import argparse
import os
import re
import shlex
import sqlite3
import sys
from pathlib import Path

from filelock import Timeout
from PIL import Image
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from tqdm import tqdm

from .archive import package_dataset
from .images import FORMATS, label_bytes, write_image
from .job import open_job
from .model import (
    DEFAULT_MODEL_PATH, DEFAULT_PROMPT, MODEL_CATALOG, MODEL_ID, LocalTagger, catalog_path, download_model,
)
from .shell import run_shell, select_option


ACTIONS = {"tag": ("打标签", "tags"), "rename": ("重命名", "renamed"), "resize": ("缩放", "resized")}


def parser():
    root = argparse.ArgumentParser(prog="yezi", description="叶子 · 本地图片打标签与批处理")
    commands = root.add_subparsers(dest="action")
    for name, (label, _) in ACTIONS.items():
        command = commands.add_parser(name, help=label)
        command.add_argument("source", type=Path, metavar="图片目录")
        command.add_argument("-o", "--output", type=Path, help=f"输出目录，默认是图片目录下的 {ACTIONS[name][1]}/")
        if name == "tag":
            command.add_argument("--model-path", type=Path, help=f"本地模型目录，默认使用 {DEFAULT_MODEL_PATH}")
            prompts = command.add_mutually_exclusive_group()
            prompts.add_argument("--prompt", help="覆盖默认提示词")
            prompts.add_argument("--prompt-file", type=Path, help="从 UTF-8 文本文件读取提示词")
            command.add_argument("--format", choices=FORMATS, default="txt", help="标签格式，默认 txt")
            trial = command.add_mutually_exclusive_group()
            trial.add_argument("--preview", dest="preview", action="store_true", help="先试跑两张并等待确认，默认开启")
            trial.add_argument("--no-preview", dest="preview", action="store_false", help="直接处理全部图片")
            command.set_defaults(preview=True)
            zip_option(command, default=True)
        elif name == "rename":
            command.add_argument("--prefix", default="image", help="文件名前缀，默认 image")
        else:
            command.add_argument("--long-edge", type=int, default=1024, help="缩放后的长边像素，默认 1024")
    resume = commands.add_parser("resume", help="从输出目录恢复任务")
    resume.add_argument("output", type=Path, metavar="输出目录")
    resume.add_argument("--no-preview", action="store_true", help="跳过尚未确认的试跑")
    zip_option(resume, default=None)
    return root


def zip_option(command, *, default):
    command.add_argument(
        "--zip", action=argparse.BooleanOptionalAction, default=default,
        help="将打标签结果打包为 dataset.zip，可用 --no-zip 关闭",
    )


def interactive():
    return sys.stdin.isatty() and sys.stdout.isatty()


def configured_model_path():
    return os.environ.get("YEZI_MODEL_PATH") or os.environ.get("LIZI_MODEL_PATH")


def model_default():
    return Path(configured_model_path() or DEFAULT_MODEL_PATH).expanduser()


def catalog_model_at(folder):
    return next(
        (model_id for model_id in MODEL_CATALOG if catalog_path(DEFAULT_MODEL_PATH, model_id).resolve() == folder),
        None,
    )


def resolve_job(args):
    if args.action == "resume":
        return args.output.expanduser().resolve(), None
    source = args.source.expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"找不到图片目录：{source}")
    output = (args.output or source / ACTIONS[args.action][1]).expanduser().resolve()
    if output == source:
        raise ValueError("请使用与图片目录不同的输出目录")
    settings = {"source": str(source), "action": args.action, "preview": False}
    if args.action == "tag":
        instruction = args.prompt
        if args.prompt_file is not None:
            instruction = args.prompt_file.expanduser().read_text(encoding="utf-8-sig")
        if instruction is not None and not instruction.strip():
            raise ValueError("自定义提示词不能为空")
        folder = (args.model_path or model_default()).expanduser().resolve()
        model_id = getattr(args, "model_id", None) or catalog_model_at(folder)
        settings.update(
            format=args.format, preview=args.preview, zip=args.zip, prompt=instruction if instruction is not None else DEFAULT_PROMPT,
            model_path=str(folder), model_id=model_id, offer_model_download=model_id is not None,
        )
    elif args.action == "rename":
        if not re.fullmatch(r"[^\\/:*?\"<>|\x00-\x1f]{1,60}", args.prefix) or not args.prefix.strip():
            raise ValueError("文件名前缀须为 1–60 个字符，且不能包含路径分隔符或特殊字符")
        settings["prefix"] = args.prefix
    else:
        if not 1 <= args.long_edge <= 16384:
            raise ValueError("长边像素须在 1–16384 之间")
        settings["long_edge"] = args.long_edge
    return output, settings


def progress(total, desc, console, initial=0):
    return tqdm(total=total, initial=initial, desc=desc, unit="张", file=console.file, dynamic_ncols=True)


def preview(job, items, tagger, console):
    samples = []
    with progress(len(items), "试跑", console) as bar:
        for item in items:
            try:
                raw = tagger.generate(job.input_path(item), job.settings["prompt"])
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                raise ValueError(f"试跑图片 {item['source']} 失败：{error}") from error
            samples.append((raw, item["id"]))
            bar.update()
    for (raw, _), item in zip(samples, items):
        console.print(Panel(Text(raw), title=Text(item["source"]), border_style="green"))
    if not select_option("使用这些设置继续整个任务？", [(True, "继续打标签")]):
        console.print("试跑已结束。可修改设置重试，或用 resume 继续。")
        return False
    job.approve(samples)
    return True


class ModelDownloadDeclined(Exception):
    pass


def offer_model_download(folder, console, model_id):
    if not interactive():
        raise RuntimeError(f"模型缺失或不完整：{folder}。请在交互终端确认下载，或用 --model-path 指定本地模型。")
    with tqdm.external_write_mode(file=console.file):
        console.print(Text(f"模型缺失或不完整。将下载 {model_id}（约 {MODEL_CATALOG[model_id]}）到 {folder}。"))
        if not select_option("自动下载模型？", [(True, "开始下载")]):
            raise ModelDownloadDeclined
    # The downloader updates tqdm from worker threads, outside the write lock.
    download_model(folder, model_id, progress_file=console.file)


def process(job, skip_preview, console):
    if not job.approved and not (skip_preview or interactive()):
        raise ValueError("试跑需要交互终端。自动化运行时请加 --no-preview。")
    items = job.items()
    action = job.settings["action"]
    tagger = None
    if action == "tag":
        folder = Path(job.settings["model_path"])
        model_id = job.settings.get("model_id") or catalog_model_at(folder)
        if model_id is None and job.settings.get("offer_model_download"):
            model_id = MODEL_ID
        callback = (lambda target: offer_model_download(target, console, model_id)) if model_id else None
        tagger = LocalTagger(folder, download_missing=callback)
    if not job.approved:
        if skip_preview:
            job.approve()
        elif not preview(job, items[:2], tagger, console):
            return 0
        items = job.items()
    pending = [item for item in items if not job.is_finished(item)]
    completed = len(items) - len(pending)
    failures = 0

    def write(item, stage):
        source = job.input_path(item)
        if action == "tag":
            raw = item["preview"]
            if raw is None:
                raw = tagger.generate(source, job.settings["prompt"])
            stage.write_bytes(label_bytes(raw, job.settings["format"]))
        else:
            write_image(action, source, stage, job.settings)

    with progress(len(items), ACTIONS[action][0], console, completed) as bar:
        for item in pending:
            try:
                job.publish(item, lambda stage: write(item, stage))
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                failures += 1
                with tqdm.external_write_mode(file=console.file):
                    console.print(Text(f"{item['source']} 失败：{error}", style="red"))
            bar.update()
    console.print(Text(f"完成 {len(items) - failures}/{len(items)} 张  ·  {job.output}", style="green"))
    if failures:
        console.print(Text(f"处理失败 {failures} 张。检查后继续：{resume_command(job.output)}", style="yellow"))
        return 1
    if action == "tag" and job.settings.get("zip", True):
        try:
            target = package_dataset(job, items, lambda: progress(len(items), "打包 ZIP", console))
        except (OSError, ValueError, RuntimeError) as error:
            raise RuntimeError(f"ZIP 打包失败：{error}\n继续：{resume_command(job.output)}") from error
        console.print(Text(f"ZIP 数据集  ·  {target}", style="green"))
    return 0


def resume_command(output):
    return f"yezi resume {shlex.quote(str(output))}"


def run_job(args, console):
    output = None
    try:
        output, settings = resolve_job(args)
        with open_job(output, settings) as job:
            if settings is None and args.zip is not None:
                job.set_zip(args.zip)
            return process(job, getattr(args, "no_preview", False), console)
    except ModelDownloadDeclined:
        console.print("已取消下载。输入 /model 选择本地模型，或用 --model-path 指定目录。", style="yellow")
        return 0
    except (KeyboardInterrupt, EOFError):
        console.print("任务已中断。", style="yellow")
        if output is not None:
            console.print(Text(f"继续：{resume_command(output)}"))
        return 130
    except Timeout:
        console.print("输出目录已有任务正在运行。", style="red")
        return 1
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        console.print(Text(str(error), style="red"))
        return 1


def main(argv=None, *, console=None):
    console = console or Console(
        stderr=True, markup=False, highlight=False,
        force_terminal=None if sys.stderr.isatty() else False,
    )
    root = parser()
    args = root.parse_args(argv)
    if args.action is not None:
        return run_job(args, console)
    if not interactive():
        root.print_help()
        return 0

    return run_shell(console, model_default(), lambda command: run_job(command, console), model_root=DEFAULT_MODEL_PATH)
