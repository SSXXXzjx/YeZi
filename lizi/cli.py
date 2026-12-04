import argparse
import os
import re
import shlex
import sqlite3
import sys
from pathlib import Path

from filelock import Timeout
from PIL import Image
from prompt_toolkit import prompt
from prompt_toolkit.completion import PathCompleter
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from tqdm import tqdm

from .images import FORMATS, label_bytes, write_image
from .job import open_job
from .model import DEFAULT_MODEL_PATH, DEFAULT_PROMPT, MODEL_ID, LocalTagger


ACTIONS = {"tag": ("打标签", "tags"), "rename": ("重命名", "renamed"), "resize": ("缩放", "resized")}


def parser():
    root = argparse.ArgumentParser(prog="lizi", description="栗子 · 本地图片打标签与批处理")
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
        elif name == "rename":
            command.add_argument("--prefix", default="image", help="文件名前缀，默认 image")
        else:
            command.add_argument("--long-edge", type=int, default=1024, help="缩放后的长边像素，默认 1024")
    resume = commands.add_parser("resume", help="从输出目录恢复任务")
    resume.add_argument("output", type=Path, metavar="输出目录")
    resume.add_argument("--no-preview", action="store_true", help="跳过尚未确认的试跑")
    return root


def interactive():
    return sys.stdin.isatty() and sys.stdout.isatty()


def ask(label, *, default="", path=False):
    completer = PathCompleter(only_directories=True, expanduser=True) if path else None
    return prompt(label + "  ", default=default, completer=completer).strip()


def model_default():
    return Path(os.environ.get("LIZI_MODEL_PATH") or DEFAULT_MODEL_PATH).expanduser()


def menu(root, console):
    console.print(Panel("1 打标签   2 批量重命名   3 批量缩放   4 继续任务   0 退出",
                        title="栗子", border_style="yellow"))
    choice = ask("选择操作", default="1")
    if choice == "0":
        return None
    if choice == "4":
        return root.parse_args(["resume", ask("输出目录", path=True)])
    action = {"1": "tag", "2": "rename", "3": "resize"}.get(choice)
    if not action:
        raise ValueError("请选择 0 到 4")
    arguments = [action]
    if action == "tag":
        console.print(MODEL_ID, style="dim")
        model = ask("本地模型目录（Tab 补全）", default=str(model_default()), path=True)
        if model:
            arguments.extend(("--model-path", model))
    source = ask("图片目录（Tab 补全）", path=True)
    if not source:
        raise ValueError("请输入图片目录")
    arguments.append(source)
    output = ask(f"输出目录（留空使用 {ACTIONS[action][1]}/）", path=True)
    if output:
        arguments.extend(("--output", output))
    if action == "tag":
        output_format = ask("标签格式（txt / json / csv）", default="txt")
        arguments.extend(("--format", output_format))
        instruction = ask("自定义提示词（留空使用默认）")
        if instruction:
            arguments.extend(("--prompt", instruction))
        if not confirm("先试跑两张？[Y/n]", default=True):
            arguments.append("--no-preview")
    elif action == "rename":
        arguments.extend(("--prefix", ask("文件名前缀", default="image")))
    else:
        arguments.extend(("--long-edge", ask("长边像素", default="1024")))
    return root.parse_args(arguments)


def confirm(label, default=False):
    while True:
        answer = ask(label).lower()
        if not answer:
            return default
        if answer in {"y", "yes", "是"}:
            return True
        if answer in {"n", "no", "否"}:
            return False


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
        settings.update(
            format=args.format, preview=args.preview, prompt=instruction if instruction is not None else DEFAULT_PROMPT,
            model_path=str((args.model_path or model_default()).expanduser().resolve()),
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
        console.print(Panel(Text(raw), title=Text(item["source"]), border_style="yellow"))
    if not confirm("使用这些设置继续整个任务？[y/N]"):
        console.print("试跑已结束。可修改设置重试，或用 resume 继续。")
        return False
    job.approve(samples)
    return True


def process(job, skip_preview, console):
    if not job.approved and not (skip_preview or interactive()):
        raise ValueError("试跑需要交互终端。自动化运行时请加 --no-preview。")
    items = job.items()
    action = job.settings["action"]
    tagger = LocalTagger(job.settings["model_path"]) if action == "tag" else None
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
    return int(bool(failures))


def resume_command(output):
    return f"lizi resume {shlex.quote(str(output))}"


def main(argv=None, *, console=None):
    console = console or Console(stderr=True, markup=False, highlight=False)
    root = parser()
    args = root.parse_args(argv)
    output = None
    try:
        if args.action is None:
            if not interactive():
                root.print_help()
                return 0
            args = menu(root, console)
            if args is None:
                return 0
        output, settings = resolve_job(args)
        with open_job(output, settings) as job:
            return process(job, getattr(args, "no_preview", False), console)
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
