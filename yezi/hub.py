"""Browse public model repositories and download exactly the checked files."""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from prompt_toolkit.application import Application, get_app
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import FormattedTextControl, Layout, Window
from rich.cells import cell_len
from rich.filesize import decimal
from rich.text import Text


MUSE_REPO = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
QWEN_REPO = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
QWEN_PREFIX = QWEN_REPO.split("/")[1].removesuffix("-GGUF")
DEFAULT_REPOS = {"muse": MUSE_REPO, "qwen4": QWEN_REPO}
QWEN_WEIGHTS = tuple(f"{QWEN_PREFIX}-AD-Q4_K_M-{part:05d}-of-00002.gguf" for part in (1, 2))


@dataclass(frozen=True)
class Repository:
    name: str
    revision: str = "main"
    focus: str = ""


@dataclass(frozen=True)
class File:
    name: str
    size: int | None

    @property
    def kind(self):
        name = self.name.lower()
        if "mmproj" in name:
            return "视觉"
        if name.endswith("-lora.gguf"):
            return "LoRA"
        if name.endswith((".gguf", ".safetensors", ".pt", ".pth", ".bin", ".onnx", ".ckpt")):
            return "模型"
        return "文件"


def safe_name(name):
    if (not name or "\\" in name or ":" in name or any(not c.isprintable() for c in name)
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError(f"无效的仓库路径 {name!r}")
    return name


def parse_repo(value):
    link = urlsplit(value.strip())
    if link.scheme or link.netloc:
        if link.scheme not in ("http", "https") or link.netloc.lower() not in (
            "huggingface.co", "www.huggingface.co", "hf.co", "hf-mirror.com",
        ):
            raise ValueError("请使用 Hugging Face 模型仓库链接")
    parts = [unquote(part) for part in link.path.strip("/").split("/")]
    if parts[0] in ("datasets", "spaces"):
        raise ValueError("这里只支持模型仓库")
    routes = ("tree", "blob", "resolve", "raw")
    n = 1 if len(parts) == 1 or (len(parts) > 2 and parts[1] in routes and parts[2] not in routes) else 2
    name = "/".join(parts[:n])
    if not all(re.fullmatch(r"[\w][\w.-]*", part) for part in parts[:n]):
        raise ValueError("请输入仓库链接或 作者/仓库名")
    rest = parts[n:]
    if not rest:
        return Repository(name)
    if len(rest) < 2 or rest[0] not in routes:
        raise ValueError("请使用仓库首页、目录链接或文件链接")
    revision = safe_name(rest[1])
    focus = "/".join(rest[2:])
    if focus or rest[0] != "tree":
        safe_name(focus)
    return Repository(name, revision, focus)


def endpoint():
    url = (os.getenv("HF_ENDPOINT") or "https://hf-mirror.com").rstrip("/")
    if url not in ("https://hf-mirror.com", "https://huggingface.co"):
        raise ValueError("请将 HF_ENDPOINT 设为 https://hf-mirror.com 或 https://huggingface.co")
    return url


class RateLimited(Exception):
    def __init__(self, seconds):
        self.seconds = seconds
        super().__init__(f"仓库 API 限流，请在 {seconds} 秒后重试。")


def retry_seconds(error):
    response = getattr(error, "response", None)
    headers = {key.lower(): value for key, value in getattr(response, "headers", {}).items()}
    for pattern, source in (
        (r"^\s*(\d+)\s*$", headers.get("retry-after", "")),
        (r"\bt\s*=\s*(\d+)", headers.get("ratelimit", "")),
        (r"retry after\s+(\d+)\s*seconds?", str(error)),
    ):
        match = re.search(pattern, source, re.I)
        if match:
            return max(1, int(match[1]))
    return 300


def list_files(repo):
    try:
        from huggingface_hub import HfApi
    except ImportError as error:
        raise RuntimeError("缺少 huggingface_hub，请用当前 Python 安装项目依赖") from error

    url = endpoint()
    try:
        api = HfApi(endpoint=url, token=False)
        info = api.model_info(repo.name, revision=None if repo.revision == "main" else repo.revision,
                              files_metadata=True, timeout=25)
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status == 429 or (status is None and "429 Too Many Requests" in str(error)):
            raise RateLimited(retry_seconds(error)) from error
        raise RuntimeError(f"无法读取 {repo.name}，请检查网络、版本和公开访问权限。{error}") from error
    files = [File(safe_name(f.rfilename), f.size) for f in info.siblings or []]
    if not files:
        raise ValueError("此仓库没有可下载的文件")
    files.sort(key=lambda f: (f.kind == "文件", f.name.casefold()))
    return Repository(repo.name, info.sha or repo.revision, repo.focus), files


def bundled_files(repo):
    if repo.name not in DEFAULT_REPOS.values() or repo.revision != "main":
        return None
    catalog = Path(__file__).with_name("repositories.json")
    if not catalog.is_file():
        return None
    entry = json.loads(catalog.read_text(encoding="utf-8"))[repo.name]
    files = [File(safe_name(name), size) for name, size in entry["files"].items()]
    if repo.focus and not any(file.name == repo.focus or file.name.startswith(repo.focus + "/") for file in files):
        return None
    files.sort(key=lambda file: (file.kind == "文件", file.name.casefold()))
    return Repository(repo.name, entry["revision"], repo.focus), files


class Catalog:
    def __init__(self):
        self.cache = {}
        self.retry_at = {}

    def browse(self, repo, console):
        url = endpoint()
        key = (url, repo.name, repo.revision)
        now = time.monotonic()
        self.cache = {key: entry for key, entry in self.cache.items() if entry[0] > now}
        if key in self.cache:
            _, revision, files = self.cache[key]
            console.print(Text("已复用最近 5 分钟的文件清单。", style="dim"))
            return Repository(repo.name, revision, repo.focus), files

        for attempt in range(2):
            remaining = math.ceil(self.retry_at.get(url, 0) - time.monotonic())
            if remaining <= 0:
                try:
                    resolved, files = list_files(repo)
                except RateLimited as error:
                    remaining = error.seconds
                    self.retry_at[url] = time.monotonic() + remaining
                else:
                    self.cache[key] = (time.monotonic() + 300, resolved.revision, files)
                    return resolved, files
            fallback = bundled_files(repo)
            if fallback:
                console.print(Text(f"API 限流，{remaining} 秒后可刷新。正在使用内置清单 "
                                   f"{fallback[0].revision[:8]}，可能缺少新文件。", style="yellow"))
                return fallback
            if attempt or remaining > 300:
                raise RuntimeError(f"{url} 的 API 仍在限流，请在 {remaining} 秒后重新输入 /hf。")
            console.print(Text(f"API 限流，{remaining} 秒后自动重试一次。按 Ctrl+C 取消。", style="yellow"))
            time.sleep(remaining)


def total_size(files):
    sizes = [f.size for f in files]
    if sizes and all(size is None for size in sizes):
        return "大小未知"
    return decimal(sum(s or 0 for s in sizes)) + (" + 未知" if None in sizes else "")


def compact(name, width):
    if cell_len(name) <= width:
        return name
    # Preserve the quantization and extension at the end of long filenames.
    tail = ""
    for char in reversed(name):
        if cell_len(tail + char) > width - 1:
            break
        tail = char + tail
    return "…" + tail


def choose_files(repo, files, style):
    index = next((i for i, f in enumerate(files) if f.name == repo.focus), None)
    checked = set()
    cursor = index if index is not None else next(
        (i for i, f in enumerate(files) if f.name.startswith(repo.focus + "/")), 0,
    )
    keys = KeyBindings()

    def page():
        return max(1, min(15, get_app().output.get_size().rows - 6))

    @keys.add("up")
    @keys.add("down")
    @keys.add("pageup")
    @keys.add("pagedown")
    def move(event):
        nonlocal cursor
        offset = {"up": -1, "down": 1, "pageup": -page(), "pagedown": page()}
        cursor = max(0, min(len(files) - 1, cursor + offset[event.key_sequence[0].key]))

    @keys.add(" ")
    def toggle(event):
        checked.symmetric_difference_update({cursor})

    @keys.add("a")
    @keys.add("A")
    def all_files(event):
        if len(checked) == len(files):
            checked.clear()
        else:
            checked.update(range(len(files)))

    @keys.add("enter")
    def accept(event):
        if checked:
            event.app.exit(result=[files[i] for i in sorted(checked)])
        else:
            event.app.output.bell()

    @keys.add("escape")
    @keys.add("c-c")
    def cancel(event):
        event.app.exit()

    def rows():
        width = get_app().output.get_size().columns
        count = page()
        start = max(0, min(cursor - count // 2, len(files) - count))
        lines = [("class:brand", f"{cursor + 1}/{len(files)}  {repo.name}\n")]
        for i in range(start, min(start + count, len(files))):
            f = files[i]
            size = decimal(f.size) if f.size is not None else "未知"
            prefix = f"{'❯' if i == cursor else ' '} [{'x' if i in checked else ' '}] {f.kind} {size:>10}  "
            lines.append(("class:brand" if i == cursor else "",
                          prefix + compact(f.name, max(5, width - cell_len(prefix) - 1)) + "\n"))
        lines.append(("", f"{files[cursor].name}\n"))
        lines.append(("class:brand", f"已选 {len(checked)} 项 · {total_size(files[i] for i in checked)}\n"))
        hint = "↑↓ 移动 · 空格勾选 · A 全选/清空 · Enter 确认 · Esc 返回"
        lines.append(("", hint if width >= cell_len(hint) else "↑↓ 空格多选 Enter确认 Esc返回"))
        return lines

    window = Window(FormattedTextControl(rows, focusable=True, show_cursor=False),
                    height=lambda: min(page(), len(files)) + 4, wrap_lines=False)
    return Application(layout=Layout(window), key_bindings=keys, style=style, erase_when_done=True).run()


def download_files(repo, files, folder, console):
    folder = folder.resolve()
    hf = shutil.which("hf") or shutil.which("hf", path=str(Path(sys.executable).parent))
    if not hf:
        raise RuntimeError("找不到 hf 命令，请在 YeZi 所在的 Python 环境安装项目依赖并检查 PATH")
    env = dict(os.environ, HF_ENDPOINT=endpoint(), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               HF_HUB_DISABLE_PROGRESS_BARS="0")
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(key, None)
    if env["HF_ENDPOINT"] == "https://hf-mirror.com":
        env["HF_HUB_DISABLE_XET"] = "1"
    if not sys.stderr.isatty():
        env["TQDM_POSITION"] = "-1"
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / ".cache/huggingface").resolve().is_relative_to(folder):
        raise ValueError("下载缓存指向目标目录以外，请更换目录")
    for i, f in enumerate(files, 1):
        target = folder / safe_name(f.name)
        if not target.resolve().is_relative_to(folder) or target.is_symlink():
            raise ValueError(f"目标路径不安全 {target}")
        console.print(Text(f"[{i}/{len(files)}] {f.name} · {total_size([f])}", style="green"))
        cmd = [hf, "download", repo.name, "--revision", repo.revision, "--local-dir", str(folder), "--", f.name]
        if subprocess.run(cmd, env=env).returncode:
            raise RuntimeError(f"{f.name} 下载失败。已完成 {i-1} 项，重新选择同一目录可重试。")
        if not target.is_file() or (f.size is not None and target.stat().st_size != f.size):
            raise RuntimeError(f"文件缺失或大小不符，请检查 {target}")
        console.print(Text(f"已完成 {i}/{len(files)} 项 · {i / len(files):.0%}", style="dim"))
    console.print(Text(f"下载完成 · {len(files)} 项 · {total_size(files)} · {folder}", style="green"))
