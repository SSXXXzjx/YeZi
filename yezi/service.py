"""Manage one local llama-server and its numeric-only event stream."""

import http.client
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

from filelock import FileLock

from . import hub, llama, webp

ROOT = llama.ROOT
KEY = ROOT / "muse-api.key"
STATE = ROOT / ".yezi-server.json"
EVENTS = ROOT / ".yezi-events.log"
PIDFILE = ROOT / "muse-8080.pid"
LOCK = ROOT / ".yezi-server.lock"
PORT = 8080
CONTEXT = 1048576


def write_private(path, value):
    out = tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8")
    temporary = Path(out.name)
    try:
        with out:
            out.write(value)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_key():
    if KEY.is_symlink() or not KEY.is_file():
        raise ValueError("请先生成密钥，密钥文件不能是符号链接")
    KEY.chmod(0o600)
    for line in KEY.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            return line
    raise ValueError("密钥文件无有效内容，请先检查文件")


def key_file():
    with FileLock(str(KEY) + ".lock", timeout=2):
        if KEY.is_symlink() or (KEY.exists() and not KEY.is_file()):
            raise ValueError("密钥路径必须是普通文件")
        if not KEY.exists() or KEY.stat().st_size == 0:
            if running(state()):
                raise RuntimeError("服务运行中，生成新密钥前请先停止服务")
            write_private(KEY, secrets.token_hex(32) + "\n")
        read_key()
        return KEY


def models(folder):
    if not folder.is_dir():
        raise ValueError(f"目录不存在 {folder}")
    result = []
    for current, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".") and not d.startswith("llama.cpp-")]
        for name in names:
            if name.lower().endswith("-lora.gguf"):
                continue
            if name.lower().endswith(".gguf") and not re.search(r"-(?!00001)\d{5}-of-\d{5}\.gguf$", name.lower()):
                path = Path(current) / name
                if path.is_file() and path.stat().st_size and name.isprintable():
                    result.append(path)
    return sorted(result)


def is_vision(path):
    return "mmproj" in path.name.lower()


def is_qwen4(model):
    return Path(model).stem.lower().startswith(hub.QWEN_PREFIX.lower() + "-")


def model_alias(model):
    if is_qwen4(model):
        return "qwen4-35b-a3b"
    if "muse-glimmer" in Path(model).name.lower():
        return "muse-glimmer"
    return re.sub(r"[^A-Za-z0-9_.-]", "-", Path(model).stem).strip("-") or "yezi-model"


def context_size(model):
    return CONTEXT if is_qwen4(model) or "muse-glimmer" in Path(model).name.lower() else 0


def qwen_sampling(model):
    if "-AD-IQ4_XS-" in Path(model).name.upper():
        return ["--temp", "0.35", "--top-k", "20", "--top-p", "0.9", "--min-p", "0",
                "--repeat-penalty", "1", "--reasoning-effort", "high", "-n", "1024"]
    return ["--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
            "--presence-penalty", "0", "--repeat-penalty", "1"]


def command(model, vision, alias, webp_enabled=False):
    cmd = [str(llama.SERVER), "-m", str(model)]
    if vision:
        cmd += ["--mmproj", str(vision), "--image-max-tokens", "4096"]
        if webp_enabled:
            cmd += ["--video-ffmpeg-dir", str(ROOT / ".yezi-webp")]
    # Explicit context stays fixed. Leave GPU layers unset so --fit can use CPU offload.
    cmd += [
        "--alias", alias, "--host", "0.0.0.0", "--port", str(PORT), "--api-key-file", str(KEY),
        "--jinja", "--fit", "on", "-c", str(context_size(model)), "-np", "1", "-fa", "on",
        "-lv", "4", "--log-jsonl",
    ]
    if is_qwen4(model):
        cmd += ["--load-mode", "mmap", "--lazy-mode", "on", "-ctk", "q8_0", "-ctv", "q8_0",
                "-b", "512", "-ub", "128", "--reasoning", "on", *qwen_sampling(model)]
    elif context_size(model):
        cmd += ["-ctk", "q8_0", "-ctv", "q8_0", "-b", "512", "-ub", "128",
                "--temp", "1.0", "--top-p", "0.95", "--top-k", "64"]
    return cmd


def state():
    if not STATE.exists():
        return None
    info = json.loads(STATE.read_text())
    if not isinstance(info, dict) or not {"pid", "start", "alias", "model", "vision", "since"} <= info.keys():
        raise ValueError(f"服务记录不完整，请检查 {STATE}")
    return info


def process_id(pid):
    # Linux /proc start time distinguishes a recycled PID from the original process.
    base = Path("/proc") / str(pid)
    fields = (base / "stat").read_text().rsplit(")", 1)[1].split()
    return fields[19], str((base / "exe").resolve(strict=True))


def running(info):
    if not info or not isinstance(info.get("pid"), int) or info["pid"] <= 1:
        return False
    try:
        start, exe = process_id(info["pid"])
        return (start == info["start"] and exe == str(llama.SERVER.resolve())
                and (Path("/proc") / str(info["pid"]) / "cmdline").read_bytes().split(b"\0")[:-1]
                == [os.fsencode(part) for part in command(Path(info["model"]), info["vision"], info["alias"],
                                                          info.get("webp_enabled", False))])
    except (OSError, KeyError):
        return False


def health():
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            f"http://127.0.0.1:{PORT}/health", timeout=0.5,
        ) as response:
            return json.load(response).get("status") == "ok"
    except (OSError, ValueError, http.client.HTTPException):
        return False


def start(model, vision):
    paths = [model, vision]
    if is_qwen4(model) and model.name.endswith("-00001-of-00002.gguf"):
        second = model.with_name(model.name.replace("-00001-of-00002.", "-00002-of-00002."))
        if not second.is_file():
            raise ValueError(f"Qwen4 缺少第二片，请用 /hf qwen4 补下载到相同目录 {second}")
        paths.append(second)
    for path in paths:
        if path:
            with path.open("rb") as src:
                if src.read(4) != b"GGUF":
                    raise ValueError(f"GGUF 文件无效 {path}")
    alias = model_alias(model)
    with FileLock(str(LOCK), timeout=0):
        if running(state()):
            raise RuntimeError("已有服务运行中，请先查看面板或停止旧服务")
        with socket.socket() as sock:
            try:
                if os.name == "posix":
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                elif hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                sock.bind(("0.0.0.0", PORT))
                sock.listen()
            except OSError as error:
                raise RuntimeError(f"{PORT} 端口已被占用或不可用，未启动新进程。旧服务请先用 /muse 6 核对。") from error
        llama.deploy()
        webp_enabled = False
        if vision and alias == "muse-glimmer" and os.environ.get("YEZI_WEBP") != "0":
            webp_enabled = webp.prepare(ROOT / ".yezi-webp")
            if webp_enabled:
                print("WebP 解码自检通过 · Pillow", flush=True)
        key_file()
        # The pipe filter discards raw messages, including during disconnected SSH sessions.
        write_private(EVENTS, "")
        with EVENTS.open("a") as log:
            filter_proc = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).with_name("telemetry.py"))],
                stdin=subprocess.PIPE, stdout=log, stderr=subprocess.DEVNULL, start_new_session=True,
            )
        try:
            with filter_proc.stdin as pipe:
                # Do not inherit log destinations, extra API keys or disk prompt caches.
                env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "LLAMA_API_KEY"))}
                child = subprocess.Popen(command(model, vision, alias, webp_enabled), stdin=subprocess.DEVNULL,
                                         stdout=pipe, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        except BaseException:
            filter_proc.wait()
            raise
        try:
            info = dict(pid=child.pid, start=process_id(child.pid)[0], model=str(model),
                        vision=str(vision) if vision else None, alias=alias, since=time.time(), webp_enabled=webp_enabled)
            write_private(STATE, json.dumps(info))
            write_private(PIDFILE, f"{child.pid}\n")
            # Reap both processes while the shell is open without tying their lifetime to it.
            for process in (child, filter_proc):
                threading.Thread(target=process.wait, daemon=True).start()
            return info
        except BaseException:
            if child.poll() is None:
                child.terminate()
            child.wait()
            filter_proc.wait()
            raise


def stop(info):
    with FileLock(str(LOCK), timeout=0):
        if not running(info):
            raise RuntimeError("未找到匹配的叶子服务，未发送停止信号")
        os.kill(info["pid"], signal.SIGTERM)
        for _ in range(60):
            if not running(info):
                if PIDFILE.exists() and PIDFILE.read_text().strip() == str(info["pid"]):
                    PIDFILE.unlink()
                return
            time.sleep(0.25)
        raise RuntimeError("服务仍在退出，请稍后查看面板")
