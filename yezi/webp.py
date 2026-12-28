"""Serve WebP stills to the pinned mtmd decoder, without changing system FFmpeg."""

import io
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def prepare(folder):
    """Install two private launchers for llama-server's --video-ffmpeg-dir."""
    from PIL import Image, features

    if not features.check("webp"):
        print("当前 Pillow 缺少 WebP 支持，继续使用系统解码。")
        return False
    folder.mkdir(mode=0o700, exist_ok=True)
    if folder.is_symlink() or folder.stat().st_uid != os.geteuid():
        raise RuntimeError(f"请检查 WebP 工具目录的归属和路径 {folder}")
    folder.chmod(0o700)
    for name in ("ffprobe", "ffmpeg"):
        args = [sys.executable, "-P", str(Path(__file__).resolve()), name]
        path = folder / name
        if path.is_symlink():
            raise RuntimeError(f"WebP 工具不能是符号链接 {path}")
        path.write_text('#!/bin/sh\nexec ' + shlex.join(args) + ' "$@"\n', encoding="utf-8", newline="\n")
        path.chmod(0o700)

    # Exercise both executables before the GPU allocation. No user photo or API key is read.
    buf = io.BytesIO()
    image = Image.new("RGB", (16, 8), (31, 120, 200))
    image.save(buf, "WEBP", lossless=True)
    for name, expected in (("ffprobe", b"width=16\nheight=8\nr_frame_rate=1/1\nnb_frames=1\n"),
                           ("ffmpeg", image.tobytes())):
        try:
            result = subprocess.run([str(folder / name), "cache:pipe:0"], input=buf.getvalue(),
                                    capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f"无法运行 WebP {name} 自检，可用 YEZI_WEBP=0 yezi 恢复系统解码") from error
        if result.returncode or result.stdout != expected:
            raise RuntimeError(f"WebP {name} 自检失败，可用 YEZI_WEBP=0 yezi 暂时恢复系统解码")
    return True


def decode(name, data, output):
    from PIL import Image

    with Image.open(io.BytesIO(data), formats=["WEBP"]) as image:
        if image.width * image.height > Image.MAX_IMAGE_PIXELS:
            raise ValueError("WebP exceeds Pillow's pixel limit")
        if name == "ffprobe":
            # mtmd requires a positive frame rate even for a still image.
            fields = f"width={image.width}\nheight={image.height}\nr_frame_rate=1/1\nnb_frames=1\n"
            output.write(fields.encode("ascii"))
        else:
            # mtmd requests the first frame in packed RGB24 at its original dimensions.
            if image.mode == "RGBA":
                background = Image.new("RGB", image.size, "white")
                background.paste(image, mask=image.getchannel("A"))
                image = background
            output.write(image.convert("RGB").tobytes())


def main(name, args):
    if name not in ("ffprobe", "ffmpeg"):
        return 1
    if "cache:pipe:0" not in args:
        os.execvp(name, [name, *args])
    stream = sys.stdin.buffer
    header = stream.read(12)
    if header[:4] == b"RIFF" and header[8:] == b"WEBP":
        decode(name, header + stream.read(), sys.stdout.buffer)
        return 0

    # Replay the inspected prefix and stream the rest to the original video tool.
    with subprocess.Popen([name, *args], stdin=subprocess.PIPE) as child:
        try:
            with child.stdin as target:
                target.write(header)
                shutil.copyfileobj(stream, target)
        except BrokenPipeError:
            pass  # ffprobe can finish before the input ends
        return child.wait()


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1], sys.argv[2:]))
    except (OSError, ValueError, RuntimeError):
        sys.exit(1)
