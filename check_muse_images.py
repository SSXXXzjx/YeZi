"""Run on the GPU instance. Only synthetic test images go to the loopback server."""

import base64
import http.client
import io
import json
from pathlib import Path
import shutil

from PIL import Image, ImageDraw


def sample(fmt):
    image = Image.new("RGB", (512, 320), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((64, 80, 224, 240), "#ee3322")
    draw.rectangle((288, 80, 448, 240), "#1560ee")
    buf = io.BytesIO()
    image.save(buf, fmt, quality=95)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def request(key, path, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", 8080, timeout=120)
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    try:
        body = None if payload is None else json.dumps(payload)
        conn.request("GET" if body is None else "POST", path, body, headers)
        response = conn.getresponse()
        data = response.read()
        try:
            doc = json.loads(data)
        except ValueError:
            doc = {}
        return response.status, doc
    finally:
        conn.close()


def main():
    for binary in ("ffmpeg", "ffprobe"):
        print(binary, shutil.which(binary) or "未找到")
    root = Path("/hy-tmp")
    build = root / "llama.cpp-af0cdb0a1e502a5610e4d44cb2047d27208f8c60/build/CMakeCache.txt"
    if build.is_file():
        for line in build.read_text(errors="replace").splitlines():
            if line.startswith(("LLAMA_SUBPROCESS:", "MTMD_VIDEO:")):
                print(line)
    key = next((s.strip() for s in (root / "muse-api.key").read_text().splitlines()
                if s.strip() and not s.startswith("#")), None)
    if not key:
        print("未找到有效的叶子密钥。")
        return
    status, doc = request(key, "/v1/models")
    print("模型接口 HTTP", status)
    if status != 200:
        return
    model = next((item for item in doc.get("data", [])
                  if "muse-glimmer" in str(item.get("id", "")).lower()), None)
    if not model:
        print("未找到 Muse-Glimmer，请核对 /server 当前模型。")
        return
    print("模型 ID", model["id"])
    modes = model.get("architecture", {}).get("input_modalities", [])
    print("输入类型", [m for m in ("text", "image", "video") if m in modes])
    if modes and "image" not in modes:
        print("未启用图片输入，请在 /server 重新选择匹配的 mmproj。")
        return
    pidfile = root / "muse-8080.pid"
    enabled = False
    if pidfile.is_file():
        pid = pidfile.read_text().strip()
        if pid.isdigit():
            try:
                args = (Path("/proc") / pid / "cmdline").read_bytes().split(b"\0")
                enabled = b"--video-ffmpeg-dir" in args and b"/hy-tmp/.yezi-webp" in args
            except OSError:
                pass
    print("当前进程的叶子 WebP 兼容模式", "已启用" if enabled else "未检测到")
    results = {}
    for fmt in ("JPEG", "PNG", "WEBP"):
        try:
            uri = sample(fmt)
        except (KeyError, OSError, ValueError):
            print(fmt, "当前 Pillow 无法生成该格式，跳过")
            continue
        content = [{"type": "image_url", "image_url": {"url": uri}},
                   {"type": "text", "text": "What color is the circle?"}]
        status, doc = request(key, "/v1/chat/completions", {
            "model": model["id"], "messages": [{"role": "user", "content": content}],
            "max_tokens": 2, "stream": False,
        })
        failed = "Failed to load image or audio file" in str(doc.get("error", doc.get("message", "")))
        if status == 200 and not doc.get("choices"):
            print(fmt, "HTTP 200，未返回生成结果")
            continue
        results[fmt] = "decode" if failed else status
        print(fmt, "HTTP", status, "解码失败" if failed else "", flush=True)
    if results.get("JPEG") == 200 and results.get("WEBP") == "decode":
        if enabled:
            print("兼容模式下 WebP 仍失败，请暂用 JPEG 并核对 /status 的错误提示。")
        else:
            print("请用新版叶子的 /server 重新启动图文模型，确认面板显示 WebP 兼容。")
    elif len(results) == 3 and all(v == 200 for v in results.values()):
        print("三种样图均被云端接受。请在 Harness 新会话单独上传 JPEG 样图对比。")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError:
        print("请在恒源云实例检查 /hy-tmp/muse-api.key 是否存在。")
    except (OSError, http.client.HTTPException) as error:
        print(type(error).__name__, "请在叶子 /status 检查 8080 服务是否就绪。")
