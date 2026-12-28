"""Filter llama-server output before it reaches disk. One slot per server."""

import json
import re
import sys
import time


ERRORS = {
    "no kernel image": "显卡架构不匹配，请执行 /llama",
    "out of memory": "显存或内存不足，请检查资源占用",
    "failed to allocate": "内存分配失败，请检查显存和内存",
    "couldn't bind": "端口被占用",
    "address already in use": "端口被占用",
    "failed to load model": "加载模型失败，请检查 GGUF 和可用内存",
    "invalid argument": "启动参数不受当前版本支持",
    "error loading shared libraries": "动态库加载失败，请重新部署",
    "failed to load multimodal": "视觉投影文件加载失败",
    "invalid api key": "请求鉴权失败，请核对客户端密钥",
    "exceeds the available context": "请求超过上下文窗口",
    "failed to process mtmd chunk": "多模态输入处理失败",
    "cuda error": "CUDA 执行失败，请检查显存和驱动",
    "error loading model": "加载模型失败，请检查 GGUF 文件",
    "failed to decode webp buffer": "WebP 解码失败，请检查兼容模式或转存 JPEG 后新建会话",
    "failed to load image or audio file": "媒体解码失败，请用新会话单独测试 JPEG",
}
TIMING = re.compile(r"\b(prompt\s+)?eval time\s*=\s*[\d.]+ ms\s*/\s*(\d{1,12}) (?:tokens|runs)")


def log_messages(lines):
    for raw in lines:
        if raw.startswith("{"):
            try:
                record = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(record, dict) or record.get("type") != "log":
                continue
            raw = record.get("msg")
            if not isinstance(raw, str):
                continue
        yield re.sub(r"\x1b\[[0-9;]*m", "", raw)


def events(lines):
    total = cached = processed = None
    for line in log_messages(lines):
        if "processing task," in line:
            total = cached = processed = None
            yield "busy"
        elif match := re.search(r"new prompt, .*?task\.n_tokens =\s*(\d{1,12})", line):
            # Same count as OpenAI usage.prompt_tokens. The timing line excludes cache hits.
            total = int(match[1])
            processed = cached = None
            yield f"input {total}"
        elif total is not None and cached is None and (match := re.search(r"cached n_tokens =\s*(\d{1,12}), memory_seq_rm", line)):
            # This repeats for every microbatch. Only the first value is reused context.
            cached = int(match[1])
            yield f"cached {cached}"
        elif "prompt processing" in line and (match := re.search(r"n_tokens =\s*(\d{1,12})", line)):
            yield f"prefill {match[1]}"
        elif "stop processing:" in line:
            total = cached = processed = None
            yield "idle"
        elif match := re.search(r"initializing, n_slots = \d+, n_ctx_slot = (\d{1,12})", line):
            yield f"context {match[1]}"
        elif match := re.search(r"offloaded (\d{1,6})/(\d{1,6}) layers to GPU", line):
            yield f"layers {match[1]} {match[2]}"
        elif "warming up the model" in line:
            yield "warmup"
        elif match := re.search(r"done request: POST /(?:v1/)?(?:chat/completions|completions|responses|messages) \S+ (\d{3})\s*$", line):
            yield f"http {match[1]}"
        elif "loading model " in line:
            yield "loading"
        elif "loaded multimodal model" in line:
            yield "vision"
        elif "model loaded" in line:
            yield "loaded"
        elif match := re.search(r"n_gen =\s*(\d{1,12}), tg =\s*(\d+\.?\d*) t/s", line):
            yield f"generating {match[1]} {match[2]}"
        elif match := TIMING.search(line):
            if match[1]:
                processed = int(match[2])
            elif processed is not None:
                speed = re.search(r"(\d+\.?\d*) tokens per second", line)
                rate = speed[1] if speed else "-"
                prompt = total if total is not None else processed
                reuse = cached if cached is not None and cached <= prompt else "-"
                yield f"tokens {prompt} {match[2]} {rate} {reuse}"
                total = cached = processed = None
        else:
            for i, marker in enumerate(ERRORS):
                if marker in line.lower():
                    yield f"error {i}"
                    break


if __name__ == "__main__":
    sys.stdin.reconfigure(errors="replace")
    for item in events(sys.stdin):
        print(time.strftime("%H:%M:%S"), item, flush=True)
