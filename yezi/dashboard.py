"""Live, read-only view of the YeZi-managed server."""

from collections import deque
from pathlib import Path
import subprocess
import time

from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import service
from .telemetry import ERRORS


def gpu_rows():
    fields = "name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    try:
        raw = subprocess.run(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3, check=True)
    except (subprocess.SubprocessError, OSError):
        return ["GPU 指标暂不可用"]
    rows = []
    for line in raw.stdout.splitlines():
        parts = [v.strip() for v in line.split(",")]
        if len(parts) == 6:
            name, use, used, total, temp, power = parts
            rows.append(f"GPU {len(rows)} · {name.removeprefix('NVIDIA GeForce ')}  {use}%  ·  显存 {used}/{total} MiB"
                        f"  ·  {temp}°C  {power} W")
    return rows or ["未检测到 GPU"]


def system_usage(previous):
    try:
        cpu = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
        current = sum(cpu), cpu[3] + cpu[4]
        load = "采样中"
        if previous and current[0] > previous[0]:
            load = f"{1 - (current[1] - previous[1]) / (current[0] - previous[0]):.0%}"
        mem = {row.split()[0]: int(row.split()[1]) for row in Path("/proc/meminfo").read_text().splitlines()}
        capacity = mem["MemTotal:"] * 1024
        used = capacity - mem["MemAvailable:"] * 1024
        group = Path("/sys/fs/cgroup")
        label = "系统内存"
        if (group / "memory.max").is_file():
            limit = (group / "memory.max").read_text().strip()
            if limit.isdigit() and int(limit) < capacity:
                capacity = int(limit)
                used = int((group / "memory.current").read_text())
                label = "容器内存"
        return current, f"系统 CPU {load}  ·  {label} {used/2**30:.1f}/{capacity/2**30:.1f} GiB"
    except (OSError, ValueError, IndexError, KeyError):
        return None, "CPU / 内存指标暂不可用"


class Stats:
    def __init__(self):
        self.offset = 0
        self.recent = deque(maxlen=8)
        self.count = self.inputs = self.outputs = 0
        self.phase = "正在初始化"
        self.error = ""
        self.context = self.prompt = self.cached = None
        self.layers = self.http = ""

    def update(self, stream):
        stream.seek(self.offset)
        for line in stream:
            if not line.endswith("\n"):
                break
            self.offset += len(line)
            match line.split():
                case [stamp, "tokens", prompt, generated, rate, cache]:
                    self.inputs += int(prompt)
                    self.outputs += int(generated)
                    self.count += 1
                    self.recent.append((stamp, prompt, cache, generated, rate))
                    self.phase = "空闲"
                    self.prompt = self.cached = None
                case [_, "context", n]:
                    self.context = int(n)
                case [_, "layers", offloaded, total]:
                    self.layers = f"  ·  GPU 层 {offloaded}/{total}"
                case [stamp, "http", status]:
                    self.http = f"  ·  最近请求 {stamp} HTTP {status}"
                case [_, "input", n]:
                    self.prompt = int(n)
                    self.phase = "处理请求"
                case [_, "cached", n]:
                    self.cached = int(n)
                case [_, "generating", n, rate]:
                    self.phase = f"生成中 · {n} tokens · {rate} t/s"
                case [_, "prefill", n]:
                    self.phase = f"处理输入 · 新计算 {n} tokens"
                case [_, "error", index]:
                    if index.isdigit() and int(index) < len(ERRORS) and not self.error:
                        self.error = list(ERRORS.values())[int(index)]
                case [_, event]:
                    if event in ("busy", "idle"):
                        self.prompt = self.cached = None
                    if event in ("busy", "loaded"):
                        self.error = ""
                    self.phase = {"busy": "处理请求", "loading": "加载模型", "vision": "视觉投影已加载",
                                  "warmup": "模型预热",
                                  "loaded": "等待健康检查", "idle": "空闲"}.get(event, self.phase)

    def view(self, info, status, resources):
        summary = Text(f"{info['alias']}   ·   PID {info['pid']}   ·   0.0.0.0:{service.PORT}\n", style="bold")
        summary.append(Path(info["model"]).name + "\n")
        target = service.context_size(info["model"])
        context = f"实际上下文 {self.context:,}" if self.context else (
            f"目标上下文 {target:,}" if target else "上下文自动分配")
        age = int(time.time() - info["since"])
        elapsed = "" if status.startswith("进程已退出") else f"  ·  已运行 {max(0, age)} 秒"
        mode = "图文" if info["vision"] else "文本"
        if info.get("webp_enabled"):
            mode += " · WebP 兼容"
        summary.append(f"{mode}  ·  {context}{self.layers}{elapsed}\n", style="dim")
        summary.append(status, style="bold green" if status.startswith("就绪") else "bold yellow")
        if self.prompt is not None:
            summary.append(f"  ·  输入 {self.prompt:,}")
            if self.cached is not None:
                summary.append(f"  ·  命中缓存 {self.cached:,}")
        else:
            summary.append(self.http)
        if target and self.context and self.context != target:
            summary.append(f"\n实际上下文与目标 {target:,} 不符", style="red")
        if self.error:
            summary.append("\n" + self.error, style="red")
        table = Table("完成时间", "输入", "其中缓存", "输出", "合计", "生成 t/s", expand=True,
                      header_style="bold green", box=None)
        for stamp, prompt, cache, generated, rate in reversed(self.recent):
            table.add_row(stamp, prompt, cache, generated, str(int(prompt) + int(generated)), rate)
        if not self.recent:
            table.add_row("暂无记录", "—", "—", "—", "—", "—")
        totals = f"本次启动 · {self.count} 次 · 输入 {self.inputs:,} · 输出 {self.outputs:,} · 合计 {self.inputs+self.outputs:,}"
        return Group(
            Panel(summary, title="叶子 · llama.cpp", border_style="green"),
            Panel(Text("\n".join(resources)), title="实时资源", border_style="cyan"),
            Panel(table, title="最近请求 · tokens", subtitle=totals, border_style="green"),
            Text("仅统计 token，不显示对话正文 · Ctrl+C 返回叶子，后台服务继续运行", style="dim"),
        )


def watch(console, info):
    if not info or not service.EVENTS.exists():
        raise RuntimeError("暂无叶子启动记录，请先用 /server 启动模型")
    stats = Stats()
    previous = None
    try:
        with service.EVENTS.open(encoding="ascii", newline="") as log, Live(
            console=console, auto_refresh=False, vertical_overflow="crop",
        ) as live:
            while True:
                alive = service.running(info)
                ready = alive and service.health()
                if not alive:
                    # Let the detached filter flush the last error before the final frame.
                    time.sleep(0.15)
                stats.update(log)
                previous, system = system_usage(previous)
                if ready:
                    status = "就绪 · " + (stats.phase if stats.phase.startswith(("生成", "处理")) else "空闲")
                elif alive:
                    status = f"未就绪 · {stats.phase}"
                else:
                    status = "进程已退出或已停止"
                live.update(stats.view(info, status, [system, *gpu_rows()]), refresh=True)
                if not alive:
                    return
                time.sleep(1)
    except KeyboardInterrupt:
        console.print("已退出监控，服务状态不变。")
