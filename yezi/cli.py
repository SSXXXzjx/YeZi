import argparse
import sys

from rich.console import Console
from rich.text import Text

from . import tunnel
from .shell import run_shell


def parser():
    root = argparse.ArgumentParser(
        prog="yezi", description="叶子 · 下载 GGUF 模型、部署 llama.cpp 并管理服务",
        epilog="运行 yezi 进入交互界面。输入 /hf 选择 Muse 或 Qwen4 仓库，/help 查看全部命令。",
    )
    commands = root.add_subparsers(dest="action")
    commands.add_parser("ssh", help="输出本地 PowerShell 隧道命令")
    return root


def interactive():
    return sys.stdin.isatty() and sys.stdout.isatty()


def main(argv=None, *, console=None):
    console = console or Console(
        stderr=True, markup=False, highlight=False,
        force_terminal=None if sys.stderr.isatty() else False,
    )
    root = parser()
    args = root.parse_args(argv)
    if args.action == "ssh":
        try:
            tunnel.show(console)
        except (OSError, ValueError) as error:
            console.print(Text(str(error), style="red"))
            return 1
        return 0
    if not interactive():
        root.print_help()
        return 0
    return run_shell(console)
