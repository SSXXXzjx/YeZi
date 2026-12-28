"""Format a local PowerShell tunnel without running SSH or handling credentials."""

from pathlib import Path
import re

from rich.text import Text

from . import service


DEFAULT_LOGIN = "ssh -p 2222 root@gpu.example.com"
SAVED_LOGIN = Path.home() / ".config" / "yezi" / "ssh-login.txt"
DESTINATION = r"[a-zA-Z_][a-zA-Z0-9_.-]*@[a-zA-Z0-9][a-zA-Z0-9.-]*"


def parse_login(value):
    # Only reconstruct validated fields. Never copy arbitrary SSH options into PowerShell.
    value = value.strip()
    match = re.fullmatch(rf"(?:ssh[ \t]+)?-p[ \t]*([0-9]{{1,5}})[ \t]+({DESTINATION})", value)
    if match:
        port, destination = match.groups()
    else:
        match = re.fullmatch(rf"(?:ssh[ \t]+)?({DESTINATION})[ \t]+-p[ \t]*([0-9]{{1,5}})", value)
        if not match:
            raise ValueError(f"请只粘贴一条 SSH 登录命令，例如 {DEFAULT_LOGIN}。无需输入密码或公网网址。")
        destination, port = match.groups()
    if not 1 <= int(port) <= 65535:
        raise ValueError("SSH 端口应在 1 到 65535 之间")
    return f"ssh -p {int(port)} {destination}"


def current_login():
    if SAVED_LOGIN.is_file():
        return parse_login(SAVED_LOGIN.read_text(encoding="utf-8"))
    return DEFAULT_LOGIN


def command(login):
    _, _, port, destination = parse_login(login).split()
    return ("ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 "
            f"-L 127.0.0.1:{service.PORT}:127.0.0.1:{service.PORT} -p {port} {destination}")


def show(console, argument=""):
    if argument:
        login = parse_login(argument)
        try:
            SAVED_LOGIN.parent.mkdir(parents=True, exist_ok=True)
            service.write_private(SAVED_LOGIN, login + "\n")
        except OSError:
            console.print("无法保存登录地址，本次仍可复制命令。下次请重新粘贴登录命令。")
    else:
        login = current_login()
        if login == DEFAULT_LOGIN:
            console.print(Text("请在叶子中粘贴控制台提供的 SSH 登录命令，例如 " + DEFAULT_LOGIN))
            return
    base = f"http://127.0.0.1:{service.PORT}"
    console.print(Text("本地 PowerShell · 复制下一行执行，连接后保持窗口开启", style="bold green"))
    console.print(Text(command(login)), soft_wrap=True)
    console.print(Text("新开一个 PowerShell 窗口验证", style="green"))
    console.print(Text(f'curl.exe --noproxy "*" {base}/health'), soft_wrap=True)
    console.print(Text(f"DeepSeek Harness Base URL  {base}/v1"), soft_wrap=True)
    console.print(Text("换实例时，直接在叶子中粘贴新的 ssh -p 端口 用户@主机。以后输入 ssh 即可复用。", style="dim"))
