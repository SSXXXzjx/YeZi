import re
from pathlib import Path

from prompt_toolkit import prompt
from prompt_toolkit.application import Application
from prompt_toolkit.completion import Completer, Completion, PathCompleter
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import FormattedTextControl, Layout, Window
from prompt_toolkit.styles import Style
from rich.cells import cell_len
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import dashboard, hub, llama, service, tunnel
from .brand import KITTEN, LEAF_GREEN, LEAF_GREEN_256, SLOGAN


COMMANDS = {
    "hf": "选择 Muse、Qwen4 或其他仓库，支持 /hf muse 和 /hf qwen4",
    "llama": "部署 llama.cpp CUDA 环境（不启动）",
    "server": "选择 GGUF、启动服务、管理 API Key 和停服",
    "status": "实时资源、服务状态与请求 token 用量",
    "ssh": "生成本地 PowerShell 隧道命令，支持直接粘贴 SSH 登录命令",
    "muse": "查看 Muse 启停、密钥、日志和 DeepSeek Harness 配置",
    "help": "全部命令",
    "clear": "清屏并显示首页",
    "exit": "退出叶子",
}
PROMPT_STYLE = Style.from_dict({
    "brand": "fg:#94d88b bold",
    "arrow": "fg:#7bc9a0 bold",
    "completion-menu.completion": "bg:#182e22 fg:#cce3ce",
    "completion-menu.completion.current": "bg:#a8e6a2 fg:#173322 bold",
})


class ShellCompleter(Completer):
    def get_completions(self, document, complete_event):
        text = document.text_before_cursor.lstrip()
        if text.startswith(("/", "\\")) and " " not in text:
            for command, label in COMMANDS.items():
                if command.startswith(text[1:]):
                    yield Completion(text[0] + command, -len(text), display_meta=label)


def show_commands(console, names):
    table = Table.grid(padding=(0, 2))
    table.add_column(style="#94d88b", no_wrap=True)
    table.add_column(style="#cce3ce")
    for name in names:
        table.add_row("/" + name, COMMANDS[name])
    console.print(table)


def show_banner(console):
    color = {"truecolor": LEAF_GREEN, "256": LEAF_GREEN_256}.get(console.color_system, "green")
    panel_width = min(20, console.width)
    if panel_width < cell_len(SLOGAN) + 4:
        console.print(Text(SLOGAN, style=color))
        return
    for row in KITTEN:
        padding = " " * ((panel_width - cell_len(row)) // 2)
        console.print(Text(padding + row, style=color, no_wrap=True))
    intro = Text(SLOGAN, justify="center")
    console.print(Panel(intro, width=panel_width, border_style=color))


def path_value(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    if not value:
        raise ValueError("请输入路径")
    return Path(value).expanduser()


def select_option(title, options, *, current=None, start_first=False, wrap_lines=False):
    choices = (*options, (None, "返回"))
    selected = 0 if start_first else len(choices) - 1
    bindings = KeyBindings()

    @bindings.add("up")
    def move_up(event):
        nonlocal selected
        selected = max(0, selected - 1)

    @bindings.add("down")
    def move_down(event):
        nonlocal selected
        selected = min(len(choices) - 1, selected + 1)

    @bindings.add("enter")
    def accept(event):
        event.app.exit(result=choices[selected][0])

    @bindings.add("escape")
    def cancel(event):
        event.app.exit()

    @bindings.add("c-c")
    def interrupt(event):
        event.app.exit(exception=KeyboardInterrupt())

    def rows():
        lines = [("class:brand", f"{title}\n")]
        if current is not None:
            lines.append(("", f"当前 · {current}\n"))
        start = max(0, min(selected - 5, len(choices) - 10))
        for index, (_, label) in enumerate(choices[start:start + 10], start):
            active = index == selected
            lines.append(("class:brand" if active else "", f"{'❯' if active else ' '} {label}\n"))
        lines.append(("", "↑↓ 选择 · Enter 确认"))
        return lines

    control = FormattedTextControl(rows, focusable=True, show_cursor=False)
    height = None if wrap_lines else min(len(choices), 10) + 2 + (current is not None)
    window = Window(control, height=height, wrap_lines=wrap_lines)
    return Application(layout=Layout(window), key_bindings=bindings, style=PROMPT_STYLE).run()


class Shell:
    def __init__(self, console):
        self.console = console
        self.download_dir = None
        self.catalog = hub.Catalog()
        self.completer = ShellCompleter()

    def ask(self, label, *, default="", completer=None):
        return prompt(label + "  ", default=default, completer=completer, complete_while_typing=True).strip()

    def choose_path(self, label, *, default="", files=False):
        completer = PathCompleter(only_directories=not files, expanduser=True)
        return self.ask(label, default=default, completer=completer)

    def show_home(self):
        if self.console.is_terminal and not self.console.is_dumb_terminal:
            self.console.clear()
        show_banner(self.console)

    def run(self):
        self.show_home()
        while True:
            try:
                text = prompt(
                    FormattedText([("class:brand", "叶子"), ("class:arrow", " ❯ ")]),
                    completer=self.completer, complete_while_typing=True, style=PROMPT_STYLE,
                ).strip()
                if text and self.dispatch(text):
                    return 0
            except EOFError:
                return 0
            except KeyboardInterrupt:
                self.console.print(Text("已取消 · 输入 /exit 退出", style="dim"))
            except (OSError, ValueError, RuntimeError) as error:
                self.console.print(Text(str(error), style="red"))

    def dispatch(self, text):
        if re.match(r"^[/\\]?ssh(?:\s|$)", text):
            tunnel.show(self.console, text.lstrip("/\\")[3:].strip())
            return False
        name, _, argument = text[1:].partition(" ") if text[0] in "/\\" else ("", "", "")
        argument = argument.lstrip()
        if name == "exit":
            return True
        if name == "help":
            show_commands(self.console, COMMANDS)
        elif name == "clear":
            self.show_home()
        elif name == "muse":
            self.muse_commands(argument)
        elif name == "llama":
            self.deploy_llama()
        elif name == "server":
            self.manage_server()
        elif name == "status":
            dashboard.watch(self.console, service.state())
        elif name == "hf" or text.startswith(("https://", "http://")):
            self.browse_hub(argument if name else text)
        else:
            self.console.print(Text("未知命令。输入 /help 查看命令，或用 /hf 浏览模型仓库。", style="yellow"))
        return False

    def muse_commands(self, argument):
        guide = Path(__file__).with_name("Muse-恒源云常用命令.txt").read_text(encoding="utf-8")
        blocks = re.split(r"(?m)(?=^\d{2}  .+\n─)", guide)[1:]
        sections = {block[:2]: block.strip() for block in blocks}
        if argument:
            number = argument.strip().zfill(2)
            if number not in sections:
                raise ValueError("输入 /muse 选择章节，或输入 /muse 1 到 /muse 8")
        else:
            choices = [(key, value.splitlines()[0]) for key, value in sections.items()]
            number = select_option("Muse 常用命令 · 仅查看", choices, start_first=True)
            if number is None:
                return
        section = sections[number]
        if number == "07":
            section = re.sub(r"(?m)^ssh -N .+$", tunnel.command(tunnel.current_login()), section)
        self.console.print(Text(section), soft_wrap=True)
        self.console.print(Text("仅展示命令。用 /exit 返回云端 Bash，Windows 命令在本机运行。", style="dim"))

    def manage_server(self):
        if not service.ROOT.is_dir():
            raise ValueError("请在挂载 /hy-tmp 的恒源云 GPU 实例运行")
        info = service.state()
        alive = service.running(info)
        choices = [("watch", "实时监控"), ("stop", "停止当前服务")] if alive else [
            ("start", "选择 GGUF 并启动"), ("watch", "查看最近一次运行"),
        ]
        choices += [("ssh", "生成本地 SSH 隧道命令"), ("key", "生成或复用 API Key"),
                    ("show", "查看 API Key 和接入地址（明文）")]
        action = select_option("llama.cpp 服务", choices, start_first=True,
                               current=f"{info['alias']} · PID {info['pid']}" if alive else "未运行")
        if action == "watch":
            dashboard.watch(self.console, info)
        elif action == "ssh":
            tunnel.show(self.console)
        elif action == "stop":
            if select_option("停止服务将中断当前请求", [(True, "确认停止")]):
                service.stop(info)
                self.console.print("服务已停止。")
        elif action == "key":
            self.console.print(Text(f"密钥已就绪 · {service.key_file()}"))
        elif action == "show":
            self.console.print(Text(f"SSH 隧道 Base URL  http://127.0.0.1:8080/v1\n"
                                    f"模型 ID  {info['alias'] if info else '启动后显示'}\n"
                                    f"API Key  {service.read_key()}"), soft_wrap=True)
        elif action == "start":
            self.start_model()

    def start_model(self):
        base = self.choose_path("GGUF 搜索目录", default=str(self.download_dir or service.ROOT))
        if not base:
            return
        root = path_value(base).resolve()
        files = service.models(root)
        models = [(p, f"{p.stat().st_size / 2**30:.2f} GiB  " +
                   hub.compact(str(p.relative_to(root)), max(16, self.console.width - 16)))
                  for p in files if not service.is_vision(p)]
        if not models:
            raise ValueError("目录中没有 GGUF 主模型，请用 /hf 下载或修改搜索目录")
        model = select_option("选择主模型", models, start_first=True)
        if not model:
            return
        projections = [p for p in files if service.is_vision(p) and p.parent == model.parent]
        choices = [(p, hub.compact(p.name, max(16, self.console.width - 6))) for p in projections]
        choices += [(False, "仅文本"), ("other", "指定其他视觉文件")]
        vision = select_option("选择匹配的视觉投影", choices, start_first=True)
        if vision is None:
            return
        if vision == "other":
            path = self.choose_path("视觉 GGUF 文件", files=True)
            if not path:
                return
            vision = path_value(path).resolve()
        context = service.context_size(model)
        settings = f"上下文 {context:,} · Q8_0 KV" if context else "上下文和 KV 缓存使用模型默认配置"
        if service.is_qwen4(model):
            settings += "\n" + " ".join(service.qwen_sampling(model))
        self.console.print(Text(
            f"模型 ID  {service.model_alias(model)}\n主模型  {model}\n视觉文件  {vision or '仅文本'}\n"
            f"监听 0.0.0.0:8080 · 单会话 · {settings}\n"
            "自动核对 GPU 架构，必要时重编译。显存不足时允许部分层使用 CPU。\n"
            "自动生成或复用 API Key。建议关闭公网端口映射并使用 SSH 隧道。"
        ))
        if select_option("启动并查看面板？", [(True, "确认启动")], start_first=True):
            info = service.start(model, vision or None)
            self.console.print(Text(f"模型 ID  {info['alias']} · 密钥文件 {service.KEY}\n"
                                    "按 Ctrl+C 返回，用 /server 查看密钥或停服，用 /status 回到面板。"))
            dashboard.watch(self.console, info)

    def deploy_llama(self):
        self.console.print(Text(
            f"llama.cpp · {llama.SERVER.parents[2]}\n"
            "核对 GPU 与已有构建，架构不匹配则保留旧构建并重编译。缺少工具时通过 apt 补齐。\n"
            "保留现有 Python 和 PyTorch，不下载模型，不启动服务。"
        ))
        if select_option("部署 llama.cpp", [(True, "检查环境并部署")], start_first=True):
            server = llama.deploy()
            self.console.print(Text(f"CUDA 已就绪 · {server}\n服务未启动。可用 /hf 下载模型。", style="green"))

    def browse_hub(self, link):
        if not link:
            options = [(name, name) for name in hub.DEFAULT_REPOS.values()]
            options.append(("custom", "输入其他仓库地址"))
            link = select_option("选择模型仓库", options, start_first=True, wrap_lines=True)
            if link == "custom":
                link = self.ask("Hugging Face 链接或作者/仓库名")
            if not link:
                return
        repo = hub.parse_repo(hub.DEFAULT_REPOS.get(link.lower(), link))
        self.console.print(Text(f"正在读取 {repo.name} · {hub.endpoint()} …", style="dim"))
        repo, files = self.catalog.browse(repo, self.console)
        if repo.name == hub.QWEN_REPO and not repo.focus:
            self.console.print(Text("请用空格勾选同一量化的两片权重，图文模式另选一个 mmproj 文件。"))
        selected = hub.choose_files(repo, files, PROMPT_STYLE)
        if not selected:
            return
        for item in selected:
            self.console.print(Text(f"  {item.name} · {hub.total_size([item])}"))
        default = Path("/hy-tmp") if Path("/hy-tmp").is_dir() else Path.cwd()
        base = self.choose_path("下载到哪个目录", default=str(default))
        if not base:
            return
        name = self.ask("子文件夹名（默认仓库名，清空则直接存入上级目录）",
                        default=repo.name.rsplit("/", 1)[-1])
        if "/" in name:
            raise ValueError("子文件夹名不能包含路径分隔符")
        folder = path_value(base).resolve()
        if name:
            folder = folder / hub.safe_name(name)
            if folder.is_symlink():
                raise ValueError("子文件夹是符号链接，请直接指定实际目录")
        self.console.print(Text(f"保存到 {folder}\n{len(selected)} 个文件 · {hub.total_size(selected)}"))
        existing = sum((folder / item.name).exists() for item in selected)
        if existing:
            self.console.print(Text(f"发现 {existing} 个同名文件，hf 会复用缓存或更新文件。", style="yellow"))
        if select_option("确认下载", [(True, "开始下载")], start_first=True):
            hub.download_files(repo, selected, folder, self.console)
            self.download_dir = folder
            self.console.print("输入 /server 可选择 GGUF 并启动服务。")


def run_shell(console):
    return Shell(console).run()
