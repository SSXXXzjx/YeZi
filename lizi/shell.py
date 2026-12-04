from argparse import Namespace
from pathlib import Path

from prompt_toolkit import prompt
from prompt_toolkit.completion import Completer, Completion, PathCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.styles import Style
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .images import FORMATS
from .model import MODEL_ID


COMMANDS = {
    "model": "本地模型目录",
    "prompt": "自定义提示词",
    "output": "标签输出目录",
    "preview": "两张图试跑",
    "zip": "打包数据集",
    "tools": "批量重命名和缩放",
    "resume": "继续已有任务",
    "help": "全部命令",
    "tag": "指定图片目录并打标签",
    "prompt-file": "从文件读取提示词",
    "format": "标签格式",
    "settings": "查看当前设置",
    "exit": "退出栗子",
}
COMMON = ("model", "prompt", "output", "format", "preview", "zip", "tools", "resume", "help")
TOOLS = {"rename": "批量重命名", "resize": "等比例缩放"}
SWITCHES = {"on": True, "off": False}
VALUES = {"format": FORMATS, "preview": SWITCHES, "zip": SWITCHES}
PATH_ARGUMENTS = {"tag", "model", "output", "resume", "prompt-file"}
HAS_ARGUMENTS = PATH_ARGUMENTS | VALUES.keys() | {"tools", "prompt"}
PROMPT_STYLE = Style.from_dict({
    "brand": "fg:#eab476 bold",
    "arrow": "fg:#8eb99a bold",
})


class ShellCompleter(Completer):
    def __init__(self):
        self.directories = PathCompleter(only_directories=True, expanduser=True)
        self.files = PathCompleter(expanduser=True)

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor.lstrip()
        if text and text[0] in "/\\":
            name, separator, argument = text[1:].partition(" ")
            if not separator:
                choices = [(command, label) for command, label in COMMANDS.items() if command.startswith(name)]
                if choices:
                    for command, label in choices:
                        suffix = " " if command in HAS_ARGUMENTS else ""
                        yield Completion(text[0] + command + suffix, -len(text), display_meta=label)
                    return
            elif name in VALUES:
                for value in VALUES[name]:
                    if value.startswith(argument.lstrip()):
                        yield Completion(value, -len(argument))
                return
            elif name == "tools":
                tool, separator, path = argument.lstrip().partition(" ")
                if not separator:
                    for action, label in TOOLS.items():
                        if action.startswith(tool):
                            yield Completion(action + " ", -len(tool), display_meta=label)
                elif tool in TOOLS:
                    yield from self.directories.get_completions(Document(path.lstrip()), complete_event)
                return
            elif name in PATH_ARGUMENTS:
                completer = self.files if name == "prompt-file" else self.directories
                yield from completer.get_completions(Document(argument.lstrip()), complete_event)
                return
            elif name in COMMANDS:
                return
        yield from self.directories.get_completions(Document(text), complete_event)


def show_commands(console, names):
    table = Table.grid(padding=(0, 2))
    table.add_column(style="#eab476", no_wrap=True)
    table.add_column(style="#c6d2c6")
    for name in names:
        table.add_row("/" + name, COMMANDS[name])
    console.print(table)


def show_banner(console):
    art = Text()
    art.append("    ╱╲\n", style="#8eb99a")
    art.append("  ╱    ╲\n ╱      ╲\n", style="#bd7852")
    art.append(" ╲      ╱\n  ╰────╯", style="#eab476")
    caption = Text()
    caption.append("栗子", style="bold #ffd49c")
    caption.append("\n本地图片标注", style="#b5c7b5")
    caption.append("\n\n输入图片目录开始打标签", style="#eff1e9")
    layout = Table.grid(padding=(0, 2))
    layout.add_column(no_wrap=True)
    layout.add_column()
    layout.add_row(art, caption)
    console.print(Panel(layout, border_style="#9e6c50", expand=False, padding=(1, 1)))
    show_commands(console, COMMON)
    console.print(Text("输入 / 或 \\ 查找命令，按 Tab 补全。", style="dim"))


def path_value(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    if not value:
        raise ValueError("请输入路径")
    return Path(value).expanduser()


class Shell:
    def __init__(self, console, model_path, run_job):
        self.console = console
        self.default_model = model_path
        self.run_job = run_job
        self.options = {
            "model_path": model_path, "output": None, "prompt": None, "prompt_file": None,
            "format": "txt", "preview": True, "zip": True,
        }
        self.completer = ShellCompleter()

    def ask(self, label, *, default="", completer=None):
        return prompt(label + "  ", default=default, completer=completer, complete_while_typing=True).strip()

    def choose_path(self, label, *, default="", files=False):
        completer = self.completer.files if files else self.completer.directories
        return self.ask(label, default=default, completer=completer)

    def run(self):
        show_banner(self.console)
        while True:
            try:
                text = prompt(
                    FormattedText([("class:brand", "栗子"), ("class:arrow", " ❯ ")]),
                    completer=self.completer, complete_while_typing=True, style=PROMPT_STYLE,
                ).strip()
                if text and self.dispatch(text):
                    return 0
            except EOFError:
                return 0
            except KeyboardInterrupt:
                self.console.print(Text("已取消 · 输入 /exit 退出", style="dim"))
            except (OSError, ValueError) as error:
                self.console.print(Text(str(error), style="red"))

    def dispatch(self, text):
        name, _, argument = text[1:].partition(" ") if text[0] in "/\\" else ("", "", "")
        argument = argument.lstrip()
        if name == "exit":
            return True
        if name == "help":
            show_commands(self.console, COMMANDS)
        elif name == "settings":
            self.show_settings()
        elif name == "tools":
            self.tools(argument)
        elif name == "resume":
            folder = argument or self.choose_path("任务输出目录")
            if folder:
                self.run_job(Namespace(action="resume", output=path_value(folder), no_preview=False, zip=None))
        elif name in VALUES:
            self.set_value(name, argument)
        elif name in {"model", "output", "prompt", "prompt-file"}:
            self.set_input(name, argument)
        else:
            folder = argument if name == "tag" else text
            folder = folder or self.choose_path("图片目录")
            if folder:
                self.run_job(Namespace(action="tag", source=path_value(folder), **self.options))
        return False

    def set_value(self, name, argument):
        if name == "format":
            if not argument:
                self.console.print(f"标签格式 · {self.options[name]}    /format txt|json|csv")
            elif argument.lower() in FORMATS:
                self.options[name] = argument.lower()
                self.console.print(f"标签格式 · {self.options[name]}")
            else:
                raise ValueError("请输入 /format txt、/format json 或 /format csv")
            return
        if argument:
            value = argument.lower()
            if value not in SWITCHES:
                raise ValueError(f"请输入 /{name} on 或 /{name} off")
            self.options[name] = SWITCHES[value]
        self.console.print(f"{COMMANDS[name]} · {'开启' if self.options[name] else '关闭'}"
                           f"    /{name} on|off")

    def set_input(self, name, argument):
        if name in {"model", "output"}:
            key = "model_path" if name == "model" else name
            previous = self.options[key]
            if not argument:
                argument = self.choose_path(
                    f"{COMMANDS[name]}（default 恢复默认）", default=str(previous or ""),
                )
            if argument == "default":
                self.options[key] = self.default_model if name == "model" else None
            elif argument:
                self.options[key] = path_value(argument)
            self.console.print(Text(f"{COMMANDS[name]} · {self.options[key] or '图片目录下的 tags/'}"))
            return
        if name == "prompt-file":
            argument = argument or self.choose_path("提示词文件", files=True)
            if not argument:
                return
            path = path_value(argument)
            if not path.is_file():
                raise ValueError(f"找不到提示词文件：{path}")
            self.options.update(prompt=None, prompt_file=path)
            self.console.print(Text(f"提示词文件 · {path}"))
        else:
            argument = argument or self.ask("自定义提示词（default 恢复默认）", default=self.options["prompt"] or "")
            if argument:
                self.options.update(prompt=None if argument == "default" else argument, prompt_file=None)
                self.console.print("已恢复默认提示词" if argument == "default" else "已设置自定义提示词")

    def show_settings(self):
        options = self.options
        prompt_mode = options["prompt_file"] or ("自定义" if options["prompt"] else "默认")
        table = Table.grid(padding=(0, 2))
        table.add_column(style="#eab476")
        table.add_column()
        table.add_row("模型目录", Text(str(options["model_path"])))
        table.add_row("默认模型", Text(MODEL_ID))
        table.add_row("提示词", Text(str(prompt_mode)))
        table.add_row("输出目录", Text(str(options["output"] or "图片目录下的 tags/")))
        table.add_row("标签格式", options["format"].upper())
        table.add_row("两张图试跑", "开启" if options["preview"] else "关闭")
        table.add_row("ZIP 数据集", "开启" if options["zip"] else "关闭")
        self.console.print(Panel(table, title="当前设置", border_style="#9e6c50", expand=False))

    def tools(self, argument):
        action, _, folder = argument.partition(" ")
        if not action:
            for tool, label in TOOLS.items():
                self.console.print(Text(f"/tools {tool} [图片目录]  ·  {label}", style="#eab476"))
            return
        if action not in TOOLS:
            raise ValueError("可用工具为 /tools rename 和 /tools resize")
        folder = folder or self.choose_path("图片目录")
        if not folder:
            return
        output = self.choose_path("输出目录（留空使用默认）")
        args = Namespace(action=action, source=path_value(folder), output=path_value(output) if output else None)
        if action == "rename":
            args.prefix = self.ask("文件名前缀", default="image")
        else:
            try:
                args.long_edge = int(self.ask("长边像素", default="1024"))
            except ValueError as error:
                raise ValueError("请输入整数长边像素") from error
        self.run_job(args)


def run_shell(console, model_path, run_job):
    return Shell(console, model_path, run_job).run()
