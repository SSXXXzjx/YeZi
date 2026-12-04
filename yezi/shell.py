from argparse import Namespace
from pathlib import Path
from platform import python_version

from prompt_toolkit import prompt
from prompt_toolkit.application import Application
from prompt_toolkit.completion import Completer, Completion, PathCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import FormattedTextControl, Layout, Window
from prompt_toolkit.styles import Style
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .brand import LEAF_GREEN, LEAF_GREEN_256, LEAF_LOGOS
from .images import FORMATS
from .model import DEFAULT_MODEL_PATH, MODEL_CATALOG, MODEL_ID, catalog_path, download_model


COMMANDS = {
    "model": "选择模型或指定本地目录",
    "prompt": "自定义提示词",
    "output": "标签输出目录",
    "preview": "两张图试跑",
    "zip": "打包数据集",
    "tools": "批量重命名和缩放",
    "resume": "继续已有任务",
    "help": "全部命令",
    "clear": "清屏并显示首页",
    "run": "开始打标签",
    "tag": "指定图片目录并打标签",
    "prompt-file": "从文件读取提示词",
    "format": "标签格式",
    "settings": "查看当前设置",
    "exit": "退出叶子",
}
TOOLS = {"rename": "批量重命名", "resize": "等比例缩放"}
SWITCHES = {"on": True, "off": False}
SWITCH_OPTIONS = [("on", "开启"), ("off", "关闭")]
VALUES = {"format": FORMATS, "preview": SWITCHES, "zip": SWITCHES}
PATH_ARGUMENTS = {"run", "tag", "model", "output", "resume", "prompt-file"}
HAS_ARGUMENTS = PATH_ARGUMENTS | VALUES.keys() | {"tools", "prompt"}
PROMPT_STYLE = Style.from_dict({
    "brand": "fg:#94d88b bold",
    "arrow": "fg:#7bc9a0 bold",
    "completion-menu.completion": "bg:#182e22 fg:#cce3ce",
    "completion-menu.completion.current": "bg:#a8e6a2 fg:#173322 bold",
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
    table.add_column(style="#94d88b", no_wrap=True)
    table.add_column(style="#cce3ce")
    for name in names:
        table.add_row("/" + name, COMMANDS[name])
    console.print(table)


def show_banner(console):
    color = {"truecolor": LEAF_GREEN, "256": LEAF_GREEN_256}.get(console.color_system, "green")
    panel_width = min(48, console.width)
    for width, logo in LEAF_LOGOS:
        if width < console.width:
            panel_width = width
            console.print(Text(logo, style=color, no_wrap=True))
            console.print()
            break
    intro = Text.assemble(
        ("叶子", "bold green"),
        ("  本地图片标注", "dim"),
        (f"\nPython {python_version()}", "dim"),
        ("\n\n输入图片目录或 /run 开始打标签", ""),
        ("\n输入 /help 查看命令", "dim"),
        justify="center",
    )
    console.print(Panel(intro, width=panel_width, border_style=color))


def path_value(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    if not value:
        raise ValueError("请输入路径")
    return Path(value).expanduser()


def select_option(title, options, *, current=None):
    choices = (*options, (None, "返回"))
    selected = len(choices) - 1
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
        for index, (_, label) in enumerate(choices):
            active = index == selected
            lines.append(("class:brand" if active else "", f"{'❯' if active else ' '} {label}\n"))
        lines.append(("", "↑↓ 选择 · Enter 确认"))
        return lines

    control = FormattedTextControl(rows, focusable=True, show_cursor=False)
    window = Window(control, height=len(choices) + 2 + (current is not None), wrap_lines=False)
    return Application(layout=Layout(window), key_bindings=bindings, style=PROMPT_STYLE).run()


class Shell:
    def __init__(self, console, model_path, run_job, model_root):
        self.console = console
        self.default_model = model_path
        self.model_root = model_root
        self.model_paths = {}
        self.run_job = run_job
        self.options = {
            "model_path": None, "model_id": None, "output": None, "prompt": None, "prompt_file": None,
            "format": "txt", "preview": True, "zip": True,
        }
        self.completer = ShellCompleter()

    def ask(self, label, *, default="", completer=None):
        return prompt(label + "  ", default=default, completer=completer, complete_while_typing=True).strip()

    def choose_path(self, label, *, default="", files=False):
        completer = self.completer.files if files else self.completer.directories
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
        if text == "run" or text.startswith("run "):
            text = "/" + text
        name, _, argument = text[1:].partition(" ") if text[0] in "/\\" else ("", "", "")
        argument = argument.lstrip()
        if name == "exit":
            return True
        if name == "help":
            show_commands(self.console, COMMANDS)
        elif name == "clear":
            self.show_home()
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
        elif name == "model" and not argument:
            self.select_model()
        elif name in {"model", "output", "prompt", "prompt-file"}:
            self.set_input(name, argument)
        else:
            folder = argument if name in {"run", "tag"} else text
            folder = folder or self.choose_path("图片目录")
            if folder:
                self.run_job(Namespace(action="tag", source=path_value(folder), **self.options))
        return False

    def set_value(self, name, argument):
        current = self.options[name]
        if name == "format":
            if not argument:
                argument = select_option(
                    COMMANDS[name], [(value, value.upper()) for value in FORMATS], current=current.upper(),
                )
            if argument is None:
                return
            if argument.lower() not in FORMATS:
                raise ValueError("请输入 /format txt、/format json 或 /format csv")
            self.options[name] = argument.lower()
            self.console.print(f"标签格式 · {self.options[name].upper()}")
            return
        if not argument:
            argument = select_option(
                COMMANDS[name], SWITCH_OPTIONS, current="开启" if current else "关闭",
            )
        if argument is None:
            return
        value = argument.lower()
        if value not in SWITCHES:
            raise ValueError(f"请输入 /{name} on 或 /{name} off")
        self.options[name] = SWITCHES[value]
        self.console.print(f"{COMMANDS[name]} · {'开启' if self.options[name] else '关闭'}")

    def select_model(self):
        choices = [(model_id, f"{model_id} · {size}") for model_id, size in MODEL_CATALOG.items()]
        choices.append(("local", "指定其他本地模型目录"))
        model_id = select_option(
            "模型列表", choices, current=self.options["model_path"] or self.default_model,
        )
        if model_id is None:
            return
        if model_id == "local":
            folder = self.choose_path("本地模型目录", default=str(self.options["model_path"] or self.default_model))
            if folder:
                self.set_input("model", folder)
            return

        folder = self.model_paths.get(model_id, catalog_path(self.model_root, model_id))
        action = select_option(
            model_id, [("use", "使用此模型"), ("path", "设置本地目录"), ("download", "自动下载")],
            current=folder,
        )
        if action is None:
            return
        if action == "path":
            value = self.choose_path("本地模型目录", default=str(folder))
            if not value:
                return
            folder = path_value(value)
        elif action == "download":
            folder = catalog_path(self.model_root, model_id)
            self.console.print(Text(f"正在下载 {model_id}（约 {MODEL_CATALOG[model_id]}）到 {folder}"))
            download_model(folder, model_id, progress_file=self.console.file)

        self.model_paths[model_id] = folder
        self.options.update(model_id=model_id, model_path=folder)
        self.console.print(Text(f"当前模型 · {model_id} · {folder}"))

    def set_input(self, name, argument):
        if name in {"model", "output"}:
            key = "model_path" if name == "model" else name
            fallback = self.default_model if name == "model" else "图片目录下的 tags/"
            if not argument:
                selected = select_option(
                    COMMANDS[name], [("edit", "输入目录"), ("default", "恢复默认")],
                    current=self.options[key] or fallback,
                )
                if selected is None:
                    return
                if selected == "edit":
                    suggested = self.options[key] or (self.default_model if name == "model" else "")
                    argument = self.choose_path(COMMANDS[name], default=str(suggested))
                    if not argument:
                        return
                else:
                    argument = selected
            self.options[key] = None if argument == "default" else path_value(argument)
            if name == "model":
                self.options["model_id"] = None
            self.console.print(Text(f"{COMMANDS[name]} · {self.options[key] or fallback}"))
            return
        if not argument:
            options = [("file", "选择提示词文件")]
            if name == "prompt":
                options = [("edit", "输入提示词"), *options, ("default", "恢复默认")]
            selected = select_option(COMMANDS[name], options, current=self.prompt_summary())
            if selected is None:
                return
            if selected == "file":
                name = "prompt-file"
                argument = self.choose_path("提示词文件", files=True)
            elif selected == "edit":
                argument = self.ask("自定义提示词", default=self.options["prompt"] or "")
            else:
                argument = selected
        if not argument:
            return
        if name == "prompt-file":
            path = path_value(argument)
            if not path.is_file():
                raise ValueError(f"找不到提示词文件：{path}")
            self.options.update(prompt=None, prompt_file=path)
            self.console.print(Text(f"提示词文件 · {path}"))
        else:
            self.options.update(prompt=None if argument == "default" else argument, prompt_file=None)
            self.console.print("已恢复默认提示词" if argument == "default" else "已设置自定义提示词")

    def prompt_summary(self):
        return self.options["prompt_file"] or ("自定义" if self.options["prompt"] else "默认")


    def show_settings(self):
        options = self.options
        prompt_mode = self.prompt_summary()
        table = Table.grid(padding=(0, 2))
        table.add_column(style="#94d88b")
        table.add_column()
        table.add_row("模型目录", Text(str(options["model_path"] or self.default_model)))
        model_id = options["model_id"] or ("本地模型" if options["model_path"] else MODEL_ID)
        table.add_row("模型", Text(model_id))
        table.add_row("提示词", Text(str(prompt_mode)))
        table.add_row("输出目录", Text(str(options["output"] or "图片目录下的 tags/")))
        table.add_row("标签格式", options["format"].upper())
        table.add_row("两张图试跑", "开启" if options["preview"] else "关闭")
        table.add_row("ZIP 数据集", "开启" if options["zip"] else "关闭")
        self.console.print(Panel(table, title="当前设置", border_style="#51906b", expand=False))

    def tools(self, argument):
        action, _, folder = argument.partition(" ")
        if not action:
            action = select_option("批量工具", TOOLS.items())
            if action is None:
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


def run_shell(console, model_path, run_job, *, model_root=DEFAULT_MODEL_PATH):
    return Shell(console, model_path, run_job, model_root).run()
