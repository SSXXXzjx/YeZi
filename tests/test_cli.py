import unittest
from io import StringIO
from unittest.mock import patch

from prompt_toolkit.document import Document
from rich.console import Console

from yezi import cli, hub
from yezi.shell import COMMANDS, Shell


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.output = StringIO()
        self.console = Console(file=self.output, width=100)
        self.shell = Shell(self.console)

    def test_entry_point_and_completion(self):
        with patch("yezi.cli.interactive", return_value=True), patch("yezi.shell.prompt", side_effect=["/help", "/exit"]):
            self.assertEqual(cli.main([], console=self.console), 0)
        self.assertEqual(set(COMMANDS), {"hf", "llama", "server", "status", "ssh", "muse", "help", "clear", "exit"})
        for command in COMMANDS:
            self.assertIn("/" + command, self.output.getvalue())
        for prefix in ("/", "\\"):
            choices = self.shell.completer.get_completions(Document(prefix), None)
            self.assertEqual({item.text for item in choices}, {prefix + name for name in COMMANDS})

    def test_unknown_input_never_starts_work(self):
        with patch("yezi.shell.prompt") as prompt, patch.object(hub, "list_files") as listing:
            self.shell.dispatch("/unknown")
            self.shell.dispatch("/hy-tmp/folder")
            prompt.assert_not_called()
            listing.assert_not_called()
        self.assertEqual(self.output.getvalue().count("未知命令"), 2)

    def test_default_and_explicit_repositories(self):
        default = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
        qwen = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
        for command, expected in (("/hf muse", default), ("/hf org/other", "org/other"), ("/hf qwen4", qwen)):
            repo = hub.Repository(expected)
            files = [hub.File("model.gguf", 123)]
            with self.subTest(command=command), patch.object(hub, "list_files", return_value=(repo, files)) as listing, \
                    patch.object(hub, "choose_files", return_value=[]) as picker, \
                    patch.object(hub, "download_files") as download, patch("yezi.shell.prompt") as prompt:
                self.shell.dispatch(command)
                listing.assert_called_once_with(repo)
                picker.assert_called_once()
                download.assert_not_called()
                prompt.assert_not_called()
                self.assertIsNone(self.shell.download_dir)

    def test_repo_menu_and_cancel(self):
        with patch("yezi.shell.select_option", side_effect=[None, hub.QWEN_REPO]) as menu, \
                patch.object(hub, "list_files", return_value=(hub.Repository(hub.QWEN_REPO), [])) as listing, \
                patch.object(hub, "choose_files", return_value=None):
            self.shell.dispatch("/hf")
            listing.assert_not_called()
            self.shell.dispatch("/hf")
            self.assertEqual(menu.call_args.args[1], [
                (hub.MUSE_REPO, hub.MUSE_REPO),
                (hub.QWEN_REPO, hub.QWEN_REPO),
                ("custom", "输入其他仓库地址"),
            ])
            self.assertTrue(menu.call_args.kwargs["wrap_lines"])
            listing.assert_called_once_with(hub.Repository(hub.QWEN_REPO))
