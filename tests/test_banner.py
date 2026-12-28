import unittest
from io import StringIO
from unittest.mock import patch

from rich.cells import cell_len
from rich.console import Console

from yezi.brand import SLOGAN
from yezi.shell import run_shell, show_banner


class BannerTests(unittest.TestCase):
    def render(self, width, color_system="auto", tty=False):
        stream = StringIO()
        show_banner(Console(
            file=stream, width=width, color_system=color_system,
            force_terminal=tty, legacy_windows=False, no_color=False,
        ))
        return stream.getvalue()

    def test_compact_kitten_and_narrow_terminal(self):
        for width in (16, 19, 20, 80):
            rows = self.render(width).splitlines()
            self.assertEqual(len(rows), 7)
            self.assertIn("🌱", rows[0])
            self.assertIn("^ω^", rows[2])
            for row in rows[:4]:
                left = len(row) - len(row.lstrip())
                right = cell_len(rows[4]) - cell_len(row)
                self.assertLessEqual(abs(left - right), 1)
        self.assertEqual(self.render(14).strip(), SLOGAN)

    def test_banner_color_and_redirection(self):
        for system, color in (
            ("truecolor", "\x1b[38;2;22;185;120m"),
            ("256", "\x1b[38;5;"),
            ("standard", "\x1b[32m"),
        ):
            with self.subTest(system=system):
                self.assertIn(color, self.render(80, system, tty=True))
        self.assertNotIn("\x1b", self.render(80))
        self.assertIn(SLOGAN, self.render(20))

    def test_panel_only_contains_one_centered_slogan(self):
        for width in (160, 80, 36, 26, 25, 20, 18, 16):
            with self.subTest(width=width):
                output = self.render(width)
                top, line, bottom = output.splitlines()[-3:]
                self.assertTrue(top.startswith("╭"))
                self.assertTrue(top.endswith("╮"))
                self.assertEqual(len(top), len(bottom))
                self.assertEqual(cell_len(top), min(width, 20))
                content = line.strip("│")
                self.assertEqual(content.strip(), SLOGAN)
                self.assertLessEqual(abs(len(content.lstrip()) - len(content.rstrip())), 1)

    def test_interactive_startup_clears_first_on_supported_terminals(self):
        for tty, term, clears in ((True, "xterm", True), (True, "dumb", False), (False, "xterm", False)):
            with self.subTest(tty=tty, term=term):
                stream = StringIO()
                console = Console(
                    file=stream, width=80, force_terminal=tty, legacy_windows=False,
                    _environ={"TERM": term}, color_system=None,
                )
                with patch("yezi.shell.prompt", return_value="/exit"):
                    run_shell(console)
                output = stream.getvalue()
                if clears:
                    self.assertTrue(output.startswith("\x1b[2J"), repr(output[:60]))
                else:
                    self.assertNotIn("\x1b", output)


    def test_clear_command_redraws_home(self):
        stream = StringIO()
        console = Console(
            file=stream, width=80, force_terminal=True, legacy_windows=False,
            _environ={"TERM": "xterm"}, color_system=None,
        )
        with patch("yezi.shell.prompt", side_effect=["/clear", "/help", "/exit"]):
            run_shell(console)
        output = stream.getvalue()
        self.assertEqual(output.count("\x1b[2J"), 2)
        self.assertEqual(output.count(SLOGAN), 2)
        self.assertIn("/server", output.split("\x1b[2J")[-1])
