import re
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from rich.console import Console

from yezi.shell import run_shell, show_banner


class BannerTests(unittest.TestCase):
    def render(self, width, color_system="auto", tty=False):
        stream = StringIO()
        show_banner(Console(
            file=stream, width=width, color_system=color_system,
            force_terminal=tty, legacy_windows=False, no_color=False,
        ))
        return stream.getvalue()

    def logo_of(self, output):
        return output.split("\n\n", 1)[0].splitlines()

    def test_banner_fits_and_keeps_three_veins_at_both_sizes(self):
        sizes = []
        for width in (80, 36):
            with self.subTest(width=width):
                output = self.render(width)
                logo = self.logo_of(output)
                self.assertGreaterEqual(len(logo), 12)
                self.assertTrue(all(re.fullmatch(r"[ #*]+", row) for row in logo))
                self.assertLess(max(map(len, logo)), width)
                self.assertTrue(any(len(row.split()) >= 4 for row in logo))
                self.assertTrue(any(len(row.split()) >= 2 for row in logo[-5:]))
                self.assertIn("叶子", output)
                self.assertIn("/run", output)
                self.assertNotIn("/model", output)
                sizes.append(max(map(len, logo)))
        self.assertGreater(sizes[0], sizes[1])

    def test_banner_color_and_redirection(self):
        for system, color in (
            ("truecolor", "\x1b[38;2;22;185;120m"),
            ("256", "\x1b[38;5;"),
            ("standard", "\x1b[32m"),
        ):
            with self.subTest(system=system):
                self.assertIn(color, self.render(80, system, tty=True))
        self.assertNotIn("\x1b", self.render(80))
        self.assertIn("叶子", self.render(20))

    def test_intro_panel_is_aligned_with_the_logo_at_different_widths(self):
        for width in (160, 80, 36):
            with self.subTest(width=width):
                output = self.render(width)
                logo = self.logo_of(output)
                lines = output.splitlines()
                top = lines[len(logo) + 1]
                self.assertTrue(top.startswith("╭"))
                self.assertTrue(top.endswith("╮"))
                self.assertEqual(len(top), max(map(len, logo)))
                for text in ("叶子", "本地图片标注", "Python", "/run", "/help"):
                    line = next(line for line in lines if text in line)
                    content = line.strip().strip("│")
                    self.assertLessEqual(abs(len(content) - len(content.lstrip())
                                             - (len(content) - len(content.rstrip()))), 1)

    def test_interactive_startup_clears_first_on_supported_terminals(self):
        for tty, term, clears in ((True, "xterm", True), (True, "dumb", False), (False, "xterm", False)):
            with self.subTest(tty=tty, term=term):
                stream = StringIO()
                console = Console(
                    file=stream, width=80, force_terminal=tty, legacy_windows=False,
                    _environ={"TERM": term}, color_system=None,
                )
                with patch("yezi.shell.prompt", return_value="/exit"):
                    run_shell(console, Path("/hy-tmp/models"), lambda _: None)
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
        with patch("yezi.shell.prompt", side_effect=["/zip off", "/clear", "/settings", "/exit"]):
            run_shell(console, Path("/hy-tmp/models"), lambda _: None)
        output = stream.getvalue()
        self.assertEqual(output.count("\x1b[2J"), 2)
        self.assertEqual(output.count("本地图片标注"), 2)
        self.assertIn("关闭", output.split("\x1b[2J")[-1])
