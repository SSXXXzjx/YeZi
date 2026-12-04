import re
import unittest
from io import StringIO

from rich.console import Console

from lizi.shell import show_banner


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
