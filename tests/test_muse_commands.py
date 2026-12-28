import unittest
from io import StringIO
from unittest.mock import patch

from rich.console import Console

from yezi.shell import Shell


class MuseCommandsTests(unittest.TestCase):
    def test_all_sections_are_read_only(self):
        output = StringIO()
        shell = Shell(Console(file=output, width=40))
        with patch("yezi.shell.select_option", return_value=None) as menu, patch("subprocess.run") as run:
            shell.dispatch("/muse")
            self.assertEqual(len(menu.call_args.args[1]), 8)
            self.assertEqual(output.getvalue(), "")
            for number, marker in enumerate(("/llama", "openssl rand -hex 32", "-c 1048576",
                                             "/v1/chat/completions", "tail -F", "kill -TERM",
                                             "http://127.0.0.1:8080/v1", "hf download"), 1):
                output.seek(0)
                output.truncate()
                shell.dispatch(f"/muse {number}")
                self.assertIn(marker, output.getvalue())
                if number == 7:
                    self.assertIn("ssh -N -o ExitOnForwardFailure=yes", output.getvalue())
                    self.assertIn("http://127.0.0.1:3080/", output.getvalue())
            with self.assertRaises(ValueError):
                shell.dispatch("/muse 9")
            run.assert_not_called()
