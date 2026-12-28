from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rich.console import Console

from yezi import cli, service, tunnel
from yezi.shell import Shell


class TunnelTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tunnel, "SAVED_LOGIN", folder / "config" / "ssh-login.txt"))
        self.enterContext(patch.object(service, "ROOT", folder))
        self.out = StringIO()
        self.console = Console(file=self.out, width=32, color_system=None)
        self.shell = Shell(self.console)

    def test_first_use_requests_current_instance(self):
        self.shell.dispatch("ssh")
        self.assertIn("控制台", self.out.getvalue())
        self.assertNotIn("ssh -N", self.out.getvalue())

    def test_saved_command_copies_as_one_line_without_connecting(self):
        tunnel.SAVED_LOGIN.parent.mkdir()
        tunnel.SAVED_LOGIN.write_text("ssh -p 2223 root@node.example.com")
        expected = ("ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 "
                    "-L 127.0.0.1:8080:127.0.0.1:8080 -p 2223 root@node.example.com")
        with patch("subprocess.Popen") as process, patch.object(service, "read_key") as key:
            self.assertFalse(self.shell.dispatch("ssh"))
            self.shell.dispatch("/ssh")
            self.assertEqual(cli.main(["ssh"], console=self.console), 0)
            self.assertEqual(self.out.getvalue().splitlines().count(expected), 3)
            self.assertIn('curl.exe --noproxy "*" http://127.0.0.1:8080/health', self.out.getvalue())
            self.assertIn("http://127.0.0.1:8080/v1", self.out.getvalue())
            process.assert_not_called()
            key.assert_not_called()


    def test_new_instance_is_remembered_for_every_entry_point(self):
        login = "ssh -p 25432 user@i-2.gpushare.com"
        self.shell.dispatch(login)
        self.assertEqual(tunnel.SAVED_LOGIN.read_text().strip(), login)
        with patch("yezi.shell.select_option", return_value="ssh"):
            self.shell.dispatch("/server")
        self.shell.dispatch("/muse 7")
        self.shell.dispatch("ssh")
        self.assertEqual(cli.main(["ssh"], console=self.console), 0)
        self.assertEqual(self.out.getvalue().splitlines().count(tunnel.command(login)), 5)
        self.assertNotIn("gpu.example.com", self.out.getvalue())

    def test_slash_command_and_port_after_hostname(self):
        self.shell.dispatch("/ssh ssh root@192.0.2.10 -p2222")
        self.assertEqual(tunnel.current_login(), "ssh -p 2222 root@192.0.2.10")

    def test_reject_invalid_input_without_overwriting_saved_login(self):
        self.shell.dispatch("ssh -p 1234 root@example.org")
        for value in ("-p 0 root@example.org", "-p 65536 root@example.org", "http://example.org:13560/",
                      "-p 22 root@example.org; extra", "-p 22 root@example.org\nextra", "-p 22 root@$(extra)"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.shell.dispatch("ssh " + value)
        self.assertEqual(tunnel.current_login(), "ssh -p 1234 root@example.org")
