import os
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from yezi import hub, llama
from yezi.shell import PROMPT_STYLE, Shell


class HubTests(unittest.TestCase):
    def setUp(self):
        self.out = StringIO()
        self.console = Console(file=self.out, color_system=None)
        self.shell = Shell(self.console)
        self.repo = hub.Repository("author/weights", "123", "dir/model.gguf")
        self.files = [hub.File("dir/model.gguf", 4), hub.File("mmproj.gguf", 4), hub.File("README.md", 4)]
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "my models"
        env = patch.dict(os.environ, HF_ENDPOINT="https://hf-mirror.com")
        env.start()
        self.addCleanup(env.stop)

    def test_links(self):
        for link in ("author/weights", "https://hf-mirror.com/author/weights/tree/main/",
                     "https://huggingface.co/author/weights?x=1"):
            self.assertEqual(hub.parse_repo(link), hub.Repository("author/weights"))
        for route in ("blob", "resolve"):
            value = f"https://huggingface.co/author/weights/{route}/123/dir/model.gguf?download=true"
            self.assertEqual(hub.parse_repo(value), self.repo)
        for value in ("https://example.org/a/b", "a/b/blob/main/%2E%2E/test", "a/../tree/main", "a/b/resolve/main"):
            with self.assertRaises(ValueError):
                hub.parse_repo(value)

    def test_metadata(self):
        api = Mock()
        api.model_info.return_value = SimpleNamespace(
            siblings=[SimpleNamespace(rfilename=f.name, size=f.size) for f in reversed(self.files)], sha="456",
        )
        module = SimpleNamespace(HfApi=Mock(return_value=api))
        with patch.dict(sys.modules, {"huggingface_hub": module}):
            repo, files = hub.list_files(self.repo)
        self.assertEqual(files, self.files)
        self.assertEqual(repo.revision, "456")
        self.assertTrue(api.model_info.call_args.kwargs["files_metadata"])
        self.assertFalse(module.HfApi.call_args.kwargs["token"])

    def test_rate_limited_defaults_use_bundled_files_and_share_cooldown(self):
        api = Mock()
        api.model_info.side_effect = RuntimeError("429 Too Many Requests: api\nRetry after 69 seconds")
        module = SimpleNamespace(HfApi=Mock(return_value=api))
        with patch.dict(sys.modules, {"huggingface_hub": module}), patch("yezi.hub.time.sleep") as sleep:
            qwen, weights = self.shell.catalog.browse(hub.Repository(hub.QWEN_REPO), self.console)
            muse, files = self.shell.catalog.browse(hub.Repository(hub.MUSE_REPO), self.console)
            self.assertTrue(set(hub.QWEN_WEIGHTS) <= {file.name for file in weights})
            self.assertIn("Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf", [file.name for file in files])
            self.assertRegex(qwen.revision, "^[a-f0-9]{40}$")
            self.assertRegex(muse.revision, "^[a-f0-9]{40}$")
            self.assertIn("内置清单", self.out.getvalue())
            api.model_info.assert_called_once()
            sleep.assert_not_called()

    def test_custom_repo_waits_once_and_respects_server_headers(self):
        error = RuntimeError("429 Too Many Requests")
        error.response = SimpleNamespace(status_code=429, headers={"RateLimit": '"api";r=0;t=39'})
        self.assertEqual(hub.retry_seconds(error), 39)
        error.response.headers["Retry-After"] = "69"
        self.assertEqual(hub.retry_seconds(error), 69)
        api = Mock()
        api.model_info.side_effect = error
        module = SimpleNamespace(HfApi=Mock(return_value=api))
        with patch.dict(sys.modules, {"huggingface_hub": module}), patch("yezi.hub.time.sleep") as sleep, \
                patch("yezi.hub.time.monotonic", side_effect=[0, 0, 0, 69, 69]):
            with self.assertRaisesRegex(RuntimeError, "仍在限流"):
                self.shell.catalog.browse(self.repo, self.console)
            sleep.assert_called_once_with(69)
            self.assertEqual(api.model_info.call_count, 2)

    def test_cache_respects_focus_version_source_and_expiry(self):
        result = (hub.Repository(self.repo.name, "456"), self.files)
        with patch.object(hub, "list_files", return_value=result) as read, \
                patch("yezi.hub.time.monotonic", return_value=0) as clock:
            browse = self.shell.catalog.browse
            browse(self.repo, self.console)
            another = hub.Repository(self.repo.name, self.repo.revision, "mmproj.gguf")
            resolved, files = browse(another, self.console)
            self.assertEqual(resolved, hub.Repository(self.repo.name, "456", another.focus))
            self.assertEqual(files, self.files)
            read.assert_called_once()
            browse(hub.Repository(self.repo.name), self.console)
            with patch.dict(os.environ, HF_ENDPOINT="https://huggingface.co"):
                browse(self.repo, self.console)
            clock.return_value = 301
            browse(self.repo, self.console)
            self.assertEqual(read.call_count, 4)

    def test_no_fallback_to_unrelated_revision_or_missing_file(self):
        self.assertIsNone(hub.bundled_files(hub.Repository(hub.MUSE_REPO, "v2")))
        self.assertIsNone(hub.bundled_files(hub.Repository(hub.QWEN_REPO, focus="missing.gguf")))

    def test_keyboard(self):
        for keys, expected in ((" \r", self.files[:1]), (" \x1b[B \r", self.files[:2]),
                               ("a\r", self.files), ("AA \r", self.files[:1]), ("\x1b", None)):
            with self.subTest(keys=keys), create_pipe_input() as stream, create_app_session(
                input=stream, output=DummyOutput(),
            ):
                stream.send_text(keys)
                self.assertEqual(hub.choose_files(self.repo, self.files, PROMPT_STYLE), expected)

    def test_files_start_unchecked_and_links_only_move_cursor(self):
        pair = [hub.File(name, 64) for name in hub.QWEN_WEIGHTS]
        vision = hub.File("mmproj-Qwen4-35B-A3B-BF16.gguf", 32)
        for name in (hub.QWEN_REPO, hub.MUSE_REPO, "author/weights"):
            for focus, expected in (("", pair[:1]), (vision.name, [vision])):
                with self.subTest(name=name, focus=focus), create_pipe_input() as stream, create_app_session(
                    input=stream, output=DummyOutput(),
                ):
                    stream.send_text("\r \r")
                    repo = hub.Repository(name, focus=focus)
                    self.assertEqual(hub.choose_files(repo, [*pair, vision], PROMPT_STYLE), expected)

    def test_download_runs_exact_files_with_progress_and_no_token(self):
        def run(cmd, env):
            self.assertNotIn("HF_TOKEN", env)
            self.assertEqual(env["HF_HUB_DISABLE_PROGRESS_BARS"], "0")
            self.assertEqual(env["HF_ENDPOINT"], "https://hf-mirror.com")
            self.assertEqual(cmd[:5], ["hf", "download", "author/weights", "--revision", "123"])
            target = Path(cmd[6]) / cmd[-1]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"GGUF")
            return SimpleNamespace(returncode=0)

        with patch("yezi.hub.shutil.which", return_value="hf"), patch.dict(os.environ, HF_TOKEN="test"), \
                patch("yezi.hub.subprocess.run", side_effect=run) as child:
            hub.download_files(self.repo, self.files[:2], self.root, self.console)
        self.assertEqual(child.call_count, 2)
        self.assertFalse((self.root / "README.md").exists())
        self.assertIn("50%", self.out.getvalue())
        self.assertIn("100%", self.out.getvalue())

    def test_failed_or_incomplete_download_is_not_counted(self):
        with patch("yezi.hub.shutil.which", return_value="hf"), patch("yezi.hub.subprocess.run") as child:
            for result in (1, 0):
                child.return_value.returncode = result
                with self.assertRaises(RuntimeError):
                    hub.download_files(self.repo, self.files, self.root, self.console)
            with self.assertRaises(ValueError):
                hub.download_files(self.repo, [hub.File("../out", 4)], self.root, self.console)
        self.assertNotIn("下载完成", self.out.getvalue())

    def test_shell_link_and_destination(self):
        homepage = hub.Repository(self.repo.name, self.repo.revision)
        for name, folder in (("weights", self.root / "weights"), ("", self.root), ("custom", self.root / "custom")):
            with patch("yezi.shell.prompt", side_effect=[str(self.root), name]) as prompt, \
                    patch("yezi.shell.select_option", return_value=True), \
                    patch.object(hub, "list_files", return_value=(homepage, self.files)), \
                    patch.object(hub, "choose_files", return_value=self.files[:2]), \
                    patch.object(hub, "download_files") as download:
                self.shell.dispatch("https://huggingface.co/author/weights")
                self.assertEqual(prompt.call_args.kwargs["default"], "weights")
                download.assert_called_once_with(homepage, self.files[:2], folder.resolve(), self.console)
                self.assertEqual(self.shell.download_dir, folder.resolve())

    def test_cancel(self):
        with patch("yezi.shell.prompt", side_effect=[str(self.root), "weights"]), \
                patch("yezi.shell.select_option", return_value=None), \
                patch.object(hub, "list_files", return_value=(self.repo, self.files)), \
                patch.object(hub, "choose_files", return_value=self.files[:1]), \
                patch.object(hub, "download_files") as download, patch.object(llama, "deploy") as deploy:
            self.shell.dispatch("/hf author/weights")
            self.shell.dispatch("/llama")
            download.assert_not_called()
            deploy.assert_not_called()
        self.assertFalse(self.root.exists())


class DeployTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "llama.cpp-abc"
        self.build = self.source / "build"
        self.server = self.build / "bin/llama-server"
        self.cache = self.build / "CMakeCache.txt"
        self.enterContext(patch.object(llama, "ROOT", self.root))
        self.enterContext(patch.object(llama, "SERVER", self.server))
        self.enterContext(patch("yezi.llama.shutil.which", side_effect=lambda cmd: cmd))
        self.enterContext(patch("yezi.llama.shutil.disk_usage", return_value=SimpleNamespace(free=10**11)))
        self.enterContext(patch.object(llama, "install_packages"))
        self.child = self.enterContext(patch("yezi.llama.subprocess.run", side_effect=self.run_tool))
        self.gpu = "8.6\n"
        self.devices = "CUDA0: RTX 3090"

    def existing(self, arch):
        self.server.parent.mkdir(parents=True)
        self.server.touch(mode=0o755)
        self.cache.write_text(f"CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED={arch}\n")
        (self.source / "CMakeLists.txt").touch()

    def run_tool(self, cmd, **kwargs):
        result = ""
        if "--query-gpu=compute_cap" in cmd:
            result = self.gpu
        if "--list-gpu-code" in cmd:
            result = "sm_86\nsm_89\n"
        if "--list-devices" in cmd:
            result = self.devices
        if "-S" in cmd:
            self.build.mkdir()
            self.cache.write_text(next(s[2:] for s in cmd if "ARCHITECTURES" in s))
        if "--build" in cmd:
            self.server.parent.mkdir()
            self.server.touch(mode=0o755)
        return SimpleNamespace(stdout=result, returncode=0)

    def test_existing_server_only_checks_gpu(self):
        self.existing("86;89")
        with patch.object(sys, "platform", "linux"):
            self.assertEqual(llama.deploy(), self.server)
        self.assertEqual([c.args[0][1] for c in self.child.call_args_list],
                         ["-L", "--query-gpu=compute_cap", "--list-devices"])

    def test_changed_gpu_recompiles(self):
        self.existing("89")
        llama.build_server()
        self.assertEqual(llama.cache_arch(self.build), {"86"})
        self.assertEqual(llama.cache_arch(next(self.source.glob("build.previous-*"))), {"89"})
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES:STRING=86", self.child.call_args_list[-3].args[0])

    def test_incompatible_gpu_binary_overrides_matching_cache(self):
        self.existing("86")
        (self.server.parent / "libggml-cuda.so.1").touch()
        def run(cmd, **kwargs):
            if "--list-elf" in cmd:
                return SimpleNamespace(stdout="ELF file 1: libggml-cuda.sm_89.cubin", returncode=0)
            return self.run_tool(cmd, **kwargs)
        self.child.side_effect = run
        llama.build_server()
        self.assertTrue(any("--build" in call.args[0] for call in self.child.call_args_list))

    def test_build_jobs_accounts_for_container_limit(self):
        data = {"cpu.max": "600000 100000", "meminfo": "MemAvailable: 33554432 kB",
                "memory.max": str(9 * 2**30), "memory.current": str(2 * 2**30)}
        with patch.object(Path, "read_text", lambda p: data[p.name]), patch.object(Path, "exists", return_value=True), \
                patch.object(os, "sched_getaffinity", return_value=set(range(16)), create=True):
            self.assertEqual(llama.build_jobs(), 2)

    def test_verification_failure_restores_build(self):
        self.existing("89")
        self.devices = "CPU only"
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            llama.build_server()
        self.assertEqual(llama.cache_arch(self.build), {"89"})
        self.assertTrue(self.server.exists())

    def test_unsupported_compiler_does_not_replace_build(self):
        self.existing("89")
        self.gpu = "12.0"
        with self.assertRaisesRegex(RuntimeError, "nvcc"):
            llama.build_server()
        self.assertEqual(llama.cache_arch(self.build), {"89"})

    def test_build_from_local_archive(self):
        self.gpu = "8.9\n8.6\n8.9"
        with ZipFile(self.root / "llama.cpp-abc.zip", "w") as archive:
            archive.writestr("llama.cpp-abc/CMakeLists.txt", "project(test)")
        with patch("yezi.llama.urllib.request.urlopen") as network:
            llama.build_server()
            network.assert_not_called()
        self.assertEqual(llama.cache_arch(self.build), {"86", "89"})
        self.assertIn("-DGGML_CUDA=ON", self.child.call_args_list[-3].args[0])
        self.assertIn("llama-server", self.child.call_args_list[-2].args[0])
