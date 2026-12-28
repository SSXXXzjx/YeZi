import json
import os
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from rich.console import Console

from yezi import dashboard, hub, service, telemetry
from yezi.shell import Shell


class ServiceTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(folder)
        self.enterContext(patch.object(service, "ROOT", self.root))
        for key in ("STATE", "LOCK", "PIDFILE", "KEY", "EVENTS"):
            self.enterContext(patch.object(service, key, self.root / key))
        self.model = self.root / "Muse-Glimmer-Q4_K_M.gguf"
        self.vision = self.root / "mmproj-BF16.gguf"
        for path in (self.model, self.vision):
            path.write_bytes(b"GGUF")
        self.out = StringIO()
        self.console = Console(file=self.out, width=105, color_system=None)
        self.shell = Shell(self.console)

    def test_api_id_keeps_filename_and_quantization(self):
        for filename in ("Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf",
                         "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf",
                         "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf",
                         "自定义模型 7B-Q5_K_M.gguf"):
            with self.subTest(filename=filename):
                path = self.root / filename
                self.assertEqual(service.model_alias(path), filename)
                cmd = service.command(path, None, service.model_alias(path))
                self.assertEqual(cmd[cmd.index("--alias") + 1], filename)
        self.assertEqual(service.model_alias("one,two-Q8_0.gguf"), "one_two-Q8_0.gguf")

    def test_key_and_flags(self):
        key = service.key_file().read_text()
        self.assertEqual(len(key.strip()), 64)
        self.assertEqual(service.key_file().read_text(), key)
        cmd = service.command(self.model, self.vision, "muse-glimmer")
        self.assertNotIn(key.strip(), " ".join(cmd))
        for arg in ["--api-key-file", str(self.vision), "1048576", "8080", "q8_0"]:
            self.assertIn(arg, cmd)
        self.assertNotIn("--mmproj", service.command(self.model, None, "test"))
        self.assertEqual(cmd[cmd.index("-lv")+1], "4")
        self.assertIn("--log-jsonl", cmd)
        self.assertNotIn("-ngl", cmd)
        other = service.command(Path("other.gguf"), None, "other")
        self.assertEqual(other[other.index("-c")+1], "0")
        self.assertNotIn("--temp", other)

    def test_qwen4_profile_and_shards(self):
        first, second = [self.root / name for name in hub.QWEN_WEIGHTS]
        first.write_bytes(b"GGUF")
        with self.assertRaisesRegex(ValueError, "第二片"):
            service.start(first, None)
        second.write_bytes(b"GGUF")
        (self.root / (hub.QWEN_PREFIX + "-Repair-LoRA.gguf")).write_bytes(b"GGUF")
        self.assertCountEqual(service.models(self.root), [first, self.model, self.vision])
        command = service.command(first, self.vision, service.model_alias(first))
        for flag, value in {"-c":"1048576", "-np":"1", "--alias":first.name, "--temp":"1.0",
                            "--top-k":"20", "--top-p":"0.95", "--min-p":"0", "--reasoning":"on",
                            "--fit":"on", "--lazy-mode":"on", "--load-mode":"mmap",
                            "-ctk":"q8_0", "-ctv":"q8_0", "--mmproj":str(self.vision)}.items():
            self.assertEqual(command[command.index(flag)+1], value)
        self.assertNotIn("-n", command)
        self.assertNotIn("-ngl", command)
        iq = first.with_name(first.name.replace("AD-Q4_K_M", "AD-IQ4_XS"))
        self.assertIn("high", service.qwen_sampling(iq))
        self.assertIn("0.35", service.qwen_sampling(iq))

    def test_private_key_only_shown_on_request(self):
        with patch("yezi.shell.select_option", side_effect=["key", "show"]):
            self.shell.dispatch("/server")
            key = service.read_key()
            self.assertNotIn(key, self.out.getvalue())
            self.shell.dispatch("/server")
            self.assertIn(key, self.out.getvalue())
        if os.name == "posix":
            self.assertEqual(service.KEY.stat().st_mode & 0o777, 0o600)

    def test_model_discovery_ignores_partial_downloads_and_secondary_shards(self):
        split = self.root / "weights-00001-of-00002.gguf"
        split.write_bytes(b"GGUF")
        (self.root / "weights-00002-of-00002.gguf").write_bytes(b"GGUF")
        (self.root / "empty.gguf").touch()
        (self.root / "partial.gguf.incomplete").write_bytes(b"GGUF")
        self.assertCountEqual(service.models(self.root), [self.model, self.vision, split])

    def test_start_filter_and_private_state_with_real_subprocesses(self):
        popen = subprocess.Popen
        children = []
        def launch(cmd, **kwargs):
            if cmd[0] == str(service.llama.SERVER):
                self.assertEqual(cmd[cmd.index("--alias") + 1], self.model.name)
                self.assertNotIn("LLAMA_ARG_LOG_FILE", kwargs["env"])
                self.assertEqual(cmd[cmd.index("--video-ffmpeg-dir") + 1], str(self.root / ".yezi-webp"))
                stub = "import sys; print('private-content'); print(open(sys.argv[1]).read()); print('model loaded')"
                cmd = [sys.executable, "-c", stub, str(service.KEY)]
            child = popen(cmd, **kwargs)
            children.append(child)
            return child
        with patch.object(service.webp, "prepare", return_value=True), patch.dict(os.environ, YEZI_WEBP="1"), \
                patch.object(service.llama, "deploy") as deploy, patch.object(service, "PORT", 0), \
                patch.object(service, "process_id", return_value=("123", "binary")), \
                patch.dict(os.environ, LLAMA_ARG_LOG_FILE="unused"), patch.object(subprocess, "Popen", launch):
            info = service.start(self.model, self.vision)
            for child in reversed(children):
                self.assertEqual(child.wait(timeout=10), 0)
        deploy.assert_called_once()
        self.assertEqual(service.state(), info)
        self.assertEqual(info["alias"], self.model.name)
        self.assertTrue(info["webp_enabled"])
        self.assertEqual(service.PIDFILE.read_text().strip(), str(info["pid"]))
        self.assertNotIn(service.read_key(), service.STATE.read_text())
        self.assertRegex(service.EVENTS.read_text(), r"^\d\d:\d\d:\d\d loaded\n$")

    def test_occupied_port_prevents_deploy_and_key_generation(self):
        with service.socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            with patch.object(service, "PORT", sock.getsockname()[1]), patch.object(service.llama, "deploy") as deploy:
                with self.assertRaisesRegex(RuntimeError, "端口"):
                    service.start(self.model, self.vision)
                deploy.assert_not_called()
        self.assertFalse(service.KEY.exists())

    def test_resource_snapshot_and_container_limit(self):
        with patch.object(subprocess, "run", return_value=Mock(
                stdout="NVIDIA GeForce RTX 3090, 92, 19000, 24576, 58, 258.11\n")):
            row, = dashboard.gpu_rows()
            for marker in ("RTX 3090", "92%", "19000/24576", "58°C", "258.11 W"):
                self.assertIn(marker, row)
        fields = {"stat": "cpu 20 0 10 70 0 0 0 0", "meminfo": "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB",
                  "memory.max": str(8 * 2**30), "memory.current": str(3 * 2**30)}
        with patch.object(Path, "read_text", lambda p: fields[p.name]), patch.object(Path, "is_file", return_value=True):
            _, system = dashboard.system_usage((50, 30))
            self.assertIn("20%", system)
            self.assertIn("3.0/8.0 GiB", system)

    def test_reused_context_and_streaming_counts_from_jsonl(self):
        messages = [
            "load_tensors: offloaded 31/50 layers to GPU",
            "srv load_model: initializing, n_slots = 1, n_ctx_slot = 1048576, kv_unified = 'false'",
            "srv request: private-content",
            "slot processing task, is_child = 0",
            "slot new prompt, n_ctx_slot = 1048576, n_keep = 0, task.n_tokens = 163",
            "slot cached n_tokens = 0, memory_seq_rm [0, end)",
            "slot prompt eval time = 212.20 ms / 163 tokens",
            "slot        eval time = 16410.75 ms / 512 tokens (32.11 ms per token, 31.14 tokens per second)",
            "slot stop processing: n_tokens = 674",
            "slot processing task, is_child = 0",
            "slot new prompt, n_ctx_slot = 1048576, n_keep = 0, task.n_tokens = 820",
            "slot cached n_tokens = 674, memory_seq_rm [674, end)",
            "slot cached n_tokens = 802, memory_seq_rm [802, end)",
            "slot n_gen =    112, tg =  30.00 t/s, tg_3s = 30.00 t/s",
            "slot prompt eval time = 300.00 ms / 146 tokens",
            "slot        eval time = 4000.00 ms / 120 tokens (33.33 ms per token, 30.00 tokens per second)",
            "srv done request: POST /v1/chat/completions 192.0.2.1 200",
        ]
        parsed = list(telemetry.events(json.dumps({"type":"log", "msg":m}) for m in messages))
        self.assertIn("generating 112 30.00", parsed)
        self.assertNotIn("private-content", str(parsed))
        self.assertNotIn("192.0.2.1", str(parsed))
        stats = dashboard.Stats()
        stream = StringIO("".join("12:05:00 " + line + "\n" for line in parsed))
        stats.update(stream)
        stats.update(stream)
        self.assertEqual(stats.context, 1048576)
        self.assertEqual((stats.count, stats.inputs, stats.outputs), (2, 983, 632))
        self.assertEqual(stats.recent[-1][1:], ("820", "674", "120", "30.00"))
        self.assertIn("HTTP 200", stats.http)
        self.assertIn("31/50", stats.layers)

    def test_return_from_monitor_does_not_kill_server(self):
        info = dict(model=str(self.model), alias="test", pid=321, since=time.time(), vision=True)
        service.EVENTS.write_text("10:00:00 context 1048576\n10:00:01 busy\n")
        with patch.object(service, "running", return_value=True), patch.object(service, "health", return_value=True), \
                patch.object(service, "stop") as stop, patch.object(dashboard, "gpu_rows", return_value=["RTX 3090"]), \
                patch.object(dashboard.time, "sleep", side_effect=KeyboardInterrupt):
            dashboard.watch(self.console, info)
        stop.assert_not_called()
        for marker in ("就绪", "处理请求", "1,048,576", "RTX 3090", "已退出监控"):
            self.assertIn(marker, self.out.getvalue())

    def test_stop_sends_term_only_for_matching_instance(self):
        service.PIDFILE.write_text("123\n")
        with patch.object(service, "running", side_effect=[True, False]), patch.object(os, "kill") as kill:
            service.stop(dict(pid=123))
        kill.assert_called_once_with(123, service.signal.SIGTERM)
        self.assertFalse(service.PIDFILE.exists())

    def test_start_selection_and_cancel(self):
        with patch.object(service, "start", return_value={"alias":"muse-glimmer"}) as start, \
                patch.object(dashboard, "watch") as watch, patch.object(self.shell, "choose_path", return_value=str(self.root)), \
                patch("yezi.shell.select_option", side_effect=["start", self.model, self.vision, None,
                                                             "start", self.model, self.vision, True]):
            self.shell.dispatch("/server")
            start.assert_not_called()
            self.shell.dispatch("/server")
            start.assert_called_once_with(self.model, self.vision)
            watch.assert_called_once()

    def test_filter_is_a_separate_process_and_never_writes_dialogue(self):
        raw = (
            "slot processing task, is_child = 0\nuser: private-input\nassistant: private-output\n"
            "slot prompt eval time =     110.52 ms /   120 tokens (0.91 ms per token, 1085.70 tokens per second)\n"
            "slot        eval time =      400.00 ms /    10 tokens (40.00 ms per token, 25.00 tokens per second)\n"
            "slot total time = 510.52 ms / 130 tokens\nslot stop processing: n_tokens = 129\n"
        )
        result = subprocess.run([sys.executable, telemetry.__file__], input=raw*2,
                                text=True, capture_output=True, check=True)
        self.assertNotIn("private", result.stdout)
        stream = StringIO(result.stdout)
        stats = dashboard.Stats()
        stats.update(stream)
        stats.update(stream)
        self.assertEqual((stats.count, stats.inputs, stats.outputs), (2, 240, 20))
        info = dict(model=str(self.model), alias="test", pid=321, since=time.time(), vision=True)
        self.console.print(stats.view(info, "就绪", ["CPU 2%"]))
        self.assertIn("25.00", self.out.getvalue())
        self.assertNotIn("private", self.out.getvalue())

    def test_stale_pid_is_never_stopped(self):
        with patch.object(service, "process_id", return_value=("new", "other")), patch.object(os, "kill") as kill:
            with self.assertRaises(RuntimeError):
                service.stop(dict(pid=123, start="old"))
            kill.assert_not_called()

    def test_architecture_failure_is_reported(self):
        self.assertEqual(list(telemetry.events(["CUDA error: no kernel image is available"])), ["error 0"])

    def test_status_does_not_stop_service(self):
        with patch.object(service, "state", return_value={"pid":123}), patch.object(dashboard,"watch") as view, \
                patch.object(service, "stop") as stop:
            self.shell.dispatch("/status")
            view.assert_called_once()
            stop.assert_not_called()
