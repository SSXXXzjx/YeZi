import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from yezi.model import download_model


class ModelDownloadTests(unittest.TestCase):
    def test_download_renders_byte_progress_to_the_console_stream(self):
        stream = StringIO()

        def snapshot_download(*, local_dir, tqdm_class, **kwargs):
            with tqdm_class(
                total=10_000, unit="B", unit_scale=True, desc="Reconstructing",
                bar_format="{l_bar}{bar}| {n_fmt}B / {total_fmt}B",
            ) as bar:
                bar.update(10_000)
            (local_dir / "config.json").write_text('{"model_type":"qwen3_vl"}', encoding="utf-8")
            for name in ("tokenizer.json", "tokenizer_config.json", "model.safetensors"):
                (local_dir / name).write_bytes(b"fixture")

        hub = SimpleNamespace(snapshot_download=snapshot_download)
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {"huggingface_hub": hub}):
            download_model(Path(folder), progress_file=stream)
        output = stream.getvalue()
        self.assertIn("Reconstructing", output)
        self.assertRegex(output, r"\d<\d\d:\d\d, [^\]]+/s")
        self.assertIn("100%", output)
        self.assertIn("10.0k/10.0k", output)
