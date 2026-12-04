import json
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image
from rich.console import Console


class CliTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.source = Path(scratch.name) / "原图"
        self.source.mkdir()
        with Image.new("RGB", (90, 60), "red") as image:
            for name in ("a.jpg", "a.png", "b.png"):
                image.save(self.source / name)
        self.output = StringIO()
        self.inputs = []

    def run_cli(self, *args, generate=None, accept=False):
        from lizi.cli import main
        from lizi.model import LocalTagger

        def record_answer(*unused, **kwargs):
            self.inputs.append(self.output.getvalue())
            return "y" if accept else "n"

        console = Console(file=self.output, color_system=None, width=120)
        with patch.object(LocalTagger, "generate", side_effect=generate), patch(
            "lizi.cli.prompt", side_effect=record_answer
        ), patch("lizi.cli.interactive", return_value=True):
            return main([str(arg) for arg in args], console=console)

    def test_preview_shows_two_labels_and_does_not_publish_when_declined(self):
        self.assertEqual(self.run_cli("tag", self.source, generate=["red", "square"]), 0)
        self.assertEqual(list((self.source / "tags").glob("*.txt")), [])
        self.assertEqual(len(self.inputs), 1)
        self.assertIn("a.jpg", self.inputs[0])
        self.assertIn("a.png", self.inputs[0])
        self.assertNotIn("b.png", self.inputs[0])
        self.assertIn("square", self.inputs[0])

    def test_preview_results_are_reused_and_output_names_do_not_collide(self):
        self.assertEqual(self.run_cli("tag", self.source, generate=["cat", "dog", "bird"], accept=True), 0)
        files = self.source / "tags"
        self.assertEqual((files / "a.txt").read_text().strip(), "cat")
        self.assertEqual((files / "a.png.txt").read_text().strip(), "dog")
        self.assertEqual((files / "b.txt").read_text().strip(), "bird")

    def test_interrupt_resume_reads_saved_prompt_and_skips_published_labels(self):
        seen = []

        def remaining(image, text):
            seen.append((image.name, text))
            return "red, block"

        self.assertEqual(self.run_cli(
            "tag", self.source, "--no-preview", "--format", "json", "--prompt", "My prompt",
            "--model-path", self.source, generate=["first", KeyboardInterrupt()]
        ), 130)
        self.assertEqual(self.run_cli("resume", self.source / "tags", generate=remaining), 0)
        self.assertEqual(seen, [("a.png", "My prompt"), ("b.png", "My prompt")])
        self.assertEqual(json.loads((self.source / "tags" / "a.json").read_text()), {"tags": ["first"]})
        self.assertEqual(json.loads((self.source / "tags" / "b.json").read_text()), {"tags": ["red", "block"]})

    def test_batch_operations_keep_originals_and_resize_without_distortion(self):
        self.assertEqual(self.run_cli("rename", self.source, "--prefix", "sample"), 0)
        self.assertEqual((self.source / "renamed" / "sample_000001.jpg").read_bytes(), (self.source / "a.jpg").read_bytes())
        self.assertEqual(self.run_cli("resize", self.source, "--long-edge", 30), 0)
        with Image.open(self.source / "resized" / "a.png") as result:
            self.assertEqual(result.size, (30, 20))
        with Image.open(self.source / "a.png") as original:
            self.assertEqual(original.size, (90, 60))

    def test_correcting_model_path_before_first_output_reuses_the_directory(self):
        self.assertEqual(self.run_cli(
            "tag", self.source, "--no-preview", "--model-path", self.source / "wrong",
            generate=RuntimeError("invalid model directory"),
        ), 1)
        self.assertEqual(self.run_cli(
            "tag", self.source, "--no-preview", "--model-path", self.source,
            generate=["one", "two", "three"],
        ), 0)
        self.assertEqual(len(list((self.source / "tags").glob("*.txt"))), 3)

    def test_resume_recovers_a_file_published_just_before_interruption(self):
        import os

        real_link = os.link

        def interrupted_link(staged, target):
            real_link(staged, target)
            raise KeyboardInterrupt

        with patch("lizi.job.os.link", side_effect=interrupted_link):
            self.assertEqual(self.run_cli("tag", self.source, "--no-preview", generate=["first"]), 130)
        self.assertEqual(self.run_cli("resume", self.source / "tags", generate=["second", "third"]), 0)
        self.assertEqual((self.source / "tags" / "a.txt").read_text().strip(), "first")

    def test_prompt_file_csv_custom_output_and_model_path_precedence(self):
        prompt = self.source / "提示词.txt"
        prompt.write_text("请输出标签", encoding="utf-8-sig")
        destination = self.source.parent / "自定义结果"
        models = self.source.parent / "手选模型"
        selected = []

        def generate(tagger, image, text):
            selected.append((tagger.folder, text))
            return "red，bright"

        from lizi.model import LocalTagger
        with patch.dict("os.environ", {"LIZI_MODEL_PATH": "ignored"}), patch.object(
            LocalTagger, "generate", autospec=True, side_effect=generate
        ):
            from lizi.cli import main
            code = main([
                "tag", str(self.source), "--output", str(destination), "--no-preview",
                "--format", "csv", "--prompt-file", str(prompt), "--model-path", str(models),
            ], console=Console(file=self.output, color_system=None))
        self.assertEqual(code, 0)
        self.assertEqual(selected, [(models, "请输出标签")] * 3)
        self.assertEqual((destination / "b.csv").read_text().splitlines(), ["tag", "red", "bright"])
        self.assertIn("0/3", self.output.getvalue())
        self.assertIn("3/3", self.output.getvalue())


    def test_complete_tag_job_packages_pairable_images_and_labels_by_default(self):
        self.assertEqual(self.run_cli("tag", self.source, "--no-preview", generate=["cat", "dog", "bird"]), 0)
        target = self.source / "tags" / "dataset.zip"
        with ZipFile(target) as archive:
            self.assertEqual(set(archive.namelist()), {
                "images/a.jpg", "labels/a.txt", "images/a.png.png", "labels/a.png.txt",
                "images/b.png", "labels/b.txt",
            })
            self.assertEqual(archive.read("images/a.png.png"), (self.source / "a.png").read_bytes())
            self.assertEqual(archive.read("labels/a.png.txt"), b"dog\n")
        self.assertEqual(self.run_cli("resume", self.source / "tags", generate=AssertionError("repeated inference")), 0)

    def test_no_zip_option_is_saved_for_resume(self):
        self.assertEqual(self.run_cli(
            "tag", self.source, "--no-zip", "--no-preview", generate=["cat", KeyboardInterrupt()],
        ), 130)
        self.assertEqual(self.run_cli("resume", self.source / "tags", generate=["dog", "bird"]), 0)
        target = self.source / "tags" / "dataset.zip"
        self.assertFalse(target.exists())
        self.assertEqual(self.run_cli("resume", self.source / "tags", "--zip"), 0)
        self.assertTrue(target.is_file())

    def test_incomplete_job_does_not_package_and_does_not_overwrite_other_zip(self):
        self.assertEqual(self.run_cli(
            "tag", self.source, "--no-preview", generate=["one", ValueError("bad image"), "three"],
        ), 1)
        target = self.source / "tags" / "dataset.zip"
        self.assertFalse(target.exists())
        target.write_bytes(b"existing")
        self.assertEqual(self.run_cli("resume", self.source / "tags", generate=["fixed"]), 1)
        self.assertEqual(target.read_bytes(), b"existing")

    def test_interactive_commands_update_settings_and_default_input_tags(self):
        from lizi.cli import main
        from lizi.model import LocalTagger

        output = self.source.parent / "标签目录 with spaces"
        model = self.source.parent / "模型目录"
        inputs = [
            f"\\model {model}", f"/output {output}", "/prompt describe the image",
            "/format json", "/preview off", "/zip off", str(self.source), "/exit",
        ]
        seen = []

        def generate(tagger, image, instruction):
            seen.append((tagger.folder, image.parent, instruction))
            return "red, bright"

        console = Console(file=self.output, color_system=None, width=100)
        with patch("lizi.shell.prompt", side_effect=inputs), patch("lizi.cli.interactive", return_value=True), patch.object(
            LocalTagger, "generate", autospec=True, side_effect=generate,
        ):
            self.assertEqual(main([], console=console), 0)
        self.assertEqual(seen, [(model, self.source, "describe the image")] * 3)
        self.assertEqual(json.loads((output / "b.json").read_text()), {"tags": ["red", "bright"]})
        self.assertFalse((output / "dataset.zip").exists())
        for text in ("栗子", "/model", "/tools", "/zip", "/help"):
            self.assertIn(text, self.output.getvalue())

    def test_slash_and_backslash_complete_commands_and_tool_operations(self):
        from prompt_toolkit.completion import CompleteEvent
        from prompt_toolkit.document import Document

        from lizi.shell import ShellCompleter

        def choices(text):
            return {item.text for item in ShellCompleter().get_completions(Document(text), CompleteEvent())}

        self.assertIn("/model ", choices("/mo"))
        self.assertIn("\\model ", choices("\\mo"))
        self.assertEqual(choices("/tools re"), {"rename ", "resize "})
        self.assertEqual(choices("\\zip o"), {"on", "off"})


    def test_interrupted_zip_retries_without_rerunning_inference(self):
        output = self.source / "tags"
        with patch("lizi.archive.ZipFile.write", side_effect=KeyboardInterrupt):
            self.assertEqual(self.run_cli(
                "tag", self.source, "--no-preview", generate=["cat", "dog", "bird"],
            ), 130)
        self.assertFalse((output / "dataset.zip").exists())
        self.assertEqual(self.run_cli("resume", output, generate=AssertionError("repeated inference")), 0)
        with ZipFile(output / "dataset.zip") as archive:
            self.assertEqual(archive.read("labels/a.txt"), b"cat\n")
            self.assertIsNone(archive.testzip())

    def test_interactive_tools_use_existing_batch_operations(self):
        from lizi.cli import main

        inputs = ["/tools", f"\\tools rename {self.source}", "", "sample",
                  f"/tools resize {self.source}", "", "30", "/exit"]
        console = Console(file=self.output, color_system=None, width=100)
        with patch("lizi.shell.prompt", side_effect=inputs), patch("lizi.cli.interactive", return_value=True):
            self.assertEqual(main([], console=console), 0)
        self.assertTrue((self.source / "renamed" / "sample_000001.jpg").is_file())
        with Image.open(self.source / "resized" / "a.png") as result:
            self.assertEqual(result.size, (30, 20))
        self.assertIn("/tools rename", self.output.getvalue())
        self.assertIn("/tools resize", self.output.getvalue())


    def test_existing_output_is_not_overwritten(self):
        output = self.source / "renamed"
        output.mkdir()
        existing = output / "image_000001.jpg"
        existing.write_bytes(b"existing")
        self.assertEqual(self.run_cli("rename", self.source), 1)
        self.assertEqual(existing.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
