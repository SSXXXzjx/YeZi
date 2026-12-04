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
        from yezi.cli import main
        from yezi.model import LocalTagger

        def record_answer(*unused, **kwargs):
            self.inputs.append(self.output.getvalue())
            return True if accept else None

        console = Console(file=self.output, color_system=None, width=120)
        with patch.object(LocalTagger, "generate", side_effect=generate), patch(
            "yezi.cli.select_option", side_effect=record_answer
        ), patch("yezi.cli.interactive", return_value=True):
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

        with patch("yezi.job.os.link", side_effect=interrupted_link):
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

        from yezi.model import LocalTagger
        with patch.dict("os.environ", {"YEZI_MODEL_PATH": "ignored"}), patch.object(
            LocalTagger, "generate", autospec=True, side_effect=generate
        ):
            from yezi.cli import main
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
        from yezi.cli import main
        from yezi.model import LocalTagger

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
        with patch("yezi.shell.prompt", side_effect=inputs), patch("yezi.cli.interactive", return_value=True), patch.object(
            LocalTagger, "generate", autospec=True, side_effect=generate,
        ):
            self.assertEqual(main([], console=console), 0)
        self.assertEqual(seen, [(model, self.source, "describe the image")] * 3)
        self.assertEqual(json.loads((output / "b.json").read_text()), {"tags": ["red", "bright"]})
        self.assertFalse((output / "dataset.zip").exists())
        for text in ("叶子", "标签格式 · JSON", "打包数据集 · 关闭", "/help"):
            self.assertIn(text, self.output.getvalue())

    def test_slash_and_backslash_complete_commands_and_tool_operations(self):
        from prompt_toolkit.completion import CompleteEvent
        from prompt_toolkit.document import Document

        from yezi.shell import ShellCompleter

        def choices(text):
            return {item.text for item in ShellCompleter().get_completions(Document(text), CompleteEvent())}

        self.assertIn("/model ", choices("/mo"))
        self.assertIn("/clear", choices("/cl"))
        self.assertIn("\\model ", choices("\\mo"))
        self.assertEqual(choices("/tools re"), {"rename ", "resize "})
        self.assertEqual(choices("\\zip o"), {"on", "off"})


    def test_interrupted_zip_retries_without_rerunning_inference(self):
        output = self.source / "tags"
        with patch("yezi.archive.ZipFile.write", side_effect=KeyboardInterrupt):
            self.assertEqual(self.run_cli(
                "tag", self.source, "--no-preview", generate=["cat", "dog", "bird"],
            ), 130)
        self.assertFalse((output / "dataset.zip").exists())
        self.assertEqual(self.run_cli("resume", output, generate=AssertionError("repeated inference")), 0)
        with ZipFile(output / "dataset.zip") as archive:
            self.assertEqual(archive.read("labels/a.txt"), b"cat\n")
            self.assertIsNone(archive.testzip())

    def test_interactive_tools_use_existing_batch_operations(self):
        from yezi.cli import main

        inputs = ["/tools", "/tools", str(self.source), "", "sample",
                  f"/tools resize {self.source}", "", "30", "/exit"]
        console = Console(file=self.output, color_system=None, width=100)
        with patch("yezi.shell.prompt", side_effect=inputs), patch(
            "yezi.shell.select_option", side_effect=[None, "rename"],
        ) as menu, patch("yezi.cli.interactive", return_value=True):
            self.assertEqual(main([], console=console), 0)
        self.assertTrue((self.source / "renamed" / "sample_000001.jpg").is_file())
        with Image.open(self.source / "resized" / "a.png") as result:
            self.assertEqual(result.size, (30, 20))
        self.assertEqual(menu.call_count, 2)
        self.assertEqual(dict(menu.call_args.args[1]), {"rename": "批量重命名", "resize": "等比例缩放"})


    def test_home_keeps_command_list_hidden_and_run_asks_for_an_image_directory(self):
        from yezi.cli import main
        from yezi.model import LocalTagger

        inputs = iter(["/preview off", "run", str(self.source), "/help", "/exit"])
        banner = []

        def enter(*args, **kwargs):
            if not banner:
                banner.append(self.output.getvalue())
            return next(inputs)

        console = Console(file=self.output, color_system=None, width=100)
        with patch("yezi.shell.prompt", side_effect=enter), patch("yezi.cli.interactive", return_value=True), patch.object(
            LocalTagger, "generate", return_value="red",
        ):
            self.assertEqual(main([], console=console), 0)
        self.assertIn("叶子", banner[0])
        self.assertNotIn("╱", banner[0])
        self.assertNotIn("/model", banner[0])
        self.assertNotIn("/tools", banner[0])
        self.assertTrue((self.source / "tags" / "a.txt").is_file())
        self.assertIn("/model", self.output.getvalue())

    def test_slash_run_accepts_a_path(self):
        from yezi.cli import main
        from yezi.model import LocalTagger

        console = Console(file=self.output, color_system=None, width=100)
        inputs = ["/preview off", f"/run {self.source}", "/exit"]
        with patch("yezi.shell.prompt", side_effect=inputs), patch("yezi.cli.interactive", return_value=True), patch.object(
            LocalTagger, "generate", return_value="red",
        ):
            self.assertEqual(main([], console=console), 0)
        self.assertTrue((self.source / "tags" / "a.txt").is_file())

    def use_model_files(self, folder, answer, *, explicit=False, tty=True, default_folder=None):
        from yezi.cli import main
        from yezi.model import LocalTagger

        def generate(tagger, path, instruction):
            tagger.ensure_model()
            return "red"

        def install(path, model_id, *, progress_file):
            path.mkdir(parents=True, exist_ok=True)
            (path / "config.json").write_text('{"model_type":"qwen3_vl"}', encoding="utf-8")
            for name in ("model.safetensors", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                (path / name).write_bytes(b"test fixture")

        args = ["tag", str(self.source), "--no-preview", "--no-zip"]
        if explicit:
            args += ["--model-path", str(folder)]
        with patch.dict("os.environ", {"YEZI_MODEL_PATH": "", "LIZI_MODEL_PATH": ""}), patch("yezi.cli.DEFAULT_MODEL_PATH", default_folder or folder), patch(
            "yezi.cli.interactive", return_value=tty,
        ), patch("yezi.cli.select_option", return_value=answer) as question, patch(
            "yezi.cli.download_model", side_effect=install,
        ) as download, patch.object(LocalTagger, "generate", autospec=True, side_effect=generate):
            status = main(args, console=Console(file=self.output, color_system=None))
        return status, question, download

    def test_missing_default_model_requires_consent_and_then_is_reused(self):
        folder = self.source.parent / "model"
        status, question, download = self.use_model_files(folder, None)
        self.assertEqual(status, 0)
        self.assertIn("自动下载", question.call_args.args[0])
        download.assert_not_called()
        self.assertFalse((self.source / "tags" / "a.txt").exists())
        status, question, download = self.use_model_files(folder, True)
        self.assertEqual(status, 0)
        question.assert_called_once()
        from yezi.model import MODEL_ID

        download.assert_called_once_with(folder, MODEL_ID, progress_file=self.output)
        self.assertTrue((self.source / "tags" / "a.txt").is_file())
        (self.source / "tags" / "a.txt").unlink()
        status, question, download = self.use_model_files(folder, None)
        self.assertEqual(status, 0)
        self.assertTrue((self.source / "tags" / "a.txt").is_file())
        question.assert_not_called()
        download.assert_not_called()

    def test_missing_default_directory_prompts_even_if_explicitly_configured(self):
        status, question, download = self.use_model_files(
            self.source.parent / "model", None, explicit=True,
        )
        self.assertEqual(status, 0)
        self.assertIn("自动下载", question.call_args.args[0])
        download.assert_not_called()

    def test_model_catalog_downloads_selected_repo_and_uses_it_for_run(self):
        from yezi.cli import main
        from yezi.model import LocalTagger

        repo_id = "Qwen/Qwen3-VL-4B-Instruct"
        model_root = self.source.parent / "models"
        downloaded = model_root / "Qwen3-VL-4B-Instruct"
        inputs = ["/model", "/preview off", f"/run {self.source}", "/exit"]
        models = []

        def generate(tagger, path, instruction):
            models.append(tagger.folder)
            return "red"

        console = Console(file=self.output, color_system=None)
        with patch.dict("os.environ", {"YEZI_MODEL_PATH": "", "LIZI_MODEL_PATH": ""}), patch(
            "yezi.cli.DEFAULT_MODEL_PATH", model_root,
        ), patch("yezi.shell.prompt", side_effect=inputs), patch(
            "yezi.cli.interactive", return_value=True,
        ), patch("yezi.shell.select_option", side_effect=[repo_id, "download"]), patch(
            "yezi.shell.download_model",
        ) as download, patch.object(LocalTagger, "generate", autospec=True, side_effect=generate):
            self.assertEqual(main([], console=console), 0)
        download.assert_called_once_with(downloaded, repo_id, progress_file=self.output)
        self.assertEqual(models, [downloaded] * 3)

    def test_missing_explicit_model_does_not_prompt_or_download(self):
        status, question, download = self.use_model_files(self.source.parent / "custom", True, explicit=True, default_folder=self.source.parent / "default")
        self.assertEqual(status, 1)
        question.assert_not_called()
        download.assert_not_called()

    def test_missing_default_model_in_a_script_reports_local_model_requirement(self):
        status, question, download = self.use_model_files(self.source.parent / "model", True, tty=False)
        self.assertEqual(status, 1)
        question.assert_not_called()
        download.assert_not_called()
        self.assertIn("--model-path", self.output.getvalue())


    def test_settings_menus_save_values_and_return_keeps_them(self):
        from yezi.cli import main
        from yezi.model import LocalTagger

        inputs = ["/zip", "/zip", "/preview", "/format", f"/run {self.source}", "/exit"]
        console = Console(file=self.output, color_system=None, width=100)
        with patch("yezi.shell.prompt", side_effect=inputs), patch("yezi.cli.interactive", return_value=True), patch.object(
            LocalTagger, "generate", return_value="red",
        ), patch("yezi.shell.select_option", side_effect=["off", None, "off", "json"]) as menu:
            self.assertEqual(main([], console=console), 0)
        self.assertTrue((self.source / "tags" / "a.json").is_file())
        self.assertFalse((self.source / "tags" / "dataset.zip").exists())
        self.assertEqual(
            [call.args[0] for call in menu.call_args_list],
            ["打包数据集", "打包数据集", "两张图试跑", "标签格式"],
        )
        self.assertEqual([call.kwargs["current"] for call in menu.call_args_list], ["开启", "关闭", "开启", "TXT"])

    def test_menus_use_arrow_keys_and_enter(self):
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        from yezi.shell import select_option

        for keys, result in (("\r", None), ("1\r", None), ("\x1b[A\r", "off"),
                             ("\x1b[A\x1b[A\r", "on"), ("\x1b[A\x1b[B\r", None), ("\x1b", None)):
            with self.subTest(keys=keys), create_pipe_input() as stream, create_app_session(
                input=stream, output=DummyOutput(),
            ):
                stream.send_text(keys)
                self.assertEqual(select_option("打包数据集", [("on", "开启"), ("off", "关闭")]), result)


    def test_model_menu_return_keeps_the_configured_path(self):
        from yezi.cli import main
        from yezi.model import LocalTagger

        first_model = self.source.parent / "my model"
        inputs = [f"/model {first_model}", "/model", "/preview off", f"/run {self.source}", "/exit"]
        seen = []

        def generate(tagger, path, instruction):
            seen.append(tagger.folder)
            return "red"

        console = Console(file=self.output, color_system=None, width=100)
        with patch("yezi.shell.prompt", side_effect=inputs), patch("yezi.cli.interactive", return_value=True), patch.object(
            LocalTagger, "generate", autospec=True, side_effect=generate,
        ), patch("yezi.shell.select_option", return_value=None) as menu:
            self.assertEqual(main([], console=console), 0)
        self.assertEqual(seen, [first_model] * 3)
        self.assertEqual(menu.call_args.kwargs["current"], first_model)


    def test_resume_accepts_an_existing_task_and_zip_from_before_the_rename(self):
        self.assertEqual(self.run_cli(
            "tag", self.source, "--no-preview", generate=["cat", "dog", "bird"],
        ), 0)
        output = self.source / "tags"
        self.assertTrue((output / ".yezi" / "job.sqlite3").is_file())
        (output / ".yezi").rename(output / ".lizi")
        archive_path = output / "dataset.zip"
        with ZipFile(archive_path, "a") as archive:
            self.assertTrue(archive.comment.startswith(b"yezi:"))
            archive.comment = archive.comment.replace(b"yezi:", b"lizi:", 1)

        before = archive_path.read_bytes()
        self.assertEqual(self.run_cli("resume", output, generate=AssertionError("repeated inference")), 0)
        self.assertEqual(archive_path.read_bytes(), before)
        self.assertFalse((output / ".yezi").exists())

    def test_new_model_environment_variable_takes_precedence(self):
        from yezi.cli import parser, resolve_job

        model = self.source.parent / "model"
        with patch.dict("os.environ", {"YEZI_MODEL_PATH": str(model), "LIZI_MODEL_PATH": "old"}):
            _, settings = resolve_job(parser().parse_args(["tag", str(self.source)]))
        self.assertEqual(Path(settings["model_path"]), model)
        self.assertFalse(settings["offer_model_download"])


    def test_existing_output_is_not_overwritten(self):
        output = self.source / "renamed"
        output.mkdir()
        existing = output / "image_000001.jpg"
        existing.write_bytes(b"existing")
        self.assertEqual(self.run_cli("rename", self.source), 1)
        self.assertEqual(existing.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
