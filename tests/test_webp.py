import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, features

from yezi import service, webp


class WebpTests(unittest.TestCase):
    def tool(self, name, data):
        if name == "ffprobe":
            args = ["-v", "quiet", "-show_program_version", "-show_entries",
                    "stream=width,height,sample_aspect_ratio,r_frame_rate,nb_frames,duration,start_time:stream_side_data=rotation",
                    "-select_streams", "v:0", "-of", "default=noprint_wrappers=1", "-read_ahead_limit", "-1", "cache:pipe:0"]
        else:
            args = ["-nostdin", "-read_ahead_limit", "-1", "-i", "cache:pipe:0", "-fps_mode", "passthrough",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1", "-loglevel", "error"]
        return subprocess.run([sys.executable, "-P", webp.__file__, name, *args], input=data,
                              capture_output=True, timeout=15)

    @unittest.skipUnless(features.check("webp"), "Pillow built without WebP")
    def test_probe_and_read_full_rgb24_frame(self):
        # Exceed a typical pipe buffer, as a real request does.
        image = Image.effect_noise((512, 320), 100).convert("RGB")
        data = io.BytesIO()
        image.save(data, "WEBP", quality=95)
        probe = self.tool("ffprobe", data.getvalue())
        self.assertEqual(probe.returncode, 0)
        self.assertEqual(probe.stdout.splitlines(), [b"width=512", b"height=320", b"r_frame_rate=1/1", b"nb_frames=1"])
        result = self.tool("ffmpeg", data.getvalue())
        self.assertEqual(result.returncode, 0)
        with Image.open(data) as decoded:
            self.assertEqual(result.stdout, decoded.convert("RGB").tobytes())

    @unittest.skipUnless(features.check("webp"), "Pillow built without WebP")
    def test_transparent_image_on_white(self):
        image = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
        image.putpixel((1, 0), (0, 55, 105, 255))
        data = io.BytesIO()
        image.save(data, "WEBP", lossless=True)
        self.assertEqual(self.tool("ffmpeg", data.getvalue()).stdout, bytes([255, 255, 255, 0, 55, 105]))

    def test_invalid_webp_has_no_output(self):
        result = self.tool("ffprobe", b"RIFF0000WEBP-invalid")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)

    def test_non_webp_video_retains_header_and_arguments(self):
        data = b"\x00\x00\x00\x20ftypisom" + b"frame" * 100
        args = ["-i", "cache:pipe:0", "-f", "rawvideo", "pipe:1"]
        class Capture(io.BytesIO):
            def close(self):
                pass
        output = Capture()
        with patch.object(webp.sys, "stdin") as source, patch.object(webp.subprocess, "Popen") as launch:
            source.buffer = io.BytesIO(data)
            child = launch.return_value.__enter__.return_value
            child.stdin = output
            child.wait.return_value = 0
            self.assertEqual(webp.main("ffmpeg", args), 0)
            launch.assert_called_once_with(["ffmpeg", *args], stdin=subprocess.PIPE)
            self.assertEqual(output.getvalue(), data)

    def test_existing_service_and_text_mode_keep_their_original_command(self):
        model = Path("Muse-Glimmer.gguf")
        self.assertNotIn("--video-ffmpeg-dir", service.command(model, "mmproj.gguf", "muse-glimmer"))
        self.assertNotIn("--video-ffmpeg-dir", service.command(model, None, "muse-glimmer", True))

    @unittest.skipUnless(os.name == "posix" and features.check("webp"), "Linux helper self-test")
    def test_launchers(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(webp.prepare(Path(directory) / "tools with spaces"))
