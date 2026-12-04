import csv
import io
import json
import re
import shutil
from pathlib import Path

from PIL import Image, ImageOps


EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
FORMATS = ("txt", "json", "csv")


def scan_images(folder):
    return sorted(
        (item for item in folder.iterdir()
         if item.suffix.lower() in EXTENSIONS and not item.is_symlink() and item.is_file()),
        key=lambda item: (item.name.casefold(), item.name),
    )


def target_names(images, action, options):
    used = set()
    for index, image in enumerate(images, 1):
        if action == "tag":
            name = f"{image.stem}.{options['format']}"
            if name.casefold() in used:
                name = f"{image.name}.{options['format']}"
            number = 2
            base = Path(name).stem
            while name.casefold() in used:
                name = f"{base}_{number}.{options['format']}"
                number += 1
        elif action == "rename":
            name = f"{options['prefix']}_{index:06d}{image.suffix.lower()}"
        else:
            name = image.name
        used.add(name.casefold())
        yield name


def label_bytes(raw, output_format):
    if output_format == "txt":
        text = raw.strip() + "\n"
    else:
        tags = [part.strip() for part in re.split(r"[,，\n]+", raw) if part.strip()]
        if output_format == "json":
            text = json.dumps({"tags": tags}, ensure_ascii=False, indent=2) + "\n"
        else:
            stream = io.StringIO(newline="")
            writer = csv.writer(stream)
            writer.writerow(["tag"])
            writer.writerows((tag,) for tag in tags)
            text = stream.getvalue()
    return text.encode("utf-8")


def write_image(action, source, target, options):
    if action == "rename":
        shutil.copyfile(source, target)
        return
    with Image.open(source) as opened:
        if getattr(opened, "is_animated", False):
            raise ValueError("缩放目前只支持静态图片")
        image = ImageOps.exif_transpose(opened)
        edge = options["long_edge"]
        ratio = edge / max(image.size)
        dimensions = tuple(max(1, round(length * ratio)) for length in image.size)
        # Palette images otherwise use nearest-neighbor resampling.
        if image.mode in {"1", "P"}:
            image = image.convert("RGBA" if "transparency" in image.info else "RGB")
        image = image.resize(dimensions, Image.Resampling.LANCZOS)
        metadata = {
            key: image.info[key] for key in ("icc_profile", "exif")
            if image.info.get(key) and opened.format in {"JPEG", "PNG", "WEBP"}
        }
        if opened.format in {"JPEG", "WEBP"}:
            metadata["quality"] = 95
        image.save(target, format=opened.format, **metadata)
