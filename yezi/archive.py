import hashlib
import json
import os
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile


def package_dataset(job, items, progress):
    target = job.output / "dataset.zip"
    archive_id = job.archive_id()
    owner = f"yezi:{archive_id}:".encode()
    legacy_owner = f"lizi:{archive_id}:".encode()
    pairs = []
    manifest = []
    for item in items:
        image = job.input_path(item)
        label = job.output / item["target"]
        image_name = Path(item["target"]).stem + image.suffix
        pairs.append((image, image_name, label))
        image_stat, label_stat = image.stat(), label.stat()
        manifest.append((image_name, label.name, image_stat.st_size, image_stat.st_mtime_ns,
                         label_stat.st_size, label_stat.st_mtime_ns))
    fingerprint = hashlib.sha256(json.dumps(manifest).encode()).hexdigest().encode()
    comment = owner + fingerprint

    if target.is_symlink():
        raise ValueError(f"ZIP 输出路径指向符号链接：{target}")
    exists = target.exists()
    if exists:
        try:
            with ZipFile(target) as archive:
                previous = archive.comment
        except BadZipFile:
            previous = b""
        if not previous.startswith((owner, legacy_owner)):
            raise ValueError(f"ZIP 已存在：{target}。请移动该文件后继续，或关闭 ZIP。")
        if previous in (comment, legacy_owner + fingerprint):
            return target

    try:
        with ZipFile(job.stage, "w", compression=ZIP_DEFLATED, strict_timestamps=False) as archive, progress() as bar:
            archive.comment = comment
            for image, image_name, label in pairs:
                archive.write(image, f"images/{image_name}", compress_type=ZIP_STORED)
                archive.write(label, f"labels/{label.name}")
                bar.update()
        with job.stage.open("rb+") as handle:
            os.fsync(handle.fileno())
        if exists:
            os.replace(job.stage, target)
        else:
            os.link(job.stage, target)
    finally:
        job.stage.unlink(missing_ok=True)
    return target
