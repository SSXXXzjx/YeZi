import hashlib
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

from .images import scan_images, target_names


@contextmanager
def open_job(output, settings=None):
    state = output / ".yezi"
    legacy_state = output / ".lizi"
    legacy_database = legacy_state / "job.sqlite3"
    # Keep older jobs on their original database and lock.
    if not state.exists() and not state.is_symlink():
        if legacy_state.is_symlink() or legacy_database.exists() or legacy_database.is_symlink():
            state = legacy_state
    database = state / "job.sqlite3"
    if settings is None and not database.is_file():
        raise ValueError(f"找不到任务记录：{output}")
    if state.is_symlink() or database.is_symlink():
        raise ValueError("任务记录不能指向符号链接")
    state.mkdir(parents=True, exist_ok=True)
    with FileLock(str(state / "job.lock"), timeout=0), closing(sqlite3.connect(database)) as connection:
        connection.row_factory = sqlite3.Row
        job = Job(output, state, connection)
        job.setup(settings)
        # The stage may remain after an abrupt termination. It belongs to this job.
        job.stage.unlink(missing_ok=True)
        yield job


class Job:
    def __init__(self, output, state, connection):
        self.output = output
        self.db = connection
        self.stage = state / "staged-output"

    def setup(self, settings):
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS job (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                settings TEXT NOT NULL,
                approved INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS items (
                id INTEGER PRIMARY KEY,
                source TEXT NOT NULL,
                target TEXT NOT NULL UNIQUE,
                preview TEXT,
                digest TEXT,
                completed INTEGER NOT NULL DEFAULT 0
            );
        """)
        saved = self.db.execute("SELECT settings, approved FROM job").fetchone()
        if saved is None:
            if settings is None:
                raise ValueError("任务尚未建立，请重新执行原命令")
            self.create(settings)
            return
        self.settings = json.loads(saved["settings"])
        self.approved = bool(saved["approved"])
        if settings is None:
            return
        changed = any(value != self.settings.get(key) for key, value in settings.items() if key not in {"preview", "zip", "model_id", "offer_model_download"})
        if changed:
            started = self.db.execute("SELECT 1 FROM items WHERE digest IS NOT NULL LIMIT 1").fetchone()
            if started:
                raise ValueError("输出目录已有参数不同的任务，请指定新的 --output")
            self.create(settings)
        elif not self.approved and not settings["preview"]:
            self.approve()
        if settings["action"] == "tag":
            self.set_zip(settings["zip"])
            download = {key: settings[key] for key in ("model_id", "offer_model_download")}
            if any(self.settings.get(key) != value for key, value in download.items()):
                self.settings.update(download)
                self.save_settings()

    def save_settings(self):
        with self.db:
            self.db.execute("UPDATE job SET settings = ?", (json.dumps(self.settings),))

    def set_zip(self, enabled):
        if self.settings["action"] != "tag":
            raise ValueError("ZIP 设置只适用于打标签任务")
        if enabled != self.settings.get("zip", True):
            self.settings["zip"] = enabled
            self.save_settings()

    def archive_id(self):
        if "archive_id" not in self.settings:
            self.settings["archive_id"] = uuid4().hex
            self.save_settings()
        return self.settings["archive_id"]

    def create(self, settings):
        source = Path(settings["source"])
        images = scan_images(source)
        if not images:
            raise ValueError(f"图片文件夹为空，或没有支持的图片：{source}")
        targets = list(target_names(images, settings["action"], settings))
        existing = {path.name.casefold() for path in self.output.iterdir()}
        for target in targets:
            if target.casefold() in existing:
                raise ValueError(f"输出文件已存在：{target}")
        with self.db:
            self.db.execute("DELETE FROM items")
            self.db.execute("DELETE FROM job")
            self.db.execute("INSERT INTO job VALUES (1, ?, ?)", (json.dumps(settings), not settings["preview"]))
            self.db.executemany(
                "INSERT INTO items (source, target) VALUES (?, ?)",
                ((image.name, target) for image, target in zip(images, targets)),
            )
        self.settings = settings
        self.approved = not settings["preview"]

    def items(self):
        return self.db.execute("SELECT * FROM items ORDER BY id").fetchall()

    def approve(self, samples=()):
        with self.db:
            self.db.executemany("UPDATE items SET preview = ? WHERE id = ?", samples)
            self.db.execute("UPDATE job SET approved = 1")
        self.approved = True

    def input_path(self, item):
        path = Path(self.settings["source"]) / item["source"]
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"原图已移走或不可读取：{path}")
        return path

    def is_finished(self, item):
        path = self.output / item["target"]
        return bool(item["completed"] and not path.is_symlink() and path.is_file())

    def publish(self, item, write):
        target = self.output / item["target"]
        if target.is_symlink():
            raise ValueError("输出文件不能指向符号链接")
        if target.exists():
            # On a crash after publishing, the committed digest identifies our own file.
            if not item["digest"] or not target.is_file() or digest(target) != item["digest"]:
                raise ValueError(f"输出文件已存在：{target.name}")
        else:
            try:
                write(self.stage)
                with self.stage.open("rb+") as handle:
                    os.fsync(handle.fileno())
                    recorded = hashlib.file_digest(handle, "sha256").hexdigest()
                with self.db:
                    self.db.execute("UPDATE items SET digest = ? WHERE id = ?", (recorded, item["id"]))
                os.link(self.stage, target)
            finally:
                self.stage.unlink(missing_ok=True)
        with self.db:
            self.db.execute("UPDATE items SET completed = 1 WHERE id = ?", (item["id"],))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
