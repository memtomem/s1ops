"""Verified local SQLite snapshots for trusted, private monitor directories."""
from __future__ import annotations

from contextlib import closing, contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import sqlite3
import stat
from tempfile import NamedTemporaryFile

from s1ops.contracts._validation import require_posix


def check_file(path: Path) -> None:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o077:
        raise ValueError(f"Expected an owner-only regular {path.name} file without links")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inspect(path: Path) -> dict:
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if db.execute("PRAGMA application_id").fetchone()[0] != 1395737668 or version not in (1, 2):
            raise ValueError("Unrecognized decision store")
        if db.execute("PRAGMA integrity_check(1)").fetchone() != ("ok",):
            raise ValueError("Snapshot integrity check failed")
        totals = db.execute("SELECT revision, attempted FROM totals WHERE id=1").fetchone()
        if not totals or totals[1] != db.execute("SELECT count(*) FROM decisions").fetchone()[0]:
            raise ValueError("Snapshot decision count mismatch")
        if version == 2:
            count = db.execute("SELECT coalesce(sum(attempted),0) FROM datasets").fetchone()[0]
            if count != totals[1]:
                raise ValueError("Snapshot dataset count mismatch")
        return {"version": version, "revision": totals[0], "attempted": totals[1]}


def _name(version: int, digest: str) -> str:
    return f"s1ops-monitor-v{version}-{digest}.sqlite3"


def verify_backup(snapshot: str | Path) -> dict:
    """Verify the original filename, digest, SQLite integrity and record counts."""
    require_posix("DecisionStore")
    path = Path(snapshot).absolute()
    check_file(path)
    digest = _digest(path)
    if path.name not in (_name(1, digest), _name(2, digest)):
        raise ValueError("Backup filename or SHA-256 mismatch")
    info = _inspect(path)
    if path.name != _name(info["version"], digest):
        raise ValueError("Backup version mismatch")
    return {**info, "sha256": digest}


def _sync_directory(directory: Path) -> None:
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@contextmanager
def _scratch(folder: Path):
    with NamedTemporaryFile(dir=folder, suffix=".partial", delete=False) as scratch:
        temp = Path(scratch.name)
    try:
        yield temp
    finally:
        temp.unlink(missing_ok=True)


def backup(directory: str | Path, destination: str | Path) -> Path:
    """Snapshot a committed revision without initializing or migrating the source."""
    require_posix("DecisionStore")
    source = Path(directory).absolute() / "decisions.sqlite3"
    check_file(source)
    folder = Path(destination).absolute()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink():
        raise ValueError("Use a local backup directory without links")
    with _scratch(folder) as temp:
        # Pin the committed view. A separate reader also works under the migrator's
        # BEGIN IMMEDIATE lock, before it makes any schema changes.
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=10)) as reader:
            reader.execute("PRAGMA trusted_schema=OFF")
            reader.execute("BEGIN")
            reader.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            with closing(sqlite3.connect(temp)) as writer:
                reader.backup(writer, pages=256)
        details = _inspect(temp)
        target = folder / _name(details["version"], _digest(temp))
        try:
            os.link(temp, target)
        except FileExistsError:
            verify_backup(target)
    _sync_directory(folder)
    return target


def restore(snapshot: str | Path, destination: str | Path) -> Path:
    """Restore into a new directory, preserving the snapshot's schema version."""
    require_posix("DecisionStore")
    path = Path(snapshot).absolute()
    details = verify_backup(path)
    folder = Path(destination).absolute()
    folder.mkdir(mode=0o700)
    target = folder / "decisions.sqlite3"
    try:
        with _scratch(folder) as temp:
            with path.open("rb") as source, temp.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
                output.flush()
                os.fsync(output.fileno())
            if _digest(temp) != details["sha256"]:
                raise ValueError("Restored file SHA-256 mismatch")
            os.link(temp, target)
    finally:
        if not target.exists():
            folder.rmdir()
    _sync_directory(folder)
    _sync_directory(folder.parent)
    return target
