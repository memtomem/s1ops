"""Verified local SQLite snapshots for trusted, private monitor directories."""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import threading
import time
from tempfile import NamedTemporaryFile

from s1ops.contracts._validation import PicklableError, TypedDict, require_posix


class SnapshotCounts(TypedDict):
    """What a store's file says of itself: the `version` of its tables, its `revision` and its number of decisions."""

    version: int
    revision: int
    attempted: int


class BackupDetails(SnapshotCounts):
    """What `DecisionStore.verify_backup` returns. `sha256` is the file's, which its name also holds."""

    sha256: str


class StoreError(PicklableError, sqlite3.OperationalError):
    """The monitor's database cannot be used now. `kind` is `busy` (another process holds it: try
    again), `unusable` (damaged, read-only, no space, ...: a retry gives the same) or `other_writer`
    (the other side of a Docker Desktop mount writes this store: see `take_over`).

    SQLite's own error is the `__cause__`, or the `OSError` of the note that names the writing side; `other_writer` has none. An `except` for `sqlite3.OperationalError`, `DatabaseError` or
    `Error` still catches this one."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def _store_error(error: sqlite3.Error, where: str) -> StoreError:
    name = getattr(error, "sqlite_errorname", None) or ""
    # The last one: a reader that may not repair the file found a write in progress, or one cut short.
    if name.startswith(("SQLITE_BUSY", "SQLITE_LOCKED", "SQLITE_READONLY_ROLLBACK")):  # extended codes included
        out = StoreError("busy", f"monitor database is busy: {where}: {error} (another process is using it; try again)")
    else:
        out = StoreError("unusable", f"monitor database cannot be used: {where}: {error}")
    for attribute in ("sqlite_errorcode", "sqlite_errorname"):  # an error of Python's own module has neither
        if hasattr(error, attribute):
            setattr(out, attribute, getattr(error, attribute))
    return out


@contextmanager
def store_errors(where: object, theirs: Sequence[BaseException] = ()):
    """SQLite's errors inside leave as a `StoreError` that names `where`. One that already is one
    keeps the file it names, and one in `theirs` came from what the caller handed us: it leaves as it is."""
    try:
        yield
    except StoreError:
        raise
    except sqlite3.Error as error:
        if any(error is e for e in theirs):
            raise
        raise _store_error(error, str(where)) from error


@contextmanager
def connection(target: str | Path, **options):
    """An open database, closed on the way out. A failure inside is the one reported: another while
    closing after it is only noted on it."""
    db = sqlite3.connect(target, **options)
    try:
        yield db
    except BaseException as first:
        try:
            db.close()
        except Exception as second:
            first.add_note(f"closing the database failed too: {second}")
        raise
    else:
        db.close()


def check_file(path: Path) -> None:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o077:
        raise ValueError(f"Expected an owner-only regular {path.name} file without links")


def this_side() -> str:
    """Which kernel this process runs on, as far as one computer needs it. A container on Docker Desktop
    runs in a virtual machine, and file locks do not reach across its bind mounts (measured on macOS)."""
    system = os.uname()
    if system.sysname == "Darwin":
        return "macOS"
    return "Docker Desktop" if "linuxkit" in system.release else system.sysname


def _writer_file(directory: Path) -> Path:
    return directory / "decisions.sqlite3-writer"


def writer_of(directory: Path) -> str | None:
    """The side that writes this store, or `None` before the first write. A name alone: no lock,
    since a lock is what the two sides do not share."""
    path = _writer_file(directory)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)  # a link may lead each side elsewhere
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError("not a regular file")
            return os.read(fd, 64).decode("ascii", "replace").strip() or "unknown"
        finally:
            os.close(fd)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise _writer_error(path, error) from error


def _writer_error(path: Path, error: OSError) -> StoreError:
    return StoreError("unusable", f"monitor database cannot be used: {path}: {error.strerror or error}")


def claim(directory: Path) -> None:
    """Before a write: take an unclaimed store for this side, or refuse one the other side writes."""
    side = this_side()
    owner = writer_of(directory)
    if owner is None:
        try:
            with _scratch(directory) as temp:
                temp.write_text(side + "\n", encoding="ascii")
                try:
                    os.link(temp, _writer_file(directory))  # whole, and only one side can
                    owner = side
                except FileExistsError:
                    owner = writer_of(directory)
        except OSError as error:
            raise _writer_error(_writer_file(directory), error) from error
    if owner != side:
        raise StoreError("other_writer", f"{directory / 'decisions.sqlite3'} is written from {owner}, and this process "
                         f"runs on {side}. File locks do not reach from one to the other, so writing from both "
                         f"damages the database. Write from {owner}, or stop every process that uses the store, on both sides, and "
                         "call DecisionStore.take_over(directory) here")


def take_over(directory: str | Path) -> None:
    """Make this side (this computer, or the container) the one that writes the store. First stop every
    other process that uses it, on both sides, the monitor included, and let this one's own reads end. A read
    that began there as the writer's may still repair the file, and one that began here as the other side's
    holds no lock a new writer would wait for. Nothing here can see either."""
    require_posix("DecisionStore")
    folder = Path(directory).absolute()
    check_file(folder / "decisions.sqlite3")
    try:
        with _scratch(folder) as temp:
            temp.write_text(this_side() + "\n", encoding="ascii")
            os.replace(temp, _writer_file(folder))
        _sync_directory(folder)
    except OSError as error:
        raise _writer_error(_writer_file(folder), error) from error


WAIT = 10  # seconds, for the lock of another process or, beside a writer whose locks are not seen, its write


_opening = threading.Lock()
_UNCLAIMED, _OURS = b"unclaimed", b"ours"


def let_openings_end() -> None:
    """Before a lock on a store this side may have taken over: closing a file drops every POSIX lock this
    process holds on it, so a `_state` that began before ends first. None begins after the note changed."""
    with _opening:
        pass


def _state(path: Path) -> bytes | None:
    """What a read beside a writer compares: SQLite's count of committed writes, or `None` while a write is in
    progress. The database is opened for it only while the other side holds the note, when no lock of this
    process matters; until then SQLite's locks hold back a writer of this side, and the note shows one of the other.

    Read through a new descriptor: a container answered from its cache on one already open, and a commit
    went unseen."""
    with _opening:
        owner = writer_of(path.parent)
        if owner is None:
            return _UNCLAIMED
        if owner == this_side():
            return _OURS
        try:
            try:
                # SQLite's own rule: until this byte is set, no page of the database has been touched. A writer
                # killed before that leaves such a journal, and its next write clears it.
                with open(f"{path}-journal", "rb") as journal:
                    if journal.read(1) not in (b"", b"\0"):
                        return None
            except FileNotFoundError:
                pass
            with path.open("rb") as stream:
                stream.seek(24)
                return stream.read(4)
        except OSError as error:
            raise _writer_error(path, error) from error


def begin_beside_writer(db: sqlite3.Connection, where: Path) -> bytes:
    """Begin a read once no write is in progress: the lock wait SQLite cannot do across the two sides.
    Returns what `written_since` compares."""
    end = time.monotonic() + WAIT
    while True:
        cause = None
        seen = _state(where)
        if seen is not None:
            db.execute("BEGIN")
            try:
                db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            except sqlite3.DatabaseError as error:
                if getattr(error, "sqlite_errorname", None) != "SQLITE_READONLY_ROLLBACK" and not written_since(seen, where):
                    raise
                cause = error
            else:
                if not written_since(seen, where):  # the first page may be of a write that has not ended
                    return seen
            db.rollback()
        if time.monotonic() > end:
            raise StoreError("busy", f"monitor database is busy: {where}: a write is in progress, or was cut short. "
                             "Try again. If no process uses the store, call DecisionStore.take_over(directory) "
                             "where you will write, and open it there to repair it") from cause
        time.sleep(.02)


def written_since(seen: bytes, where: Path) -> bool:
    """Whether a write was committed, or is in progress, since such a read began: it may be half in the
    answer. One that was begun and undone in between is not seen; it can spoil an answer, not the file."""
    now = _state(where)
    return now != seen and (seen, now) != (_UNCLAIMED, _OURS)  # that writer waits for this read's lock


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inspect(path: Path, where: object = None) -> SnapshotCounts:
    with store_errors(where or path), connection(path.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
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


_BACKUP_NAME = re.compile(r"s1ops-monitor-v[12]-[0-9a-f]{64}\.sqlite3")


def verify_backup(snapshot: str | Path) -> BackupDetails:
    """Verify the original filename, digest, SQLite integrity and record counts."""
    require_posix("DecisionStore")
    path = Path(snapshot).absolute()
    check_file(path)
    # Before the file is opened: closing a store's own database, given by mistake, would drop every lock this
    # process holds on it. A store's database never has a backup's name, and `check_file` took no link.
    if not _BACKUP_NAME.fullmatch(path.name):
        raise ValueError("Backup filename or SHA-256 mismatch")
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


def _refuse_other_side(directory: Path) -> None:
    owner = writer_of(directory)
    if owner not in (None, this_side()):
        raise StoreError("other_writer", f"{directory / 'decisions.sqlite3'} is written from {owner}, and this process "
                         f"runs on {this_side()}. Back it up from {owner}: a copy made here could mix two revisions")


def backup(directory: str | Path, destination: str | Path) -> Path:
    """Snapshot a committed revision without initializing or migrating the source. On the side that
    writes the store: the other one's lock would not hold a write back while it copies."""
    require_posix("DecisionStore")
    source = Path(directory).absolute() / "decisions.sqlite3"
    check_file(source)
    _refuse_other_side(source.parent)
    let_openings_end()
    folder = Path(destination).absolute()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink():
        raise ValueError("Use a local backup directory without links")
    copy = f"the copy of {source} in {folder}"
    with _scratch(folder) as temp:
        # Pin the committed view. A separate reader also works under the migrator's
        # BEGIN IMMEDIATE lock, before it makes any schema changes.
        with store_errors(source), connection(source.as_uri() + "?mode=ro", uri=True, timeout=10) as reader:
            reader.execute("PRAGMA trusted_schema=OFF")
            reader.execute("BEGIN")
            reader.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            with store_errors(copy), connection(temp) as writer:
                with store_errors(f"{source}, or its copy in {folder}"):  # SQLite does not say which side failed
                    reader.backup(writer, pages=256)
        _refuse_other_side(source.parent)  # its first write may have come during the copy
        details = _inspect(temp, copy)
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
