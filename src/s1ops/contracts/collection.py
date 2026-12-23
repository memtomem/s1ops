"""Local, retryable batch collection for a single SDK-owned JSONL file."""
from __future__ import annotations

import json
import os
import stat
import tempfile
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._validation import require_posix
from .records import ANSWER_KEYS, Record, RecordBuildError, RecordError, build_record, parse_record


@dataclass(frozen=True)
class SyncResult:
    """Counts per input row. labels_filled counts updates to previously unlabeled decisions."""

    inserted: int
    labels_filled: int
    unchanged: int
    total: int


def _check(record: Record) -> Record:
    """Only accept build_record output. Never copy arbitrary application fields into the file."""
    row = record.raw
    keys = ANSWER_KEYS[record.primitive]
    args = {k: v for k, v in row.items() if k not in keys and k != "schema"}
    if "state" in args or "answer" in args:
        raise ValueError("Expected a row from build_record")
    if record.model_served is not None:
        args["answer"] = {k: row[k] for k in keys}
    try:
        rebuilt = build_record(**args)
    except TypeError:
        raise ValueError("Unexpected field. Use rows from build_record only") from None
    if rebuilt != row:
        raise ValueError("Expected a row from build_record")
    try:
        json.dumps(row)  # equal is not enough: a NumPy integer equals the plain one build_record wrote
    except TypeError:
        raise ValueError("Expected a row from build_record") from None
    return record


def _check_batch_row(row: dict[str, Any], number: int) -> Record:
    record = parse_record(deepcopy(row), number)
    try:
        return _check(record)
    except RecordBuildError as e:
        raise RecordError(number, e.reason) from None
    except RecordError:
        raise
    except ValueError as e:
        raise ValueError(f"{e} (batch row {number})") from None


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def _existing(path: Path) -> list[Record]:
    # Replacement must never silently normalize duplicate keys (including probability labels).
    records = []
    with path.open(encoding="utf-8", errors="surrogateescape") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique_fields)
                records.append(_check(parse_record(row, number)))
            except (TypeError, ValueError, RecursionError):
                raise RecordError(number, "Expected an unambiguous build_record row", path) from None
    return records


def _fills_label(old: dict, row: dict, line: int = 1) -> bool:
    # Choice order breaks ties even though dict equality ignores it.
    label = row.get("label")
    if (dict(old, label=None) != dict(row, label=None)
            or list(old.get("probabilities", {})) != list(row.get("probabilities", {}))
            or (label is not None and old.get("label") not in (None, label))):
        raise ValueError(f"Conflicting decision at batch row {line}")
    return old.get("label") is None and label is not None


def _merge(existing: list[Record], batch: list[Record]) -> tuple[list[dict], SyncResult]:
    rows: dict[tuple, dict] = {}
    classes: dict[tuple, set] = {}
    inserted = labeled = unchanged = 0
    for index, rec in enumerate(existing + batch):
        # Avoid conflating a failed request with a model literally named "None".
        key = (rec.item, rec.question_id, rec.primitive, rec.model_served,
               rec.model_requested if rec.model_served is None else None)
        if rec.model_served is not None:
            options = set(rec.classes)
            if classes.setdefault(rec.key, options) != options:
                raise ValueError("Inconsistent answer classes in one group")
        old = rows.get(key)
        if old is None:
            rows[key] = rec.raw
            inserted += int(index >= len(existing))
            continue
        if index < len(existing):
            raise ValueError(f"Duplicate decision in existing file at line {rec.line}")
        if _fills_label(old, rec.raw, index - len(existing) + 1):
            rows[key] = rec.raw
            labeled += 1
        else:
            unchanged += 1
    return list(rows.values()), SyncResult(inserted, labeled, unchanged, len(rows))


def sync_records(path: str | Path, rows: Iterable[dict[str, Any]]) -> SyncResult:
    """Merge a batch of build_record rows into a dedicated local file on macOS or Linux.

    Reuse stable item IDs for retries. Replaying a decision with its first known label
    fills the missing label. Conflicting updates abort the batch. Each call reads the
    full file. Use a trusted local directory and this writer exclusively.
    """
    require_posix("sync_records")
    import fcntl

    target = Path(path).absolute()
    # Snapshot reused/mutable input dictionaries before acquiring the lock or changing any files.
    batch = [_check_batch_row(row, i) for i, row in enumerate(rows, 1)]
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        # Lock the directory, since the destination inode changes on each atomic replacement.
        fcntl.flock(directory, fcntl.LOCK_EX)
        try:
            info = target.lstat()
        except FileNotFoundError:
            existing = []
        else:
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Expected a regular file without links")
            existing = _existing(target)
        merged, result = _merge(existing, batch)
        if result.inserted or result.labels_filled:
            fd, name = tempfile.mkstemp(dir=target.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    for row in merged:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(name, target)
            finally:
                Path(name).unlink(missing_ok=True)
        return result
    finally:
        os.close(directory)
