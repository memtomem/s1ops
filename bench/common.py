"""What every part of the benchmark shares: the record files it measures on, and how one is read.

The records are not in the repository. `--data` (or `S1_BENCH_DATA`) names a JSON file that lists
them:

    {"sources": [{"name": "klue-ynat model-a", "path": "records/model-a.jsonl"}]}

A relative `path` is read from the folder that file is in. Each records file holds one group (one
question answered by one model) with two splits: one to fit on (`fit_split`, default `val`) and one
to score on (`score_split`, default `test`).
"""

from __future__ import annotations

import json
import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import s1ops as s1
from s1ops.contracts.records import Group, Record, RecordError


# Control characters, lone surrogates, line and paragraph separators. Not `str.isprintable`: it refuses a
# no-break space and an emoji's joiner, and a new emoji on an older Python.
NOT_IN_A_NAME = {"Cc", "Cs", "Zl", "Zp"}


class BenchInputError(ValueError):
    """The data file or one of its records files is not what the benchmark reads."""


@dataclass(frozen=True)
class Source:
    name: str
    path: Path
    fit_split: str = "val"
    score_split: str = "test"


@dataclass(frozen=True)
class Case:
    """One records file, read: the fold a part fits on, the fold it scores on, and the scored fold's
    rows as they were written, in the order of `score`'s rows. The two folds hold the same classes,
    each in the order of its own first row: align them by class, never by column."""

    name: str
    fit: Group
    score: Group
    rows: tuple[dict, ...]


def data_file(given: str | None) -> Path:
    # An empty `--data` is refused, not replaced by the variable: it is a shell variable that was not set.
    path = os.environ.get("S1_BENCH_DATA") if given is None else given
    if not path:
        raise BenchInputError("no data: pass --data FILE or set S1_BENCH_DATA (see bench/README.md)")
    return Path(path)


def load_sources(path: Path) -> list[Source]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise BenchInputError(f"{path}: {error}") from error
    listed = doc.get("sources") if isinstance(doc, dict) else None
    if not isinstance(listed, list) or not listed:
        raise BenchInputError(f'{path}: expected {{"sources": [{{"name": ..., "path": ...}}, ...]}}')
    sources = []
    for number, entry in enumerate(listed, start=1):
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not isinstance(entry.get("path"), str):
            raise BenchInputError(f"{path}: source {number} needs a name and a path")
        if any(unicodedata.category(c) in NOT_IN_A_NAME for c in entry["name"]):
            # The name heads a row of every table: a line break would make two rows of it, and a lone
            # surrogate cannot be printed, which would be found out after everything was measured.
            raise BenchInputError(f"{path}: source {number} has a name with a line break or another control character, or a lone surrogate: {entry['name']!a}")
        unknown = sorted(set(entry) - {"name", "path", "fit_split", "score_split"})
        if unknown:
            raise BenchInputError(f"{path}: source {number} has unknown keys {unknown}")
        sources.append(
            Source(
                name=entry["name"],
                path=path.parent / entry["path"],
                fit_split=entry.get("fit_split", "val"),
                score_split=entry.get("score_split", "test"),
            )
        )
    names = [s.name for s in sources]
    if len(set(names)) != len(names):
        raise BenchInputError(f"{path}: two sources share a name")
    return sources


def _one_group(records: list[Record], split: str, source: Source) -> Group:
    # As every command of the CLI selects: the group is the model that answered, whatever name was asked for.
    groups = s1.select(records, split=split, allow_model_mismatch=True).groups
    if len(groups) != 1:
        raise BenchInputError(f"{source.path}: split {split!r} holds {len(groups)} groups, expected exactly one")
    return groups[0]


def load_case(source: Source) -> Case:
    try:
        records = s1.read_records(source.path)
        fit = _one_group(records, source.fit_split, source)
        score = _one_group(records, source.score_split, source)
    except (OSError, RecordError) as error:
        # One message a worker process can hand back: a `RecordError` of s1ops 0.25.0 or
        # earlier, which `--source other` may measure, does not survive pickling.
        text = str(error)
        raise BenchInputError(text if str(source.path) in text else f"{source.path}: {text}") from None
    if fit.key != score.key or set(fit.classes) != set(score.classes):
        raise BenchInputError(f"{source.path}: the two splits hold different groups: {fit.key} with {len(fit.classes)} classes, {score.key} with {len(score.classes)}")
    if set(fit.items) & set(score.items):
        raise BenchInputError(f"{source.path}: an item is in both splits, so the fitted fold is not held out")
    if not hasattr(score, "lines"):
        raise BenchInputError(f"s1ops {s1.__version__} at {s1.__file__} does not say which rows it selected: the benchmark needs 0.25.0 or later")
    # By line, never by item: a row the selection left out (no answer, no label, another split) can
    # carry a selected item's identity.
    by_line = {r.line: r.raw for r in records}
    rows = tuple(dict(by_line[line]) for line in score.lines)
    # The rows a part relabels must be the rows the group's `y` was read from.
    if [row["label"] for row in rows] != [score.classes[y] for y in score.y]:
        raise BenchInputError(f"{source.path}: the scored rows and their group disagree on a label")
    return Case(source.name, fit, score, rows)
