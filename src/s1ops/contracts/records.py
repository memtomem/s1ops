"""Read, validate and group `jev-record/1` and `s1-record/1` decision records.

Every record is checked before anything is computed: a calibration or threshold number built on a
stringly-typed label, a NaN probability, or a distribution that sums to 0.7 is worse than no number.
The first invalid line stops the run with its 1-based line number.

Records are grouped strictly by `(question_id, model_served, primitive)`. Nothing is ever pooled
across groups: a different wording, option order or served model is a different probability
distribution.
"""

import hashlib
import io
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from s1ops.contracts._validation import UNDECODABLE, PicklableError, TypedDict

SCHEMAS = ("jev-record/1", "s1-record/1")
DEFAULT_SCHEMA = "jev-record/1"
PRIMITIVES = ("noul", "choice", "score")
REQUIRED = ("schema", "item_id", "question_id", "primitive", "model_requested", "model_served")
ANSWER_KEYS = {
    "noul": ("p",),
    "choice": ("choice", "probabilities", "confidence"),
    "score": ("score", "probabilities", "confidence"),
}
DEFAULT_SUM_TOL = 0.02
MAX_SCORE_LEVEL = 2**53
"""Every level up to it is an exact float, so two levels never round to one and no sum over levels
overflows."""
_MAX_LEVEL_DIGITS = 20
# `model_served` is server text that reaches records, ledgers and exports, so it must look like a model name.
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}")
_SURROGATE = re.compile(f"[{chr(0xD800)}-{chr(0xDFFF)}]")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class RecordError(PicklableError, ValueError):
    """An input line is not a valid decision record. Carries the 1-based line number and, when the
    record was read from a file (`read_records`, or `Record.path` after reading), the file's path,
    which then starts the message."""

    def __init__(self, line: int, message: str, path: str | Path | None = None) -> None:
        where = f"line {line}" if path is None else f"{path}: line {line}"
        super().__init__(f"{where}: {message}")
        self.line = line
        self.reason = message
        self.path = path


GroupKey = tuple[str, str, str]
"""`(question_id, model_served, primitive)`."""

ItemKey = tuple[str | None, str]
"""`(dataset, item_id)`: an item's identity. `item_id` is unique only within `dataset`."""


@dataclass(frozen=True)
class Record:
    line: int
    item_id: str
    question_id: str
    primitive: str
    model_requested: str
    model_served: str | None
    split: str | None
    dataset: str | None
    label: bool | str | int | None
    classes: tuple
    """Answer classes in canonical order: `(False, True)` for Noul, option labels in the record's
    order for Choice, integer levels ascending for Score."""
    probs: tuple[float, ...]
    """Probabilities aligned with `classes`, renormalized to sum to 1."""
    raw: dict = field(repr=False, compare=False)
    path: str | Path | None = field(default=None, kw_only=True, repr=False, compare=False)
    """The file `read_records` read this record from, as it was passed; `None` from `parse_record`.
    Errors found after reading (`select`, a re-parse) name it."""

    @property
    def key(self) -> GroupKey:
        return (self.question_id, str(self.model_served), self.primitive)

    @property
    def item(self) -> ItemKey:
        return (self.dataset, self.item_id)

    @property
    def model_mismatch(self) -> bool:
        return self.model_served != self.model_requested


def _reject_constant(name: str) -> float:
    raise ValueError(f"non-finite number {name} is not valid JSON")


class _OutOfRange(Exception):
    pass


def _finite_float(text: str) -> float:
    value = float(text)
    if math.isinf(value):  # a JSON number literal never parses to NaN
        raise _OutOfRange(text)
    return value


def _number(value: object, what: str, line: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RecordError(line, f"{what} must be a number, got {value!r}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        # A JSON integer beyond the float range, such as 1 followed by 400 zeros.
        finite = False
    if not finite:
        raise RecordError(line, f"{what} must be finite, got {value!r:.40}")
    return float(value)


def _probability(value: object, what: str, line: int) -> float:
    x = _number(value, what, line)
    if not 0.0 <= x <= 1.0:
        raise RecordError(line, f"{what} must be in [0, 1], got {x!r}")
    return x


def label_problem(primitive: str, label: object, options: Collection[Any]) -> str | None:
    """Why `label` cannot label a `primitive` record answering over `options`, or `None`.

    `options` holds a choice's option names or a score's integer levels; a noul has none. The one label
    rule: the parser applies it to a record, `check_labels` to a states row before anything is sent.
    """
    if label is None:
        return None
    shown = short_repr(label)
    if primitive == "noul":
        return None if isinstance(label, bool) else f"noul label must be a JSON boolean, got {shown}"
    if primitive == "choice":
        if not isinstance(label, str):
            return f"choice label must be a string, got {shown}"
        return None if label in options else f"choice label {shown} is not one of the options {list(options)}"
    if isinstance(label, bool) or not isinstance(label, int):
        return f"score label must be an integer level, got {shown}"
    return None if label in options else f"score label {shown} is not one of the levels {sorted(options)}"


def _check_label(primitive: str, label: object, options: Collection[Any], line: int) -> None:
    problem = label_problem(primitive, label, options)
    if problem is not None:
        raise RecordError(line, problem)


def surrogate_problem(what: str, text: str) -> str | None:
    """Why `text` cannot be kept, when it holds a lone surrogate (U+D800..U+DFFF), else `None`.

    A surrogate is half of a UTF-16 pair, not a character. JSON can escape one on its own and Python
    keeps it, but no UTF-8 file can hold it, so a writer given the string fails part-way through its
    output. The message names the code point rather than showing it, so it can be written anywhere.
    """
    if text.isascii():
        return None
    found = _SURROGATE.search(text)
    if found is None:
        return None
    return f"{what} holds a lone surrogate (U+{ord(found.group()):04X}), which is not a character"


def _row_surrogate_problem(row: object) -> str | None:
    """`surrogate_problem` for the first string found among a decoded row's keys and values, at any
    depth. A loop over a stack: a row nested as deep as the decoder allows must not overflow here."""
    stack = [row]
    while stack:
        value = stack.pop()
        if isinstance(value, str):
            problem = surrogate_problem("a string", value)
            if problem is not None:
                return problem
        elif isinstance(value, dict):
            stack.extend(value)
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
    return None


StateValue = str | dict[str, Any] | list[Any]

STATE_MAX_VALUES = 2**24
"""The most JSON values a structured `state` may expand to, counted per occurrence (a list or
object reached through several references counts each time). Every check and hash of a structured
state walks the expanded tree, so without a bound a small object whose lists share references could
take hours to hash (#219). 2**24 lets through every state the System One backend's 32 MiB limit
does: compact JSON spends at least 2n - 1 bytes on n values."""


def inspect_json_state(
    state: dict[str, Any] | list[Any],
    *,
    max_depth: int | None = None,
    max_values: int | None = None,
) -> tuple[int, int]:
    """Validate a JSON object or array `state` iteratively and return `(max_depth, value_count)`.

    Allows only pure JSON types (`None`, `bool`, `int`, finite `float`, `str`, `list`, and `dict`
    with `str` keys; `tuple` is intentionally refused as non-JSON) with no lone surrogates and no
    circular references. Shared non-circular references (DAGs) are accepted and counted per
    occurrence in the serialized tree, which may hold at most `max_values` values, never more than
    `STATE_MAX_VALUES` (also the bound when `max_values` is `None`). Container depth starts at 1 for
    the root object or array.
    Messages name `'state'`, types, limits, or surrogate code points, never state content.
    """
    if not isinstance(state, (dict, list)):
        raise ValueError(f"'state' must be a JSON object or array, got {type(state).__name__}")
    # Explicit DFS enter/exit stack avoids Python's recursion limit while rejecting true cycles
    # immediately and permitting shared non-circular DAG references.
    limit = STATE_MAX_VALUES if max_values is None else min(max_values, STATE_MAX_VALUES)
    active: set[int] = set()
    stack: list[tuple[Any, int, bool]] = [(state, 0, False)]
    deepest = 0
    values = 0
    while stack:
        node, depth, exiting = stack.pop()
        if exiting:
            active.remove(id(node))
            continue
        values += 1
        if values > limit:
            raise ValueError(f"'state' exceeds the limit of {limit} JSON values")
        if node is None or isinstance(node, bool):
            continue
        if isinstance(node, int):
            continue
        if isinstance(node, float):
            if not math.isfinite(node):
                raise ValueError("'state' contains a non-finite number")
            continue
        if isinstance(node, str):
            problem = surrogate_problem("'state'", node)
            if problem is not None:
                raise ValueError(problem)
            continue
        if isinstance(node, (dict, list)):
            container_depth = depth + 1
            if container_depth > deepest:
                deepest = container_depth
            if max_depth is not None and container_depth > max_depth:
                raise ValueError(f"'state' exceeds the nesting limit of {max_depth} container levels")
            nid = id(node)
            if nid in active:
                raise ValueError("'state' contains a circular reference")
            active.add(nid)
            stack.append((node, container_depth, True))
            if isinstance(node, dict):
                for key, val in node.items():
                    if not isinstance(key, str):
                        raise ValueError(f"'state' object keys must be strings, got {type(key).__name__}")
                    problem = surrogate_problem("'state'", key)
                    if problem is not None:
                        raise ValueError(problem)
                    stack.append((val, container_depth, False))
            else:
                for item in node:
                    stack.append((item, container_depth, False))
            continue
        raise ValueError(f"'state' contains a non-JSON value of type {type(node).__name__}")
    return deepest, values


def canonical_state(
    state: object,
    *,
    max_depth: int | None = None,
    max_values: int | None = None,
) -> str:
    """Canonical text form of a `state` value (a string, JSON object, or JSON array).

    - String states are validated for lone surrogates and returned unchanged.
    - JSON objects (`dict`) and arrays (`list`) are validated with `inspect_json_state` and
      serialized with `json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
      allow_nan=False)` (Unicode code-point key order, no whitespace, UTF-8 text, Python
      `float.__repr__` number formatting).

    Never quotes or interpolates `state` content in any error message (`safe-v1`).
    """
    if isinstance(state, str):
        problem = surrogate_problem("'state'", state)
        if problem is not None:
            raise ValueError(problem)
        return state
    if isinstance(state, (dict, list)):
        inspect_json_state(state, max_depth=max_depth, max_values=max_values)
        try:
            return json.dumps(
                state,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except RecursionError:
            raise ValueError("'state' is nested too deeply") from None
        except ValueError:
            raise ValueError("'state' cannot be serialized as JSON") from None
    raise ValueError(f"'state' must be a string, JSON object, or array, got {type(state).__name__}")


def state_sha256(state: StateValue) -> str:
    """Canonical SHA-256 hex digest of a state value.

    - String state: SHA-256 of `state.encode("utf-8")` (unchanged from earlier versions).
    - JSON object (`dict`) or array (`list`): SHA-256 of `canonical_state(state).encode("utf-8")`,
      i.e., `json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
      allow_nan=False).encode("utf-8")`. Follows Python's `json.dumps` rules (matching
      `question_id` and `trainrun_id`, not RFC 8785 JCS): reproducing outside Python requires
      preserving JSON int/float distinction, Unicode code-point key sort, and Python
      `float.__repr__`.

    Untagged (no type prefix): a string whose text equals the canonical JSON of an object or array
    produces the same digest as that object or array (e.g., `'{"a":1}'` and `{"a": 1}`).
    """
    return hashlib.sha256(canonical_state(state).encode("utf-8")).hexdigest()


def _state_sha256_problem(value: object) -> str | None:
    """Why `value` is not a record's `state_sha256`, else `None`: the field is absent or null, or holds
    the 64 lowercase hex characters `hashlib.sha256(...).hexdigest()` gives.

    Both exporters copy the field out and `s1 apply` copies it through, so it is the one place a
    records file could put item text that reaches an export. The message therefore describes the
    value by its type and length and never shows it.
    """
    if value is None or (isinstance(value, str) and _SHA256_HEX.fullmatch(value)):
        return None
    if not isinstance(value, str):
        got = f"a value of type {type(value).__name__}"
    elif len(value) == 64:
        got = "64 characters that are not all in 0-9 and a-f"
    else:
        got = f"a string of {len(value)} characters"
    return f"state_sha256 must be the 64 lowercase hex characters of a SHA-256 digest, got {got}"


def _string(value: object, what: str, line: int) -> str:
    if not isinstance(value, str) or not value:
        raise RecordError(line, f"{what} must be a non-empty string, got {value!r}")
    problem = surrogate_problem(what, value)
    if problem is not None:
        raise RecordError(line, problem)
    return value


def score_level(key: object) -> int:
    """The level a score key names: a non-negative int (never a bool) or a string of 1 to 20 ASCII
    digits (`"01"` is level 1), at most `MAX_SCORE_LEVEL`.

    The length is checked before `int()`, which raises its own error past
    `sys.get_int_max_str_digits()`.
    """
    if isinstance(key, str) and key.isascii() and key.isdigit():
        if len(key) > _MAX_LEVEL_DIGITS:
            raise ValueError(f"score level {short_repr(key)} is too large: keys have at most {_MAX_LEVEL_DIGITS} digits")
        level = int(key)
    elif isinstance(key, int) and not isinstance(key, bool) and key >= 0:
        level = key
    else:
        raise ValueError(f"score levels must be non-negative integers or their decimal strings, got {short_repr(key)}")
    if level > MAX_SCORE_LEVEL:
        raise ValueError(f"score level {short_repr(key)} is too large: the largest is 2**53")
    return level


def short_repr(value: object) -> str:
    """`repr` cut to about 40 characters for an error message. A large int is described by its size:
    `repr` would convert all of it to decimal first, which is slow when the digit limit is off."""
    if isinstance(value, str):
        return repr(value[:40]) + (f"... ({len(value)} characters)" if len(value) > 40 else "")
    if isinstance(value, int) and value.bit_length() > 64:
        return f"<int of {value.bit_length()} bits>"
    try:
        return f"{value!r:.40}"
    except ValueError:  # an int past sys.get_int_max_str_digits()
        return f"<{type(value).__name__} too large to print>"


def score_levels(keys: Iterable[object]) -> dict[int, object]:
    """Map each key's level to the key, refusing two keys that name one level (`"0"` and `"00"`)."""
    named: dict[int, object] = {}
    for key in keys:
        level = score_level(key)
        if level in named:
            raise ValueError(f"score keys {short_repr(named[level])} and {short_repr(key)} both name level {level}")
        named[level] = key
    return named


def probability_total(values: Iterable[float]) -> float:
    """The sum a distribution is checked against and divided by.

    `math.fsum` is correctly rounded, so the total does not depend on key order. Plain `sum` is
    naive on Python 3.11, where the order a backend or `s1 apply` (`sort_keys=True`) wrote the keys
    would change the last bit, and with it which side of a tuned threshold an answer lands on.
    """
    return math.fsum(values)


def without_state(row: Mapping[str, object]) -> dict:
    """A copy of a record row without its top-level `state`, the item text `safe-v1` never writes
    (`state_sha256` and every other field are kept). For commands that copy input rows out."""
    return {k: v for k, v in row.items() if k != "state"}


def has_calib(row: Mapping[str, object], primitive: str) -> bool:
    """Whether a record row carries the calibrated distribution `parse_record(use_calib=True)`
    reads for its primitive: `calib.p` for noul, `calib.probabilities` for choice and score."""
    calib = row.get("calib")
    return isinstance(calib, dict) and ("p" if primitive == "noul" else "probabilities") in calib


def _distribution(value: object, line: int, sum_tol: float) -> dict[str, float]:
    if not isinstance(value, dict) or not value:
        raise RecordError(line, f"probabilities must be a non-empty object, got {value!r}")
    probs = {k: _probability(v, f"probabilities[{k!r}]", line) for k, v in value.items()}
    total = probability_total(probs.values())
    if abs(total - 1.0) > sum_tol:
        raise RecordError(line, f"probabilities sum to {total:.6g}, not 1 within {sum_tol}")
    return probs


def parse_record(
    row: object,
    line: int = 1,
    *,
    sum_tol: float = DEFAULT_SUM_TOL,
    require_answer: bool = True,
    use_calib: bool = False,
) -> Record:
    """Validate one decoded record dict.

    When `use_calib=True` and the record carries a `calib` object from `s1 apply`, the calibrated
    probabilities (`calib.p` or `calib.probabilities`) are used as `probs`.
    """
    return _parse_record(row, line, sum_tol=sum_tol, require_answer=require_answer, use_calib=use_calib, path=None)


def as_records(records: Iterable[Record | dict[str, Any]]) -> Iterator[Record]:
    """`records` as `Record`s, one at a time: a `Record` as it is, and a row such as `build_record`
    returns parsed as `parse_record` parses it, its position (from 1) as its line.

    The SDK functions that take records call this, so rows need no file on the way. As from a file, a row that is
    no record is a `RecordError`; its `calib` is read where a function asks for it, not here.
    """
    for line, record in enumerate(records, start=1):
        yield record if isinstance(record, Record) else parse_record(record, line)


def reparse(record: Record, *, use_calib: bool = False) -> Record:
    """Parse `record.raw` again, as `parse_record(record.raw, record.line, use_calib=...)` does, keeping
    `record.path` on the result and in any `RecordError`, so an error found after reading still
    names the file. Drift, routing and the exporters call it to read the distribution they need."""
    try:
        return _parse_record(
            record.raw, record.line, sum_tol=DEFAULT_SUM_TOL, require_answer=True, use_calib=use_calib, path=record.path
        )
    except RecordError as e:
        raise RecordError(e.line, e.reason, record.path) from None


def _parse_record(
    row: object, line: int, *, sum_tol: float, require_answer: bool, use_calib: bool, path: str | Path | None
) -> Record:
    if not isinstance(row, dict):
        raise RecordError(line, f"expected a JSON object, got {type(row).__name__}")
    missing = [k for k in REQUIRED if k not in row]
    if missing:
        raise RecordError(line, f"missing required keys {missing}")
    if row["schema"] not in SCHEMAS:
        raise RecordError(line, f"schema must be one of {SCHEMAS}, got {row['schema']!r}")
    primitive = row["primitive"]
    if primitive not in PRIMITIVES:
        raise RecordError(line, f"primitive must be one of {PRIMITIVES}, got {primitive!r}")
    item_id = _string(row["item_id"], "item_id", line)
    question_id = _string(row["question_id"], "question_id", line)
    model_requested = _string(row["model_requested"], "model_requested", line)
    served = row["model_served"]
    if served is not None:
        served = _string(served, "model_served", line)
    split = row.get("split")
    if split is not None:
        split = _string(split, "split", line)
    dataset = row.get("dataset")
    if dataset is not None:
        dataset = _string(dataset, "dataset", line)
    # Before the no-answer return: a failed call's record is exported and copied like any other.
    problem = _state_sha256_problem(row.get("state_sha256"))
    if problem is not None:
        raise RecordError(line, problem)

    common = {
        "line": line,
        "item_id": item_id,
        "question_id": question_id,
        "primitive": primitive,
        "model_requested": model_requested,
        "model_served": served,
        "split": split,
        "dataset": dataset,
        "raw": row,
        "path": path,
    }
    if served is None or not require_answer:
        return Record(label=None, classes=(), probs=(), **common)

    missing = [k for k in ANSWER_KEYS[primitive] if k not in row]
    if missing:
        raise RecordError(line, f"{primitive} record is missing answer keys {missing}")
    label = row.get("label")
    calib = row.get("calib") if use_calib and isinstance(row.get("calib"), dict) else None

    if primitive == "noul":
        p_raw = _probability(row["p"], "p", line)
        p = _probability(calib["p"], "calib.p", line) if calib and "p" in calib else p_raw
        _check_label(primitive, label, (), line)
        return Record(label=label, classes=(False, True), probs=(1.0 - p, p), **common)

    _probability(row["confidence"], "confidence", line)
    dist_raw = _distribution(row["probabilities"], line, sum_tol)
    dist = _distribution(calib["probabilities"], line, sum_tol) if calib and "probabilities" in calib else dist_raw
    if set(dist) != set(dist_raw):
        raise RecordError(line, f"calib.probabilities keys {sorted(dist)} differ from probabilities keys {sorted(dist_raw)}")
    total = probability_total(dist.values())
    if primitive == "choice":
        choice = _string(row["choice"], "choice", line)
        if choice not in dist_raw:
            raise RecordError(line, f"choice {choice!r} is not one of the probability keys {sorted(dist_raw)}")
        _check_label(primitive, label, dist_raw, line)
        classes: tuple = tuple(dist_raw)
        probs = tuple(dist[c] / total for c in classes)
    else:
        not_str = next((k for k in dist if not isinstance(k, str)), None)
        if not_str is not None:
            raise RecordError(line, f"score level keys must be strings of digits, got {short_repr(not_str)}")
        try:
            levels = {level: dist[k] for level, k in score_levels(dist).items()}
        except ValueError as e:
            raise RecordError(line, str(e)) from None
        _number(row["score"], "score", line)
        _check_label(primitive, label, levels, line)
        classes = tuple(sorted(levels))
        probs = tuple(levels[c] / total for c in classes)
    return Record(label=label, classes=classes, probs=probs, **common)


def read_records(
    path: str | Path,
    *,
    sum_tol: float = DEFAULT_SUM_TOL,
    require_answer: bool = True,
    use_calib: bool = False,
) -> list[Record]:
    # Text mode keeps universal newlines; surrogateescape lets a line that is not UTF-8 be refused
    # with its own number instead of failing a read-ahead block with a byte offset.
    with open(path, encoding="utf-8", errors="surrogateescape") as f:
        return _read_lines(f, path, sum_tol=sum_tol, require_answer=require_answer, use_calib=use_calib)


def read_records_hashed(path: str | Path, *, use_calib: bool = False) -> tuple[list[Record], str]:
    """`read_records`, plus the SHA-256 of the bytes it parsed, from one read: a FIFO has only one."""
    data = Path(path).read_bytes()
    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors="surrogateescape") as f:
        return _read_lines(f, path, use_calib=use_calib), hashlib.sha256(data).hexdigest()


def _read_lines(lines: Iterable[str], path: str | Path, **options: Any) -> list[Record]:
    return [read_row(text, n, path, **options) for n, text in enumerate(lines, start=1) if text.strip()]


def read_row(
    text: str,
    line: int,
    path: str | Path | None,
    *,
    sum_tol: float = DEFAULT_SUM_TOL,
    require_answer: bool = True,
    use_calib: bool = False,
) -> Record:
    """One line of a records file, read as `read_records` reads it: a `RecordError` names `path`."""
    try:
        return _read_line(text, line, sum_tol, require_answer, use_calib, path)
    except RecordError as e:
        raise RecordError(e.line, e.reason, path) from None


def _read_line(
    text: str, n: int, sum_tol: float, require_answer: bool, use_calib: bool, path: str | Path | None
) -> Record:
    if not text.isascii() and _SURROGATE.search(text):
        # Read with errors="surrogateescape", a file's text holds one exactly where its bytes were not
        # UTF-8, in U+DC80..U+DCFF. Any other is a string a caller passed to `read_row`.
        if UNDECODABLE.search(text):
            raise RecordError(n, "not valid UTF-8")
        raise RecordError(n, surrogate_problem("the line", text))
    try:
        row = json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float)
    except _OutOfRange as e:
        # Not "not valid JSON": the grammar allows it, but a writer would turn it into `Infinity`.
        raise RecordError(n, f"number {short_repr(e.args[0])} is beyond the float range") from None
    except ValueError as e:
        raise RecordError(n, f"not valid JSON: {e}") from None
    except RecursionError:
        raise RecordError(n, "not valid JSON: nested too deeply") from None
    # An escaped lone surrogate is valid JSON, so it is refused here, anywhere in the row, as `NaN` is:
    # no writer then copies one from a field the parser does not read. An escaped pair decodes to one
    # character, so only a line holding such an escape is walked.
    if "\\ud" in text or "\\uD" in text:
        problem = _row_surrogate_problem(row)
        if problem is not None:
            raise RecordError(n, problem)
    return _parse_record(row, n, sum_tol=sum_tol, require_answer=require_answer, use_calib=use_calib, path=path)


def _read_back(row: Mapping[str, Any]) -> Record:
    """`row` as `read_records` reads it once a writer dumps it (`json.dumps(row, sort_keys=True)`)."""
    return read_row(json.dumps(row, sort_keys=True), 1, None)


def reads_back(row: Mapping[str, Any]) -> bool:
    """Whether `read_records` would take `row` as a writer dumps it (`json.dumps(row, sort_keys=True)`).
    Over the dumped text, since the parser does not look at `latency_ms` or other fields it does not
    read, and `NaN` shows only there. `s1 probe` and `build_record` check every row they make with it."""
    try:
        _read_back(row)
    except (TypeError, ValueError, RecursionError):
        return False
    return True


ERROR_CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")
"""A failed call's `error_code` as `build_record` takes it: a code, never a server's text."""

_ABSENT: Any = object()


class RecordBuildError(RecordError):
    """`build_record`'s refusal: a `RecordError` (so a `ValueError`) without a line, since no file was read."""

    def __init__(self, reason: str) -> None:
        ValueError.__init__(self, f"cannot build a record: {reason}")
        self.line = None
        self.reason = reason
        self.path = None


def _kind(value: object) -> str:
    """A refused value described without showing it: a caller's field may hold state text."""
    if value is None or isinstance(value, bool):
        return repr(value)
    if isinstance(value, (str, bytes, list, tuple, dict)):
        return f"{type(value).__name__} of length {len(value)}"
    return type(value).__name__


def _plain(value: Any) -> Any:
    """A NumPy boolean, integer or float, which a model's output holds, as the Python value it stands
    for; anything else as it is, an array and a NumPy time included (a time in nanoseconds is an `int`
    to `item`). By type, never by an `item` method: a caller's object may have one."""
    if not isinstance(value, np.generic) or value.dtype.kind not in "biuf":
        return value
    return float(value) if value.dtype.kind == "f" else value.item()  # a longdouble's `item` is itself


def _plain_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


_state_digest = state_sha256  # `build_record` takes a keyword of the same name


def _label_type_problem(primitive: str, label: object) -> str | None:
    """`label_problem` without the options, for a failed call's row, whose question is not known here."""
    if primitive == "noul":
        return label_problem(primitive, label, ())
    if primitive == "choice":
        ok = isinstance(label, str)
    else:
        ok = isinstance(label, int) and not isinstance(label, bool)
    return None if ok else label_problem(primitive, label, ())


def build_record(
    *,
    item_id: str,
    question_id: str,
    primitive: str,
    model_requested: str,
    model_served: str | None,
    answer: Mapping[str, Any] | None = None,
    error_code: str | None = None,
    dataset: str | None = "default",
    split: str | None = None,
    label: Any = _ABSENT,
    latency_ms: float | None = None,
    trace_id: str | None = None,
    state: StateValue | None = None,
    state_sha256: str | None = None,
) -> dict[str, Any]:
    """One `s1-record/1` row, for records made outside `s1 probe`: decisions logged in production, or
    answers another tool collected. Write it as one line, `json.dumps(row, sort_keys=True)`.

    An answered call gives `model_served` (a model name, `MODEL_NAME`) and `answer`, of which only the
    primitive's keys are kept (`ANSWER_KEYS`: noul `p`; choice `choice`, `probabilities`,
    `confidence`; score `score`, `probabilities`, `confidence`), so an `answer` cannot set `state`, a
    label or an identity field. A failed call gives `model_served=None` and `error_code` (a code such as
    `timeout`, never a server's text) and no answer. `state` is hashed (`state_sha256`, the rule
    `s1 probe` uses) and never written; give it or `state_sha256`, not both. `label` is written when
    given, `None` included; on a failed call only its type is checked, since the options are the
    question's. A NumPy boolean, integer or float in `answer`, `label` or `latency_ms` is written as its Python value. `latency_ms` is a finite number >= 0, which the reader does not check but both
    exporters copy.

    The row is checked as every reader checks it (`parse_record` on the row and `read_row` on its
    dumped line) before it is returned; anything they would refuse is a `RecordBuildError` here (a
    `RecordError`, so a `ValueError`). A refusal never shows `state`, which is only hashed, nor an
    `error_code` or a malformed field's contents (it names the field and the value's type). Once every
    field has its shape, the reason is the reader's own sentence, as `read_records` prints it for a
    file, and may quote what the caller passed in a scalar field: a choice, a label, a probability key. `MODEL_NAME` is stricter than the reader, which takes any non-empty
    string: a shipped backend holds a server's model name to it, and so does this.
    """
    def refuse(reason: str) -> RecordBuildError:
        return RecordBuildError(reason)

    # Shapes first, each refusal naming a field and a type, never a value: a caller's malformed field may
    # hold anything, state included, and checked here nothing nested reaches the walk below.
    if not isinstance(primitive, str) or primitive not in PRIMITIVES:
        raise refuse(f"primitive must be one of {PRIMITIVES}, got {_kind(primitive)}")
    for name, value, optional in (
        ("item_id", item_id, False),
        ("question_id", question_id, False),
        ("model_requested", model_requested, False),
        ("dataset", dataset, True),
        ("split", split, True),
        ("state_sha256", state_sha256, True),
    ):
        if not (isinstance(value, str) or (optional and value is None)):
            raise refuse(f"{name} must be a string{' or None' if optional else ''}, got {_kind(value)}")
    if state is not None and state_sha256 is not None:
        raise refuse("give state or state_sha256, not both")
    if model_served is None:
        if answer is not None:
            raise refuse("a failed call (model_served None) has no answer")
        if not isinstance(error_code, str) or not ERROR_CODE.fullmatch(error_code):
            # A server's text may echo the request, state included: the value is not shown.
            raise refuse(f"a failed call (model_served None) needs an error_code such as 'timeout' ({ERROR_CODE.pattern}), got {_kind(error_code)}")
        if latency_ms is not None:
            raise refuse("a failed call (model_served None) has no latency_ms")
    else:
        if not isinstance(model_served, str) or not MODEL_NAME.fullmatch(model_served):
            raise refuse(f"model_served must be a model name ({MODEL_NAME.pattern}), got {_kind(model_served)}")
        if error_code is not None:
            raise refuse("an answered call has no error_code")
        if not isinstance(answer, Mapping):
            raise refuse(f"an answered call needs an answer mapping, got {_kind(answer)}")
    label, latency_ms = _plain(label), _plain(latency_ms)
    if label is not _ABSENT and label is not None and not (
        isinstance(label, (bool, str)) or (isinstance(label, int) and not isinstance(label, bool))
    ):
        raise refuse(f"label must be a boolean, a string or an integer, got {_kind(label)}")
    if model_served is None and label is not _ABSENT and label is not None:
        problem = _label_type_problem(primitive, label)
        if problem is not None:
            raise refuse(problem)
    if latency_ms is not None:
        number = isinstance(latency_ms, (int, float)) and not isinstance(latency_ms, bool)
        try:
            ok = number and math.isfinite(float(latency_ms)) and latency_ms >= 0
        except OverflowError:
            ok = False
        if not ok:
            raise refuse(f"latency_ms must be a finite number >= 0, got {_kind(latency_ms)}")

    fields: list[tuple[str, Any]] = []
    if model_served is not None:
        # In the answer's own order, as `run_batch` keeps it, under this module's key strings: nothing of the
        # caller's mapping becomes a field name.
        own = {key: key for key in ANSWER_KEYS[primitive]}
        for given, value in answer.items():
            key = own.get(given) if isinstance(given, str) else None
            if key is None:
                continue
            value = _plain(value)
            if key == "probabilities":
                if not isinstance(value, Mapping):
                    raise refuse(f"probabilities must be a mapping, got {_kind(value)}")
                # One read of each key and value, copied as it is checked: a mapping read twice could
                # answer otherwise the second time.
                copied: dict[str, Any] = {}
                for k, v in value.items():
                    v = _plain(v)
                    if not isinstance(k, str) or not _plain_number(v):
                        raise refuse("probabilities must map strings to numbers")
                    copied[str(k)] = v
                value = copied
            elif key == "choice":
                if not isinstance(value, str):
                    raise refuse(f"choice must be a string, got {_kind(value)}")
            elif not _plain_number(value):
                raise refuse(f"{key} must be a number, got {_kind(value)}")
            fields.append((key, value))

    row: dict[str, Any] = {"schema": "s1-record/1", "dataset": dataset, "item_id": item_id}
    if trace_id is not None:
        if not isinstance(trace_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", trace_id):
            raise refuse("trace_id must be an opaque identifier of 1 to 128 ASCII characters")
        row["trace_id"] = trace_id
    try:
        if state is not None:
            row["state_sha256"] = _state_digest(state)
        elif state_sha256 is not None:
            row["state_sha256"] = state_sha256
    except ValueError as e:
        raise refuse(str(e)) from None
    row.update(question_id=question_id, primitive=primitive, model_requested=model_requested)
    if split is not None:
        row["split"] = split
    row["model_served"] = model_served
    if model_served is None:
        row["error_code"] = error_code
    else:
        if latency_ms is not None:
            row["latency_ms"] = latency_ms
        row.update(fields)
    if label is not _ABSENT:
        row["label"] = label

    problem = _row_surrogate_problem(row)
    if problem is not None:
        raise refuse(problem)
    try:
        # The row as returned (an SDK caller's `parse_record`), then as written (`read_records`). Every field
        # is a string, a number or a flat mapping of numbers here, so a reason quotes no container.
        parse_record(row)
        _read_back(row)
    except RecordError as e:
        raise refuse(e.reason) from None
    except (TypeError, ValueError, RecursionError) as e:
        raise refuse(f"the row cannot be written as JSON ({type(e).__name__})") from None
    return row


@dataclass(frozen=True)
class Group:
    """All labeled answers to one question from one served model."""

    key: GroupKey
    classes: tuple
    P: np.ndarray
    """`n × K` probabilities aligned with `classes`."""
    y: np.ndarray
    """`n` indices into `classes`."""
    items: tuple[ItemKey, ...]
    """`(dataset, item_id)` per row."""
    splits: tuple[str | None, ...]
    lines: tuple[int, ...] = ()
    """The 1-based line each row was read from; empty for a group not made by `select`."""

    @property
    def question_id(self) -> str:
        return self.key[0]

    @property
    def model_served(self) -> str:
        return self.key[1]

    @property
    def primitive(self) -> str:
        return self.key[2]

    @property
    def n(self) -> int:
        return len(self.y)


class ModelMismatch(TypedDict):
    """Labeled answers of one question left out because another model answered than the one asked for."""

    question_id: str
    model_requested: str
    model_served: str
    n: int


class SelectionCounts(TypedDict):
    """What `Selection.as_dict` returns: how many records `select` left out, by reason."""

    no_response: int
    unlabeled: int
    other_split: int
    model_mismatch: list[ModelMismatch]


@dataclass
class Selection:
    """What was kept, and why the rest was not."""

    groups: list[Group]
    no_response: int = 0
    unlabeled: int = 0
    other_split: int = 0
    model_mismatch: Counter = field(default_factory=Counter)

    def as_dict(self) -> SelectionCounts:
        return {
            "no_response": self.no_response,
            "unlabeled": self.unlabeled,
            "other_split": self.other_split,
            "model_mismatch": [
                {"question_id": q, "model_requested": req, "model_served": srv, "n": n}
                for (q, req, srv), n in sorted(self.model_mismatch.items())
            ],
        }


def check_classes(key: GroupKey, expected: Sequence, record: Record) -> None:
    if set(record.classes) != set(expected):
        _classes_differ(key, expected, record, "seen earlier")


def _classes_differ(key: GroupKey, expected: Sequence, record: Record, where: str) -> None:
    raise RecordError(
        record.line,
        f"{key[0]} ({key[1]}): answer classes {sorted(map(str, record.classes))} differ from "
        f"{sorted(map(str, expected))} {where} for the same question; the question_id cannot be trusted",
        record.path,
    )


def _first_on(first: Record, record: Record) -> str:
    """Where `first` is, said from `record`'s error, whose message starts with `record.path`. Paths
    are compared as passed, not resolved: one relative spelling read from two working directories
    counts as one file."""
    same = first.path is None if record.path is None else (
        first.path is not None and os.fspath(first.path) == os.fspath(record.path)
    )
    if same:
        return f"first on line {first.line}"
    if first.path is None:
        return f"first on line {first.line} of a record with no path"
    return f"first on line {first.line} of {first.path}"


def repeated_item(first: Record, record: Record) -> RecordError:
    """The refusal of a second record of one item in one group."""
    return RecordError(
        record.line,
        f"item {record.item} (dataset, item_id) appears twice in group {record.key} ({_first_on(first, record)})",
        record.path,
    )


def select(
    records: Iterable[Record | dict[str, Any]],
    *,
    split: str | None = None,
    allow_model_mismatch: bool = False,
) -> Selection:
    sel = Selection(groups=[])
    buckets: dict[GroupKey, list[Record]] = defaultdict(list)
    for r in as_records(records):
        if r.model_served is None:
            sel.no_response += 1
        elif split is not None and r.split != split:
            sel.other_split += 1
        elif r.label is None:
            sel.unlabeled += 1
        elif r.model_mismatch and not allow_model_mismatch:
            sel.model_mismatch[(r.question_id, r.model_requested, r.model_served)] += 1
        else:
            buckets[r.key].append(r)
    for key in sorted(buckets):
        rows = buckets[key]
        classes = rows[0].classes
        seen: dict[ItemKey, Record] = {}
        for r in rows:
            if set(r.classes) != set(classes):
                _classes_differ(key, classes, r, f"({_first_on(rows[0], r)})")
            if r.item in seen:
                raise repeated_item(seen[r.item], r)
            seen[r.item] = r
        index = {c: i for i, c in enumerate(classes)}
        P = np.array([[dict(zip(r.classes, r.probs))[c] for c in classes] for r in rows], dtype=float)
        y = np.array([index[r.label] for r in rows], dtype=int)
        sel.groups.append(
            Group(key, classes, P, y, tuple(r.item for r in rows), tuple(r.split for r in rows), tuple(r.line for r in rows))
        )
    return sel
