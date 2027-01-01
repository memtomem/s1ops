"""Run a compiled model: one question, answered on the CPU from one small file (`s1-compiled/1`).

`s1 compile` (`improve/compiler.py`) writes the file; this module reads and runs it with NumPy alone.
`load_compiled(path)` gives a `CompiledModel`; `.answer(state)` is the calibrated answer under the
keys a record holds, `.decide(state)` that answer routed by the policy inside the file, and a text
unlike what the model was trained on is refused, never answered (`UnfamiliarInputError`).
`TrafficMonitor` says when the texts as a whole no longer look like the ones the policy was certified on.

How a text is scored. It is normalized (`normalize`), its character n-grams, words and word pairs are
hashed (`text_hashes`), and each hash picks a row of a small table of 8-bit integers. The rows are
summed with integer weights, so that sum is exact and does not depend on the order, the machine or the
linear algebra library; the last steps are ordinary floating point, rounded to 6 decimals.

A state that is a pair of records (an object of two objects) is also compared field by field
(`pair_values`), and those few numbers join the sum.

safe-v1: the file holds no text of a state. A feature or a field's name is known only by its hash, and
nothing here or in an error repeats a state.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import secrets
import unicodedata
import zlib
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from s1ops.contracts._validation import TypedDict, pydantic_errors, read_json_bytes
from s1ops.contracts.questions import ChoiceQuestion, NoulQuestion, QuestionModel, parse_wire_question, question_id
from s1ops.contracts.records import MODEL_NAME, StateValue, _row_surrogate_problem, canonical_state, probability_total
from s1ops.contracts.schemas import PolicyEntry, _PolicyRow, check_policy
from s1ops.runtime.routing import route

COMPILED_SCHEMA = "s1-compiled/1"
HASH_RULE = "s1-ngram/1"
"""Names `normalize` and `text_hashes` together: a change to what either gives is a new rule."""
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_HEADER_BYTES = 4 * 1024 * 1024
MIN_BITS, MAX_BITS = 8, 22
MAX_COLUMNS = 1024
UNFAMILIAR = "unfamiliar_input"
"""The `error_code` of the record of a state the model did not answer."""
_DECIMALS = 6


class CompiledModelError(ValueError):
    """A compiled model file that is malformed, damaged or of another schema."""


class UnfamiliarInputError(ValueError):
    """A state too unlike the model's training texts to answer. The message never shows the state."""


# --- features --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSpec:
    """What is read from a text. Part of the file, so a model always reads what it was trained on."""

    char_min: int = 1
    char_max: int = 4
    words: bool = True
    word_gap: int = 2
    """Pairs of words, in order, up to this many words apart; 0 for none. How far apart is not part of
    the feature."""
    prefix_chars: int = 2
    """The first characters of each word as a feature of its own, which stands for a Korean stem; 0 for none."""
    prefix_gap: int = 8
    """Pairs of those beginnings, in either order, up to this many words apart; 0 for none."""
    punctuation: bool = False
    """`False`: every punctuation mark is read as a space."""
    head_chars: int = 3072
    tail_chars: int = 1024
    """A text longer than both together is read as its first `head_chars` and its last `tail_chars`."""

    @property
    def max_chars(self) -> int:
        return self.head_chars + self.tail_chars


class _Spaced(dict):
    """`str.translate` table that turns punctuation into spaces, filled as characters are met.

    At most one entry for each character of the basic plane, and each punctuation mark beyond it."""

    def __missing__(self, code: int) -> int:
        out = 32 if unicodedata.category(chr(code))[0] == "P" else code
        if out == 32 or code < 0x10000:
            self[code] = out
        return out


_SPACED = _Spaced()


def normalize(text: str, spec: FeatureSpec = FeatureSpec()) -> str:
    """The text as its features are read: cut to `spec`'s length, NFC, case-folded, punctuation and runs
    of white space as one space, and one space at each end. `""` when nothing is left."""
    if len(text) > spec.max_chars:
        text = text[: spec.head_chars] + " " + text[-spec.tail_chars :]
    if text.isascii():
        text = text.lower()
    else:
        # Folding can leave a decomposed character, so it is composed again.
        text = unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())
    if not spec.punctuation:
        text = text.translate(_SPACED)
    text = " ".join(text.split())
    if len(text) > spec.max_chars + 1:  # folding can lengthen a text; 1 is the space between the ends
        text = " ".join((text[: spec.head_chars] + " " + text[-spec.tail_chars :]).split())
    return f" {text} " if text else ""


_U32 = np.uint32
_JOIN = _U32(0xCC9E2D51)
_BASE = 0x9E3779B1  # odd, so it has an inverse modulo 2**32
# Families apart from the character n-grams, which are named by their length.
_WORD, _WORD_PAIR, _PREFIX, _PREFIX_PAIR = 101, 102, 103, 104


@lru_cache(maxsize=8)
def _powers(n: int) -> tuple[np.ndarray, np.ndarray]:
    """`_BASE**i` and `_BASE**-i` modulo 2**32, for i under `n`."""
    out = []
    for base in (_BASE, pow(_BASE, -1, 2**32)):
        values, x = [], 1
        for _ in range(n):
            values.append(x)
            x = x * base & 0xFFFFFFFF
        a = np.array(values, dtype=_U32)
        a.setflags(write=False)
        out.append(a)
    return out[0], out[1]


def _mixed(h: np.ndarray) -> np.ndarray:
    """MurmurHash3's finalizer, in place."""
    h ^= h >> _U32(16)
    h *= _U32(0x85EBCA6B)
    h ^= h >> _U32(13)
    h *= _U32(0xC2B2AE35)
    h ^= h >> _U32(16)
    return h


def _family(name: int) -> np.uint32:
    """What moves a family's hashes, so equal text in two families differs."""
    return _U32(name * 0x9E3779B9 & 0xFFFFFFFF)


def _hashes(normalized: str, spec: FeatureSpec) -> np.ndarray:
    """The 32-bit hashes of a normalized text's features, one per occurrence. All arithmetic is modulo
    2**32 on code points, so it is the same on every machine."""
    if not normalized:
        return np.zeros(0, dtype=_U32)
    points = np.frombuffer(normalized.encode("utf-32-le"), dtype="<u4").astype(_U32)
    n = len(points)
    up, down = _powers(spec.max_chars + 4)
    # sums[j] - sums[i] is the polynomial of characters i..j-1 times _BASE**i, which `down` takes off.
    sums = np.zeros(n + 1, dtype=_U32)
    np.cumsum((points + _U32(1)) * up[:n], dtype=_U32, out=sums[1:])
    found = [(sums[k:] - sums[:-k]) * down[: n - k + 1] + _family(k) for k in range(spec.char_min, min(spec.char_max, n) + 1)]
    if spec.words or spec.word_gap or spec.prefix_chars:
        spaces = (points == 32).nonzero()[0]
        start, end = spaces[:-1] + 1, spaces[1:]
        first, off = sums[start], down[start]
        words = (sums[end] - first) * off
        if spec.words:
            found.append(words + _family(_WORD))
        for gap in range(1, min(spec.word_gap, len(words) - 1) + 1):
            found.append(words[:-gap] * _JOIN + words[gap:] + _family(_WORD_PAIR))
        if spec.prefix_chars:
            begins = (sums[np.minimum(start + spec.prefix_chars, end)] - first) * off
            found.append(begins + _family(_PREFIX))
            for gap in range(1, min(spec.prefix_gap, len(words) - 1) + 1):
                a, b = begins[:-gap], begins[gap:]
                found.append(np.minimum(a, b) * _JOIN + np.maximum(a, b) + _family(_PREFIX_PAIR))
    return _mixed(np.concatenate(found)) if found else np.zeros(0, dtype=_U32)


def text_hashes(text: str, spec: FeatureSpec = FeatureSpec()) -> np.ndarray:
    """The 32-bit hash of every feature of `text`, one per occurrence. A table of `2**bits` rows takes
    the low `bits` of each."""
    return _hashes(normalize(text, spec), spec)


def counted(hashes: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """The table rows `hashes` fall on, in order and each once, and how many fall on each."""
    rows = hashes & _U32((1 << bits) - 1)
    rows.sort()
    new = np.ones(len(rows) + 1, dtype=bool)
    np.not_equal(rows[1:], rows[:-1], out=new[1:-1])
    first = new.nonzero()[0]  # the last is the end, not a row
    return rows[first[:-1]], first[1:] - first[:-1]


MAX_COUNT = 4096
"""A feature seen more often than this counts as this often."""


@lru_cache(maxsize=1)
def count_weights() -> np.ndarray:
    """`256 * (1 + ln count)` as an integer, for counts up to `MAX_COUNT`: a feature seen twice counts
    for less than two. Whole numbers, so a sum of them is exact in any order."""
    a = np.array([0] + [round(256 * (1 + math.log(c))) for c in range(1, MAX_COUNT + 1)], dtype=np.float64)
    a.setflags(write=False)
    return a


# --- pairs of records -------------------------------------------------------------------------------

PAIR_VALUES = 5
"""Numbers for each field: the same, how alike, that squared, missing on one side, missing on both."""
PAIR_OVERALL = 2
"""Numbers after the fields: how alike all the words are, and the share of the compared fields that are the same."""
MAX_FIELDS = 64
_FIELD_CHARS = 256


def pair_sides(state: object) -> tuple[Mapping, Mapping] | None:
    """The two records of a state that is a pair of them, an object of two objects; else `None`."""
    if not isinstance(state, dict) or len(state) != 2:
        return None
    a, b = (state[k] for k in sorted(state))
    return (a, b) if isinstance(a, dict) and isinstance(b, dict) else None


def field_hash(name: str) -> int:
    return zlib.crc32(name.encode("utf-8"))


def _alike(a: set, b: set) -> float:
    """The Dice coefficient: 1 for the same set, 0 for nothing in common."""
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


def pair_values(sides: tuple[Mapping, Mapping], fields: Mapping[int, int], spec: FeatureSpec) -> list[float] | None:
    """The two records compared field by field, `PAIR_VALUES` numbers for each of `fields` (a name's
    hash: its place) and `PAIR_OVERALL` for the whole; `None` when no field has a value on both sides.
    A value is compared as its first 256 characters, normalized; how alike is by pairs of characters."""
    texts: list[dict[int, str]] = []
    for side in sides:
        read = {}
        for name, value in side.items():
            place = fields.get(field_hash(name))
            if place is not None and value is not None:
                value = value if isinstance(value, str) else canonical_state(value) if isinstance(value, (dict, list)) else json.dumps(value)
                value = normalize(value[:_FIELD_CHARS], spec)
                if value:
                    read[place] = value
        texts.append(read)
    a, b = texts
    out = [0.0] * (PAIR_VALUES * len(fields) + PAIR_OVERALL)
    both = same = 0
    for place in range(len(fields)):
        x, y, at = a.get(place), b.get(place), PAIR_VALUES * place
        if x is None or y is None:
            out[at + (4 if x is y else 3)] = 1.0
            continue
        both += 1
        if x == y:
            same += 1
            out[at] = out[at + 1] = out[at + 2] = 1.0
        else:
            alike = _alike(set(zip(x, x[1:])), set(zip(y, y[1:])))
            out[at + 1], out[at + 2] = alike, alike * alike
    if not both:
        return None
    out[-2] = _alike({w for t in a.values() for w in t.split()}, {w for t in b.values() for w in t.split()})
    out[-1] = same / both
    return out


# --- familiar texts ---------------------------------------------------------------------------------

SURPRISE_STEPS = 16
"""A feature's surprise is kept in sixteenths of a nat, one byte."""


def surprise(table: np.ndarray, hashes: np.ndarray) -> float:
    """The mean surprise of a text's features: a whole-number sum, so it is exact, over their number."""
    return int(table.take(hashes & _U32(len(table) - 1)).sum(dtype=np.int64)) / (SURPRISE_STEPS * len(hashes))


def by_length(n: int, lengths: Sequence[int], values: Sequence[float]) -> float:
    """`values` between the lengths they were measured at, on a straight line, and flat past the ends."""
    i = bisect_right(lengths, n)
    if i == 0:
        return values[0]
    if i == len(lengths):
        return values[-1]
    return values[i - 1] + (values[i] - values[i - 1]) * ((n - lengths[i - 1]) / (lengths[i] - lengths[i - 1]))


def share_as_strange(z: float, tail: Sequence[float], ranks: Sequence[int], texts: int) -> float:
    """A conformal p-value: at most this share of ordinary texts is as strange as `z`. `tail` are some of
    the `texts` ordinary values, sorted, and `ranks` their places among all; between two, rounded up."""
    i = bisect_left(tail, z)
    if i == len(tail):
        below = texts
    elif tail[i] == z or i == 0:
        below = ranks[i]
    else:
        below = ranks[i - 1] + 1
    return (texts - below + 1) / (texts + 1)


# --- the file --------------------------------------------------------------------------------------


_SPARE_KEYS = 8
_MAX_LENGTHS = 64


def _too_many_keys(data: object, model: type[BaseModel]) -> str | None:
    """Why `data` is not worth validating as `model`: pydantic makes an error for each key it does not know."""
    known = len(model.model_fields)
    if isinstance(data, dict) and len(data) > known + _SPARE_KEYS:
        return f"holds {len(data)} keys, where at most {known} are known"
    return None


class _Strict(BaseModel):
    """A part of the header. pydantic makes one error for each bad item of a list and each unknown key, which
    for a crafted header came to a gigabyte: so the keys are counted here, and every list has a `max_length`."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def _few_keys(cls, data: Any) -> Any:
        problem = _too_many_keys(data, cls)
        if problem is not None:
            raise ValueError(problem)
        return data


class _Features(_Strict):
    hash: Literal["s1-ngram/1"]
    char_min: int = Field(ge=1, le=8)
    char_max: int = Field(ge=1, le=8)
    words: bool
    word_gap: int = Field(ge=0, le=16)
    prefix_chars: int = Field(ge=0, le=8)
    prefix_gap: int = Field(ge=0, le=16)
    punctuation: bool
    head_chars: int = Field(ge=1, le=1 << 15)
    tail_chars: int = Field(ge=1, le=1 << 15)


class _Table(_Strict):
    bits: int = Field(ge=MIN_BITS, le=MAX_BITS)
    rows: int = Field(ge=1, le=1 << MAX_BITS)
    linear: int = Field(ge=0, le=MAX_COLUMNS)
    """Columns added to the outputs as they are."""
    embedding: int = Field(ge=0, le=MAX_COLUMNS)
    """Columns that are the input of the dense layers."""
    hidden: list[int] = Field(max_length=3)
    """Widths of the dense layers between `embedding` and the outputs, each followed by a ReLU."""
    unseen_weight: int = Field(ge=0, le=255)
    """The weight of a feature on a row no training text used: it adds to the length, not the sum."""


class _Calibration(_Strict):
    temperature: float = Field(ge=1e-3, le=1e3)
    bias: list[float] = Field(max_length=MAX_COLUMNS)


class _Familiarity(_Strict):
    """What an ordinary text looks like: its surprise by length, and how far ordinary texts stray from it."""

    bits: int = Field(ge=MIN_BITS, le=MAX_BITS)
    refuse: float = Field(ge=0.0, le=1.0)
    """A text is unfamiliar when at most this share of ordinary texts is as strange."""
    max_features: int = Field(ge=1)
    """A text with more is far longer than any training text, and unfamiliar."""
    lengths: list[int] = Field(min_length=1, max_length=_MAX_LENGTHS)
    centres: list[float] = Field(max_length=_MAX_LENGTHS)
    spreads: list[float] = Field(max_length=_MAX_LENGTHS)
    texts: int = Field(ge=1, le=2**31 - 1)
    kept: int = Field(ge=1, le=4096)


class _Traffic(_Strict):
    """How many texts of the certificate fell into each bin of `TrafficMonitor`'s signals."""

    confidence: list[int] = Field(max_length=MAX_COLUMNS + 1)
    familiarity: list[int] = Field(max_length=MAX_COLUMNS + 1)
    answer: list[int] = Field(max_length=MAX_COLUMNS + 1)


_Count = Annotated[int, Field(ge=0)]
_Share = Annotated[float, Field(ge=0.0, le=1.0)]
_Word = Annotated[str, Field(pattern=r"^[!-~]+$")]
"""Visible ASCII without a space, as a version or a rule's name is."""


class _Teacher(_Strict):
    model: str = Field(pattern=f"^(?:{MODEL_NAME.pattern})$")
    rows: _Count


class _Versions(_Strict):
    s1ops: _Word
    numpy: _Word
    scipy: _Word


class _Training(_Strict):
    """What `compile_question` says of how the model was made. Nothing computes with it. The keys, types and
    plain ranges are checked, not that the values are ones the compiler takes or that they are true."""

    recipe: _Word
    seed: int = Field(ge=0, lt=2**63)
    labeled: _Count
    trained_on: _Count
    certified_on: _Count
    certify_rows: _Count
    unlabeled: _Count
    labels: dict
    """Checked by `_checked_header`, which knows the answers: an error here would show a key of the file."""
    near_copy_families: _Count
    answer_descriptions: _Count
    teacher: _Teacher | None
    helper: bool
    penalty: float = Field(gt=0.0)
    error_budget: _Share
    certify: _Share
    certify_share: _Share
    refuse_share: _Share
    items_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    versions: _Versions


class _Header(_Strict):
    question_id: str
    question: dict
    features: _Features
    table: _Table
    calibration: _Calibration
    familiarity: _Familiarity
    pair_fields: int = Field(ge=0, le=MAX_FIELDS)
    """How many fields of a pair of records are compared; 0 for a model of ordinary texts."""
    traffic: _Traffic
    policy: dict
    training: _Training


def check_features(spec: FeatureSpec) -> None:
    """Refuse (`ValueError`) a `FeatureSpec` no file can hold."""
    try:
        _Features.model_validate({"hash": HASH_RULE, **asdict(spec)})
    except ValidationError as e:
        raise ValueError("features: " + "; ".join(pydantic_errors(e))) from None
    if spec.char_min > spec.char_max:
        raise ValueError("features: char_min is over char_max")


def _array_specs(header: _Header, outputs: int) -> list[tuple[str, str, tuple[int, ...]]]:
    """Every array of the file, in order: name, little-endian type and shape. The header decides them
    all, so nothing about them is taken from the file twice."""
    table, familiarity = header.table, header.familiarity
    columns = table.linear + table.embedding
    out: list[tuple[str, str, tuple[int, ...]]] = [
        ("used", "|u1", ((1 << table.bits) // 8,)),
        ("weights", "|u1", (table.rows,)),
        ("table", "|i1", (table.rows, columns)),
        ("scales", "<f4", (columns,)),
        ("bias", "<f4", (outputs,)),
        ("surprise", "|u1", (1 << familiarity.bits,)),
        ("tail", "<f8", (familiarity.kept,)),
        ("tail_ranks", "<i4", (familiarity.kept,)),
    ]
    if header.pair_fields:
        rows = PAIR_VALUES * header.pair_fields + PAIR_OVERALL
        out += [("pair_names", "<u4", (header.pair_fields,)), ("pair_table", "<f4", (rows, columns))]
    if table.embedding:
        widths = [table.embedding, *table.hidden, outputs]
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            out += [(f"layer{i}_w", "<f4", (a, b)), (f"layer{i}_b", "<f4", (b,))]
    return out


def classes_of(question: QuestionModel) -> tuple:
    """The answers of a question, in the order a policy and a table's outputs hold them."""
    if isinstance(question, NoulQuestion):
        return (False, True)
    if isinstance(question, ChoiceQuestion):
        return tuple(question.criteria)
    return tuple(range(len(question.criteria)))


def label_key(value: bool | int | str) -> str:
    """An answer as a key of a JSON object: `"true"`, `"0"`, or an option's name."""
    return json.dumps(value) if isinstance(value, bool) else str(value)


def encode_compiled(header: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> bytes:
    """The bytes of a compiled file. The first line names the schema and the SHA-256 of everything
    after it; then the length of the header (4 bytes, little-endian), the header as JSON, and the
    arrays of `_array_specs`, one after another."""
    parsed = _Header.model_validate(dict(header))
    question = parse_wire_question(parsed.question)
    outputs = 1 if question.type == "noul" else len(classes_of(question))
    text = json.dumps(dict(header), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    parts = [len(text).to_bytes(4, "little"), text]
    for name, dtype, shape in _array_specs(parsed, outputs):
        a = np.asarray(arrays[name])
        if a.shape != shape:
            raise ValueError(f"{name} must have the shape {shape}, got {a.shape}")
        parts.append(a.astype(dtype, casting="same_kind").tobytes())
    body = b"".join(parts)
    return f"{COMPILED_SCHEMA} {hashlib.sha256(body).hexdigest()}\n".encode("ascii") + body


class CompiledDecisionDict(TypedDict):
    """What `CompiledDecision.as_dict` returns: its fields, every one always there. `predicted` and `answer`
    are `None` for an unfamiliar text."""

    action: str
    escalated: bool
    reason: str | None
    predicted: bool | str | int | None
    answer: dict[str, Any] | None
    familiarity: float
    model_served: str
    policy_sha256: str


@dataclass(frozen=True)
class CompiledDecision:
    """One routed answer. `escalated` is what to act on: ask another judge when it is true."""

    action: str
    """`'ALLOW'`, `'BLOCK'`, `'ESCALATE'`, or `'SELECT:<label>'`, as `DecisionGate` gives them."""
    escalated: bool
    reason: str | None
    """Why it was escalated: `'unfamiliar'` (the model gave no answer), `'unsure'` (the policy does not
    accept this one), or `None` when it was accepted."""
    predicted: bool | str | int | None
    answer: dict[str, Any] | None
    """The answer under a record's keys; `None` for an unfamiliar text."""
    familiarity: float
    """About this share of ordinary texts is as strange as this one, or stranger: near 1 for the most
    ordinary, near 0 for a strange one."""
    model_served: str
    policy_sha256: str

    def as_dict(self) -> CompiledDecisionDict:
        return cast(CompiledDecisionDict, asdict(self))


_BLOCK_CELLS = 1 << 20
"""Numbers of the table turned into floats at once, 8 MB of them: a file may be small and its table wide."""


def _blocks(rows: np.ndarray, columns: int) -> Iterator[slice]:
    """`rows` in parts of at most `_BLOCK_CELLS` numbers of the table, or of one row."""
    step = max(1, _BLOCK_CELLS // columns)
    return (slice(i, i + step) for i in range(0, len(rows), step))


class CompiledModel:
    """A model read by `load_compiled`. It holds no state between calls, so threads can share one."""

    def __init__(self, data: bytes, *, path: str | Path = "compiled model") -> None:
        doc, body, digest = _open(data, path)
        header, self.question = _checked_header(doc, path)
        self.content_sha256 = digest
        self.name = f"compiled-{digest[:12]}"
        """The `model_served` of its answers: the first 12 hex digits of the file's own hash."""
        self.question_id: str = header.question_id
        self.primitive: str = self.question.type
        self.classes = classes_of(self.question)
        self.training: dict[str, Any] = header.training.model_dump()
        self.size_bytes = len(data)
        self.features = FeatureSpec(**header.features.model_dump(exclude={"hash"}))
        self.policy = _checked_policy(header, self.question.type, self.name, path)
        outputs = 1 if self.primitive == "noul" else len(self.classes)
        arrays = _checked_arrays(body, _array_specs(header, outputs), header.familiarity.texts, path)
        t = header.table
        if len(header.calibration.bias) != outputs:
            raise CompiledModelError(f"{path}: calibration.bias must hold {outputs} number(s)")
        used = np.unpackbits(arrays["used"], bitorder="little")
        if int(used.sum()) != t.rows:
            raise CompiledModelError(f"{path}: the table's rows do not match the rows marked as used")
        # Row 0 stands for every feature the training texts did not have: no evidence, a weight only.
        self._row = np.where(used, np.cumsum(used, dtype=np.int32), 0).astype(np.int32)
        self._weights = np.concatenate(([t.unseen_weight], arrays["weights"])).astype(np.float64)
        columns = t.linear + t.embedding
        self._table = np.concatenate((np.zeros((1, columns), dtype=np.int8), arrays["table"]))
        self._scales = arrays["scales"].astype(np.float64)
        self._bias = arrays["bias"].astype(np.float64)
        self._bits, self._linear, self._embedding = t.bits, t.linear, t.embedding
        self._layers = [
            (arrays[f"layer{i}_w"].astype(np.float64), arrays[f"layer{i}_b"].astype(np.float64))
            for i in range(len(t.hidden) + 1 if t.embedding else 0)
        ]
        self._temperature = header.calibration.temperature
        self._shift = np.array(header.calibration.bias, dtype=np.float64)
        f = header.familiarity
        self.refuse = f.refuse
        self._surprise, self._max_features = arrays["surprise"], f.max_features
        self._lengths, self._centres, self._spreads = f.lengths, f.centres, f.spreads
        self._tail, self._ranks, self._texts = arrays["tail"].tolist(), arrays["tail_ranks"].tolist(), f.texts
        self._fields = {name: i for i, name in enumerate(arrays["pair_names"].tolist())} if header.pair_fields else {}
        self._pair_table = arrays["pair_table"].astype(np.float64) if self._fields else None
        self.traffic: dict[str, list[int]] = header.traffic.model_dump()
        """Counts over the texts the policy was certified on, for `TrafficMonitor`."""
        self._counts = count_weights()

    def _read(self, state: StateValue) -> tuple[np.ndarray, list[float] | None, float]:
        """A state's hashes, the numbers of a pair, and how ordinary the state is (0 for one that is not
        of the kind this model reads)."""
        hashes = _hashes(normalize(canonical_state(state), self.features), self.features)
        pair = None
        if self._fields:
            sides = pair_sides(state)
            pair = None if sides is None else pair_values(sides, self._fields, self.features)
            if pair is None:
                return hashes, None, 0.0
        n = len(hashes)
        if not 0 < n <= self._max_features:
            return hashes, pair, 0.0
        z = (surprise(self._surprise, hashes) - by_length(n, self._lengths, self._centres)) / by_length(n, self._lengths, self._spreads)
        return hashes, pair, share_as_strange(z, self._tail, self._ranks, self._texts)

    def _scores(self, hashes: np.ndarray, pair: list[float] | None) -> np.ndarray:
        """The outputs before calibration."""
        rows, n = counted(hashes, self._bits)
        rows = self._row.take(rows)
        w = self._counts.take(np.minimum(n, MAX_COUNT)) * self._weights.take(rows)
        length = math.sqrt(float(w @ w)) or 1.0
        # The table's sums are of whole numbers and stay under 2**53, so they are exact in any order and in any
        # blocks. (The length's can pass it, but only with features far wider than the default.)
        columns = self._table.shape[1]
        if len(rows) * columns > _BLOCK_CELLS:
            # A feature no training text had is a row of zeros. Leaving those out bounds the work by the file's size.
            known = rows.nonzero()[0]
            rows, w = rows.take(known), w.take(known)
        x = np.zeros(columns)
        for part in _blocks(rows, columns):
            x += w[part] @ self._table.take(rows[part], axis=0).astype(np.float64)
        x = x * self._scales / length
        if pair is not None:
            x += np.array(pair) @ self._pair_table
        z = self._bias.copy()
        if self._linear:
            z += x[: self._linear]
        if self._embedding:
            h = x[self._linear :]
            for i, (weights, bias) in enumerate(self._layers):
                h = (h if i == 0 else np.maximum(h, 0.0)) @ weights + bias
            z += h
        return z

    def scores(self, state: StateValue) -> np.ndarray:
        """The outputs before calibration, for fitting one; a familiar text or not."""
        hashes, pair, _ = self._read(state)
        return self._scores(hashes, pair)

    def familiarity(self, state: StateValue) -> float:
        """About which share of ordinary texts is as strange as `state`, or stranger. At `refuse` or
        under it the model does not answer."""
        return self._read(state)[2]

    def _answer(self, hashes: np.ndarray, pair: list[float] | None) -> dict[str, Any]:
        z = self._scores(hashes, pair) / self._temperature + self._shift
        if self.primitive == "noul":
            x = float(z[0])
            p = 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(max(x, -700.0)) / (1.0 + math.exp(max(x, -700.0)))
            return {"p": round(p, _DECIMALS)}
        e = np.exp(z - z.max())
        probs = [round(q, _DECIMALS) for q in (e / e.sum()).tolist()]
        top = max(probs)
        if self.primitive == "choice":
            named = dict(zip(self.classes, probs))
            return {"choice": self.classes[probs.index(top)], "probabilities": named, "confidence": top}
        total = probability_total(probs)
        level = round(math.fsum(i * q for i, q in enumerate(probs)) / total, _DECIMALS)
        return {"score": level, "probabilities": {str(i): q for i, q in enumerate(probs)}, "confidence": top}

    def answer(self, state: StateValue) -> dict[str, Any]:
        """The calibrated answer to `state` (a string, or a JSON object or array), under the keys a
        record of the primitive holds. `UnfamiliarInputError` for a text unlike the training texts."""
        hashes, pair, share = self._read(state)
        if share <= self.refuse:
            raise UnfamiliarInputError(f"unfamiliar input: fewer than {max(self.refuse, 0.0001):.2%} of ordinary texts are as strange to this model, so it does not answer")
        return self._answer(hashes, pair)

    def decide(self, state: StateValue) -> CompiledDecision:
        """The answer and what the policy inside the file does with it. An unfamiliar text is escalated."""
        hashes, pair, share = self._read(state)
        shown = dict(familiarity=round(share, _DECIMALS), model_served=self.name, policy_sha256=self._policy_sha256)
        if share <= self.refuse:
            return CompiledDecision("ESCALATE", True, "unfamiliar", None, None, **shown)
        answer = self._answer(hashes, pair)
        if self.primitive == "noul":
            probs = [1.0 - answer["p"], answer["p"]]
        else:
            # Divided by their sum as a reader of the record does, so both compare one number.
            probs = list(answer["probabilities"].values())
            total = probability_total(probs)
            probs = [q / total for q in probs]
        routed = route(self.policy, self.classes, probs)
        return CompiledDecision(routed.action, routed.escalated, "unsure" if routed.escalated else None, routed.predicted, answer, **shown)

    @property
    def policy(self) -> PolicyEntry:
        """The policy inside the file, for `save_policies` or a `DecisionGate`."""
        return self._policy

    @policy.setter
    def policy(self, value: PolicyEntry) -> None:
        self._policy, self._policy_sha256 = value, value.policy_sha256

    def __repr__(self) -> str:
        return f"<CompiledModel {self.name} {self.primitive} {self.question_id}>"


_CONFIDENCE_EDGES = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995)
_FAMILIARITY_EDGES = tuple(i / 16 for i in range(1, 16))
SIGNALS = ("confidence", "familiarity", "answer")


def traffic_bins(decision: CompiledDecision, classes: tuple) -> tuple[int, int, int]:
    """The bin of each of `SIGNALS` a decision falls into. An unfamiliar text has confidence bin 0 and an
    answer bin of its own, after the answers'."""
    if decision.answer is None:
        confidence, answer = 0.0, len(classes)
    else:
        p = decision.answer.get("p")
        confidence = decision.answer["confidence"] if p is None else max(p, 1.0 - p)
        answer = classes.index(decision.predicted)
    return bisect_right(_CONFIDENCE_EDGES, confidence), bisect_right(_FAMILIARITY_EDGES, decision.familiarity), answer


class TrafficReport(TypedDict):
    """What `TrafficMonitor.as_dict` returns. `alarm_at` and `signal` are `None` while the alarm is off."""

    alarm: bool
    alarm_at: int | None
    signal: str | None
    texts: int
    alpha: float
    seed: int


class TrafficMonitor:
    """Do the texts a model is given still look like the ones its policy was certified on?

    `update(decision)` takes each `CompiledModel.decide` result, in the order the texts came, and returns
    whether the alarm is on; once on, it stays on. It keeps counts only: no text, no item and no label.
    While the certified texts and the new ones are independent draws from one source, the chance that a monitor
    is ever raised, however long it runs, is at most `alpha`. That is over both draws and the random numbers that
    rank texts of one bin. Texts that come in groups, such as one thread or one customer at a time, are no
    independent draws, and can raise it more often although the traffic as a whole is the same.
    They come from a fresh `seed`, kept as an attribute; give one only to repeat a run.

    An alarm says the texts changed, so the certificate no longer covers them: escalate everything, and
    compile again on labels drawn from the new texts. No alarm is no proof. It cannot see answers that
    became wrong while the texts look the same, and a small or slow change can stay under it.

    How it works: each decision is ranked among the certified ones and the ones before it, by its
    confidence, its familiarity and its answer. While nothing changed, those ranks are uniform and
    independent, whatever the texts are, so nobody can win by betting on them. A few bettors learn the
    ranks' histogram as it grows; the alarm is one of them having multiplied its stake by
    `3 / alpha` (Ville's inequality). Not for several threads at once."""

    def __init__(self, model: CompiledModel, *, alpha: float = 0.01, seed: int | None = None) -> None:
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        self.model_served, self._classes = model.name, model.classes
        self.alpha = float(alpha)
        self.texts = 0
        self.alarm_at: int | None = None
        """How many texts had been seen when the alarm was raised, and `signal`, by which of `SIGNALS`."""
        self.signal: str | None = None
        self._counts = [list(model.traffic[name]) for name in SIGNALS]
        self._totals = [sum(c) for c in self._counts]
        self._bettors: list[list[list]] = [[] for _ in SIGNALS]
        self._next, self._round = 1, 0
        self.seed = secrets.randbelow(2**53) if seed is None else seed
        self._random = random.Random(self.seed).random  # breaks ties between texts in one bin

    @property
    def alarm(self) -> bool:
        return self.alarm_at is not None

    def update(self, decision: CompiledDecision) -> bool:
        if decision.model_served != self.model_served:
            raise ValueError(f"the decision is by {decision.model_served}, and this monitor is for {self.model_served}")
        self.add(traffic_bins(decision, self._classes))
        return self.alarm

    def add(self, bins: Sequence[int]) -> None:
        """`update` with the bins `traffic_bins` gave for a decision."""
        self.texts += 1
        if self.texts == self._next:
            # New bettors at texts 1, 65, 257, 1025, ...: a change that comes late is met by fresh ones.
            prior = -math.log(2 * (self._round + 1) * (self._round + 2))
            for bettors in self._bettors:
                bettors += [[prior, [1] * cells, cells] for cells in (4, 12)]
            self._round += 1
            self._next = 65 if self.texts == 1 else (self.texts - 1) * 4 + 1
        for i, b in enumerate(bins):
            counts = self._counts[i]
            rank = (sum(counts[:b]) + self._random() * (counts[b] + 1)) / (self._totals[i] + 1)
            counts[b] += 1
            self._totals[i] += 1
            stake = 0.0
            for bettor in self._bettors[i]:
                _, seen, total = bettor
                cell = min(int(rank * len(seen)), len(seen) - 1)
                bettor[0] += math.log(seen[cell] * len(seen) / total)
                seen[cell] += 1
                bettor[2] = total + 1
                stake += math.exp(min(bettor[0], 600.0))
            if self.alarm_at is None and stake >= len(SIGNALS) / self.alpha:
                self.alarm_at, self.signal = self.texts, SIGNALS[i]

    def as_dict(self) -> TrafficReport:
        return {"alarm": self.alarm, "alarm_at": self.alarm_at, "signal": self.signal, "texts": self.texts, "alpha": self.alpha, "seed": self.seed}


def batch_traffic(model: CompiledModel, bins: Iterable[Sequence[int]], *, alpha: float = 0.01, seed: int | None = None) -> TrafficMonitor:
    """A monitor that has seen a whole batch in a random order: a file sorted by label or date is judged
    by what is in it, not by its order. A batch near the alarm can raise it in one run and not in another; the
    result's `seed` repeats a run, whatever order the file is in then."""
    monitor = TrafficMonitor(model, alpha=alpha, seed=seed)
    batch = sorted(tuple(b) for b in bins)
    random.Random(f"order:{monitor.seed}").shuffle(batch)
    for b in batch:
        monitor.add(b)
    return monitor


def load_compiled(path: str | Path) -> CompiledModel:
    """The model in `path`, checked first: a file that is damaged, cut short, too large or fails a check of its
    structure is a `CompiledModelError` (a `ValueError`) naming the file. Nothing
    in a file is executed. The checks say that a file is whole and well formed, not who made it or that its
    answers are right."""
    with open(path, "rb") as f:
        data = f.read(MAX_FILE_BYTES + 1)
    return CompiledModel(data, path=path)


def _open(data: bytes, path: str | Path) -> tuple[object, memoryview, str]:
    """The header document, the arrays' bytes and the content hash, which is checked before either is read."""
    if len(data) > MAX_FILE_BYTES:
        raise CompiledModelError(f"{path}: is larger than the {MAX_FILE_BYTES >> 20} MiB a compiled model may be")
    mark = f"{COMPILED_SCHEMA} ".encode("ascii")
    start = len(mark) + 65
    if not data.startswith(mark):
        raise CompiledModelError(f"{path}: not a {COMPILED_SCHEMA} file")
    digest = hashlib.sha256(memoryview(data)[start:]).hexdigest()
    if data[len(mark) : start] != digest.encode("ascii") + b"\n":
        raise CompiledModelError(f"{path}: its contents do not match the SHA-256 on its first line; the file is damaged, cut short or was edited")
    size = int.from_bytes(data[start : start + 4], "little")
    if len(data) < start + 4 or size > MAX_HEADER_BYTES or start + 4 + size > len(data):
        raise CompiledModelError(f"{path}: the header's length is not one a {COMPILED_SCHEMA} file has")
    header = read_json_bytes(data[start + 4 : start + 4 + size], path, CompiledModelError, refuse_overflow=True)
    return header, memoryview(data)[start + 4 + size :], digest


def _first_errors(error: ValidationError) -> str:
    """The first five errors, each cut short, and how many more there are."""
    found = pydantic_errors(error)
    shown = "; ".join(e if len(e) <= 200 else f"{e[:200]}..." for e in found[:5])
    return shown if len(found) <= 5 else f"{shown}; and {len(found) - 5} more"


def _checked_header(doc: object, path: str | Path) -> tuple[_Header, QuestionModel]:
    if not isinstance(doc, dict):
        raise CompiledModelError(f"{path}: the header must be a JSON object")
    problem = _row_surrogate_problem(doc)
    if problem is not None:
        raise CompiledModelError(f"{path}: {problem}")
    try:
        header = _Header.model_validate(doc)
    except ValidationError as e:
        raise CompiledModelError(f"{path}: " + _first_errors(e)) from None
    t, f = header.table, header.features
    # No form of a question has more keys than these, and pydantic would make an error for each.
    criteria = header.question.get("criteria") if header.question.get("type") == "noul" else None
    if len(header.question) > 4 or isinstance(criteria, dict) and len(criteria) > 2:
        raise CompiledModelError(f"{path}: question is not a question s1ops can read")
    try:
        question = parse_wire_question(header.question)
        same = question.wire_dict() == header.question and question_id(question) == header.question_id
        n = len(classes_of(question))
    except (ValueError, TypeError, RecursionError):
        raise CompiledModelError(f"{path}: question is not a question s1ops can read") from None
    if not same:
        raise CompiledModelError(f"{path}: question_id is not the id of the question in the file")
    outputs = 1 if question.type == "noul" else n
    if n < 2 or n > MAX_COLUMNS:
        raise CompiledModelError(f"{path}: the question must have from 2 to {MAX_COLUMNS} answers, got {n}")
    classes = classes_of(question)
    if question.type == "choice" and "" in classes:
        raise CompiledModelError(f"{path}: an option of the question has an empty name")
    labels = header.training.labels
    if set(labels) != {label_key(c) for c in classes} or any(type(n) is not int or n < 0 for n in labels.values()):
        raise CompiledModelError(f"{path}: training.labels must hold a count for each answer of the question, and nothing else")
    if sum(labels.values()) != header.training.labeled:
        raise CompiledModelError(f"{path}: training.labels must add up to training.labeled")
    if f.char_min > f.char_max:
        raise CompiledModelError(f"{path}: features.char_min is over features.char_max")
    if t.linear not in (0, outputs) or t.linear + t.embedding == 0:
        raise CompiledModelError(f"{path}: table.linear must be {outputs}, or 0 beside an embedding")
    if any(not 1 <= w <= MAX_COLUMNS for w in t.hidden) or (t.hidden and not t.embedding):
        raise CompiledModelError(f"{path}: table.hidden must hold widths from 1 to {MAX_COLUMNS}, beside an embedding")
    if any(abs(b) > 1e6 for b in header.calibration.bias):
        raise CompiledModelError(f"{path}: calibration.bias is out of range")
    k = header.familiarity
    if not len(k.lengths) == len(k.centres) == len(k.spreads) or k.lengths[0] < 1 or any(a >= b for a, b in zip(k.lengths, k.lengths[1:])):
        raise CompiledModelError(f"{path}: familiarity.lengths must ascend, with one centre and one spread each")
    if any(abs(c) > 1e6 for c in k.centres) or any(not 1e-3 <= v <= 1e6 for v in k.spreads) or k.kept > k.texts:
        raise CompiledModelError(f"{path}: familiarity is out of range")
    counts = header.traffic
    sizes = (len(_CONFIDENCE_EDGES) + 1, len(_FAMILIARITY_EDGES) + 1, n + 1)
    for name, size in zip(SIGNALS, sizes):
        bins = getattr(counts, name)
        if len(bins) != size or any(not 0 <= c < 2**31 for c in bins) or sum(bins) != sum(counts.confidence) or not sum(bins):
            raise CompiledModelError(f"{path}: traffic.{name} must hold {size} counts of the same texts")
    return header, question


def _checked_policy(header: _Header, primitive: str, name: str, path: str | Path) -> PolicyEntry:
    """The embedded policy, which leaves out the model's name: the name is made from the file's hash."""
    if {"model_served", "policy_sha256", "created_at"} & set(header.policy):
        raise CompiledModelError(f"{path}: policy must leave out model_served, policy_sha256 and created_at")
    problem = _too_many_keys(header.policy, _PolicyRow)
    if problem is not None:
        raise CompiledModelError(f"{path}: policy: {problem}")
    row = {**header.policy, "model_served": name, "created_at": ""}
    try:
        _PolicyRow.model_validate(row)
    except ValidationError as e:
        raise CompiledModelError(f"{path}: policy: " + _first_errors(e)) from None
    policy = PolicyEntry(**row)
    # First: `check_policy` shows the policy's question_id, which in a crafted file can be as long as the file.
    if (policy.question_id, policy.primitive) != (header.question_id, primitive):
        raise CompiledModelError(f"{path}: the policy is for another question than the model")
    try:
        check_policy(policy)
    except ValueError as e:
        raise CompiledModelError(f"{path}: {e}") from None
    if policy.calibrated:
        raise CompiledModelError(f"{path}: the policy must route the model's own answers (calibrated: false)")
    return policy


def _checked_arrays(body: memoryview, specs: list[tuple[str, str, tuple[int, ...]]], texts: int, path: str | Path) -> dict[str, np.ndarray]:
    sizes = [np.dtype(dtype).itemsize * math.prod(shape) for _, dtype, shape in specs]
    if len(body) != sum(sizes):
        raise CompiledModelError(f"{path}: holds {len(body)} bytes of arrays, and its header describes {sum(sizes)}")
    out, at = {}, 0
    for (name, dtype, shape), size in zip(specs, sizes):
        a = np.frombuffer(body[at : at + size], dtype=dtype).reshape(shape)
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise CompiledModelError(f"{path}: {name} holds a number that is not finite")
        out[name], at = a, at + size
    tail, ranks = out["tail"], out["tail_ranks"]
    if (tail[1:] < tail[:-1]).any() or ranks[0] < 0 or ranks[-1] >= texts or (np.diff(ranks.astype(np.int64)) <= 0).any():
        raise CompiledModelError(f"{path}: tail and tail_ranks must ascend")
    if "pair_names" in out and len(np.unique(out["pair_names"])) < len(out["pair_names"]):
        raise CompiledModelError(f"{path}: pair_names holds a name twice")
    return out
