"""Run a compiled model: one question, answered on the CPU from one small file (`s1-compiled/1`).

`s1 compile` (`improve/compiler.py`) writes the file; this module reads and runs it with NumPy alone.
`load_compiled(path)` gives a `CompiledModel`; `.answer(state)` is the calibrated answer under the
keys a record holds, `.decide(state)` that answer routed by the policy inside the file, and a text
unlike what the model was trained on is refused, never answered (`UnfamiliarInputError`).

How a text is scored. It is normalized (`normalize`), its character n-grams, words and word pairs are
hashed (`text_hashes`), and each hash picks a row of a small table of 8-bit integers. The rows are
summed with integer weights, so that sum is exact and does not depend on the order, the machine or the
linear algebra library; the last steps are ordinary floating point, rounded to 6 decimals.

safe-v1: the file holds no text. A feature is known only by its hash, and nothing here or in an error
repeats a state.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from s1ops.contracts._validation import pydantic_errors, read_json_bytes
from s1ops.contracts.questions import ChoiceQuestion, NoulQuestion, QuestionModel, parse_wire_question, question_id
from s1ops.contracts.records import StateValue, _row_surrogate_problem, canonical_state, probability_total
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
    char_max: int = 5
    words: bool = True
    word_pairs: bool = True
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
    text = " ".join(text.split())[: spec.max_chars].rstrip()  # folding can lengthen a text
    return f" {text} " if text else ""


_U32 = np.uint32
_BASE = 0x9E3779B1  # odd, so it has an inverse modulo 2**32
_WORD, _PAIR = 101, 102  # families apart from the character n-grams, which are named by their length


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


def _blocks(normalized: str, spec: FeatureSpec) -> tuple[np.ndarray, dict[int, slice]]:
    """The 32-bit hashes of a normalized text, one per occurrence, and where each family's are. All
    arithmetic is modulo 2**32 on code points, so it is the same on every machine."""
    if not normalized:
        return np.zeros(0, dtype=_U32), {}
    points = np.frombuffer(normalized.encode("utf-32-le"), dtype="<u4").astype(_U32)
    n = len(points)
    up, down = _powers(spec.max_chars + 3)
    # sums[j] - sums[i] is the polynomial of characters i..j-1 times _BASE**i, which `down` takes off.
    sums = np.zeros(n + 1, dtype=_U32)
    np.cumsum((points + _U32(1)) * up[:n], dtype=_U32, out=sums[1:])
    found = {}
    for k in range(spec.char_min, min(spec.char_max, n) + 1):
        found[k] = (sums[k:] - sums[:-k]) * down[: n - k + 1] + _family(k)
    if spec.words or spec.word_pairs:
        spaces = (points == 32).nonzero()[0]
        start = spaces[:-1] + 1
        words = (sums[spaces[1:]] - sums[start]) * down[start]
        if spec.words:
            found[_WORD] = words + _family(_WORD)
        if spec.word_pairs and len(words) > 1:
            found[_PAIR] = words[:-1] * _U32(0xCC9E2D51) + words[1:] + _family(_PAIR)
    places, at = {}, 0
    for name, h in found.items():
        places[name] = slice(at, at + len(h))
        at += len(h)
    return _mixed(np.concatenate(list(found.values()))) if found else np.zeros(0, dtype=_U32), places


def text_hashes(text: str, spec: FeatureSpec = FeatureSpec()) -> np.ndarray:
    """The 32-bit hash of every feature of `text`, one per occurrence. A table of `2**bits` rows takes
    the low `bits` of each."""
    return _blocks(normalize(text, spec), spec)[0]


def counted(hashes: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """The table rows `hashes` fall on, in order and each once, and how many fall on each."""
    rows = hashes & _U32((1 << bits) - 1)
    rows.sort()
    new = np.ones(len(rows) + 1, dtype=bool)
    np.not_equal(rows[1:], rows[:-1], out=new[1:-1])
    first = new.nonzero()[0]  # the last is the end, not a row
    return rows[first[:-1]], first[1:] - first[:-1]


@lru_cache(maxsize=4)
def count_weights(n: int) -> np.ndarray:
    """`256 * (1 + ln count)` as an integer, for counts up to `n`: a feature seen twice counts for less
    than two. Whole numbers, so a sum of them is exact in any order."""
    a = np.array([0] + [round(256 * (1 + math.log(c))) for c in range(1, n + 1)], dtype=np.float64)
    a.setflags(write=False)
    return a


FAMILIAR_NGRAM = 4


def _familiar(hashes: np.ndarray, places: Mapping[int, slice], ngram: int) -> np.ndarray:
    """The hashes familiarity is judged on: character n-grams of one length, and words."""
    found = [hashes[places[k]] for k in (ngram, _WORD) if k in places]
    return np.concatenate(found) if found else np.zeros(0, dtype=_U32)


def familiar_hashes(text: str, spec: FeatureSpec = FeatureSpec(), ngram: int = FAMILIAR_NGRAM) -> np.ndarray:
    return _familiar(*_blocks(normalize(text, spec), spec), ngram)


# --- the file --------------------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Features(_Strict):
    hash: Literal["s1-ngram/1"]
    char_min: int = Field(ge=1, le=8)
    char_max: int = Field(ge=1, le=8)
    words: bool
    word_pairs: bool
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
    bias: list[float]


class _Familiarity(_Strict):
    ngram: int = Field(ge=1, le=8)
    bits: int = Field(ge=MIN_BITS, le=26)
    min_share: float = Field(ge=0.0, le=1.0)


class _Header(_Strict):
    question_id: str
    question: dict
    features: _Features
    table: _Table
    calibration: _Calibration
    familiarity: _Familiarity
    policy: dict
    training: dict


def check_features(spec: FeatureSpec) -> None:
    """Refuse (`ValueError`) a `FeatureSpec` no file can hold, or one that leaves nothing to judge
    familiarity on."""
    try:
        _Features.model_validate({"hash": HASH_RULE, **asdict(spec)})
    except ValidationError as e:
        raise ValueError("features: " + "; ".join(pydantic_errors(e))) from None
    if spec.char_min > spec.char_max:
        raise ValueError("features: char_min is over char_max")
    if not spec.words and not spec.char_min <= FAMILIAR_NGRAM <= spec.char_max:
        raise ValueError(f"features: words, or character sequences of length {FAMILIAR_NGRAM}, are needed to tell a familiar text")


def _array_specs(table: _Table, familiarity: _Familiarity, outputs: int) -> list[tuple[str, str, tuple[int, ...]]]:
    """Every array of the file, in order: name, little-endian type and shape. The header decides them
    all, so nothing about them is taken from the file twice."""
    columns = table.linear + table.embedding
    out: list[tuple[str, str, tuple[int, ...]]] = [
        ("used", "|u1", ((1 << table.bits) // 8,)),
        ("weights", "|u1", (table.rows,)),
        ("table", "|i1", (table.rows, columns)),
        ("scales", "<f4", (columns,)),
        ("bias", "<f4", (outputs,)),
        ("seen", "|u1", ((1 << familiarity.bits) // 8,)),
    ]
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


def encode_compiled(header: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> bytes:
    """The bytes of a compiled file. The first line names the schema and the SHA-256 of everything
    after it; then the length of the header (4 bytes, little-endian), the header as JSON, and the
    arrays of `_array_specs`, one after another."""
    parsed = _Header.model_validate(dict(header))
    question = parse_wire_question(parsed.question)
    outputs = 1 if question.type == "noul" else len(classes_of(question))
    text = json.dumps(dict(header), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    parts = [len(text).to_bytes(4, "little"), text]
    for name, dtype, shape in _array_specs(parsed.table, parsed.familiarity, outputs):
        a = np.asarray(arrays[name])
        if a.shape != shape:
            raise ValueError(f"{name} must have the shape {shape}, got {a.shape}")
        parts.append(a.astype(dtype, casting="same_kind").tobytes())
    body = b"".join(parts)
    return f"{COMPILED_SCHEMA} {hashlib.sha256(body).hexdigest()}\n".encode("ascii") + body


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
    model_served: str
    policy_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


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
        self.training: dict[str, Any] = header.training
        self.size_bytes = len(data)
        self.features = FeatureSpec(**header.features.model_dump(exclude={"hash"}))
        self.policy = _checked_policy(header, self.question.type, self.name, path)
        outputs = 1 if self.primitive == "noul" else len(self.classes)
        arrays = _checked_arrays(body, _array_specs(header.table, header.familiarity, outputs), path)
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
        self._seen, self._seen_mask = arrays["seen"], _U32((1 << header.familiarity.bits) - 1)
        self._ngram, self.min_familiarity = header.familiarity.ngram, header.familiarity.min_share
        self._counts = count_weights((self.features.max_chars + 2) * 10)

    def _read(self, state: StateValue) -> tuple[np.ndarray, float]:
        """A state's hashes, and the share of the ones familiarity is judged on that training had."""
        hashes, places = _blocks(normalize(canonical_state(state), self.features), self.features)
        h = _familiar(hashes, places, self._ngram) & self._seen_mask
        if not len(h):
            return hashes, 0.0
        hits = (self._seen[h >> _U32(3)] >> (h & _U32(7)).astype(np.uint8)) & 1
        return hashes, int(np.count_nonzero(hits)) / len(h)

    def _scores(self, hashes: np.ndarray) -> np.ndarray:
        """The outputs before calibration."""
        rows, n = counted(hashes, self._bits)
        rows = self._row[rows]
        w = self._counts[n] * self._weights[rows]
        # Whole numbers under 2**53 throughout, so both products are exact in any order of summing.
        length = math.sqrt(float(w @ w)) or 1.0
        x = (w @ self._table[rows].astype(np.float64)) * self._scales / length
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
        hashes, _ = self._read(state)
        return self._scores(hashes) if len(hashes) else self._bias.copy()

    def familiarity(self, state: StateValue) -> float:
        """The share of the text's 4-character sequences and words that the training texts had. Under
        `min_familiarity` the model does not answer."""
        return self._read(state)[1]

    def _answer(self, hashes: np.ndarray) -> dict[str, Any]:
        z = self._scores(hashes) / self._temperature + self._shift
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
        hashes, share = self._read(state)
        if share < self.min_familiarity or not len(hashes):
            raise UnfamiliarInputError(
                f"unfamiliar input: {share:.0%} of its text was seen in training, under the {self.min_familiarity:.0%} this model needs to answer"
            )
        return self._answer(hashes)

    def decide(self, state: StateValue) -> CompiledDecision:
        """The answer and what the policy inside the file does with it. An unfamiliar text is escalated."""
        hashes, share = self._read(state)
        shown = dict(familiarity=round(share, _DECIMALS), model_served=self.name, policy_sha256=self._policy_sha256)
        if share < self.min_familiarity or not len(hashes):
            return CompiledDecision("ESCALATE", True, "unfamiliar", None, None, **shown)
        answer = self._answer(hashes)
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


def load_compiled(path: str | Path) -> CompiledModel:
    """The model in `path`, checked first: a file that is damaged, cut short, too large or not one that
    `s1 compile` could have written is a `CompiledModelError` (a `ValueError`) naming the file. Nothing
    in a file is executed."""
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
    header = read_json_bytes(data[start + 4 : start + 4 + size], path, CompiledModelError)
    return header, memoryview(data)[start + 4 + size :], digest


def _checked_header(doc: object, path: str | Path) -> tuple[_Header, QuestionModel]:
    if not isinstance(doc, dict):
        raise CompiledModelError(f"{path}: the header must be a JSON object")
    problem = _row_surrogate_problem(doc)
    if problem is not None:
        raise CompiledModelError(f"{path}: {problem}")
    try:
        header = _Header.model_validate(doc)
    except ValidationError as e:
        raise CompiledModelError(f"{path}: " + "; ".join(pydantic_errors(e))) from None
    t, f = header.table, header.features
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
    if f.char_min > f.char_max:
        raise CompiledModelError(f"{path}: features.char_min is over features.char_max")
    if t.linear not in (0, outputs) or t.linear + t.embedding == 0:
        raise CompiledModelError(f"{path}: table.linear must be {outputs}, or 0 beside an embedding")
    if any(not 1 <= w <= MAX_COLUMNS for w in t.hidden) or (t.hidden and not t.embedding):
        raise CompiledModelError(f"{path}: table.hidden must hold widths from 1 to {MAX_COLUMNS}, beside an embedding")
    if any(abs(b) > 1e6 for b in header.calibration.bias):
        raise CompiledModelError(f"{path}: calibration.bias is out of range")
    return header, question


def _checked_policy(header: _Header, primitive: str, name: str, path: str | Path) -> PolicyEntry:
    """The embedded policy, which leaves out the model's name: the name is made from the file's hash."""
    if {"model_served", "policy_sha256", "created_at"} & set(header.policy):
        raise CompiledModelError(f"{path}: policy must leave out model_served, policy_sha256 and created_at")
    row = {**header.policy, "model_served": name, "created_at": ""}
    try:
        _PolicyRow.model_validate(row)
        policy = PolicyEntry(**row)
        check_policy(policy)
    except ValidationError as e:
        raise CompiledModelError(f"{path}: policy: " + "; ".join(pydantic_errors(e))) from None
    except ValueError as e:
        raise CompiledModelError(f"{path}: {e}") from None
    if (policy.question_id, policy.primitive) != (header.question_id, primitive):
        raise CompiledModelError(f"{path}: the policy is for another question than the model")
    if policy.calibrated:
        raise CompiledModelError(f"{path}: the policy must route the model's own answers (calibrated: false)")
    return policy


def _checked_arrays(body: memoryview, specs: list[tuple[str, str, tuple[int, ...]]], path: str | Path) -> dict[str, np.ndarray]:
    sizes = [np.dtype(dtype).itemsize * math.prod(shape) for _, dtype, shape in specs]
    if len(body) != sum(sizes):
        raise CompiledModelError(f"{path}: holds {len(body)} bytes of arrays, and its header describes {sum(sizes)}")
    out, at = {}, 0
    for (name, dtype, shape), size in zip(specs, sizes):
        a = np.frombuffer(body[at : at + size], dtype=dtype).reshape(shape)
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise CompiledModelError(f"{path}: {name} holds a number that is not finite")
        out[name], at = a, at + size
    return out
