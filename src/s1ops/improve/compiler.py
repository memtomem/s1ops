"""Compile one question and its labeled examples into a small model (`s1 compile`).

The one place where s1ops trains a model. `compile_question` takes a question and the labeled rows
`s1 probe` reads, and gives the bytes of one file that answers the question on a CPU
(`runtime/compiled.py`), with the policy that says which of its answers to accept and the
`s1-training-manifest/1` of every item it has seen.

What it does, in order:

1. Keeps labels aside for the certificate: the `certify_rows` given for it, best drawn from live
   traffic, or else a random part of the labeled rows. Nothing after this step reads them until 4.
2. Trains on the larger part (`improve/recipe.py`, the one place that decides how a model is trained), with each
   answer's own description as one more example, the unlabeled texts, and another model's answers to
   them when they are given (`teacher`).
3. Calibrates on the answers that models trained without a row gave to it (cross-fitting), so no
   label is spent on calibration alone. The same answers choose the penalty. A fifth of
   `certify_rows`, drawn at random, then corrects the calibration for the mix of answers it shows. It also learns what an ordinary text looks like.
4. Writes the model, reads it back and lets it answer the other part, whose labels nothing before
   this step has used: `tune_policy(certify=...)` picks the threshold on those answers. If no
   threshold can be certified, the policy escalates everything and `summary["labels_needed"]` says
   how many labels to plan for.

The same rows, options, seed and library versions give the same bytes; without a seed a fresh one is drawn
and written into the file. Training is floating point, so another machine or version may give a slightly
different file.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from s1ops.contracts.questions import QuestionModel, question_id
from s1ops.contracts.records import MODEL_NAME, Record, RecordError, as_records, build_record, canonical_state, label_problem, select, short_repr, state_sha256
from s1ops.contracts.schemas import PolicyEntry
from s1ops.eval.metrics import noul_routed_label
from s1ops.improve.policy import CERTIFY_MIN_BUDGET
from s1ops.improve.recipe import DIRECTION_LABELS, FEW_LABELS, OPTION_WEIGHT, PENALTIES, RECIPE, TEACHER_WEIGHT, Trained, learn_directions, train
from s1ops.improve.trainset import TrainingItem, TrainingManifest, _item_order
from s1ops.improve.tune import tune_policy
from s1ops.monitor.runner import check_questions, check_states, probe_tasks, row_questions
from s1ops.runtime.compiled import (
    HASH_RULE,
    MAX_COLUMNS,
    MAX_COUNT,
    MAX_FIELDS,
    PAIR_OVERALL,
    PAIR_VALUES,
    SIGNALS,
    SURPRISE_STEPS,
    UNFAMILIAR,
    CompiledModel,
    FeatureSpec,
    by_length,
    check_features,
    classes_of,
    count_weights,
    counted,
    encode_compiled,
    field_hash,
    pair_sides,
    pair_values,
    surprise,
    text_hashes,
    traffic_bins,
)

MAX_BYTES = 10_000_000
"""The largest file `compile_question` writes unless told otherwise."""
MIN_LABELS = 20
FOLDS = 5
_MANY_LABELS = 5000
_CORRECT_SHARE = 0.2
_MIX_ROWS = 10
_TABLE_BITS = 18
_SURPRISE_BITS = 18
_LENGTH_BINS = 8
_TAIL, _QUANTILES = 256, 64


class CompileError(ValueError):
    """The question or the rows cannot be compiled into a model. The message never shows a state."""


# --- features of a set of texts ----------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureTable:
    """Which rows of the hashed table the training texts use, and the weight of each (rarer: heavier)."""

    bits: int
    used: np.ndarray
    """The rows some text uses, ascending. Column `j` of `matrix` is row `used[j]`."""
    weights: np.ndarray
    """1..255 for each used row."""
    unseen_weight: int

    @classmethod
    def of(cls, hashes: Sequence[np.ndarray], bits: int) -> FeatureTable:
        rows = np.concatenate([counted(h, bits)[0] for h in hashes])
        used, texts = np.unique(rows, return_counts=True)
        n = len(hashes)
        most = math.log(1 + n) + 1
        idf = np.log((1 + n) / (1 + texts)) + 1
        return cls(bits, used, np.maximum(np.rint(idf * (255 / most)), 1).astype(np.uint8), 255)

    def matrix(self, hashes: Sequence[np.ndarray]):
        """One row of length 1 for each text, as the runtime weighs it. A feature outside the table is
        left out but counts towards the length, as it does there."""
        from scipy.sparse import csr_matrix

        place = np.full(1 << self.bits, -1, dtype=np.int64)
        place[self.used] = np.arange(len(self.used))
        table = count_weights()
        starts, columns, values = [0], [], []
        for h in hashes:
            rows, n = counted(h, self.bits)
            at = place[rows]
            known = at >= 0
            w = table[np.minimum(n, MAX_COUNT)] * np.where(known, self.weights[np.where(known, at, 0)], self.unseen_weight)
            columns.append(at[known])
            values.append(w[known] / (math.sqrt(float(w @ w)) or 1.0))
            starts.append(starts[-1] + int(known.sum()))
        if not hashes:
            return csr_matrix((0, len(self.used)))
        return csr_matrix((np.concatenate(values), np.concatenate(columns), np.array(starts)), shape=(len(hashes), len(self.used)))


def learn_familiar(hashes: Sequence[np.ndarray], refuse: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The header fields and arrays that tell an ordinary text from a strange one, from ordinary texts
    alone. A feature's surprise is `ln(2 N / (2 c + 1))` when `c` of `N` texts have it. Each text is
    judged by the counts of the others, so none has to be kept out."""
    N = len(hashes)
    distinct = len(np.unique(np.concatenate(list(hashes))))
    bits = min(_SURPRISE_BITS, max(12, math.ceil(math.log2(4 * distinct))))
    mask = np.uint32((1 << bits) - 1)
    count = np.zeros(1 << bits, dtype=np.int64)
    for h in hashes:
        count[np.unique(h & mask)] += 1
    # Entry c + 1 is for a count of c; the first, for a count under 0, is never asked for.
    c = np.arange(-1, N + 1)
    steps = np.clip(np.rint(SURPRISE_STEPS * np.log(2 * N / np.maximum(2 * c + 1, 1))), 0, 255).astype(np.uint8)
    without = steps[count]  # each text's own features, had it not been counted
    raw = np.array([surprise(without, h) for h in hashes])
    size = np.array([len(h) for h in hashes])
    # The mean over a short text strays more, so centre and spread go by length.
    order = np.argsort(size, kind="stable")
    parts = [p for p in np.array_split(order, _LENGTH_BINS) if len(p) >= 20] or [order]
    lengths, centres, spreads = [], [], []
    for part in parts:
        length = int(np.median(size[part]))
        if lengths and length <= lengths[-1]:
            continue
        centre = float(np.median(raw[part]))
        lengths.append(length)
        centres.append(centre)
        spreads.append(max(1.4826 * float(np.median(np.abs(raw[part] - centre))), 0.05))
    z = np.sort([(r - by_length(n, lengths, centres)) / by_length(n, lengths, spreads) for r, n in zip(raw.tolist(), size.tolist())])
    at = np.unique(np.concatenate((np.linspace(0, N - 1, _QUANTILES).astype(np.int64), np.arange(max(0, N - _TAIL), N))))
    header = {
        "bits": bits,
        # With few texts even one stranger than all of them is only known to be among the strangest 1 in N + 1.
        "refuse": max(refuse, 1 / (N + 1)) if refuse > 0 else 0.0,
        "max_features": int(2 * size.max()),
        "lengths": lengths, "centres": centres, "spreads": spreads, "texts": N, "kept": len(at),
    }
    return header, {"surprise": steps[count + 1], "tail": z[at], "tail_ranks": at.astype(np.int32)}


def _pair_fields(states: Sequence[Any]) -> list[int] | None:
    """The hashes of the fields to compare, ascending, when every state is a pair of records with a field
    in common; else `None`. The `MAX_FIELDS` most frequent."""
    found: Counter[int] = Counter()
    for state in states:
        sides = pair_sides(state)
        if sides is None:
            return None
        found.update({field_hash(name) for name in sides[0]} & {field_hash(name) for name in sides[1]})
    names = sorted(found, key=lambda h: (-found[h], h))[:MAX_FIELDS]
    return sorted(names) or None


def near_copies(texts_hashes: Sequence[np.ndarray], *, alike: float = 0.7, seed: int = 0) -> np.ndarray:
    """A family number for each text: two texts sharing at least `alike` of their hashes (Jaccard) are
    put in one family, by MinHash candidates that are then checked. A pair can be missed, but not two texts
    of the same hashes."""
    n = len(texts_hashes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    sets = [np.unique(h) for h in texts_hashes]
    full = [i for i in range(n) if len(sets[i])]
    # Below only neighbours of a candidate group are compared, so many texts made from one template can stand
    # between a text and its exact copy.
    first: dict[bytes, int] = {}
    for i in full:
        parent[i] = first.setdefault(hashlib.sha256(sets[i].tobytes()).digest(), i)
    if full:
        joined = np.concatenate([sets[i] for i in full]).astype(np.uint64)
        starts = np.cumsum([0] + [len(sets[i]) for i in full])[:-1]
        rng = np.random.default_rng([seed, 1])
        bands, width = 12, 3
        mult = rng.integers(1, 2**31, size=(bands, width), dtype=np.uint64) * np.uint64(2) + np.uint64(1)
        add = rng.integers(0, 2**32, size=(bands, width), dtype=np.uint64)
        for band in range(bands):
            keys = np.stack([
                np.minimum.reduceat(((joined * mult[band, j] + add[band, j]) & np.uint64(0xFFFFFFFF)), starts) for j in range(width)
            ], axis=1)
            _, group = np.unique(keys, axis=0, return_inverse=True)
            group = np.asarray(group).reshape(-1)
            order = np.argsort(group, kind="stable")
            for a, b in zip(order[:-1], order[1:]):
                if group[a] != group[b]:
                    continue
                i, j = full[a], full[b]
                if find(i) == find(j):
                    continue
                both = len(np.intersect1d(sets[i], sets[j], assume_unique=True))
                if both >= alike * (len(sets[i]) + len(sets[j]) - both):
                    parent[max(find(i), find(j))] = min(find(i), find(j))
    return np.array([find(i) for i in range(n)])


def _drawn(n: int, share: float, rng: np.random.Generator) -> np.ndarray:
    """Which of `n` rows are in a random draw of `share` of them. Every row has the same chance, whatever its
    copies: leaving a text out for being frequent would certify the policy on other texts than it will see."""
    out = np.zeros(n, dtype=bool)
    out[rng.permutation(n)[: int(round(share * n, 6))]] = True
    return out


def _targets(y: np.ndarray, classes: int, primitive: str) -> np.ndarray:
    """Targets of 0 and 1: a column for each answer, and for a noul the one of `true`."""
    Y = np.eye(classes)[y]
    return Y[:, 1:] if primitive == "noul" else Y


def kept_at_most(error_budget: float) -> int:
    """The most labels worth keeping for the certificate. With this many, accepted answers at the budget hold
    about 150 errors, so chance moves their error rate by about an eighth of the budget; the rest train."""
    return max(2000, math.ceil(150 / error_budget))


def _folds(families: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """A fold for each row, whole families together, the largest families placed first."""
    names, sizes = np.unique(families, return_counts=True)
    order = rng.permutation(len(names))
    order = order[np.argsort(-sizes[order], kind="stable")]
    load, fold_of = [0] * k, {}
    for i in order:
        f = load.index(min(load))
        fold_of[names[i]] = f
        load[f] += int(sizes[i])
    return np.array([fold_of[f] for f in families])


# --- calibration -------------------------------------------------------------------------------------


def _log_loss(z: np.ndarray, Y: np.ndarray, primitive: str) -> tuple[float, np.ndarray]:
    """The summed log loss of the outputs `z` against `Y`, and the probabilities they give."""
    if primitive == "noul":
        return float((np.logaddexp(0.0, z) - Y * z).sum()), 0.5 * (1.0 + np.tanh(0.5 * z))
    top = z.max(axis=1, keepdims=True)
    e = np.exp(z - top)
    total = e.sum(axis=1, keepdims=True)
    return float((np.log(total) + top).sum() - (Y * z).sum()), e / total


def _calibrate(Z: np.ndarray, Y: np.ndarray, primitive: str) -> tuple[float, np.ndarray, float]:
    """The temperature and shifts that make `Z / T + shift` fit `Y` best, the shifts held near 0, and how
    badly it then fits (the mean log loss)."""
    from scipy.optimize import minimize

    k = Z.shape[1]

    def loss(v: np.ndarray) -> tuple[float, np.ndarray]:
        scale = math.exp(v[0])
        value, P = _log_loss(scale * Z + v[1:], Y, primitive)
        R = P - Y
        return value + float(0.5 * (v[1:] ** 2).sum() + 0.05 * v[0] ** 2), np.r_[(R * Z).sum() * scale + 0.1 * v[0], R.sum(axis=0) + v[1:]]

    v = minimize(loss, np.zeros(k + 1), jac=True, method="L-BFGS-B", bounds=[(-5.0, 5.0)] + [(-20.0, 20.0)] * k).x
    return math.exp(-v[0]), v[1:], _log_loss(math.exp(v[0]) * Z + v[1:], Y, primitive)[0] / len(Z)


def _mix_shift(trained: np.ndarray, live: np.ndarray, classes: int, primitive: str) -> np.ndarray:
    """What the calibrated outputs gain when the answers come in another mix than in training:
    `ln(live share / training share)` of each answer (Bayes' rule), and nothing is fitted. The live rows
    are few, so their shares lean on the training ones as if by ten more rows an answer.

    Shifts fitted freely on the live rows were worse: with a few rows an answer they follow chance."""
    before = np.bincount(trained, minlength=classes) + 1.0
    before /= before.sum()
    after = np.bincount(live, minlength=classes) + _MIX_ROWS * classes * before
    moved = np.log(after / after.sum() / before)
    return np.array([moved[1] - moved[0]]) if primitive == "noul" else moved


def _temper(Z: np.ndarray, moved: np.ndarray, Y: np.ndarray, primitive: str) -> float:
    """The temperature that makes `Z / T + moved` fit `Y` best, held near 1: one number, from few rows."""
    from scipy.optimize import minimize_scalar

    def loss(v: float) -> float:
        return _log_loss(Z * math.exp(-v) + moved, Y, primitive)[0] + 2.5 * v * v

    return math.exp(float(minimize_scalar(loss, bounds=(-3.0, 3.0), method="bounded").x))


# --- the compiler ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CompileResult:
    """What `compile_question` made. `data` is the file; `model` is that file, already loaded."""

    data: bytes = field(repr=False)
    model: CompiledModel
    policy: PolicyEntry
    """The policy inside the file, for `save_policies`. Its `source_sha256` is the hash of `records_jsonl`."""
    manifest: TrainingManifest = field(repr=False)
    """Every item the compiler saw, so `--training-manifest` refuses to judge the model on one. Items
    without a label are among `inherited_items`."""
    records: list[dict[str, Any]] = field(repr=False)
    """The model's `s1-record/1` rows for the labels kept aside: what the policy was certified on."""
    summary: dict[str, Any]

    @property
    def records_jsonl(self) -> str:
        """`records` as a file's text, which `s1 policy check --tuned-on` takes."""
        return _jsonl(self.records)

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            f.write(self.data)


def _asking(rows: Sequence[Mapping[str, Any]], name: str | None) -> list[tuple[int, Mapping[str, Any]]]:
    """The rows that ask the question `name`, each with its number: all but those whose `questions` leave it out."""
    out = []
    for i, row in enumerate(rows, start=1):
        asked = row_questions(row, i)
        if asked is not None and name is None:
            raise CompileError(f"row {i}: has 'questions'; pass name, the question's name in them")
        if asked is None or name in asked:
            out.append((i, row))
    return out


def _label(row: Mapping[str, Any], number: int, name: str | None, question: QuestionModel) -> Any:
    if "label" in row and "labels" in row:
        raise CompileError(f"row {number}: carry 'label' or 'labels', not both")
    label = row.get("label")
    if row.get("labels") is not None:
        if not isinstance(row["labels"], Mapping):
            raise CompileError(f"row {number}: 'labels' must be an object, got {type(row['labels']).__name__}")
        if name is None:
            raise CompileError(f"row {number}: has 'labels' by question name; pass name, the question's name in them")
        label = row["labels"].get(name)
    problem = label_problem(question.type, label, classes_of(question))
    if problem is not None:
        raise CompileError(f"row {number}: {problem}")
    return label


_OPTIONS = {
    "error_budget": (CERTIFY_MIN_BUDGET, 1.0, f"in [{CERTIFY_MIN_BUDGET:g}, 1)"),
    "certify": (0.5, 1.0, "a confidence level in [0.5, 1), such as 0.95"),
    "certify_share": (0.05, 0.9, "in [0.05, 0.9)"),
    "refuse_share": (0.0, 0.5, "in [0, 0.5)"),
    "seed": (0, 2**63, "an integer from 0 to 2**63 - 1"),
}


def check_option(name: str, value: object) -> None:
    """Refuse (`CompileError`, starting with `name`) a value `compile_question` does not take."""
    low, high, shown = _OPTIONS[name]
    kinds = int if name == "seed" else (int, float)
    if isinstance(value, bool) or not isinstance(value, kinds) or not low <= value < high:
        raise CompileError(f"{name} must be {shown}, got {short_repr(value)}")


def _bits_for(hashes: Sequence[np.ndarray], columns: int, room: int) -> int:
    """The largest table, up to 2**`_TABLE_BITS` rows, whose used rows fit in `room` bytes."""
    every = np.unique(np.concatenate(list(hashes)))
    for bits in range(_TABLE_BITS, 9, -1):
        used = len(np.unique(every & np.uint32((1 << bits) - 1)))
        if used * (columns + 1) + (1 << bits) // 8 <= room:
            return bits
    raise CompileError("max_bytes is too small for a model of this question")


def compile_question(
    question: QuestionModel | Mapping[str, Any],
    rows: Iterable[Mapping[str, Any]],
    *,
    unlabeled: Iterable[Mapping[str, Any]] = (),
    teacher: Iterable[Record | Mapping[str, Any]] = (),
    helper: Callable[[list[str]], np.ndarray] | None = None,
    certify_rows: Iterable[Mapping[str, Any]] | None = None,
    name: str | None = None,
    error_budget: float = 0.05,
    certify: float = 0.95,
    certify_share: float = 0.4,
    refuse_share: float = 0.01,
    seed: int | None = None,
    max_bytes: int = MAX_BYTES,
    features: FeatureSpec = FeatureSpec(),
    source_sha256: str | None = None,
) -> CompileResult:
    """Compile `question` into a model that answers it on a CPU, from labeled `rows`.

    `rows` are the states rows `s1 probe` reads: `item_id`, `state` (a string, or a JSON object or
    array), an optional `dataset`, and a `label`, or `labels` by question name with this question's
    `name`. A row whose `questions` leave this one out is not read. A row without a label, and every row of `unlabeled`, shows which words go together (with up to
    `DIRECTION_LABELS` labels), how rare each is, and what an ordinary text looks like. `teacher` holds
    one other model's records of this question (`s1 probe` writes them) on rows without a label: the new
    model learns from its probabilities, and is judged on your labels alone. Whether that model's terms allow it is yours to check.
    `helper` gives each of a list of texts a vector of numbers, such as the mean of its words' vectors from
    a language package you have. It is asked while compiling only, with up to `DIRECTION_LABELS` labels to train on
    and not for pairs of records, and is worth the most when labels are fewest; the file neither holds nor needs it.

    - `certify_rows`: labeled rows, every one with a label, drawn at random from the texts the model will
      see. Four fifths of them give the certificate and the rest correct the calibration; none is
      trained on. Then all of `rows` is for training.
    - `error_budget`: at most this share of accepted answers may be wrong, shown at the confidence
      level `certify` on labels kept aside for it (`certify_threshold`).
    - `certify_share`: without `certify_rows`, the share of the labels kept aside for the certificate, up
      to `kept_at_most(error_budget)` labels. They are drawn at random, and
      copies of them in the rest are trained on: as often as live texts repeat, that is what the model
      will meet. A file in which copies were added holds more of them, and its certificate promises too much.
    - `refuse_share`: about this share of ordinary texts is refused as unfamiliar; with N texts to learn
      from, at least 1 in N + 1. 0 refuses only a text with nothing to read, or far longer than any
      seen, and for a model of pairs a pair without a field to compare.
    - `seed` decides the splits. Leave it out: a fresh one is drawn and kept in `summary["seed"]` and the file, and
      giving that one again repeats the file. The certificate rests on a draw that has nothing to do with the
      rows. Rows are drawn in item order, so one seed always takes the same places in it: where ids sort by source,
      a seed that is the same for every file certified too much up to three times as often as promised.
    - `max_bytes` bounds the file. `features` is what is read from a text.
    - `source_sha256`: the hash of the file the rows came from, for the manifest; computed from the
      rows when it is not given.

    The certificate holds for texts drawn as the rows it was given on, labeled as those were, and for one try:
    compiling again until one passes, with other options, seeds or labels, is a choice it does not count.
    """
    if isinstance(question, Mapping):
        question = dict(question)
    task = _question(question)
    qid, primitive, classes = question_id(task), task.type, classes_of(task)
    if not 2 <= len(classes) <= MAX_COLUMNS:
        raise CompileError(f"the question must have from 2 to {MAX_COLUMNS} answers, got {len(classes)}")
    if seed is None:
        seed = secrets.randbelow(2**53)  # a number any JSON reader keeps whole
    for option, value in (
        ("error_budget", error_budget), ("certify", certify), ("certify_share", certify_share), ("refuse_share", refuse_share), ("seed", seed),
    ):
        check_option(option, value)
    if not isinstance(features, FeatureSpec):
        raise CompileError(f"features must be a FeatureSpec, got {type(features).__name__}")
    try:
        check_features(features)
    except ValueError as e:
        raise CompileError(str(e)) from None
    # As a command hands them over: `0` and `0.0` are two fingerprints.
    error_budget, certify = float(error_budget), float(certify)
    certify_share, refuse_share = float(certify_share), float(refuse_share)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise CompileError(f"max_bytes must be a positive integer, got {short_repr(max_bytes)}")

    if source_sha256 is not None and not (isinstance(source_sha256, str) and re.fullmatch("[0-9a-f]{64}", source_sha256)):
        raise CompileError("source_sha256 must be 64 lowercase hex characters")

    given, extra = list(rows), list(unlabeled)
    try:
        check_states(given)
        asking = _asking(given, name)
    except ValueError as e:
        raise CompileError(str(e)) from None
    given = [r for _, r in asking]
    try:
        check_states(extra)
    except ValueError as e:
        raise CompileError(f"unlabeled: {e}") from None
    both = {(r.get("dataset", "default"), str(r["item_id"])) for r in given}
    for i, r in enumerate(extra, start=1):
        if (r.get("dataset", "default"), str(r["item_id"])) in both:
            raise CompileError(f"unlabeled: row {i} is the same item as one of rows")
    live = [] if certify_rows is None else list(certify_rows)
    try:
        check_states(live)
        live_asking = _asking(live, name)
        live_labels = [_label(row, i, name, task) for i, row in live_asking]
    except ValueError as e:
        raise CompileError(f"certify_rows: {e}") from None
    live = [r for _, r in live_asking]
    if certify_rows is not None and not live:  # else the certificate would quietly come from `rows`
        raise CompileError("certify_rows: no row asks this question")
    both |= {(r.get("dataset", "default"), str(r["item_id"])) for r in extra}
    for (i, r), label in zip(live_asking, live_labels):
        if label is None:
            raise CompileError(f"certify_rows: row {i} has no label; leaving some out would make the rest no random draw")
        if (r.get("dataset", "default"), str(r["item_id"])) in both:
            raise CompileError(f"certify_rows: row {i} is the same item as one of the other rows")
    labels = [_label(row, i, name, task) for i, row in asking]
    # In item order, so the order of the file changes nothing.
    keyed = [((r.get("dataset", "default"), str(r["item_id"])), r["state"], y) for r, y in zip(given, labels)]
    keyed += [((r.get("dataset", "default"), str(r["item_id"])), r["state"], None) for r in extra]
    is_live = {(r.get("dataset", "default"), str(r["item_id"])) for r in live}
    keyed += [((r.get("dataset", "default"), str(r["item_id"])), r["state"], label) for r, label in zip(live, live_labels)]
    keyed.sort(key=lambda row: _item_order(row[0]))
    labeled, blank = [row for row in keyed if row[2] is not None], [row for row in keyed if row[2] is None]
    n = len(labeled)
    if n - len(live) < MIN_LABELS:
        beside = " beside the ones to certify on" if live else ""
        raise CompileError(f"at least {MIN_LABELS} labeled rows are needed to train and check a model, got {n - len(live)}{beside}")
    index = {c: i for i, c in enumerate(classes)}
    y = np.array([index[row[2]] for row in labeled])
    taught_by, taught = _taught(teacher, qid, primitive, classes, {row[0]: row[1] for row in blank}, {row[0] for row in labeled})
    rows_all = labeled + blank
    hashes = [text_hashes(canonical_state(row[1]), features) for row in rows_all]
    if any(len(h) == 0 for h in hashes[:n]):
        empty = sum(len(h) == 0 for h in hashes[:n])
        raise CompileError(f"{empty} labeled row(s) hold no text once punctuation is taken out; leave them out")

    draw = np.random.default_rng([seed, 2])
    corrects = np.zeros(0, dtype=np.int64)
    if live:
        held = np.array([row[0] in is_live for row in labeled])
        kept = np.flatnonzero(held)
        few = _drawn(len(kept), _CORRECT_SHARE, draw)
        corrects, kept = kept[few], kept[~few]
    else:
        held = _drawn(n, min(certify_share, kept_at_most(error_budget) / n), draw)
        kept = np.flatnonzero(held)
    fit = np.flatnonzero(~held)
    if len(np.unique(y[fit])) < 2:
        raise CompileError("the rows to train on hold only one label; label examples of the other answers too")
    # Nothing the model is made from may hang on a kept row, not even to leave a copy of one out: the certificate
    # would then be given on the texts the model has not met, and fresh ones hold the others too.
    more = np.array([i for i in range(n, len(rows_all)) if len(hashes[i])], dtype=np.int64)
    asked = np.array([i for i in more if rows_all[i][0] in taught], dtype=np.int64)

    # Not from the rows kept for the certificate: one field, or one text among them, would change the model.
    fields = _pair_fields([rows_all[i][1] for i in [*fit, *more]])
    outputs = 1 if primitive == "noul" else len(classes)
    options = [text_hashes(t, features) for t in _descriptions(task)] if fields is None else []
    options = options if all(len(h) for h in options) else []
    learn = [hashes[i] for i in [*fit, *asked]]
    learn[len(fit) : len(fit)] = options
    background = [hashes[i] for i in [*fit, *more]]
    familiar, familiar_arrays = learn_familiar(background, refuse_share)
    spare = 100_000 + (4 * outputs * (PAIR_VALUES * len(fields) + PAIR_OVERALL) if fields else 0)
    table = FeatureTable.of(background + options, _bits_for(background + options, outputs, max_bytes - spare - (1 << familiar["bits"])))
    pairs = None
    if fields is not None:
        places = {name: i for i, name in enumerate(fields)}
        empty = [0.0] * (PAIR_VALUES * len(fields) + PAIR_OVERALL)
        pairs = {}
        for i in [*fit, *more, *corrects]:
            sides = pair_sides(rows_all[i][1])  # None only for one of `corrects`
            pairs[int(i)] = (None if sides is None else pair_values(sides, places, features)) or empty

    def columns(texts: Sequence[np.ndarray], rows: Iterable[int]):
        X = table.matrix(texts)
        return X if pairs is None else _beside(X, [pairs[int(i)] for i in rows])

    X = columns(learn, [*fit, *asked])
    Y = _targets(np.concatenate((y[fit], np.arange(len(options)))), len(classes), primitive)
    if len(asked):
        told = np.array([taught[rows_all[i][0]] for i in asked])
        Y = np.concatenate((Y, told[:, 1:] if primitive == "noul" else told))
    weight = np.repeat([1.0, OPTION_WEIGHT, TEACHER_WEIGHT], [len(fit), len(options), len(asked)])

    # The labels are not read here, so every fold can share what this finds.
    m = len(fit)
    directions = None
    if pairs is None and m <= DIRECTION_LABELS and (len(more) >= 50 or helper is not None):
        texts = [canonical_state(rows_all[i][1]) for i in [*more, *fit]]
        directions = learn_directions(table.matrix([hashes[i] for i in [*more, *fit]]), seed, None if helper is None else _vectors(helper, texts))

    # Each labeled row is scored by a model that saw neither it nor a near copy of it. With very many
    # labels one held-out fold says enough.
    penalties = PENALTIES if m >= FEW_LABELS else PENALTIES[-1:]
    options_for = dict(primitive=primitive, directions=directions, seed=seed)
    families = near_copies([hashes[i] for i in [*fit, *asked]], seed=seed)
    folds = _folds(families[:m], FOLDS, np.random.default_rng([seed, 3]))
    fold_of = dict(zip(families[:m].tolist(), folds.tolist()))
    group = np.array([*folds, *[-1] * len(options), *(fold_of.get(f, -1) for f in families[m:].tolist())])
    out_of_fold, scored = np.zeros((len(penalties), m, outputs)), np.zeros(m, dtype=bool)
    for f in range(1 if m > _MANY_LABELS else FOLDS):
        out, rest = np.flatnonzero(folds == f), np.flatnonzero(group != f)
        if len(out) == 0 or len(np.unique(y[fit][folds != f])) < 2:
            continue
        for i, part in enumerate(train(X[rest], Y[rest], weight=weight[rest], penalties=penalties, **options_for)):
            out_of_fold[i, out] = _apply(part, X[out])
        scored[out] = True
    if not scored.any():
        raise CompileError("too few different texts to calibrate the model; add labeled rows")
    fits = [_calibrate(Z[scored], Y[:m][scored], primitive) for Z in out_of_fold]
    best = min(range(len(fits)), key=lambda i: fits[i][2])
    temperature, shift, _ = fits[best]
    trained = train(X, Y, weight=weight, penalties=penalties[: best + 1], **options_for)[-1]  # by the same path as the folds'
    if len(corrects):
        # These rows are apart from the certificate's, and only they: a mix counted on the certificate's own
        # labels would move the model towards the very labels it is then judged on.
        Z = _apply(trained, columns([hashes[i] for i in corrects], corrects)) / temperature + shift
        moved = _mix_shift(y[fit], y[corrects], len(classes), primitive)
        again = _temper(Z, moved, _targets(y[corrects], len(classes), primitive), primitive)
        temperature, shift = min(max(temperature * again, 1e-3), 1e3), shift / again + moved
    items = tuple(TrainingItem(row[0][0], row[0][1], qid, row[2]) for row in labeled)
    others = tuple(row[0] for row in blank)
    training = {
        "recipe": RECIPE,
        "seed": seed,
        "labeled": n,
        "trained_on": len(fit),
        "certified_on": len(kept),
        "certify_rows": len(live),
        "unlabeled": len(others),
        "labels": {_key(c): int((y == i).sum()) for i, c in enumerate(classes)},
        "near_copy_families": int(len(np.unique(families[:m]))),
        "answer_descriptions": len(options),
        "teacher": {"model": taught_by, "rows": len(asked)} if len(asked) else None,
        "helper": directions is not None and helper is not None,
        "penalty": penalties[best],
        "error_budget": error_budget,
        "certify": certify,
        "certify_share": certify_share,
        "refuse_share": refuse_share,
        "items_sha256": _items_sha256(items, others),
        "versions": _versions(),
    }
    header, arrays = _pack(task, qid, features, table, trained, fields, temperature, shift, training)
    header["familiarity"] = familiar
    arrays |= familiar_arrays

    def written(policy: PolicyEntry, traffic: dict[str, list[int]]) -> bytes:
        entry = {k: v for k, v in policy.to_dict().items() if k not in ("model_served", "policy_sha256", "created_at")}
        return encode_compiled({**header, "traffic": traffic, "policy": entry}, arrays)

    # Certified on what the finished file answers, read back as any caller reads it. Its policy and its
    # traffic counts are not known yet, and no answer depends on them.
    bins = {"confidence": 16, "familiarity": 16, "answer": len(classes) + 1}
    draft = CompiledModel(written(
        PolicyEntry(question_id=qid, model_served="-", primitive=primitive, mode="error_budget", split="eval", n=1),
        {name: [1] + [0] * (size - 1) for name, size in bins.items()},
    ))
    traffic = {name: [0] * size for name, size in bins.items()}
    certified = []
    for i in kept:
        (dataset, item_id), state, label = labeled[i]
        decision = draft.decide(state)
        for signal, b in zip(SIGNALS, traffic_bins(decision, classes)):
            traffic[signal][b] += 1
        outcome = {"model_served": None, "error_code": UNFAMILIAR} if decision.answer is None else {"model_served": draft.name, "answer": decision.answer}
        certified.append(build_record(
            item_id=item_id, dataset=dataset, question_id=qid, primitive=primitive, model_requested=draft.name,
            state=state, label=label, **outcome,
        ))
    refused = sum(r["model_served"] is None for r in certified)
    if refused == len(certified):
        raise CompileError("every row kept to check the model is unfamiliar to it; add labeled rows, or set refuse_share to 0")
    (group,) = select(certified).groups
    policy = tune_policy(group, error_budget=error_budget, certify=certify, noul_routing="threshold")
    data = written(policy, traffic)
    model = CompiledModel(data)
    if len(data) > max_bytes:
        raise CompileError(f"the model takes {len(data)} bytes, over max_bytes {max_bytes}")

    # The file's name comes from its bytes, which hold the policy: only now do both have it.
    records = [{**r, "model_requested": model.name, "model_served": r["model_served"] and model.name} for r in certified]
    policy = replace(policy, model_served=model.name, source_sha256=hashlib.sha256(_jsonl(records).encode("utf-8")).hexdigest())
    if source_sha256 is None:
        source_sha256 = training["items_sha256"]
    manifest = TrainingManifest(
        checkpoint=model.name,
        split="compile",
        source_sha256=source_sha256,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        items=items,
        inherited_items=others,
    )
    metrics = policy.metrics_on_split
    # As the policy answers: a yes/no answer of exactly 0.5 is true.
    right = noul_routed_label(group.P, group.y)[1] if primitive == "noul" else group.P.argmax(axis=1) == group.y
    summary: dict[str, Any] = {
        "model": model.name,
        "question_id": qid,
        "primitive": primitive,
        "bytes": len(data),
        "labeled": n,
        "trained_on": len(fit),
        "certified_on": len(kept),
        "certify_rows": len(live),
        "unlabeled": len(others),
        "unfamiliar": refused,
        "accuracy": int(right.sum()) / group.n,
        "threshold": policy.threshold,
        "certified": policy.threshold is not None,
        "accepted": metrics["accepted"],
        "accepted_share": metrics["accepted"] / len(kept),
        "accepted_error": metrics["accepted_error"],
        "error_budget": error_budget,
        "certify": certify,
        "seed": seed,
    }
    if fields is not None:
        summary["pair_fields"] = len(fields)
    if len(asked):
        summary["teacher"] = training["teacher"]
    missing = [_key(c) for i, c in enumerate(classes) if not (y[fit] == i).any()]
    if missing:
        summary["answers_never_trained"] = missing
    if policy.threshold is None:
        summary |= _labels_needed(metrics["certificate"], group.n / len(kept))
    return CompileResult(data, model, policy, manifest, records, summary)


def _jsonl(records: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)


def _question(question: QuestionModel | Mapping[str, Any]) -> QuestionModel:
    """The question as `s1 probe` reads it, so both give it one `question_id`."""
    try:
        (task,) = probe_tasks({"question": question}, probe_mode=False)
        check_questions([task])
    except ValueError as e:
        raise CompileError(str(e)) from None
    if task.question.type == "choice" and "" in task.question.criteria:
        raise CompileError("an option of the question has an empty name")
    return task.question


def _descriptions(task: QuestionModel) -> list[str]:
    """What each option of a choice says of itself: its description, or its name without one."""
    if task.type != "choice":
        return []
    return [name if d is None else d if isinstance(d, str) else json.dumps(d, ensure_ascii=False) for name, d in task.criteria.items()]


def _taught(teacher, qid: str, primitive: str, classes: tuple, blank: Mapping[tuple, Any], labeled: set) -> tuple[str | None, dict]:
    """The model that gave the teacher's answers, and its probabilities in the order of `classes` by item.
    `blank` holds the states without a label, `labeled` the items with one."""
    model, out = None, {}
    try:
        for r in as_records(teacher):
            if r.model_served is None:
                continue
            if (r.question_id, r.primitive) != (qid, primitive) or set(r.classes) != set(classes):
                raise CompileError(f"teacher: the record on line {r.line} answers another question than {qid}")
            if not MODEL_NAME.fullmatch(r.model_served):  # it goes into the file, and could be anything, a text included
                raise CompileError(f"teacher: the model_served on line {r.line} is not a model name ({MODEL_NAME.pattern})")
            if model not in (None, r.model_served):
                raise CompileError(f"teacher: the records are by more than one model: {model} and {r.model_served}")
            model = r.model_served
            if r.item in labeled:
                continue  # its label says more
            if r.item not in blank:
                raise CompileError(f"teacher: the record on line {r.line} is of item {r.item}, which no row holds, so its text is not known")
            if r.item in out:
                raise CompileError(f"teacher: item {r.item} is answered twice")
            sha = r.raw.get("state_sha256")
            if sha is not None and sha != state_sha256(blank[r.item]):
                raise CompileError(f"teacher: the record on line {r.line} answered another text of item {r.item} than its row holds")
            by_class = dict(zip(r.classes, r.probs))
            out[r.item] = [by_class[c] for c in classes]
    except RecordError as e:
        raise CompileError(f"teacher: {e}") from None
    return model, out


def _vectors(helper: Callable[[list[str]], np.ndarray], texts: list[str]) -> np.ndarray:
    """The helper's vector of each text, made one long. A text it has nothing for may be all zeros."""
    V = np.asarray(helper(texts))
    if V.ndim != 2 or len(V) != len(texts) or V.shape[1] < 1 or V.dtype.kind not in "fiu" or not np.isfinite(V).all():
        raise CompileError(f"helper must return one row of finite numbers for each of the {len(texts)} texts, got {V.dtype} of the shape {V.shape}")
    V = V.astype(np.float32)
    length = np.linalg.norm(V, axis=1, keepdims=True)
    return V / np.where(length == 0, 1, length)


def _beside(X, pairs: list[list[float]]):
    """`X` with the comparisons of each row's pair of records as its last columns."""
    from scipy.sparse import csr_matrix, hstack

    return hstack([X, csr_matrix(np.array(pairs, dtype=float))], format="csr")


def _key(value: bool | int | str) -> str:
    return json.dumps(value) if isinstance(value, bool) else str(value)


def _labels_needed(certificate: Mapping[str, Any], answered: float) -> dict[str, Any]:
    """How many `certify_rows` to plan for, with the share of them that corrects the calibration and the ones the
    model does not answer (`answered` is the share it does): `None` when no threshold came near the budget, since
    more labels alone may never be enough then."""
    if certificate["nearest"] is not None:
        return {"labels_needed": math.ceil(round(certificate["nearest"]["records_needed"] / answered / (1 - _CORRECT_SHARE), 6))}
    return {
        "labels_needed": None,
        "note": f"No threshold came near the error budget, so more labels alone may not be enough. The least that can ever do is {certificate['min_accepted']} accepted answers, all of them right. A larger error budget, more training labels or a clearer question may help.",
    }


def _apply(part: Trained, X) -> np.ndarray:
    """`Trained` in floating point, as the runtime runs it."""
    x = np.asarray(X @ part.table)
    z = np.tile(np.asarray(part.bias, dtype=float), (X.shape[0], 1))
    if part.linear:
        z = z + x[:, : part.linear]
    h = x[:, part.linear :]
    for i, (weights, bias) in enumerate(part.layers):
        h = (h if i == 0 else np.maximum(h, 0.0)) @ weights + bias
    return z + h if part.layers else z


def _pack(task, qid, features, table, trained, fields, temperature, shift, training):
    """The header, all but its policy and what is learned from texts alone, and the arrays of a file."""
    every = np.asarray(trained.table, dtype=np.float64)
    values, compared = every[: len(table.used)], every[len(table.used) :]
    scales = np.abs(values).max(axis=0) / 127.0
    scales = np.where(scales == 0, 1.0, scales).astype(np.float32)
    used = np.zeros(1 << table.bits, dtype=np.uint8)
    used[table.used] = 1
    header = {
        "question_id": qid,
        "question": task.wire_dict(),
        "features": {"hash": HASH_RULE, **asdict(features)},
        "table": {
            "bits": table.bits, "rows": len(table.used), "linear": trained.linear, "embedding": values.shape[1] - trained.linear,
            "hidden": [int(w.shape[1]) for w, _ in trained.layers[:-1]], "unseen_weight": table.unseen_weight,
        },
        "calibration": {"temperature": temperature, "bias": [float(b) for b in shift]},
        "pair_fields": len(fields or ()),
        "training": training,
    }
    arrays = {
        "used": np.packbits(used, bitorder="little"),
        "weights": table.weights,
        "table": np.clip(np.rint(values / scales), -127, 127).astype(np.int8),
        "scales": scales,
        "bias": np.asarray(trained.bias, dtype=np.float32),
    }
    if fields:
        arrays |= {"pair_names": np.array(fields, dtype=np.uint32), "pair_table": compared.astype(np.float32)}
    for i, (weights, bias) in enumerate(trained.layers):
        arrays[f"layer{i}_w"] = np.asarray(weights, dtype=np.float32)
        arrays[f"layer{i}_b"] = np.asarray(bias, dtype=np.float32)
    return header, arrays


def _items_sha256(items: Sequence[TrainingItem], others: Sequence[tuple[str | None, str]]) -> str:
    """The items and labels a manifest lists, as one hash: the file names its data without holding an id."""
    doc = [[[i.dataset, i.item_id, i.label] for i in items], [list(o) for o in others]]
    return hashlib.sha256(json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _versions() -> dict[str, str]:
    import scipy

    import s1ops

    return {"s1ops": s1ops.__version__, "numpy": np.__version__, "scipy": scipy.__version__}
