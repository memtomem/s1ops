"""Learn how to merge several models' answers to one question (`s1 combine`).

`combine_records` takes the labeled records of two or more models on the same items and gives the
`s1-combined/1` file that merges their answers (`runtime/combined.py`), with an ordinary policy for the
merged model. `apply_combined` merges further records with such a file.

The promise rests on one split. The labeled items are divided at random:

1. FIT: the weights and the offsets are learned here (`fit_rule`, the one place that
   decides how). It prunes no source: a weight is rarely exactly 0, and any other one keeps its source needed.
2. CERTIFY: the finished file, a fixed function by now, answers these items, and
   `tune_policy(certify=...)` picks the threshold on those answers as it would for any one model.

So nothing the file is made from may hang on a CERTIFY item, not even to leave a near copy of one out of
FIT: the certificate would then be given on other items than the model will meet. For the same reason
nothing is cross-fitted over all the labels. When no threshold can be certified, the policy escalates
everything and `summary["labels_needed"]` says how many labels to plan for.
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from s1ops.contracts.records import (
    ANSWER_KEYS,
    MODEL_NAME,
    ItemKey,
    Record,
    RecordError,
    as_records,
    build_record,
    check_classes,
    label_problem,
    repeated_item,
    reparse,
    select,
    short_repr,
)
from s1ops.contracts.schemas import PolicyEntry
from s1ops.improve.policy import CERTIFY_METHODS, CERTIFY_MIN_BUDGET
from s1ops.improve.trainset import TrainedItemError, TrainingManifest, _item_order, check_not_trained, trained_by_checkpoint
from s1ops.improve.tune import tune_policy
from s1ops.runtime.combined import COMBINED_SCHEMA, MAX_CLASSES, MAX_SOURCES, RULE, CombinedModel, SourceAnswerError, content_sha256, save_combined
from s1ops.runtime.gate import ModelServedMismatchError

MIN_FIT = 20
"""The fewest FIT items that every model answered."""
FIT_SHARE = 0.2
FLOOR = 1e-4
"""A probability under this counts as this. A model that rounds to 0 does not mean never."""
_WEIGHT_RIDGE = 10.0
_OFFSET_RIDGE = 3.0


class CombineError(ValueError):
    """The records or options cannot be combined. The message never shows a state."""


# --- the rule ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """What `fit_rule` learned: a softmax over `sum of weights[m] * log p[m] + offsets`."""

    weights: tuple[float, ...]
    """One for each source. A source whose weight is exactly 0 in the file is not needed; `fit_rule` rarely gives that."""
    offsets: tuple[float, ...]


def fit_rule(L: np.ndarray, y: np.ndarray) -> Rule:
    """Learn the merge from the FIT items alone.

    `L` is items x sources x classes, the log of each probability (at least `FLOOR`); `y` the index of each
    item's label. First the start: the even mix of the sources or one source alone, each with the one scale
    that fits it best, whichever then fits best (the earlier on a tie). Then a weight for each source and an
    offset for each class together, by the summed log loss, the weights held near the start (`_WEIGHT_RIDGE`)
    and the offsets near 0 (`_OFFSET_RIDGE`). The loss is a sum, so the more labels, the less that holds.
    A weight can come out under 0.

    To learn another way, replace this function: nothing else knows how the numbers were found.
    """
    sources = L.shape[1]
    mixes = np.vstack([np.full(sources, 1.0 / sources), np.eye(sources)])
    tried = [_newton(np.einsum("nmk,m->nk", L, mix)[:, None, :], y, np.ones(1), 1.0, None) for mix in mixes]
    best = min(range(len(tried)), key=lambda i: tried[i][2])
    start = max(float(tried[best][0][0]), 0.05) * mixes[best]
    weights, offsets, _ = _newton(L, y, start, _WEIGHT_RIDGE, _OFFSET_RIDGE)
    return Rule(tuple(weights.tolist()), tuple((offsets - offsets.mean()).tolist()))


def _newton(L: np.ndarray, y: np.ndarray, start: np.ndarray, weight_ridge: float, offset_ridge: float | None) -> tuple[np.ndarray, np.ndarray, float]:
    """The weights and offsets with the least summed log loss plus `weight_ridge / 2 * |w - start|^2` and
    `offset_ridge / 2 * |b|^2`, and that sum, by Newton steps halved until the loss falls. The loss is convex, so there is
    one answer. With no `offset_ridge` the offsets stay 0."""
    n, sources, classes = L.shape
    rows = np.arange(n)
    Y = np.zeros((n, classes))
    Y[rows, y] = 1.0
    ridge = offset_ridge or 0.0
    w, b = start.copy(), np.zeros(classes)

    def loss(w: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.einsum("nmk,m->nk", L, w) + b
        top = z.max(axis=1, keepdims=True)
        e = np.exp(z - top)
        total = e.sum(axis=1, keepdims=True)
        value = float((np.log(total) + top).sum() - z[rows, y].sum())
        return value + weight_ridge / 2 * float(((w - start) ** 2).sum()) + ridge / 2 * float((b**2).sum()), e / total

    now, p = loss(w, b)
    for _ in range(50):
        mean = np.einsum("nk,nmk->nm", p, L)
        gradient = np.einsum("nk,nmk->m", Y - p, L) - weight_ridge * (w - start)
        H = np.einsum("nk,nmk,njk->mj", p, L, L, optimize=True) - mean.T @ mean + weight_ridge * np.eye(sources)
        if offset_ridge is not None:
            cross = np.einsum("nk,nmk->mk", p, L) - mean.T @ p
            H = np.block([[H, cross], [cross.T, np.diag(p.sum(axis=0) + ridge) - p.T @ p]])
            gradient = np.r_[gradient, (Y - p).sum(axis=0) - ridge * b]
        step = np.linalg.solve(H, gradient)
        dw, db = step[:sources], step[sources:] if offset_ridge is not None else np.zeros(classes)
        size = 1.0
        while size > 1e-6:
            value, q = loss(w + size * dw, b + size * db)
            if value <= now:
                break
            size /= 2
        else:
            break
        w, b, p, fell, now = w + size * dw, b + size * db, q, now - value, value
        if fell <= 1e-8 * (1 + abs(now)):
            break
    return w, b, now


# --- the items ---------------------------------------------------------------------------------------


@dataclass
class _Item:
    """What the sources said of one item. `label`, `split` and `state_sha256` are the records' own."""

    item: ItemKey
    answers: dict[str, Record] = field(default_factory=dict)
    label: Any = None
    labeled_by: Record | None = None
    state_sha256: str | None = None
    hashed_by: Record | None = None
    splits: set[str | None] = field(default_factory=set)

    @property
    def split(self) -> str | None:
        return next(iter(self.splits)) if len(self.splits) == 1 else None


def _where(record: Record) -> str:
    return f"line {record.line}" if record.path is None else f"line {record.line} of {record.path}"


def _by_item(records: Sequence[Record], classes: tuple | None = None) -> dict[ItemKey, _Item]:
    """The records of one question by item, in the order the items came.

    Each model answers an item once (a failed call beside its answer is a retry, and is left out), over one
    set of classes, and every record of an item agrees on its label and on the hash of its state: else the
    records are not of the same items, and merging them would mean nothing. `classes` are the first answer's
    when they are not given."""
    found: dict[ItemKey, _Item] = {}
    first = records[0]
    if classes is None:
        classes = next((r.classes for r in records if r.model_served is not None), None)
    for r in records:
        if r.primitive != first.primitive:
            raise RecordError(r.line, f"question {r.question_id} is a {r.primitive} here and a {first.primitive} on {_where(first)}", r.path)
        at = found.setdefault(r.item, _Item(r.item))
        if r.model_served is not None:
            check_classes(r.key, classes, r)
            if r.model_served in at.answers:
                raise repeated_item(at.answers[r.model_served], r)
            at.answers[r.model_served] = r
        label = r.raw.get("label")  # a failed call's too, which the reader does not read
        if label is not None:
            problem = None if classes is None else label_problem(r.primitive, label, classes)
            if problem is not None:
                raise RecordError(r.line, problem, r.path)
            if at.labeled_by is None:
                at.label, at.labeled_by = label, r
            elif at.label != label:
                raise RecordError(r.line, f"item {r.item} is labeled {short_repr(label)}, and {short_repr(at.label)} on {_where(at.labeled_by)}", r.path)
        digest = r.raw.get("state_sha256")
        if digest is not None:
            if at.hashed_by is None:
                at.state_sha256, at.hashed_by = digest, r
            elif at.state_sha256 != digest:
                raise RecordError(r.line, f"item {r.item} has another state_sha256 here than on {_where(at.hashed_by)}: the models did not answer the same text", r.path)
        at.splits.add(r.split)
    return found


def _raw_records(records: Iterable[Record | Mapping[str, Any]]) -> list[Record]:
    # Parsed again, whatever options they were read with: the raw probabilities are what is merged.
    return [reparse(r) for r in as_records(records)]


def _of_question(every: list[Record], qid: str | None) -> tuple[list[Record], int]:
    """The records of the one question (`qid`, or the only one there is), and how many are of others."""
    names = sorted({r.question_id for r in every})
    if qid is None:
        if len(names) > 1:
            raise CombineError(f"the records are of {len(names)} questions, and one is combined at a time; choose one of {', '.join(names[:5])}{', ...' if len(names) > 5 else ''}")
        return every, 0
    kept = [r for r in every if r.question_id == qid]
    if not kept:
        raise CombineError(f"no record is of question {short_repr(qid)}")
    return kept, len(every) - len(kept)


def _merged(model: CombinedModel, at: _Item) -> dict[str, Any]:
    """The merged model's `s1-record/1` row of one item. Without a merged answer it is a failed call's row."""
    answers = {m: {k: r.raw[k] for k in ANSWER_KEYS[r.primitive]} for m, r in at.answers.items()}
    try:
        outcome: dict[str, Any] = {"model_served": model.name, "answer": model.answer(answers)}
    except SourceAnswerError as e:
        outcome = {"model_served": None, "error_code": e.code}
    if at.label is not None:
        outcome["label"] = at.label
    dataset, item_id = at.item
    return build_record(
        item_id=item_id, dataset=dataset, question_id=model.question_id, primitive=model.primitive, model_requested=model.name,
        split=at.split, state_sha256=at.state_sha256, **outcome,
    )


# --- combining ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CombineResult:
    """What `combine_records` made. `model` is the file's contents, already loaded."""

    model: CombinedModel
    policy: PolicyEntry
    """The merged model's policy, for `save_policies`. Its `source_sha256` is the hash of `records_jsonl`."""
    records: list[dict[str, Any]] = field(repr=False)
    """The merged model's `s1-record/1` rows for the CERTIFY items: what the policy was certified on."""
    summary: dict[str, Any]

    @property
    def records_jsonl(self) -> str:
        """`records` as a file's text, which `s1 policy check --tuned-on` takes."""
        return jsonl(self.records)

    def save(self, path: str | Path) -> None:
        save_combined(self.model, path)


def jsonl(records: Iterable[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)


_OPTIONS = {
    "error_budget": (CERTIFY_MIN_BUDGET, 1.0, f"in [{CERTIFY_MIN_BUDGET:g}, 1)"),
    "certify": (0.5, 1.0, "a confidence level in [0.5, 1), such as 0.95"),
    "fit_share": (0.05, 0.95, "in [0.05, 0.95)"),
    "seed": (0, 2**63, "an integer from 0 to 2**63 - 1"),
}


def check_option(name: str, value: object) -> None:
    """Refuse (`CombineError`, starting with `name`) a value `combine_records` does not take."""
    low, high, shown = _OPTIONS[name]
    kinds = int if name == "seed" else (int, float)
    if isinstance(value, bool) or not isinstance(value, kinds) or not low <= value < high:
        raise CombineError(f"{name} must be {shown}, got {short_repr(value)}")


def combine_records(
    records: Iterable[Record | Mapping[str, Any]],
    *,
    error_budget: float = 0.05,
    certify: float = 0.95,
    certify_method: str = "count",
    fit_share: float = FIT_SHARE,
    seed: int | None = None,
    question_id: str | None = None,
    training_manifests: Iterable[TrainingManifest] = (),
    source: str = "the records",
) -> CombineResult:
    """Learn to merge the answers of the models in `records` to one question, and certify a policy for the result.

    `records` hold two or more models' records (each a `model_served`) of the same labeled items, in any
    order. Their raw probabilities are used; a stored `calib` is not read. An item without a label is left out.

    An item some model did not answer: in FIT it is not learned from. In CERTIFY it gets no merged answer
    when that model has a weight; it counts as escalated and is a failed row (`source_missing`) in the
    result's `records`, as it would be live.

    - `error_budget`: at most this share of accepted answers may be wrong, shown at the confidence level
      `certify` on the CERTIFY items by `certify_threshold`. `certify_method` is its `method`, and
      `"count"` is the default here (`tune_policy` has `"shares"`). Choose it before you look at a result.
    - `fit_share`: the share of the labeled items that is learned from; the rest gives the certificate.
    - `seed` decides the split. Leave it out: a fresh one is drawn and kept in the file, and giving that one
      again repeats the file. The certificate rests on a draw that has nothing to do with the items.
    - `question_id`: which question, when the records hold several.
    - `training_manifests`: what the models were trained on (`ManifestError` when a manifest's checkpoint
      answered no record in `records`). An item of a source model's training set among the labeled ones is a
      `TrainedItemError`: a model is surer of what it has seen, so neither part would show how it does live.
    - `source` names the records in an error about those.

    The certificate holds for items drawn as these were, answered by the same models, and for one try:
    combining again until one passes, with other models, options, seeds or labels, is a choice it does not count.
    """
    if seed is None:
        seed = secrets.randbelow(2**53)  # a number any JSON reader keeps whole
    for name, value in (("error_budget", error_budget), ("certify", certify), ("fit_share", fit_share), ("seed", seed)):
        check_option(name, value)
    if certify_method not in CERTIFY_METHODS:
        raise CombineError(f"certify_method must be 'shares' or 'count', got {short_repr(certify_method)}")
    every_row = _raw_records(records)
    trained = trained_by_checkpoint(training_manifests, (r.model_served for r in every_row), source)
    rows, others = _of_question(every_row, question_id)
    if not rows:
        raise CombineError("there are no records to combine")
    every = _by_item(rows)
    # In item order, so the order of the records changes nothing.
    items = sorted((at for at in every.values() if at.label is not None), key=lambda at: _item_order(at.item))
    models = sorted({m for at in items for m in at.answers})
    if len(models) < 2:
        raise CombineError(f"at least two models' answers to the same labeled items are needed, got {len(models)}{': ' + models[0] if models else ''}")
    if len(models) > MAX_SOURCES:
        raise CombineError(f"at most {MAX_SOURCES} models can be combined, got {len(models)}")
    for m in models:
        if not MODEL_NAME.fullmatch(m):
            raise CombineError(f"model_served {short_repr(m)} is not a model name ({MODEL_NAME.pattern})")
    qid, primitive = rows[0].question_id, rows[0].primitive
    if trained:
        for m in models:
            check_not_trained((qid, m, primitive), [at.item for at in items if m in at.answers], trained, source)
    classes = _classes(primitive, next(r for at in items for r in at.answers.values()))
    if len(classes) < 2:
        raise CombineError("the question must have at least 2 answers")
    if len(classes) > MAX_CLASSES:  # asked before the fit, whose memory grows with the square of this
        raise CombineError(f"a question of at most {MAX_CLASSES} answers can be combined, got {len(classes)}")

    n = len(items)
    n_fit = round(fit_share * n)
    order = np.random.default_rng([seed, 1]).permutation(n)
    fit_at, certify_at = np.sort(order[:n_fit]), np.sort(order[n_fit:])
    # From here to the finished file, only `fit_at` is read.
    fit = [items[i] for i in fit_at if len(items[i].answers) == len(models)]
    if len(fit) < MIN_FIT or not len(certify_at):
        raise CombineError(f"at least {MIN_FIT} labeled items that every model answered are needed to learn from, got {len(fit)} of the {n_fit} drawn from {n}")
    index = {c: k for k, c in enumerate(classes)}
    y = np.array([index[at.label] for at in fit])
    if len(np.unique(y)) < 2:
        raise CombineError("the items to learn from hold only one label; label examples of the other answers too")
    P = np.array([[_aligned(at.answers[m], classes) for m in models] for at in fit])
    rule = fit_rule(np.log(np.maximum(P, FLOOR)), y)
    doc: dict[str, Any] = {
        "schema": COMBINED_SCHEMA,
        "rule": RULE,
        "question_id": qid,
        "primitive": primitive,
        "classes": list(classes),
        "sources": [{"model_served": m, "weight": round(float(w), 6)} for m, w in zip(models, rule.weights)],
        "floor": FLOOR,
        "offsets": [round(float(b), 6) for b in rule.offsets],
        "trained": {"seed": seed, "fit_share": float(fit_share), "labeled": n, "certify_items": len(certify_at)},
        "fit_items": [list(items[i].item) for i in fit_at],
    }
    doc["combined_sha256"] = content_sha256(doc)
    model = CombinedModel(doc)

    # Certified on what the finished file answers, read as any reader of the records reads them.
    held = [items[i] for i in certify_at]
    merged = [_merged(model, at) for at in held]
    groups = select(merged).groups
    if not groups:
        raise CombineError("no item kept for the certificate was answered by every model the merged answer needs")
    (group,) = groups
    policy = tune_policy(group, error_budget=error_budget, certify=certify, certify_method=certify_method, noul_routing="threshold")
    policy = replace(policy, source_sha256=hashlib.sha256(jsonl(merged).encode("utf-8")).hexdigest())
    metrics = policy.metrics_on_split
    summary: dict[str, Any] = {
        "model": model.name,
        "question_id": qid,
        "primitive": primitive,
        "sources": dict(model.weights),
        "labeled": n,
        "unlabeled": len(every) - n,
        "fitted_on": len(fit),
        "fit_incomplete": n_fit - len(fit),
        "certified_on": len(held),
        "unanswered": len(held) - group.n,
        "accuracy": _right(group) / group.n,
        "threshold": policy.threshold,
        "certified": policy.threshold is not None,
        "accepted": metrics["accepted"],
        "accepted_share": metrics["accepted"] / len(held),
        "accepted_error": metrics["accepted_error"],
        "error_budget": float(error_budget),
        "certify": float(certify),
        "certify_method": certify_method,
        "seed": seed,
    }
    if others:
        summary["other_questions"] = others
    if policy.threshold is None:
        summary |= _labels_needed(metrics["certificate"], group.n / len(held), 1 - n_fit / n)
    return CombineResult(model, policy, merged, summary)


def _classes(primitive: str, record: Record) -> tuple:
    """One order whatever the records' own: a reader of `s1 apply`'s sorted rows sees another."""
    return record.classes if primitive == "noul" else tuple(sorted(record.classes))


def _aligned(record: Record, classes: tuple) -> list[float]:
    by_class = dict(zip(record.classes, record.probs))
    return [by_class[c] for c in classes]


def _right(group) -> int:
    from s1ops.eval.metrics import noul_routed_label

    # As the policy answers: a yes/no answer of exactly 0.5 is true.
    right = noul_routed_label(group.P, group.y)[1] if group.primitive == "noul" else group.P.argmax(axis=1) == group.y
    return int(right.sum())


def _labels_needed(certificate: Mapping[str, Any], answered: float, kept: float) -> dict[str, Any]:
    """How many labeled items to plan for, the FIT part and the ones without a merged answer included: `None` when
    the certificate carries no `nearest` plan."""
    nearest = certificate["nearest"]
    if nearest is not None:
        out: dict[str, Any] = {"labels_needed": math.ceil(round(nearest["records_needed"] / answered / kept, 6))}
        if "note" in nearest:
            out["note"] = nearest["note"]
        return out
    min_accepted = certificate["min_accepted"]
    if certificate.get("method") == "count":
        if certificate.get("thresholds_tested", 0) > 0:
            note = (
                f"The first threshold with at least {min_accepted} accepted answers failed and the 'count' method stopped "
                "there, without checking any lower thresholds that might still meet the error budget; neither that threshold nor "
                "any above it gave a sample-size plan (up to a million accepted answers). If no lower threshold meets the "
                "budget either, more labels alone may not be enough and a larger error budget or better models may help; "
                "otherwise the 'shares' method on a new labeled sample checks every threshold."
            )
        else:
            note = (
                f"No threshold accepted {min_accepted} answers, where the 'count' method starts testing, and none gave a "
                "sample-size plan under the error budget (up to a million accepted answers), so more labels alone may not be "
                "enough unless too few answers were seen to tell. At least that many accepted answers are needed here, or a "
                "larger error budget or better models may help."
            )
    else:
        note = (
            "No threshold gave a sample-size plan under the error budget (up to a million accepted answers), so more labels "
            f"alone may not be enough unless too few answers were seen to tell. The least that can ever do is {min_accepted} "
            "accepted answers, all of them right. A larger error budget or better models may help."
        )
    return {"labels_needed": None, "note": note}


@dataclass(frozen=True)
class CombinedRecords:
    """What `apply_combined` gives: `records`, one `s1-record/1` row for each item, and what was left out."""

    records: list[dict[str, Any]] = field(repr=False)
    unanswered: dict[str, int]
    """Rows without a merged answer, by `error_code`."""
    other_questions: int
    """Records of other questions, which were not read further."""


def apply_combined(records: Iterable[Record | Mapping[str, Any]], model: CombinedModel) -> CombinedRecords:
    """Merge the source models' `records` with `model`: one row for each item, in the order the items came.

    An item without an answer from a source that has a weight gets a failed row (`source_missing`), so it
    counts as one the merged model did not answer. Records of other questions are counted and left out.

    Refused: an item the weights were learned on (`TrainedItemError`; `s1 apply` refuses its fit's items the
    same way), a `model_served` that is no source of `model` (`ModelServedMismatchError`), and what
    `combine_records` refuses in records of one item (`RecordError`).
    """
    rows, others = _of_question(_raw_records(records), model.question_id)
    for r in rows:
        where = f"line {r.line}" if r.path is None else f"{r.path}: line {r.line}"
        if r.primitive != model.primitive:
            raise RecordError(r.line, f"the record is a {r.primitive}, and {model.name} answers a {model.primitive}", r.path)
        if r.item in model.fit_items:
            raise TrainedItemError(f"{where}: item {r.item} (dataset, item_id) is among the ones {model.name} was fitted on; merge records it has not seen")
        if r.model_served is None:
            continue
        if r.model_served not in model.weights:
            raise ModelServedMismatchError(f"{where}: {r.model_served} is not one of the models {model.name} merges: {', '.join(model.weights)}")
    merged = [_merged(model, at) for at in _by_item(rows, model.classes).values()]
    return CombinedRecords(merged, dict(sorted(Counter(r["error_code"] for r in merged if r["model_served"] is None).items())), others)
