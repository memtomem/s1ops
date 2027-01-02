"""Merge several models' answers to one item into one answer, by a file `s1 combine fit` wrote (`s1-combined/1`).

`load_combined(path)` gives a `CombinedModel`; `.answer(answers)` takes each source model's answer to one
item by its name and returns the merged answer under the keys a record holds, and `.decide(answers, policy)`
routes it. The merged model has a name of its own, `combined-` and 12 characters of the file's hash, so
everything in s1ops treats it as one more model.

How answers are merged. For each class: the sum over the sources of `weight * ln(max(p, floor))`, plus the
class's offset, and then a softmax, rounded to 6 decimals. Nothing is learned here.

A source that is missing, failed or answered over other classes gives no merged answer
(`SourceAnswerError`), never one made from the rest: the weights were learned, and the policy certified,
with every source there. `decide` escalates such an item.

safe-v1: the file holds item ids, as `fits.json` does, and no text of a state.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from s1ops.contracts._validation import PicklableError, TypedDict, pydantic_errors, read_json_file
from s1ops.contracts.records import (
    ANSWER_KEYS,
    MAX_SCORE_LEVEL,
    MODEL_NAME,
    ItemKey,
    RecordError,
    _row_surrogate_problem,
    parse_record,
    probability_total,
)
from s1ops.contracts.schemas import PolicyEntry, check_policy
from s1ops.runtime.routing import route

COMBINED_SCHEMA = "s1-combined/1"
RULE = "log-linear/1"
"""Names the arithmetic of `CombinedModel.merge`: a change to what it gives is a new rule."""
SOURCE_MISSING = "source_missing"
SOURCE_INVALID = "source_invalid"
"""The `error_code` of an item without a merged answer: a source gave none, or none this file can read."""
MAX_SOURCES = 64
MAX_CLASSES = 4096
_DECIMALS = 6
_SHOWN_ERRORS = 5


class CombinedModelError(ValueError):
    """A combined model file that is malformed, was edited or is of another schema."""


class SourceAnswerError(PicklableError, ValueError):
    """The sources' answers to an item cannot be merged. `code` is the `error_code` of its record."""

    def __init__(self, code: str, model: str, reason: str) -> None:
        super().__init__(f"{model}: {reason}")
        self.code, self.model, self.reason = code, model, reason


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Source(_Strict):
    model_served: str = Field(pattern=f"^(?:{MODEL_NAME.pattern})$")
    weight: float = Field(ge=-1e3, le=1e3)
    """0: the source was offered and is not used, so its answer is neither needed nor read."""


class _FitOn(_Strict):
    """What the file was learned from, for the reader. Nothing computes with it."""

    seed: int = Field(ge=0, lt=2**63)
    fit_share: float = Field(gt=0.0, lt=1.0)
    labeled: int = Field(ge=1)
    certify_items: int = Field(ge=1)


class _File(_Strict):
    schema_: Literal["s1-combined/1"] = Field(alias="schema")
    rule: Literal["log-linear/1"]
    question_id: str = Field(min_length=1)
    primitive: Literal["noul", "choice", "score"]
    classes: list[bool | int | str] = Field(min_length=2, max_length=MAX_CLASSES)
    sources: list[_Source] = Field(min_length=2, max_length=MAX_SOURCES)
    floor: float = Field(ge=1e-12, le=0.1)
    offsets: list[float] = Field(max_length=MAX_CLASSES)
    trained: _FitOn
    fit_items: list = Field(min_length=1)
    """Every `[dataset, item_id]` the weights were learned on, which `s1 combine apply` refuses. Checked by
    `_items_problem`: pydantic makes an error for each bad one."""
    combined_sha256: str = Field(pattern="^[0-9a-f]{64}$")


def content_sha256(doc: Mapping[str, Any]) -> str:
    """The hash of a file's contents, all but the hash itself."""
    core = {k: v for k, v in doc.items() if k != "combined_sha256"}
    return hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _classes_problem(primitive: str, classes: Sequence) -> str | None:
    if primitive == "noul":
        ok = len(classes) == 2 and classes[0] is False and classes[1] is True
        return None if ok else "classes of a noul must be [false, true]"
    if primitive == "choice":
        ok = all(isinstance(c, str) and c for c in classes) and len(set(classes)) == len(classes)
        return None if ok else "classes of a choice must be distinct option names"
    ok = all(type(c) is int and 0 <= c <= MAX_SCORE_LEVEL for c in classes) and all(a < b for a, b in zip(classes, classes[1:]))
    return None if ok else "classes of a score must be ascending levels"


def _first_errors(error: ValidationError) -> str:
    """The first errors, each cut short: a key of a crafted file can be as long as the file."""
    return "; ".join(e if len(e) <= 200 else f"{e[:200]}..." for e in pydantic_errors(error)[:_SHOWN_ERRORS])


def _too_many_keys(doc: Mapping[str, Any]) -> bool:
    """Whether an object of the file holds more keys than it has fields. Asked first: pydantic makes an error for each."""
    sources = doc.get("sources")
    parts = [(doc, _File), (doc.get("trained"), _FitOn), *((s, _Source) for s in (sources[:MAX_SOURCES] if isinstance(sources, list) else []))]
    return any(isinstance(part, dict) and len(part) > len(fields.model_fields) for part, fields in parts)


def _items_problem(items: list) -> str | None:
    for i, item in enumerate(items):
        if not (isinstance(item, list) and len(item) == 2 and isinstance(item[1], str) and item[1] and (item[0] is None or isinstance(item[0], str) and item[0])):
            return f"fit_items.{i} must be a [dataset, item_id] pair"
    return None


class CombinedDecisionDict(TypedDict):
    """What `CombinedDecision.as_dict` returns: its fields, every one always there. `predicted` and `answer`
    are `None` when there is no merged answer."""

    action: str
    escalated: bool
    reason: str | None
    predicted: bool | str | int | None
    answer: dict[str, Any] | None
    model_served: str
    policy_sha256: str


@dataclass(frozen=True)
class CombinedDecision:
    """One routed answer. `escalated` is what to act on: ask another judge when it is true."""

    action: str
    """`'ALLOW'`, `'BLOCK'`, `'ESCALATE'`, or `'SELECT:<label>'`, as `DecisionGate` gives them."""
    escalated: bool
    reason: str | None
    """Why it was escalated: `'source_missing'` or `'source_invalid'` (there is no merged answer), `'unsure'`
    (the policy does not accept this one), or `None` when it was accepted."""
    predicted: bool | str | int | None
    answer: dict[str, Any] | None
    """The merged answer under a record's keys; `None` without one."""
    model_served: str
    policy_sha256: str

    def as_dict(self) -> CombinedDecisionDict:
        return cast(CombinedDecisionDict, asdict(self))


class CombinedModel:
    """A merged model read by `load_combined`. It holds no state between calls, so threads can share one."""

    def __init__(self, doc: object, *, path: str | Path = "combined model") -> None:
        if not isinstance(doc, dict) or doc.get("schema") != COMBINED_SCHEMA:
            raise CombinedModelError(f"{path}: not a {COMBINED_SCHEMA} file")
        problem = "it holds extra keys" if _too_many_keys(doc) else _row_surrogate_problem(doc)
        if problem is not None:
            raise CombinedModelError(f"{path}: {problem}")
        try:
            file = _File.model_validate(doc)
        except ValidationError as e:
            raise CombinedModelError(f"{path}: " + _first_errors(e)) from None
        names = [s.model_served for s in file.sources]
        problem = _classes_problem(file.primitive, file.classes)
        if problem is None and len(set(names)) != len(names):
            problem = "sources name one model twice"
        if problem is None and not any(s.weight for s in file.sources):
            problem = "every source has weight 0, so nothing would be merged"
        if problem is None and (len(file.offsets) != len(file.classes) or any(abs(b) > 1e6 for b in file.offsets)):
            problem = f"offsets must hold {len(file.classes)} numbers, one for each class"
        if problem is None:
            problem = _items_problem(file.fit_items)
        if problem is not None:
            raise CombinedModelError(f"{path}: {problem}")
        digest = content_sha256(doc)
        if digest != file.combined_sha256:
            raise CombinedModelError(f"{path}: combined_sha256 does not match the contents; the file was edited or damaged")
        self.doc: dict[str, Any] = doc
        """The file's contents, as `save_combined` writes them."""
        self.combined_sha256 = digest
        self.name = f"combined-{digest[:12]}"
        """The `model_served` of its answers."""
        self.question_id = file.question_id
        self.primitive: str = file.primitive
        self.classes = tuple(file.classes)
        self.weights: dict[str, float] = {s.model_served: s.weight for s in file.sources}
        """The weight of every source, in the file's order."""
        self.needs = tuple(name for name, w in self.weights.items() if w)
        """The sources whose answers it needs: those with a weight."""
        self.fit_items: frozenset[ItemKey] = frozenset((d, i) for d, i in file.fit_items)
        self._floor, self._offsets = file.floor, file.offsets

    def _parsed(self, model: str, answer: Mapping[str, Any]) -> tuple[tuple, tuple[float, ...]]:
        """An answer's classes and distribution, by the one rule for a record's answer keys."""
        row = {
            "schema": "s1-record/1", "item_id": "-", "question_id": self.question_id, "primitive": self.primitive,
            "model_requested": model, "model_served": model,
            **{k: answer[k] for k in ANSWER_KEYS[self.primitive] if k in answer},
        }
        record = parse_record(row)
        return record.classes, record.probs

    def _source(self, model: str, answers: Mapping[str, Mapping[str, Any] | None]) -> list[float]:
        answer = answers.get(model)
        if answer is None:
            raise SourceAnswerError(SOURCE_MISSING, model, "gave no answer to this item, and the merged answer needs it")
        if not isinstance(answer, Mapping):
            raise SourceAnswerError(SOURCE_INVALID, model, f"an answer must be a mapping, got {type(answer).__name__}")
        try:
            classes, probs = self._parsed(model, answer)
        except RecordError as e:
            raise SourceAnswerError(SOURCE_INVALID, model, e.reason) from None
        except TypeError:  # option names of several types, which no JSON gives, cannot be listed in a refusal
            raise SourceAnswerError(SOURCE_INVALID, model, "probabilities must name the options with strings") from None
        by_class = dict(zip(classes, probs))
        if set(by_class) != set(self.classes):
            raise SourceAnswerError(SOURCE_INVALID, model, "answered over other classes than the question this file was fitted for")
        return [by_class[c] for c in self.classes]

    def merge(self, sources: Sequence[Sequence[float]]) -> list[float]:
        """The merged distribution over `classes`, from one distribution for each of `needs`, in their order."""
        weights = [self.weights[m] for m in self.needs]
        z = [math.fsum(w * math.log(max(p[k], self._floor)) for w, p in zip(weights, sources)) + b for k, b in enumerate(self._offsets)]
        top = max(z)
        e = [math.exp(x - top) for x in z]
        total = math.fsum(e)
        return [round(x / total, _DECIMALS) for x in e]

    def answer(self, answers: Mapping[str, Mapping[str, Any] | None]) -> dict[str, Any]:
        """The merged answer to one item, under the keys a record of the primitive holds.

        `answers` maps each source's `model_served` to its answer to that item, under the same keys (`p`; or
        `choice` / `score`, `probabilities` and `confidence`), as the model gave it: a calibrated one is
        another number than the weights were learned on. `SourceAnswerError` when a source in `needs` is not
        there, is `None` or cannot be read. An answer of any other model is not looked at.
        """
        probs = self.merge([self._source(model, answers) for model in self.needs])
        if self.primitive == "noul":
            return {"p": probs[1]}
        top = max(probs)
        shown = {str(c): q for c, q in zip(self.classes, probs)}
        if self.primitive == "choice":
            return {"choice": self.classes[probs.index(top)], "probabilities": shown, "confidence": top}
        mean = math.fsum(c * q for c, q in zip(self.classes, probs)) / probability_total(probs)
        return {"score": round(mean, _DECIMALS), "probabilities": shown, "confidence": top}

    def decide(self, answers: Mapping[str, Mapping[str, Any] | None], policy: PolicyEntry) -> CombinedDecision:
        """The merged answer and what `policy` does with it, as every report routes its record. An item
        without a merged answer is escalated. `ValueError` for a policy of another model or question, or
        one tuned on calibrated probabilities."""
        check_policy(policy)
        if (policy.question_id, policy.model_served, policy.primitive) != (self.question_id, self.name, self.primitive):
            raise ValueError(
                f"the policy is for {policy.question_id} ({policy.model_served}, {policy.primitive}), "
                f"not for {self.question_id} ({self.name}, {self.primitive})"
            )
        if policy.calibrated:
            raise ValueError("the policy was tuned on calibrated probabilities; route the merged answer with DecisionGate and its fit")
        shown = dict(model_served=self.name, policy_sha256=policy.policy_sha256)
        try:
            answer = self.answer(answers)
        except SourceAnswerError as e:
            return CombinedDecision("ESCALATE", True, e.code, None, None, **shown)
        routed = route(policy, *self._parsed(self.name, answer))
        return CombinedDecision(routed.action, routed.escalated, "unsure" if routed.escalated else None, routed.predicted, answer, **shown)

    def __repr__(self) -> str:
        return f"<CombinedModel {self.name} {self.primitive} {self.question_id}>"


def load_combined(path: str | Path) -> CombinedModel:
    """The combined model in `path`, checked against its own hash (`CombinedModelError`)."""
    return CombinedModel(read_json_file(path, CombinedModelError), path=path)


def combined_bytes(model: CombinedModel) -> bytes:
    return (json.dumps(model.doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def save_combined(model: CombinedModel, path: str | Path) -> None:
    # Encoded before the file is opened, so what cannot be written leaves an old file in place.
    data = combined_bytes(model)
    with open(path, "wb") as f:
        f.write(data)
