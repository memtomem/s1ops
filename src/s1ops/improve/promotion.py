"""Reading an `s1 promote` report (`s1-promotion/1`, `promotion.json`) back, for the workbench's
checkpoint view.

`s1 promote` writes the whole output of each step it ran; the view shows the report's own verdicts
and counts, never decides one: whether the candidate is `replaceable` (the report's, and each
compared question's), the drift summary, how many fits and policies were written, and the run
record it names. Only those fields are checked and kept; the rest of the report is left as written.
Like a manifest, a report holds ids, counts and the steps' numbers; never `state` text.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from s1ops.contracts._validation import pydantic_errors, read_json_file
from s1ops.contracts.records import MODEL_NAME, _row_surrogate_problem

PROMOTION_SCHEMA = "s1-promotion/1"


class PromotionError(ValueError):
    """A file that is not a report `s1 promote` writes; the message starts with its path."""


class _Shown(BaseModel):
    # The writer's other keys (each step's whole output) are kept in the file and not read here.
    model_config = ConfigDict(extra="ignore", strict=True)


class _Question(_Shown):
    question_id: str = Field(min_length=1)
    primitive: str = Field(min_length=1)
    n: int = Field(ge=0)
    replaceable: bool


class _Compare(_Shown):
    shared_pairs: int = Field(ge=0)
    questions: list[_Question]


class _DriftSummary(_Shown):
    n_questions: int = Field(ge=0)
    critical: int = Field(ge=0)
    warn: int = Field(ge=0)
    ok: int = Field(ge=0)


class _Drift(_Shown):
    summary: _DriftSummary


class _Fit(_Shown):
    n_fits: int = Field(ge=0)


class _Policy(_Shown):
    n_policies: int = Field(ge=0)


class _Report(_Shown):
    schema_: str = Field(alias="schema")
    checkpoint: str = Field(min_length=1)
    current_models: list[str]
    replaceable: bool
    output: dict[str, str]
    compare: _Compare
    drift: _Drift
    fit: _Fit
    policy: _Policy
    trainrun_id: str | None = None


@dataclass(frozen=True)
class Promotion:
    """The fields of a report the checkpoint view shows, and the file it was read from."""

    path: str
    checkpoint: str
    current_models: tuple[str, ...]
    replaceable: bool
    trainrun_id: str | None
    shared_pairs: int
    questions: tuple[dict, ...]
    drift: dict
    n_fits: int
    n_policies: int
    output: dict


def load_promotion(path: str | Path) -> Promotion:
    """The report `s1 promote` wrote to `path`. A file that is not one raises `PromotionError`
    naming `path` and the field; an unreadable one its `OSError`."""
    doc = read_json_file(path, PromotionError)
    if not isinstance(doc, dict) or doc.get("schema") != PROMOTION_SCHEMA:
        raise PromotionError(f"{path}: not a {PROMOTION_SCHEMA} file")
    # Before the row model, as a manifest is checked: the fields kept are copied into a response,
    # which cannot hold an escaped lone surrogate.
    problem = _row_surrogate_problem(doc)
    if problem is not None:
        raise PromotionError(f"{path}: {problem}")
    try:
        parsed = _Report.model_validate(doc)
    except ValidationError as e:
        raise PromotionError(f"{path}: " + "; ".join(pydantic_errors(e))) from None
    if not MODEL_NAME.fullmatch(parsed.checkpoint):
        raise PromotionError(f"{path}: checkpoint {parsed.checkpoint!r} is not a model name")
    return Promotion(
        path=str(path),
        checkpoint=parsed.checkpoint,
        current_models=tuple(parsed.current_models),
        replaceable=parsed.replaceable,
        trainrun_id=parsed.trainrun_id,
        shared_pairs=parsed.compare.shared_pairs,
        questions=tuple(q.model_dump() for q in parsed.compare.questions),
        drift=parsed.drift.summary.model_dump(),
        n_fits=parsed.fit.n_fits,
        n_policies=parsed.policy.n_policies,
        output=dict(parsed.output),
    )
