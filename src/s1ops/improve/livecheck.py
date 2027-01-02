"""How often a policy's automatic decisions are wrong, from a reviewed random sample of them
(`s1 policy sample` / `s1 policy estimate`, `s1-policy-sample/1`).

Live decisions have no labels, and the ones a team does learn are mostly those it escalated, which
say nothing about the ones it did not. `sample_accepted` routes live records by the gate's own rule,
draws accepted (not escalated) ones uniformly at random without replacement, and writes them as a
blind review sheet with a secret key. `estimate_accepted` counts the reviewer's disagreements with
System 1 and bounds how many of ALL the accepted decisions in that file are wrong.

The bound is exact for a finite population (hypergeometric), so it assumes only that the sample was
drawn at random and that the reviewer is right: nothing about how the decisions arose. It is a
statement about the decisions in the file, not about later ones. `alpha` and the budget are written
into the key when the sample is drawn, so neither can be picked after the answers are known.
"""

from __future__ import annotations

import random
import secrets
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from s1ops.contracts._validation import TypedDict, pydantic_errors
from s1ops.contracts.questions import QuestionModel, ScoreQuestion, parse_wire_question
from s1ops.contracts.records import ItemKey, Record, as_records, StateValue, check_classes, repeated_item, reparse, state_sha256
from s1ops.contracts.schemas import PolicyEntry, check_policy
from s1ops.improve.calibrate import Fit, apply_fits
from s1ops.improve.labelaudit import (
    POLICY_SAMPLE_KEY_SCHEMA,
    Identity,
    SheetInputError,
    check_options,
    check_review,
    parse_answers,
    render_form,
    sheet_options,
    sheet_question,
    sheet_question_id,
)
from s1ops.runtime.routing import ROUTING_RULE, route_record

POLICY_SAMPLE_SCHEMA = "s1-policy-sample/1"
MIN_ALPHA = 1e-12
MAX_POPULATION = 10**9
MAX_REVIEWED = 10_000
_CDF_SLACK = 1e-6
"""scipy's tail was measured within 3.4e-7 of the exact one, relatively, for tails down to
`MIN_ALPHA`, populations up to `MAX_POPULATION` and reviews up to `MAX_REVIEWED`. A count whose tail is this close to `alpha` is kept, so rounding can only raise the bound."""


class SampleKeyError(ValueError):
    """The secret key is not one `sample_accepted` wrote."""


def _check_alpha(alpha: float) -> None:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not MIN_ALPHA <= alpha < 1:
        raise ValueError(f"alpha must be at least {MIN_ALPHA} and under 1, got {alpha!r}")


def population_errors_upper(errors: int, n: int, population: int, alpha: float = 0.05) -> int:
    """The most errors `population` decisions can hold, at confidence `1 - alpha`, when `n` of them
    drawn at random without replacement hold `errors`.

    The largest `m` for which seeing `errors` or fewer has a probability over `alpha`, or under it by no
    more than a `_CDF_SLACK` share of it: whatever the
    true count is, the chance that this is below it is at most `alpha`. With every decision reviewed
    (`n == population`) it is `errors` itself.
    """
    _check_alpha(alpha)
    if not 0 <= errors <= n <= population or n == 0:
        raise ValueError(f"need 0 <= errors <= n <= population and n > 0, got {errors}, {n}, {population}")
    if n > MAX_REVIEWED or population > MAX_POPULATION:
        raise ValueError(f"need n <= {MAX_REVIEWED} and population <= {MAX_POPULATION}, got {n}, {population}")
    from scipy.stats import hypergeom  # here, so the CLI and the web app start without scipy

    lo, hi = errors, population - (n - errors)  # every count the sample does not rule out
    while lo < hi:  # the probability falls as the count grows
        mid = (lo + hi + 1) // 2
        if hypergeom.cdf(errors, population, mid, n) > alpha * (1 - _CDF_SLACK):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _within(errors: int, n: int, population: int, budget: float, alpha: float) -> bool:
    return population_errors_upper(errors, n, population, alpha) / population <= budget


def errors_allowed(n: int, population: int, budget: float, alpha: float = 0.05) -> int | None:
    """The most errors a review of `n` may find and still show the budget is met; `None` when even
    a review that finds none would not."""
    if not _within(0, n, population, budget, alpha):
        return None
    lo, hi = 0, n
    while lo < hi:  # the bound grows with the errors found
        mid = (lo + hi + 1) // 2
        if _within(mid, n, population, budget, alpha):
            lo = mid
        else:
            hi = mid - 1
    return lo


def smallest_sample(population: int, budget: float, alpha: float = 0.05) -> int | None:
    """The fewest decisions to review for a review that finds no error to show the budget is met;
    `None` when that takes more than `MAX_REVIEWED`."""
    lo, hi = 1, min(population, MAX_REVIEWED)  # reviewing all of them and finding none always shows it
    if not _within(0, hi, population, budget, alpha):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if _within(0, mid, population, budget, alpha):
            hi = mid
        else:
            lo = mid + 1
    return lo


@dataclass(frozen=True)
class AcceptedSample:
    """`form` is for the reviewer. `key` holds what System 1 answered: keep it from the reviewer."""

    form: str
    key: dict


def _check_states(items: list[Identity], text_of: Mapping[Identity, StateValue], answered: Mapping[ItemKey, Record]) -> None:
    missing = [item for item in items if item not in text_of]
    if missing:
        raise SheetInputError(
            f"no state for {len(missing)} of the {len(items)} accepted items, first {missing[0]!r}; a sample of "
            "only those with a state would not be a random sample of the accepted ones",
            source="states",
        )
    for item in items:
        recorded = answered[item].raw.get("state_sha256")
        try:
            digest = state_sha256(text_of[item])  # refuses a state that cannot be put on a sheet
        except ValueError as e:
            raise SheetInputError(f"item {item!r}: {e}", source="states") from None
        if recorded is not None and digest != recorded:
            raise SheetInputError(
                f"the state of item {item!r} is not the one its record was made from (state_sha256 differs)", source="states"
            )


def sample_accepted(
    records: Iterable[Record | dict],
    policy: PolicyEntry,
    text_of: Mapping[Identity, StateValue],
    size: int,
    *,
    fit: Fit | None = None,
    question: QuestionModel | Mapping | None = None,
    alpha: float = 0.05,
    seed: int | None = None,
) -> AcceptedSample:
    """A blind review sheet of `size` of the decisions `policy` accepts among `records`.

    Only the answered records of the policy's own `(question_id, model_served, primitive)` count; a
    label a record carries is not read. A policy tuned on calibrated probabilities needs `fit`:
    the records are calibrated from their raw probabilities, as the gate calibrates a live answer,
    and an item the fit was fitted on is refused (`FitApplyError`). `text_of` must hold the state of
    every ACCEPTED item, and the state its record was made from when the record carries a
    `state_sha256` (`SheetInputError`, whose `source` is `"states"`): were only the sampled ones
    checked, drawing again until all of them have a state would sample only the items that do.

    `seed` is drawn afresh when not given, and is in the key either way. The bound counts on that: a
    fixed seed picks the same items of the same decisions every time, so it is for repeating a draw.
    The draw does not depend on the order of `records`. Each record needs a `raw` of its own, as
    `read_records` gives it, and nothing passed in may change during the call: no copy is made.
    """
    _check_alpha(alpha)
    check_policy(policy)
    if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= MAX_REVIEWED:
        raise ValueError(f"size must be an integer from 1 to {MAX_REVIEWED}, got {size!r}")
    if seed is None:
        seed = secrets.randbits(64)
    elif isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    key = (policy.question_id, policy.model_served, policy.primitive)
    name = f"the policy for {policy.question_id} ({policy.model_served})"
    if policy.calibrated:
        if fit is None:
            raise ValueError(f"{name} was tuned on calibrated probabilities; pass the fit it was tuned through")
        if fit.key != key:
            raise ValueError(f"the fit is for {fit.key}, {name} needs one for {key}")
        if policy.fit_sha256 is not None and fit.fit_sha256 != policy.fit_sha256:
            raise ValueError(f"{name} was tuned through fit {policy.fit_sha256!r}, but the fit given is {fit.fit_sha256!r}")

    answered: dict[ItemKey, Record] = {}
    for record in map(reparse, as_records(records)):
        if record.model_served is None or record.key != key:
            continue
        if answered:
            check_classes(key, next(iter(answered.values())).classes, record)
        if record.item in answered:
            raise repeated_item(answered[record.item], record)
        answered[record.item] = record
    if not answered:
        raise SheetInputError(f"no answered record of the group {name} is for")
    rows = list(answered.values())
    try:
        options = sheet_options(rows)
    except ValueError as e:
        raise SheetInputError(str(e)) from None
    header = sheet_question(policy.question_id, question, rows[0], options)
    if policy.primitive == "score" and question is not None:
        # Every level the sheet shows, also one System 1 never answers with: it may be the right one.
        parsed = question if isinstance(question, ScoreQuestion) else parse_wire_question(dict(question))
        options = [str(level) for level in range(len(parsed.criteria))]
    if policy.calibrated:
        rows = apply_fits(rows, [fit]).records

    accepted: list[tuple[Identity, str]] = []
    for record in rows:
        routed = route_record(policy, record)
        if not routed.escalated:
            accepted.append((record.item, str(routed.predicted)))
    if size > len(accepted):
        raise SheetInputError(
            f"{name} accepts {len(accepted)} of the {len(rows)} answered records, fewer than the {size} to review"
        )
    _check_states([item for item, _ in accepted], text_of, answered)
    # Sorted first, so the same decisions in another file order give the same sample.
    accepted.sort(key=lambda a: (a[0][0] is not None, a[0][0] or "", a[0][1]))
    drawn = random.Random(seed).sample(accepted, size)
    form = render_form([item for item, _ in drawn], text_of, options, header, policy.question_id)
    return AcceptedSample(
        form,
        {
            "schema": POLICY_SAMPLE_KEY_SCHEMA,
            "question_id": policy.question_id,
            "model_served": policy.model_served,
            "primitive": policy.primitive,
            "policy_sha256": policy.policy_sha256,
            "fit_sha256": fit.fit_sha256 if policy.calibrated else None,
            "routing_rule": ROUTING_RULE,
            "error_budget": policy.error_budget,
            "alpha": alpha,
            "seed": seed,
            "answered": len(rows),
            "accepted": len(accepted),
            "options": options,
            "items": [
                {"n": n, "dataset": item[0], "item_id": item[1], "predicted": predicted}
                for n, (item, predicted) in enumerate(drawn, 1)
            ],
        },
    )


class _KeyItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    n: int = Field(ge=1)
    dataset: str | None
    item_id: str
    predicted: str


class _Key(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_: Literal["s1-policy-sample-key/1"] = Field(alias="schema")
    question_id: str
    model_served: str
    primitive: Literal["noul", "choice", "score"]
    policy_sha256: str
    fit_sha256: str | None
    routing_rule: str
    error_budget: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    alpha: float = Field(ge=MIN_ALPHA, lt=1, allow_inf_nan=False)
    seed: int
    records_sha256: str | None = None
    """The records file's hash, which `s1 policy sample` adds: `sample_accepted` reads no file."""
    answered: int = Field(ge=1)
    accepted: int = Field(ge=1, le=MAX_POPULATION)
    options: list[str] = Field(min_length=1)
    items: list[_KeyItem] = Field(min_length=1)


def _read_key(key: object) -> _Key:
    if not isinstance(key, Mapping):
        raise SampleKeyError(f"the key must be a JSON object, got {type(key).__name__}")
    if key.get("schema") != POLICY_SAMPLE_KEY_SCHEMA:
        raise SampleKeyError(f"not a key from `s1 policy sample`: its schema is not {POLICY_SAMPLE_KEY_SCHEMA!r}")
    try:
        doc = _Key.model_validate(key)
    except ValidationError as e:
        raise SampleKeyError("; ".join(pydantic_errors(e))) from None
    if [item.n for item in doc.items] != list(range(1, len(doc.items) + 1)):
        raise SampleKeyError("items: must be numbered from 1 in order")
    if max(Counter((item.dataset, item.item_id) for item in doc.items).values()) > 1:
        raise SampleKeyError("items: one item appears more than once")
    try:
        check_options(doc.options, doc.options, doc.question_id)  # an empty one would take a blank answer
    except ValueError as e:
        raise SampleKeyError(str(e)) from None
    if any(item.predicted not in doc.options for item in doc.items):
        raise SampleKeyError("items: an answer of System 1 is not one of the options")
    if not len(doc.items) <= doc.accepted <= doc.answered:
        raise SampleKeyError(f"need items <= accepted <= answered, got {len(doc.items)}, {doc.accepted}, {doc.answered}")
    return doc


def plan(key: Mapping) -> dict:
    """What a review of this sample can show, known before anyone answers it: `errors_allowed`, the
    most errors it may find and still show the budget is met (`None`: not even with none), and
    `smallest_size`, the fewest decisions a review that finds none needs. Both are `None` for a
    policy without a budget."""
    doc = _read_key(key)
    if doc.error_budget is None:
        return {"errors_allowed": None, "smallest_size": None}
    return {
        "errors_allowed": errors_allowed(len(doc.items), doc.accepted, doc.error_budget, doc.alpha),
        "smallest_size": smallest_sample(doc.accepted, doc.error_budget, doc.alpha),
    }


class WrongDecision(TypedDict):
    """A reviewed decision the reviewer answered otherwise."""

    dataset: str | None
    item_id: str
    predicted: str
    reviewed: str


class AcceptedEstimate(TypedDict):
    """What `estimate_accepted` returns (`s1-policy-sample/1`)."""

    schema: str
    question_id: str
    model_served: str
    primitive: str
    policy_sha256: str
    fit_sha256: str | None
    routing_rule: str
    records_sha256: str | None
    error_budget: float | None
    alpha: float
    answered: int
    accepted: int
    coverage: float
    reviewed: int
    errors: int
    accepted_error: float
    accepted_errors_upper: int
    accepted_error_upper: float
    meets_budget: bool | None
    wrong: list[WrongDecision]


def estimate_accepted(form: str, key: Mapping, *, allow_unverified: bool = False) -> AcceptedEstimate:
    """The finished sheet against its key. Every item must be answered: leaving out the ones that
    are hard to judge would leave a sample that is no longer random.

    `accepted_errors_upper` bounds how many of the `accepted` decisions are wrong, at confidence
    `1 - alpha`; `accepted_error_upper` is its share of them and `meets_budget` is that share
    `<= error_budget` (`None` without a budget). `wrong` lists the reviewed decisions the reviewer
    answered otherwise, by id.

    A sheet written with another key is a `ValueError`: its answers are for other decisions. So is one
    without a review id (`UnverifiedSheetError`; s1ops 0.30.0 and earlier printed none), unless
    `allow_unverified` says that it belongs to this key.
    """
    doc = _read_key(key)
    asked = sheet_question_id(form)
    # Compared as the sheet prints it: the record parser takes an id with newlines in it.
    if asked != "\n".join(doc.question_id.splitlines() or [""]):
        # Not quoted: a heading deleted from the sheet would put the first item's state in it.
        raise ValueError(f"the sheet does not ask the key's question, {doc.question_id!r}; pass the key written with this sheet")
    check_review(form, doc.question_id, [(item.dataset, item.item_id) for item in doc.items], allow_unverified=allow_unverified)
    answers = parse_answers(form, doc.options, quote_answer=False)
    numbers = {str(item.n) for item in doc.items}
    missing = [n for n in sorted(numbers, key=int) if n not in answers]
    if missing:
        raise ValueError(f"item {missing[0]}: no answer; the sheet must hold every item of its key")
    extra = [n for n in answers if n not in numbers]
    if extra:
        raise ValueError(f"item {extra[0]} is not in the key; pass the key written with this sheet")
    wrong: list[WrongDecision] = [
        {"dataset": item.dataset, "item_id": item.item_id, "predicted": item.predicted, "reviewed": answers[str(item.n)]}
        for item in doc.items
        if answers[str(item.n)] != item.predicted
    ]
    n = len(doc.items)
    upper = population_errors_upper(len(wrong), n, doc.accepted, doc.alpha)
    rate = upper / doc.accepted
    return {
        "schema": POLICY_SAMPLE_SCHEMA,
        "question_id": doc.question_id,
        "model_served": doc.model_served,
        "primitive": doc.primitive,
        "policy_sha256": doc.policy_sha256,
        "fit_sha256": doc.fit_sha256,
        "routing_rule": doc.routing_rule,
        "records_sha256": doc.records_sha256,
        "error_budget": doc.error_budget,
        "alpha": doc.alpha,
        "answered": doc.answered,
        "accepted": doc.accepted,
        "coverage": doc.accepted / doc.answered,
        "reviewed": n,
        "errors": len(wrong),
        "accepted_error": len(wrong) / n,
        "accepted_errors_upper": upper,
        "accepted_error_upper": rate,
        "meets_budget": None if doc.error_budget is None else rate <= doc.error_budget,
        "wrong": wrong,
    }

