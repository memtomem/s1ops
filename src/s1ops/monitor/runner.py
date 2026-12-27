"""Budget-guarded System 1 probe & batch runner under the Reserve-Then-Settle Ledger.

Key guarantees:
1. **Reserve-Then-Settle Accounting**: Every backend attempt first reserves its worst-case USD
   cost (`token_bound(state) * price_per_token`) in `Ledger` and settles it as `measured` when the
   backend reports a cost, `unsent` when the request provably never left, and `unknown` (charged at
   the reservation) otherwise. A measured cost above its reservation stops the run.
2. **Zero-State Privacy (`safe-v1`)**: Raw `state` text is hashed (`state_sha256`) in memory and
   never written to output `s1-record/1` JSONL files or ledger metadata.
3. **Automatic Probe Expansion (`probe_tasks`)**: Given a `NoulQuestion`, automatically constructs
   its `twin` (`ChoiceQuestion` with `{"yes", "no"}`) and `inverse` (the question's
   `x-s1-lint.inverse` when supplied, else a generated negation) for coherence auditing
   (`s1 lint probe-audit`). Each inverse record says which (`probe_inverse`).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import time
from typing import Any, NamedTuple, Protocol

from s1ops.contracts._validation import PicklableError
from s1ops.contracts.questions import (
    ChoiceQuestion,
    NoulQuestion,
    QuestionModel,
    ScoreQuestion,
    question_id,
)
from s1ops.contracts.records import (
    ANSWER_KEYS,
    ERROR_CODE,
    MODEL_NAME,
    StateValue,
    canonical_state,
    label_problem,
    reads_back,
    short_repr,
    state_sha256,
    surrogate_problem,
)
from s1ops.ledger.journal import BudgetExceeded, Ledger, LedgerUnusable, Reservation, token_bound
from s1ops.lint.loader import parse_question
from s1ops.lint.rules import RULES


@dataclass(frozen=True)
class BackendResponse:
    """What a backend returns for one question. `run_batch` keeps only `answer`'s `ANSWER_KEYS` for the
    question's primitive, and an answer it could not read back as a record is an `invalid_response`."""

    model_served: str
    answer: dict[str, Any]
    cost_usd: float
    latency_ms: float


class BackendError(PicklableError, RuntimeError):
    """A backend attempt that produced no usable answer.

    The message is `error_code` plus a fixed phrase, never server-supplied text: a server may echo
    the request, and the request carries the raw `state`.
    """

    def __init__(
        self,
        error_code: str,
        *,
        sent: bool | None,
        retryable: bool = False,
        retry_after_s: float | None = None,
        usage_usd: float | None = None,
    ) -> None:
        super().__init__(f"{error_code}: the backend returned no usable answer")
        self.error_code = error_code
        self.sent = sent
        """`False` only when the request provably never left; `None` when that is unknown."""
        self.retryable = retryable
        self.retry_after_s = retry_after_s
        """The server's requested wait before retrying, in seconds."""
        self.usage_usd = usage_usd
        """Measured cost when a response arrived with valid usage but an unusable answer."""


@dataclass(frozen=True)
class FanOutResult:
    """What a backend's optional `infer_many` returns for one request that asked several questions.

    `outcomes` has one entry per question, in the order asked: the answer's keys, or a `BackendError`
    for that question alone (a refusal, an answer that could not be read). `model_served`, `cost_usd`
    and `latency_ms` belong to the request, so every answer of it carries the same three.
    """

    outcomes: tuple[dict[str, Any] | BackendError, ...]
    model_served: str
    cost_usd: float
    latency_ms: float


class Backend(Protocol):
    """Protocol for System 1 execution backends (`/v1/systemone`, `/v1/decisions`, or mock).

    Custom backends receive string states only unless they declare `accepts_json_state = True`.
    Backends must not mutate a structured `state` in place.

    A backend that can ask several questions in one request also defines `infer_many(state,
    questions, *, model_requested) -> FanOutResult` and `max_fan_out` (the most questions one request
    may carry), and may define `check_fan_out(state, questions)`, raising `ValueError` for a request
    it cannot send; `run_batch(fan_out=True)` uses them.

    A backend is trusted with the contents of what it returns. `run_batch` copies only the answer keys
    (`ANSWER_KEYS`), `model_served`, `latency_ms` and a failure's `error_code`, holds the last three to
    their shapes (`MODEL_NAME`, a finite number >= 0, `ERROR_CODE`; otherwise `invalid_response`) and
    checks that a record holding them reads back, but it does not compare an answer's options or levels
    with the question asked, nor tell a code from text that looks like one. The shipped backends do
    both; a custom backend that puts `state` text into an answer or a code writes it to the records.
    """

    def infer(
        self,
        state: StateValue,
        question: QuestionModel,
        *,
        model_requested: str,
    ) -> BackendResponse:
        ...


class DeterministicMockBackend:
    """100% offline deterministic System 1 backend for testing, dry-runs, and CI."""

    accepts_json_state = True

    def __init__(
        self,
        *,
        served_model: str | None = None,
        cost_per_token_usd: float = 1e-7,
    ) -> None:
        self.served_model = served_model
        self.cost_per_token_usd = cost_per_token_usd

    def infer(
        self,
        state: StateValue,
        question: QuestionModel,
        *,
        model_requested: str,
    ) -> BackendResponse:
        state_text = canonical_state(state)
        qid = question_id(question)
        seed_bytes = hashlib.sha256(f"{state_text}::{qid}".encode("utf-8")).digest()
        u = int.from_bytes(seed_bytes[:4], "big") / 0xFFFFFFFF
        p = round(0.05 + 0.90 * u, 6)
        served = self.served_model or model_requested
        tokens = token_bound(state_text) + token_bound(json.dumps(question.wire_dict()))
        cost = round(tokens * self.cost_per_token_usd, 8)
        latency = round(15.0 + 10.0 * u, 2)

        if isinstance(question, NoulQuestion):
            return BackendResponse(
                model_served=served,
                answer={"p": p},
                cost_usd=cost,
                latency_ms=latency,
            )
        if isinstance(question, ChoiceQuestion):
            keys = list(question.criteria.keys())
            if keys == ["yes", "no"]:
                probs = {"yes": p, "no": round(1.0 - p, 6)}
            else:
                raw_weights = [
                    ((seed_bytes[i % len(seed_bytes)] + 1) / 256.0)
                    for i in range(len(keys))
                ]
                total = sum(raw_weights)
                probs = {k: round(w / total, 6) for k, w in zip(keys, raw_weights)}
                # fix rounding residual on first key
                diff = round(1.0 - sum(probs.values()), 6)
                probs[keys[0]] = round(probs[keys[0]] + diff, 6)
            top_c = max(probs.items(), key=lambda kv: kv[1])[0]
            return BackendResponse(
                model_served=served,
                answer={
                    "choice": top_c,
                    "probabilities": probs,
                    "confidence": probs[top_c],
                },
                cost_usd=cost,
                latency_ms=latency,
            )
        if isinstance(question, ScoreQuestion):
            n_lv = len(question.criteria)
            raw_weights = [
                ((seed_bytes[(i + 3) % len(seed_bytes)] + 1) / 256.0)
                for i in range(n_lv)
            ]
            total = sum(raw_weights)
            probs = {str(i): round(w / total, 6) for i, w in enumerate(raw_weights)}
            diff = round(1.0 - sum(probs.values()), 6)
            probs["0"] = round(probs["0"] + diff, 6)
            top_k = max(probs.items(), key=lambda kv: kv[1])[0]
            exp_score = round(sum(int(k) * v for k, v in probs.items()), 6)
            return BackendResponse(
                model_served=served,
                answer={
                    "score": exp_score,
                    "probabilities": probs,
                    "confidence": probs[top_k],
                },
                cost_usd=cost,
                latency_ms=latency,
            )
        raise ValueError(f"Unsupported question model: {type(question)}")

    max_fan_out = 400

    def infer_many(
        self,
        state: StateValue,
        questions: Sequence[QuestionModel],
        *,
        model_requested: str,
    ) -> FanOutResult:
        """Each question's answer is `infer`'s; the request is costed once, its state counted once."""
        state_text = canonical_state(state)
        answers = tuple(self.infer(state, q, model_requested=model_requested).answer for q in questions)
        qids = "|".join(question_id(q) for q in questions)
        seed_bytes = hashlib.sha256(f"{state_text}::{qids}".encode("utf-8")).digest()
        u = int.from_bytes(seed_bytes[:4], "big") / 0xFFFFFFFF
        tokens = token_bound(state_text) + sum(token_bound(json.dumps(q.wire_dict())) for q in questions)
        return FanOutResult(
            outcomes=answers,
            model_served=self.served_model or model_requested,
            cost_usd=round(tokens * self.cost_per_token_usd, 8),
            latency_ms=round(15.0 + 10.0 * u, 2),
        )


def check_questions(work_questions: Sequence[ProbeTask | tuple[str, str, QuestionModel]], backend: Backend | None = None) -> None:
    """Reject questions no backend can answer, or this one cannot, before anything is reserved.

    A backend may define `check_question(question)`, raising `ValueError` for a question its API
    cannot take.
    """
    check = getattr(backend, "check_question", None)
    for name, role, q, *_ in work_questions:
        if isinstance(q, (ChoiceQuestion, ScoreQuestion)) and not q.criteria:
            raise ValueError(f"question {name!r}: {q.type} criteria is empty")
        if check is not None:
            try:
                check(q)
            except ValueError as e:
                probe = "" if role in ("primary", "noul") else f" ({role} probe)"
                raise ValueError(f"question {name!r}{probe}: {e}") from None


def check_backend_states(states: Sequence[Mapping[str, Any]], backend: Backend) -> None:
    """Reject states `backend` cannot accept, before anything is reserved.

    Custom backends receive string states only unless they set `accepts_json_state = True`.
    A backend may also define `check_state(state)`, raising `ValueError` for a state its API
    cannot take (never quoting state content).
    """
    accepts_json = bool(getattr(backend, "accepts_json_state", False))
    check = getattr(backend, "check_state", None)
    for i, row in enumerate(states, start=1):
        state = row["state"]
        if not isinstance(state, str) and not accepts_json:
            raise ValueError(f"row {i}: 'state' must be a string for this backend, got {type(state).__name__}")
        if check is not None:
            try:
                check(state)
            except ValueError as e:
                raise ValueError(f"row {i}: {e}") from None


def check_states(states: Sequence[Any], backend: Backend | None = None) -> None:
    """Reject state rows `run_batch` cannot send, before anything is reserved.

    Each row needs `item_id` (a string or integer) and `state` (a string, JSON object, or JSON
    array — valid pure JSON with finite numbers, string dict keys, and no lone surrogates), and no
    two rows may be the same item as records key it, `(row.get("dataset", "default"), str(item_id))`
    (an explicit `null` dataset stays `None`): both would be paid for, and every reader of the
    output refuses an item that appears twice in a group. When `backend` is given, also checks
    `accepts_json_state` and any `backend.check_state(state)`. Messages name rows, fields, types,
    limits, or surrogate code points, never state content, since `state` must not leave the process.
    """
    seen: dict[tuple[Any, str], int] = {}
    for i, row in enumerate(states, start=1):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {i} is not an object")
        if "item_id" not in row or "state" not in row:
            raise ValueError(f"row {i} is missing 'item_id' or 'state'")
        item_id = row["item_id"]
        if isinstance(item_id, bool) or not isinstance(item_id, (str, int)) or item_id == "":
            raise ValueError(f"row {i}: 'item_id' must be a non-empty string or an integer, got {type(item_id).__name__}")
        try:
            canonical_state(row["state"])
        except ValueError as e:
            raise ValueError(f"row {i}: {e}") from None
        dataset = row.get("dataset")
        if dataset is not None and (not isinstance(dataset, str) or not dataset):
            raise ValueError(f"row {i}: 'dataset' must be a non-empty string, got {type(dataset).__name__}")
        split = row.get("split")
        if split is not None and (not isinstance(split, str) or not split):
            raise ValueError(f"row {i}: 'split' must be a non-empty string, got {type(split).__name__}")
        # These three are copied into every record of the row, and a reader refuses a lone surrogate.
        for field in ("item_id", "dataset", "split"):
            problem = surrogate_problem(f"'{field}'", row[field]) if isinstance(row.get(field), str) else None
            if problem is not None:
                raise ValueError(f"row {i}: {problem}")
        key = (row.get("dataset", "default"), str(item_id))
        if key in seen:
            raise ValueError(f"row {i} is the same item as row {seen[key]}: (dataset, item_id) = {key!r}")
        seen[key] = i
    if backend is not None:
        check_backend_states(states, backend)


def _label_options(question: QuestionModel) -> Collection[Any]:
    """The options a label of this question names: what the shipped backends require a response's keys to be."""
    if isinstance(question, ChoiceQuestion):
        return list(question.criteria)
    if isinstance(question, ScoreQuestion):
        return range(len(question.criteria))
    return ()


def row_questions(row: Mapping[str, Any], row_num: int, known_names: Collection[Any] | None = None) -> set[str] | None:
    """The question names selected by `row["questions"]`, or `None` when absent/null (every question). Without
    `known_names`, a name of no question is not told."""
    qlist = row.get("questions")
    if qlist is None:
        return None
    if isinstance(qlist, (str, bytes, bytearray)) or not isinstance(qlist, Sequence):
        raise ValueError(f"row {row_num}: 'questions' must be a list of question names, got {type(qlist).__name__}")
    if not qlist:
        raise ValueError(f"row {row_num}: 'questions' must not be empty")
    selected: set[str] = set()
    for qname in qlist:
        if not isinstance(qname, str):
            raise ValueError(f"row {row_num}: 'questions' entries must be strings, got {type(qname).__name__}")
        if qname in selected:
            raise ValueError(f"row {row_num}: duplicate question {short_repr(qname)} in 'questions'")
        if known_names is not None and qname not in known_names:
            raise ValueError(f"row {row_num}: unknown question {short_repr(qname)} in 'questions'")
        selected.add(qname)
    return selected


def check_labels(states: Sequence[Mapping[str, Any]], work_questions: Sequence[ProbeTask | tuple[str, str, QuestionModel]]) -> None:
    """Reject a row's `questions`, `label` or `labels` before anything is reserved.

    Run after `check_states`. Each row may carry optional `"questions"` (a non-empty list of distinct
    question-name strings present in `work_questions`) to restrict which questions it is sent with, and
    either `"label"` (applied to every selected question in `LABELED_ROLES`) or `"labels"` (a mapping of
    question-name strings to per-question labels), never both keys. Every label must suit the record of
    the question it goes onto, whether the call would have answered or not: the reader ignores a label on
    a no-answer record, but a run should not start on a file that is wrong.
    """
    known_names = {name for name, *_ in work_questions}
    labeled_tasks: list[tuple[Any, QuestionModel]] = []
    labeled_by_name: dict[Any, list[QuestionModel]] = {}
    for name, role, q, *_ in work_questions:
        if role in LABELED_ROLES:
            labeled_tasks.append((name, q))
            labeled_by_name.setdefault(name, []).append(q)

    for i, row in enumerate(states, start=1):
        selected = row_questions(row, i, known_names)
        if "label" in row and "labels" in row:
            raise ValueError(f"row {i}: carry 'label' or 'labels', not both")
        raw_labels = row.get("labels")
        if raw_labels is not None:
            if not isinstance(raw_labels, Mapping):
                raise ValueError(f"row {i}: 'labels' must be an object, got {type(raw_labels).__name__}")
            for qname, val in raw_labels.items():
                if not isinstance(qname, str):
                    raise ValueError(f"row {i}: 'labels' keys must be strings, got {type(qname).__name__}")
                if qname not in known_names:
                    raise ValueError(f"row {i}: unknown question {short_repr(qname)} in 'labels'")
                if selected is not None and qname not in selected:
                    raise ValueError(f"row {i}: 'labels' names {short_repr(qname)}, which 'questions' leaves out")
                for q in labeled_by_name.get(qname, ()):
                    problem = label_problem(q.type, val, _label_options(q))
                    if problem is not None:
                        raise ValueError(f"row {i}: question {short_repr(qname)}: {problem}")
        else:
            for name, q in labeled_tasks:
                if selected is not None and name not in selected:
                    continue
                problem = label_problem(q.type, row.get("label"), _label_options(q))
                if problem is not None:
                    raise ValueError(f"row {i}: question {short_repr(name)}: {problem}")


def _check_state_tokens(value: object) -> float:
    """Validate a custom backend's `state_token_bound` return value so NaN/negative values cannot
    collapse reservations to the $1e-6 floor, without echoing arbitrary return objects."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"state_token_bound must return a finite number >= 0, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"state_token_bound must return a finite number >= 0, got {value!r}")
    return float(value)


def check_reservation(worst_usd_per_token: float, reserve_overhead_tokens: float) -> None:
    """Reject reservation inputs that would collapse every reservation to the $1e-6 floor."""
    for name, value, low in (
        ("worst_usd_per_token", worst_usd_per_token, "> 0"),
        ("reserve_overhead_tokens", reserve_overhead_tokens, ">= 0"),
    ):
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        if not ok or value < 0 or (low == "> 0" and value == 0):
            raise ValueError(f"{name} must be a finite number {low}, got {value!r}")


def _settle_failure(ledger: Ledger, reservation: Reservation, error: BackendError) -> None:
    if error.usage_usd is not None:
        ledger.settle(reservation, error.usage_usd, outcome="measured")
    elif error.sent is False:
        ledger.settle(reservation, 0.0, outcome="unsent")
    else:
        ledger.settle(reservation, outcome="unknown")


def _readable(record: Mapping[str, Any]) -> bool:
    """Whether a reader would take `record` as `s1 probe` writes it (`records.reads_back`)."""
    return reads_back(record)


def _answered_record(envelope: Mapping[str, Any], resp: BackendResponse, primitive: str, tail: Mapping[str, Any]) -> dict[str, Any] | None:
    """The record of an answer, or `None` when it cannot be one: a `model_served` that is not a model name
    (`MODEL_NAME`, which `None` is not), a `latency_ms` that is not a finite number >= 0 (`build_record`'s
    rules; the reader checks neither), or a record no reader would take. Only the answer keys are copied,
    so nothing a backend returns can set `state`, an identity field or a `label`, and `probabilities` is
    copied into a mapping of the record's own, so a backend that reuses its mapping cannot change a record
    it already returned."""
    model = resp.model_served
    if not isinstance(model, str) or not MODEL_NAME.fullmatch(model) or not _latency_ok(resp.latency_ms):
        return None
    if not isinstance(resp.answer, Mapping):
        return None
    answer = {key: value for key, value in resp.answer.items() if key in ANSWER_KEYS[primitive]}
    if isinstance(answer.get("probabilities"), Mapping):
        # A copy, read once: the backend's own mapping may be reused and changed by a later call, which
        # would change this record after it was read back (#235).
        answer["probabilities"] = dict(answer["probabilities"].items())
    record = {**envelope, "model_served": resp.model_served, "latency_ms": resp.latency_ms, **answer, **tail}
    return record if _readable(record) else None


def _record_parts(
    item: Mapping[str, Any], state_sha: str, task: ProbeTask, model_requested: str, probe_mode: bool, *, qid: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A record's identity fields (`envelope`) and what follows the answer (`tail`: label, probe role)."""
    base_name, role, q_model, inverse_source = task
    envelope: dict[str, Any] = {
        "schema": "s1-record/1",
        "dataset": item.get("dataset", "default"),
        "item_id": str(item["item_id"]),
        "state_sha256": state_sha,
        "question_id": qid if qid is not None else question_id(q_model),
        "primitive": q_model.type,
        "model_requested": model_requested,
    }
    if item.get("split") is not None:
        envelope["split"] = item["split"]
    tail: dict[str, Any] = {}
    if role in LABELED_ROLES:
        row_labels = item.get("labels")
        if "label" in item:
            tail["label"] = item["label"]
        elif row_labels is not None and base_name in row_labels:
            tail["label"] = row_labels[base_name]
    if probe_mode and role in ("noul", "twin", "inverse"):
        tail["probe_role"] = role
        tail["probe_question"] = base_name
        if inverse_source is not None:
            tail["probe_inverse"] = inverse_source
    return envelope, tail


def _failed_record(envelope: Mapping[str, Any], error_code: object, tail: Mapping[str, Any]) -> dict[str, Any]:
    """A failure record. A code that is not one (`ERROR_CODE`, the rule `build_record` holds to) is
    `invalid_response`: the reader does not check `error_code`, and a backend's code could carry what a
    server sent."""
    if not isinstance(error_code, str) or not ERROR_CODE.fullmatch(error_code):
        error_code = "invalid_response"
    rec = {**envelope, "model_served": None, "error_code": error_code, **tail}
    if not _readable(rec):
        rec["error_code"] = "invalid_response"
    return rec


def _latency_ok(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:  # an int past the float range
        return False


def _row_tasks(item: Mapping[str, Any], work_questions: Sequence[ProbeTask]) -> list[ProbeTask]:
    """The tasks a states row asks, in order (its `questions` filter applied)."""
    row_questions = item.get("questions")
    if row_questions is None:
        return list(work_questions)
    selected = set(row_questions)
    return [t for t in work_questions if t.name in selected]


def _chunks(tasks: Sequence[ProbeTask], size: int) -> list[list[ProbeTask]]:
    return [list(tasks[i : i + size]) for i in range(0, len(tasks), size)]


def check_fan_out(states: Sequence[Mapping[str, Any]], work_questions: Sequence[ProbeTask], backend: Backend) -> int:
    """Raise `ValueError` unless `backend` can send every request `run_batch(fan_out=True)` would, before
    anything is reserved; return the backend's `max_fan_out`.

    The backend needs a callable `infer_many` and a `max_fan_out` that is a positive integer, and every
    request (each states row's selected questions, `max_fan_out` at a time) passes its `check_fan_out`.
    """
    if not callable(getattr(backend, "infer_many", None)):
        raise ValueError("this backend cannot ask several questions in one request (it has no infer_many)")
    size = getattr(backend, "max_fan_out", None)
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError(f"the backend's max_fan_out must be a positive integer, got {short_repr(size)}")
    check = getattr(backend, "check_fan_out", None)
    if check is not None:
        for i, item in enumerate(states, start=1):
            for chunk in _chunks(_row_tasks(item, work_questions), size):
                try:
                    check(item["state"], [t.question for t in chunk])
                except ValueError as e:
                    raise ValueError(f"row {i}: {e}") from None
    return size


def _fan_out_records(
    parts: Sequence[tuple[ProbeTask, dict[str, Any], dict[str, Any]]], result: object
) -> tuple[list[dict[str, Any]] | None, int]:
    """The records of one answered request and how many hold an answer, or `(None, 0)` when the response
    as a whole cannot be used: not a `FanOutResult`, a model name no record could hold (`MODEL_NAME`), a
    `latency_ms` that is not a finite number >= 0 (both are the request's, so either voids every outcome,
    a question's own failure included), or not one outcome per question asked."""
    if not isinstance(result, FanOutResult):
        return None, 0
    model = result.model_served
    outcomes = result.outcomes
    if (
        not isinstance(model, str)
        or not MODEL_NAME.fullmatch(model)
        or not _latency_ok(result.latency_ms)
        or not isinstance(outcomes, (tuple, list))
        or len(outcomes) != len(parts)
    ):
        return None, 0
    records: list[dict[str, Any]] = []
    answered = 0
    for (task, envelope, tail), outcome in zip(parts, outcomes):
        rec = None
        if isinstance(outcome, BackendError):
            rec = _failed_record(envelope, outcome.error_code, tail)
        elif isinstance(outcome, Mapping):
            resp = BackendResponse(model_served=model, answer=dict(outcome), cost_usd=result.cost_usd, latency_ms=result.latency_ms)
            rec = _answered_record(envelope, resp, task.question.type, tail)
            if rec is not None:
                answered += 1
        if rec is None:
            rec = _failed_record(envelope, "invalid_response", tail)
        records.append(rec)
    return records, answered


def _backoff_s(attempt: int, initial: float, maximum: float) -> float:
    return min(maximum, initial * 2**attempt)


def _retry_wait(error: BackendError, attempt: int, initial: float, maximum: float, max_retry_after: float) -> float | None:
    """Seconds to wait before retrying after `error`, or `None` when the server asked for longer than
    `max_retry_after` (which ends the retries)."""
    wait = error.retry_after_s
    if wait is None:
        return _backoff_s(attempt, initial, maximum)
    return None if wait > max_retry_after else wait


_KNOWN_RULES = frozenset(RULES)
LABELED_ROLES = ("primary", "noul")
"""The probe roles a states row's `label` is copied to; a twin or inverse answers another wording."""


class ProbeTask(NamedTuple):
    name: str
    role: str
    question: QuestionModel
    inverse_source: str | None = None


def _read_question(name: str, raw: QuestionModel | dict[str, Any]) -> tuple[QuestionModel, NoulQuestion | None]:
    """A question and its supplied inverse, read as `s1 lint check` reads them."""
    if isinstance(raw, (NoulQuestion, ChoiceQuestion, ScoreQuestion)):
        return raw, None
    spec = parse_question(name, raw, _KNOWN_RULES)
    if spec.errors:
        raise ValueError(f"question {name!r}: {'; '.join(spec.errors)}")
    return spec.question, spec.inverse


def _generated_inverse(q: NoulQuestion) -> NoulQuestion:
    criteria = None
    if q.criteria is not None:
        criteria = {k: q.criteria[other] for k, other in (("true", "false"), ("false", "true")) if other in q.criteria}
    return NoulQuestion(instructions=f"Is it false that: {q.instructions.strip()}", criteria=criteria)


def probe_tasks(
    questions: Mapping[str, QuestionModel | dict[str, Any]],
    *,
    probe_mode: bool,
) -> list[ProbeTask]:
    """The questions `run_batch` sends, in order.

    A dict question may carry an `x-s1-lint` / `x-jev-lint` extension, read and stripped as lint
    does, so its `question_id` is lint's. In probe mode a `NoulQuestion` becomes `noul`, `twin`
    (yes/no `ChoiceQuestion`) and `inverse`: the extension's `inverse` when one is supplied,
    otherwise "Is it false that: <instructions>" with the true/false criteria swapped (only for
    string instructions). Everything else is `primary`.

    Raises `ValueError` for a name or a wording that holds a lone surrogate: a probe's name is copied
    into its records, which no reader would then take, and `question_id` cannot hash such a wording.
    Here, so that every question is refused before anything is reserved, not when its turn comes.
    """
    out: list[ProbeTask] = []
    for name, raw in questions.items():
        problem = surrogate_problem("the name", name) if isinstance(name, str) else None
        if problem is not None:
            raise ValueError(f"question {name!r}: {problem}")
        q, supplied = _read_question(name, raw)
        if probe_mode and isinstance(q, NoulQuestion) and (supplied is not None or isinstance(q.instructions, str)):
            out.append(ProbeTask(name, "noul", q))
            twin = ChoiceQuestion(
                instructions=q.instructions,
                criteria={"yes": "True / Yes", "no": "False / No"},
            )
            out.append(ProbeTask(name, "twin", twin))
            if supplied is not None:
                out.append(ProbeTask(name, "inverse", supplied, "supplied"))
            else:
                out.append(ProbeTask(name, "inverse", _generated_inverse(q), "generated"))
        else:
            out.append(ProbeTask(name, "primary", q))
    for task in out:
        try:
            question_id(task.question)
        except UnicodeEncodeError as e:
            raise ValueError(f"question {task.name!r} ({task.role}): {surrogate_problem('the wording', e.object)}") from None
    return out


def expand_probes(
    questions: Mapping[str, QuestionModel | dict[str, Any]],
) -> list[tuple[str, str, QuestionModel]]:
    """`(base_name, probe_role, QuestionModel)` for each probe `run_batch(probe_mode=True)` sends."""
    return [(t.name, t.role, t.question) for t in probe_tasks(questions, probe_mode=True)]


def run_batch(
    states: Sequence[Mapping[str, Any]],
    questions: Mapping[str, QuestionModel | dict[str, Any]],
    *,
    backend: Backend,
    ledger: Ledger,
    model_requested: str,
    worst_usd_per_token: float = 2e-6,
    reserve_overhead_tokens: float | None = None,
    probe_mode: bool = False,
    max_retries: int = 0,
    backoff_initial_s: float = 0.5,
    backoff_max_s: float = 8.0,
    max_retry_after_s: float = 60.0,
    on_record: Callable[[dict[str, Any]], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    fan_out: bool = False,
    on_attempt: Callable[[], None] | None = None,
) -> list[dict[str, Any]]:
    """Run System 1 questions over a batch of states with strict `Ledger` reserve-then-settle.

    `model_requested` is the name sent to the backend. It has no default: `model_served` is whatever the
    server reports, and a server that echoes the request reports this name. It must be a non-empty string,
    the rule `read_records` applies to the records written here.

    Each attempt reserves `(token_bound(state) + token_bound(question) + reserve_overhead_tokens) *
    worst_usd_per_token`. `reserve_overhead_tokens` defaults to the backend's own
    `reserve_overhead_tokens` attribute (the server-side prompt tokens it bills per request), or 0.
    A retryable `BackendError` is retried up to `max_retries` times, waiting the
    server's `Retry-After` or an exponential backoff; a requested wait above `max_retry_after_s` ends
    the retries instead. An item that still fails gets a no-answer record: `model_served: null` and its
    `error_code`. Each record is passed to `on_record` as soon as it exists, so a run that stops early
    keeps what it already paid for. A measured cost above its reservation raises `LedgerUnusable` after
    that record is passed on.

    Every record is one `read_records` takes: each row's `questions`, `label` and `labels` are checked
    before anything is reserved (`check_labels`, where `questions` entries and `labels` keys are
    question-name strings matching `questions`), and a response that would not read back, or whose
    `model_served` is not a model name (`MODEL_NAME`) or whose `latency_ms` is not a finite number >= 0,
    is settled as the `invalid_response` a shipped backend raises, not retried, and recorded with no
    answer; a failure's `error_code` that is not a code (`ERROR_CODE`) is recorded as `invalid_response`.
    A `cost_usd` that is neither valid nor `None` still raises from `Ledger.settle`.

    With `fan_out=True` each states row's selected questions go `backend.max_fan_out` at a time in one
    request (`backend.infer_many`), reserved, settled and retried as one: the reservation counts the
    state and the overhead once, and the records have the fields and order the questions asked alone would
    give, with the request's `model_served` and `latency_ms` on every answer; a server may answer a question
    differently when it is asked beside others. It refuses `probe_mode`, since
    a twin or inverse asked beside its question would no longer be asked as written, and a backend that
    cannot fan out (`check_fan_out`), before anything is reserved. `on_attempt` is called after each
    reservation, so a caller can count requests. `infer_many` is held to the rules `infer` is, per request:
    a `model_served` or `latency_ms` that breaks them voids every question of the request, a question's
    own failure included.

    Never writes raw `state` into returned `s1-record/1` dicts or ledger metadata.
    """
    if not isinstance(model_requested, str) or not model_requested:
        raise ValueError(f"model_requested must be a non-empty string, got {model_requested!r}")
    problem = surrogate_problem("model_requested", model_requested)
    if problem is not None:
        raise ValueError(problem)
    work_questions = probe_tasks(questions, probe_mode=probe_mode)

    check_states(states)
    check_labels(states, work_questions)
    check_questions(work_questions, backend)
    check_backend_states(states, backend)
    if fan_out:
        if probe_mode:
            raise ValueError("fan_out asks each question as written: it cannot be combined with probe_mode")
        fan_out_size = check_fan_out(states, work_questions, backend)
    if reserve_overhead_tokens is None:
        reserve_overhead_tokens = getattr(backend, "reserve_overhead_tokens", 0.0)
    check_reservation(worst_usd_per_token, reserve_overhead_tokens)

    state_token_bound = getattr(backend, "state_token_bound", None)
    prepared: list[tuple[Mapping[str, Any], str, str, float]] = []
    for i, item in enumerate(states, start=1):
        state = item["state"]
        state_canon = canonical_state(state)
        state_sha = hashlib.sha256(state_canon.encode("utf-8")).hexdigest()
        if state_token_bound is not None:
            try:
                state_tokens = _check_state_tokens(state_token_bound(state))
            except ValueError as e:
                raise ValueError(f"row {i}: {e}") from None
        else:
            state_tokens = token_bound(state_canon)
        prepared.append((item, state_canon, state_sha, state_tokens))

    records_out: list[dict[str, Any]] = []
    if fan_out:
        for item, _, state_sha, state_tokens in prepared:
            for chunk in _chunks(_row_tasks(item, work_questions), fan_out_size):
                _run_fan_out_request(
                    item,
                    state_sha,
                    state_tokens,
                    chunk,
                    backend=backend,
                    ledger=ledger,
                    model_requested=model_requested,
                    worst_usd_per_token=worst_usd_per_token,
                    reserve_overhead_tokens=reserve_overhead_tokens,
                    max_retries=max_retries,
                    backoff_initial_s=backoff_initial_s,
                    backoff_max_s=backoff_max_s,
                    max_retry_after_s=max_retry_after_s,
                    on_record=on_record,
                    on_attempt=on_attempt,
                    sleep=sleep,
                    records_out=records_out,
                )
        return records_out

    for item, _, state_sha, state_tokens in prepared:
        dataset = item.get("dataset", "default")
        item_id = str(item["item_id"])
        state = item["state"]

        row_questions = item.get("questions")
        selected = set(row_questions) if row_questions is not None else None

        for base_name, role, q_model, inverse_source in work_questions:
            if selected is not None and base_name not in selected:
                continue
            qid = question_id(q_model)
            q_wire = json.dumps(q_model.wire_dict())
            est_tokens = state_tokens + token_bound(q_wire) + reserve_overhead_tokens
            worst_usd = max(1e-6, round(est_tokens * worst_usd_per_token, 8))
            envelope, tail = _record_parts(
                item, state_sha, ProbeTask(base_name, role, q_model, inverse_source), model_requested, probe_mode, qid=qid
            )

            attempt = 0
            refused: BudgetExceeded | None = None
            while True:
                try:
                    reservation = ledger.reserve(
                        worst_usd,
                        dataset=dataset,
                        item_id=item_id,
                        question_id=qid,
                        model_requested=model_requested,
                    )
                except BudgetExceeded as e:
                    if attempt == 0:
                        raise
                    # A paid attempt already failed: record it before stopping.
                    refused = e
                    break
                settling = False
                try:
                    if on_attempt is not None:
                        on_attempt()
                    try:
                        resp = backend.infer(
                            state,
                            q_model,
                            model_requested=model_requested,
                        )
                        error: BackendError | None = None
                    except BackendError as e:
                        error = e
                    if error is None:
                        # Before settling: `Ledger.settle` itself refuses a `model_served` JSON cannot hold.
                        answered = _answered_record(envelope, resp, q_model.type, tail)
                        if answered is None:
                            error = BackendError("invalid_response", sent=True, usage_usd=resp.cost_usd)
                    if error is None:
                        cost_usd, model_served = resp.cost_usd, resp.model_served
                    # From here on a failure is the settlement's own; settling again could charge twice.
                    settling = True
                    if error is None:
                        ledger.settle(
                            reservation,
                            cost_usd,
                            outcome="measured",
                            model_served=model_served,
                        )
                    else:
                        _settle_failure(ledger, reservation, error)
                except BaseException:
                    if not settling:
                        # The request may have left: charge the reservation rather than nothing.
                        ledger.settle(reservation, outcome="unknown")
                    raise
                if error is None or ledger.overrun or not error.retryable or attempt >= max_retries:
                    break
                wait = _retry_wait(error, attempt, backoff_initial_s, backoff_max_s, max_retry_after_s)
                if wait is None:
                    break
                sleep(wait)
                attempt += 1

            if error is None:
                rec = answered
            else:
                rec = _failed_record(envelope, error.error_code, tail)
            records_out.append(rec)
            if on_record is not None:
                on_record(rec)
            if ledger.overrun:
                raise LedgerUnusable(ledger.overrun)
            if refused is not None:
                raise refused

    return records_out


def _run_fan_out_request(
    item: Mapping[str, Any],
    state_sha: str,
    state_tokens: float,
    chunk: Sequence[ProbeTask],
    *,
    backend: Backend,
    ledger: Ledger,
    model_requested: str,
    worst_usd_per_token: float,
    reserve_overhead_tokens: float,
    max_retries: int,
    backoff_initial_s: float,
    backoff_max_s: float,
    max_retry_after_s: float,
    on_record: Callable[[dict[str, Any]], None] | None,
    on_attempt: Callable[[], None] | None,
    sleep: Callable[[float], None],
    records_out: list[dict[str, Any]],
) -> None:
    """One request of `run_batch(fan_out=True)`: the rules of one question asked alone, per request.

    A failed request gives every question its error code; an answered one gives each question its
    answer or its own failure, and is settled `measured` when any answer reads back. A response that
    cannot be used as a whole (`_fan_out_records`) or holds no readable answer is settled as the
    `invalid_response` of one question asked alone, at its measured cost when there is one.
    """
    parts = [(task, *_record_parts(item, state_sha, task, model_requested, False)) for task in chunk]
    questions = [task.question for task in chunk]
    qids = [envelope["question_id"] for _, envelope, _ in parts]
    est_tokens = state_tokens + sum(token_bound(json.dumps(q.wire_dict())) for q in questions) + reserve_overhead_tokens
    worst_usd = max(1e-6, round(est_tokens * worst_usd_per_token, 8))
    dataset = item.get("dataset", "default")
    item_id = str(item["item_id"])
    state = item["state"]

    attempt = 0
    refused: BudgetExceeded | None = None
    error: BackendError | None = None
    records: list[dict[str, Any]] | None = None
    while True:
        try:
            reservation = ledger.reserve(
                worst_usd,
                dataset=dataset,
                item_id=item_id,
                question_ids=qids,
                model_requested=model_requested,
            )
        except BudgetExceeded as e:
            if attempt == 0:
                raise
            # A paid attempt already failed: record it before stopping.
            refused = e
            break
        settling = False
        records = None
        try:
            if on_attempt is not None:
                on_attempt()
            try:
                result = backend.infer_many(state, questions, model_requested=model_requested)
                error = None
            except BackendError as e:
                error = e
            if error is None:
                # Every record is built and read back before settling, as for one question.
                records, answered = _fan_out_records(parts, result)
                if records is None or not answered:
                    error = BackendError("invalid_response", sent=True, usage_usd=getattr(result, "cost_usd", None))
                else:
                    cost_usd, model_served = result.cost_usd, result.model_served
            # A retry is decided by the request's error; the records of a failed request are built here, before settling.
            retry = error is not None and records is None
            if records is None:
                records = [_failed_record(envelope, error.error_code, tail) for _, envelope, tail in parts]
            settling = True
            if error is None:
                ledger.settle(reservation, cost_usd, outcome="measured", model_served=model_served)
            else:
                _settle_failure(ledger, reservation, error)
        except BaseException:
            if not settling:
                ledger.settle(reservation, outcome="unknown")
            raise
        if not retry or ledger.overrun or not error.retryable or attempt >= max_retries:
            break
        wait = _retry_wait(error, attempt, backoff_initial_s, backoff_max_s, max_retry_after_s)
        if wait is None:
            break
        sleep(wait)
        attempt += 1

    # Every attempt builds its records before settling, and a refused retry keeps the last attempt's.
    assert records is not None
    for rec in records:
        records_out.append(rec)
        if on_record is not None:
            on_record(rec)
    if ledger.overrun:
        raise LedgerUnusable(ledger.overrun)
    if refused is not None:
        raise refused
