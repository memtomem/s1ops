"""System 1 backends implementing the `Backend` protocol: two live APIs and a local file.

`HttpSystemOneBackend` calls `POST /v1/systemone` through `typesafe-sdk` (the `typesafe` extra), and
`OpenAIDecisionsBackend` calls `POST /v1/decisions` through `openai` (the `openai` extra). SDK
retries are off: `run_batch` retries, so that every attempt gets its own ledger reservation.
`CompiledBackend` runs a model that `s1 compile` wrote, in this process: nothing is sent.

safe-v1: errors carry only an error code (`BackendError`), never server text, because a server may
echo the request and the request carries the raw `state`. The SDKs' and their transport's logs carry
it too (request bodies at DEBUG, request IDs and response headers, an unknown answer type at
WARNING, the reason phrase at INFO) and reach any handler the caller configured, so records those
loggers emit during `infer` are dropped. Their logs outside that call pass through.
"""

from __future__ import annotations

import contextvars
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from s1ops.contracts.questions import ChoiceQuestion, NoulQuestion, QuestionModel, ScoreQuestion, question_id, to_openai_decision
from s1ops.contracts.records import MODEL_NAME, RecordError, StateValue, canonical_state, parse_record
from s1ops.ledger.journal import token_bound
from s1ops.monitor.runner import BackendError, BackendResponse, FanOutResult
from s1ops.runtime.compiled import UNFAMILIAR, CompiledModel, TrafficMonitor, batch_traffic, load_compiled, traffic_bins

RETRY_STATUSES = frozenset({408, 429, *range(500, 600)})
_NAME = "q"

# TypeSafe `/v1/systemone` documented structural and payload limits (docs.typesafe.ai: System One
# request rules — at most 64 nested levels of objects/arrays, at most 32 MiB request body).
# Whether the server counts the top-level container as level 1 has not been live-verified.
_SYSTEMONE_MAX_DEPTH = 64
_SYSTEMONE_MAX_BYTES = 32 * 1024 * 1024

# OpenAI `/v1/decisions` `DecisionInputJSON` limits (openai/types/shared_params/decision_input_json.py:
# "Limited to 32 container levels, 10,000 values, and 256 KiB of compact UTF-8 JSON").
# Whether the server counts the root container in both levels and values has not been live-verified.
_OPENAI_JSON_MAX_DEPTH = 32
_OPENAI_JSON_MAX_VALUES = 10_000
_OPENAI_JSON_MAX_BYTES = 256 * 1024
_OPENAI_JSON_ENVELOPE = '[{"role":"user","type":"message","content":[{"type":"input_json","data":}]}]'


def _pretty_json_tokens(state: dict[str, Any] | list[Any]) -> float:
    """Conservative token bound over indented JSON for structured states whose server-side
    rendering overhead has not been live-measured."""
    return token_bound(json.dumps(state, indent=2, ensure_ascii=False, allow_nan=False))

def _close_keeping_first_error(backend: Any, exc_type: object) -> None:
    """A `with backend:` block's own error wins over a `close()` that fails while it unwinds."""
    try:
        backend.close()
    except Exception:
        if exc_type is None:
            raise


_IN_INFER: contextvars.ContextVar[bool] = contextvars.ContextVar("s1ops_backend_infer", default=False)

# A logger's filter does not see records from its child loggers, so every logger that can carry server
# text is named. Some exist only after a lazy import (`httpcore2.http2`, `httpcore2.socks`); creating
# them here hands the later import the same, filtered, logger. tests/test_openai_backend.py fails if a
# library adds a logger under these prefixes that is not listed.
QUIET_LOGGERS = (
    "typesafe_sdk",
    "openai",
    "openai._base_client",
    "openai._response",
    "openai._legacy_response",
    "httpx2",
    "httpcore2.connection",
    "httpcore2.http11",
    "httpcore2.http2",
    "httpcore2.proxy",
    "httpcore2.socks",
)


class _DropDuringInfer(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _IN_INFER.get()


_DROP_DURING_INFER = _DropDuringInfer()


def _quiet_sdk_logs() -> None:
    for name in QUIET_LOGGERS:
        # addFilter ignores a filter already added.
        logging.getLogger(name).addFilter(_DROP_DURING_INFER)


def _usd(tokens: int | None, usd_per_input_token: float) -> float | None:
    """Tokens times the price, or `None` when the product is not a finite number of dollars.

    A server-reported count can be any JSON integer; `10**400 * price` raises OverflowError, and this
    can run while an SDK error is being handled, where an escaping exception chains to its server text.
    """
    if tokens is None:
        return None
    try:
        usd = tokens * usd_per_input_token
    except OverflowError:
        return None
    return usd if math.isfinite(usd) else None


def _check_price(usd_per_input_token: object) -> float:
    if isinstance(usd_per_input_token, bool) or not (
        isinstance(usd_per_input_token, (int, float)) and math.isfinite(usd_per_input_token) and usd_per_input_token >= 0
    ):
        raise ValueError(f"usd_per_input_token must be a finite number >= 0, got {usd_per_input_token!r}")
    return float(usd_per_input_token)


def retry_after_s(headers: Mapping[str, str]) -> float | None:
    """The server's requested wait in seconds from `retry-after-ms` or `Retry-After`, if valid."""
    ms = headers.get("retry-after-ms")
    if ms is not None:
        try:
            value = float(ms)
        except ValueError:
            value = math.nan
        if math.isfinite(value) and value >= 0:
            return value / 1000
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        # This runs while the SDK error is being handled, so an escaping exception would chain to it
        # and a traceback would print the server's body. An absurd offset raises OverflowError.
        try:
            when = parsedate_to_datetime(raw)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None
    return value if math.isfinite(value) and value >= 0 else None


class _Invalid(Exception):
    pass


def _tokens(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _body_tokens(body: Any) -> int | None:
    """Billable input tokens from an error body, when it reports valid usage."""
    usage = body.get("usage") if isinstance(body, dict) else None
    return _tokens(usage.get("input_tokens")) if isinstance(usage, dict) else None


def _validated(question: QuestionModel, out: dict[str, Any]) -> dict[str, Any]:
    """Check mapped answer keys the way `s1-record/1` will, plus the score range it does not check."""
    if isinstance(question, ScoreQuestion):
        score = out["score"]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= len(question.criteria) - 1:
            raise _Invalid
    envelope = {
        "schema": "s1-record/1",
        "item_id": "-",
        "question_id": "-",
        "primitive": question.type,
        "model_requested": "-",
        "model_served": "-",
    }
    try:
        parse_record({**envelope, **out})
    except RecordError:
        raise _Invalid from None
    return out


def _typesafe_answer(question: QuestionModel, answer: Any, sdk: Any) -> dict[str, Any]:
    """Map the SDK answer to `s1-record/1` answer keys, checking it against the question asked."""
    if isinstance(question, NoulQuestion):
        if not isinstance(answer, sdk.NoulAnswer):
            raise _Invalid
        out: dict[str, Any] = {"p": answer.noul}
    elif isinstance(question, ChoiceQuestion):
        if not isinstance(answer, sdk.ChoiceAnswer) or set(answer.probabilities) != set(question.criteria):
            raise _Invalid
        out = {
            "choice": answer.choice,
            "probabilities": {k: answer.probabilities[k] for k in question.criteria},
            "confidence": answer.confidence,
        }
    elif isinstance(question, ScoreQuestion):
        levels = range(len(question.criteria))
        if not isinstance(answer, sdk.ScoreAnswer) or set(answer.probabilities) != set(levels):
            raise _Invalid
        out = {
            "score": answer.score,
            "probabilities": {str(k): answer.probabilities[k] for k in levels},
            "confidence": answer.confidence,
        }
    else:
        raise _Invalid
    return _validated(question, out)


class HttpSystemOneBackend:
    """`POST {base_url}/v1/systemone`, one question per request (`infer`) or several (`infer_many`, up to
    `max_fan_out`), priced by billable input tokens.

    `api_key`, `base_url` and `timeout` default to the SDK's (`TYPESAFE_API_KEY`, `TYPESAFE_BASE_URL`).
    The response carries token counts, not dollars: cost is `usage.input_tokens * usd_per_input_token`
    (output tokens are free). `transport` is an `httpx2` transport, for tests.
    """

    accepts_json_state = True
    # Measured 2026-10-25 on jev-1.13.0: a short state billed up to 216 input tokens more than
    # `token_bound` estimated (about 236 extrapolated to an empty state); `run_batch` adds this to every
    # reservation. docs/NEXT_STEPS_PLAN.md Track 2 has the table.
    reserve_overhead_tokens = 300.0

    def __init__(
        self,
        *,
        usd_per_input_token: float,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        transport: Any = None,
    ) -> None:
        try:
            import typesafe_sdk
        except ImportError:
            raise ImportError("HttpSystemOneBackend needs the typesafe extra: pip install 's1ops[typesafe]'") from None
        self.usd_per_input_token = _check_price(usd_per_input_token)
        self._sdk = typesafe_sdk
        _quiet_sdk_logs()
        try:
            self._client = typesafe_sdk.TypeSafeClient(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                transport=transport,
                retry=typesafe_sdk.RetryPolicy(max_retries=0),
            )
        except typesafe_sdk.TypeSafeError as e:
            # Configuration messages name the setting, never the key itself.
            raise ValueError(f"TypeSafe client: {e}") from None

    def _usd(self, tokens: int | None) -> float | None:
        return _usd(tokens, self.usd_per_input_token)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> HttpSystemOneBackend:
        return self

    def __exit__(self, exc_type: object, *exc: object) -> None:
        _close_keeping_first_error(self, exc_type)

    def check_state(self, state: StateValue) -> None:
        """Raise `ValueError` for a state `/v1/systemone` cannot take, before anything is reserved.

        The 32 MiB check is a lower bound on the HTTP request body (which also carries the question
        and request envelope, so a state under 32 MiB may still be refused by the server) and
        applies to both string and structured states.
        """
        canon = canonical_state(state, max_depth=_SYSTEMONE_MAX_DEPTH)
        if len(canon.encode("utf-8")) > _SYSTEMONE_MAX_BYTES:
            raise ValueError(f"'state' exceeds the System One {_SYSTEMONE_MAX_BYTES // (1024 * 1024)} MiB payload limit")

    def state_token_bound(self, state: StateValue) -> float:
        """Estimate input tokens for `state`: strings as before, structured JSON conservatively
        over indented text because live structured-state token billing has not been measured."""
        return token_bound(state) if isinstance(state, str) else _pretty_json_tokens(state)

    # No question limit is documented or checked by typesafe-sdk 0.7.5; 32 keeps a request near the
    # sizes measured (the 2026-12-13 fan-out measurement asked 5 on local Kev) until one is.
    max_fan_out = 32

    def check_fan_out(self, state: StateValue, questions: Sequence[QuestionModel]) -> None:
        """Raise `ValueError` for a request of several questions over the 32 MiB body limit: a lower bound,
        the state and each question as compact UTF-8 JSON."""
        size = len(canonical_state(state, max_depth=_SYSTEMONE_MAX_DEPTH).encode("utf-8")) + sum(
            len(json.dumps(q.wire_dict(), ensure_ascii=False, separators=(",", ":")).encode("utf-8")) for q in questions
        )
        if size > _SYSTEMONE_MAX_BYTES:
            raise ValueError(f"a request of {len(questions)} questions exceeds the System One {_SYSTEMONE_MAX_BYTES // (1024 * 1024)} MiB payload limit")

    def infer(
        self,
        state: StateValue,
        question: QuestionModel,
        *,
        model_requested: str,
    ) -> BackendResponse:
        resp, latency_ms = self._send(state, lambda: {_NAME: question.wire_dict()}, model_requested)
        usage_usd = self._usd(_tokens(resp.usage.input_tokens))
        try:
            if not isinstance(resp.model, str) or not MODEL_NAME.fullmatch(resp.model):
                raise _Invalid
            answer = _typesafe_answer(question, resp.answers.get(_NAME), self._sdk)
        except _Invalid:
            raise BackendError("invalid_response", sent=True, usage_usd=usage_usd) from None
        if usage_usd is None:
            raise BackendError("invalid_usage", sent=True)
        return BackendResponse(
            model_served=resp.model,
            answer=answer,
            cost_usd=usage_usd,
            latency_ms=latency_ms,
        )

    def infer_many(
        self,
        state: StateValue,
        questions: Sequence[QuestionModel],
        *,
        model_requested: str,
    ) -> FanOutResult:
        """One request for every question, named by position (`q0`, `q1`, ...). The SDK validates the
        whole response, so an answer it rejects fails the request; an answer it accepts that does not fit
        its question fails that question alone."""
        names = [f"{_NAME}{i}" for i in range(len(questions))]
        resp, latency_ms = self._send(state, lambda: {n: q.wire_dict() for n, q in zip(names, questions)}, model_requested)
        usage_usd = self._usd(_tokens(resp.usage.input_tokens))
        if not isinstance(resp.model, str) or not MODEL_NAME.fullmatch(resp.model):
            raise BackendError("invalid_response", sent=True, usage_usd=usage_usd)
        if usage_usd is None:
            raise BackendError("invalid_usage", sent=True)
        outcomes: list[dict[str, Any] | BackendError] = []
        for name, question in zip(names, questions):
            try:
                outcomes.append(_typesafe_answer(question, resp.answers.get(name), self._sdk))
            except _Invalid:
                outcomes.append(BackendError("invalid_response", sent=True))
        return FanOutResult(outcomes=tuple(outcomes), model_served=resp.model, cost_usd=usage_usd, latency_ms=latency_ms)

    def _send(self, state: StateValue, questions: Callable[[], dict[str, Any]], model_requested: str) -> tuple[Any, float]:
        """`POST /v1/systemone` with every failure mapped to a `BackendError`; the response and its latency.
        `questions` is built inside the timed, log-quieted call, where `infer` always built it."""
        try:
            self.check_state(state)
        except ValueError:
            raise BackendError("invalid_request", sent=False) from None
        sdk = self._sdk
        started = time.perf_counter()
        quiet = _IN_INFER.set(True)
        try:
            resp = self._client.system_one(
                state=state,
                questions=questions(),
                model=model_requested,
            )
        # Subclasses first: a validation error is an API error, and a timeout is a connection error.
        # A body that failed the SDK's schema, or an HTTP error body, may still report valid usage:
        # keep it as the measured cost, so that an overrun there stops the run too.
        except sdk.TypeSafeAPIResponseValidationError as e:
            raise BackendError("invalid_response", sent=True, usage_usd=self._usd(_body_tokens(e.body))) from None
        except sdk.TypeSafeAPIError as e:
            raise BackendError(
                f"http_{e.status}",
                sent=True,
                retryable=e.status in RETRY_STATUSES,
                retry_after_s=retry_after_s(e.headers),
                usage_usd=self._usd(_body_tokens(e.body)),
            ) from None
        except sdk.TypeSafeAPITimeoutError:
            raise BackendError("timeout", sent=None, retryable=True) from None
        except sdk.TypeSafeAPIConnectionError:
            # The SDK does not say whether the request left before the connection failed.
            raise BackendError("connect", sent=None, retryable=True) from None
        except sdk.TypeSafeError:
            raise BackendError("invalid_request", sent=False) from None
        finally:
            _IN_INFER.reset(quiet)
        return resp, round((time.perf_counter() - started) * 1000, 2)


class _Refused(Exception):
    pass


def _json_body(response: Any) -> Any:
    """The decoded JSON body, or `None` when there is none to read."""
    try:
        return json.loads(response.content)
    except Exception:
        # Not JSON, not UTF-8, or never read (httpx2.ResponseNotRead). This runs while an SDK error is
        # being handled, and an escaping exception would chain to that error and its server text.
        return None


def _openai_tokens(body: Any) -> int | None:
    """Billable input tokens, or `None` when the usage is missing or its price is not known.

    Requests disable prompt caching, so a cache write (charged at a rate other than the input
    price) means the measured cost is unknown. Cached reads are discounted, so the input price is
    an upper bound for them.
    """
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return None
    details = usage.get("input_tokens_details", {})
    if not isinstance(details, dict) or _tokens(details.get("cache_write_tokens", 0)) != 0:
        return None
    return _tokens(usage.get("input_tokens"))


def _distribution(entries: Any, keys: list[Any], key_ok: Any) -> dict[Any, Any]:
    """`[{value, probability}]` as a dict over exactly `keys`.

    One entry per key, checked before the dict exists: as many entries as keys whose values cover the
    keys leaves no room for a duplicate, which a dict would otherwise collapse into a valid-looking
    distribution.
    """
    if not isinstance(entries, list) or len(entries) != len(keys):
        raise _Invalid
    values = [e.get("value") if isinstance(e, dict) else None for e in entries]
    if not all(key_ok(v) for v in values) or set(values) != set(keys):
        raise _Invalid
    return {e["value"]: e.get("probability") for e in entries}


def _openai_answer(question: QuestionModel, body: Any) -> dict[str, Any]:
    """Map the one answer in a `/v1/decisions` body to `s1-record/1` answer keys."""
    answers = body.get("answers") if isinstance(body, dict) else None
    if not isinstance(answers, list) or len(answers) != 1 or not isinstance(answers[0], dict):
        raise _Invalid
    if answers[0].get("name") != _NAME:
        raise _Invalid
    return _openai_one(question, answers[0])


def _openai_one(question: QuestionModel, answer: dict[str, Any]) -> dict[str, Any]:
    """Map one `/v1/decisions` answer, already matched to `question` by name, to answer keys."""
    kind = answer.get("type")
    if kind == "refusal":
        raise _Refused
    if isinstance(question, NoulQuestion) and kind == "predicate":
        out: dict[str, Any] = {"p": answer.get("probability")}
    elif isinstance(question, ChoiceQuestion) and kind == "choice":
        keys = list(question.criteria)
        probs = _distribution(answer.get("probabilities"), keys, lambda v: isinstance(v, str))
        out = {
            "choice": answer.get("choice"),
            "probabilities": {k: probs[k] for k in keys},
            "confidence": answer.get("confidence"),
        }
    elif isinstance(question, ScoreQuestion) and kind == "score":
        levels = list(range(len(question.criteria)))
        probs = _distribution(
            answer.get("probabilities"), levels, lambda v: isinstance(v, int) and not isinstance(v, bool)
        )
        out = {
            "score": answer.get("score"),
            "probabilities": {str(k): probs[k] for k in levels},
            "confidence": answer.get("confidence"),
        }
    else:
        raise _Invalid
    return _validated(question, out)


class OpenAIDecisionsBackend:
    """`POST {base_url}/v1/decisions`, one question per request (`infer`) or several (`infer_many`, up to
    `max_fan_out`), priced by billable input tokens.

    `api_key`, `base_url` and `timeout` default to the SDK's (`OPENAI_API_KEY`, `OPENAI_BASE_URL`).
    Prompt caching is disabled (`prompt_cache_options={"mode": "explicit"}` with no breakpoints), so
    cost is `usage.input_tokens * usd_per_input_token` and the state is not kept in a server cache.
    The SDK does not validate responses by default, so the raw JSON is read and checked here.
    `http_client` is an `httpx2.Client`, for tests.
    """

    accepts_json_state = True
    # Measured 2026-10-25 on gpt-6-luna: a short state billed up to 98 input tokens more than
    # `token_bound` estimated (about 118 extrapolated to an empty state); `run_batch` adds this to every
    # reservation. docs/NEXT_STEPS_PLAN.md Track 2 has the table.
    reserve_overhead_tokens = 200.0

    def __init__(
        self,
        *,
        usd_per_input_token: float,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        http_client: Any = None,
    ) -> None:
        try:
            import openai
        except ImportError:
            raise ImportError("OpenAIDecisionsBackend needs the openai extra: pip install 's1ops[openai]'") from None
        self.usd_per_input_token = _check_price(usd_per_input_token)
        self._sdk = openai
        _quiet_sdk_logs()
        options: dict[str, Any] = {"api_key": api_key, "base_url": base_url, "max_retries": 0, "http_client": http_client}
        # The SDK applies its default timeout only when the argument is omitted; None disables it.
        if timeout is not None:
            options["timeout"] = timeout
        try:
            self._client = openai.OpenAI(**options)
        except openai.OpenAIError as e:
            # Configuration messages name the setting, never the key itself.
            raise ValueError(f"OpenAI client: {e}") from None

    def _usd(self, tokens: int | None) -> float | None:
        return _usd(tokens, self.usd_per_input_token)

    def check_question(self, question: QuestionModel) -> None:
        """Raise `ValueError` for a question `/v1/decisions` cannot take, before anything is reserved."""
        to_openai_decision(_NAME, question)

    def check_state(self, state: StateValue) -> None:
        """Raise `ValueError` for a state `/v1/decisions` cannot take, before anything is reserved.

        Strings are sent directly as `input`. JSON objects and arrays of JSON objects (including
        `[]`, which `DecisionInputJSON`'s `Iterable[Dict]` permits; not live-verified) are wrapped
        in a user message `input_json` part, which OpenAI limits to 32 container levels, 10,000
        values, and 256 KiB of compact UTF-8 JSON. Arrays containing non-object elements have no
        `input_json` form and are refused.
        """
        if isinstance(state, str):
            canonical_state(state)
            return
        if isinstance(state, list) and not all(isinstance(item, dict) for item in state):
            raise ValueError("OpenAI Decisions input_json takes a JSON object or an array of JSON objects")
        canon = canonical_state(
            state,
            max_depth=_OPENAI_JSON_MAX_DEPTH,
            max_values=_OPENAI_JSON_MAX_VALUES,
        )
        if len(canon.encode("utf-8")) > _OPENAI_JSON_MAX_BYTES:
            raise ValueError("'state' exceeds the OpenAI input_json limit of 256 KiB compact UTF-8 JSON")

    def state_token_bound(self, state: StateValue) -> float:
        """Estimate input tokens for `state`: strings as before, structured JSON conservatively
        over indented text plus the `input_json` message envelope (live `input_json` billing has
        not been measured)."""
        if isinstance(state, str):
            return token_bound(state)
        return _pretty_json_tokens(state) + token_bound(_OPENAI_JSON_ENVELOPE)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenAIDecisionsBackend:
        return self

    def __exit__(self, exc_type: object, *exc: object) -> None:
        _close_keeping_first_error(self, exc_type)

    # "Ask 1–400 questions about the input" (openai/types/decision_create_params.py).
    max_fan_out = 400

    def infer(
        self,
        state: StateValue,
        question: QuestionModel,
        *,
        model_requested: str,
    ) -> BackendResponse:
        self._check_sendable(state)
        body, latency_ms = self._send(state, [to_openai_decision(_NAME, question)], model_requested)
        usage_usd = self._usd(_openai_tokens(body))
        model = body.get("model") if isinstance(body, dict) else None
        try:
            if not isinstance(model, str) or not MODEL_NAME.fullmatch(model):
                raise _Invalid
            answer = _openai_answer(question, body)
        except _Refused:
            raise BackendError("refusal", sent=True, usage_usd=usage_usd) from None
        except _Invalid:
            raise BackendError("invalid_response", sent=True, usage_usd=usage_usd) from None
        if usage_usd is None:
            raise BackendError("invalid_usage", sent=True)
        return BackendResponse(
            model_served=model,
            answer=answer,
            cost_usd=usage_usd,
            latency_ms=latency_ms,
        )

    def infer_many(
        self,
        state: StateValue,
        questions: Sequence[QuestionModel],
        *,
        model_requested: str,
    ) -> FanOutResult:
        """One request for every question, named by position (`q0`, `q1`, ...) and matched back by name:
        a refusal, a missing or repeated name, or an answer that does not fit fails that question alone."""
        self._check_sendable(state)
        names = [f"{_NAME}{i}" for i in range(len(questions))]
        body, latency_ms = self._send(
            state, [to_openai_decision(n, q) for n, q in zip(names, questions)], model_requested
        )
        usage_usd = self._usd(_openai_tokens(body))
        model = body.get("model") if isinstance(body, dict) else None
        answers = body.get("answers") if isinstance(body, dict) else None
        if not isinstance(model, str) or not MODEL_NAME.fullmatch(model) or not isinstance(answers, list):
            raise BackendError("invalid_response", sent=True, usage_usd=usage_usd)
        if usage_usd is None:
            raise BackendError("invalid_usage", sent=True)
        by_name: dict[Any, list[dict[str, Any]]] = {}
        for answer in answers:
            if isinstance(answer, dict) and isinstance(answer.get("name"), str):
                by_name.setdefault(answer["name"], []).append(answer)
        outcomes: list[dict[str, Any] | BackendError] = []
        for name, question in zip(names, questions):
            found = by_name.get(name, [])
            try:
                if len(found) != 1:
                    raise _Invalid
                outcomes.append(_openai_one(question, found[0]))
            except _Refused:
                outcomes.append(BackendError("refusal", sent=True))
            except _Invalid:
                outcomes.append(BackendError("invalid_response", sent=True))
        return FanOutResult(outcomes=tuple(outcomes), model_served=model, cost_usd=usage_usd, latency_ms=latency_ms)

    def _check_sendable(self, state: StateValue) -> None:
        """The state is checked before any question is converted, as it always was."""
        try:
            self.check_state(state)
        except ValueError:
            raise BackendError("invalid_request", sent=False) from None

    def _send(self, state: StateValue, wires: list[Any], model_requested: str) -> tuple[Any, float]:
        """`POST /v1/decisions` (the state already checked) with every failure mapped to a `BackendError`;
        the decoded body and its latency."""
        sdk = self._sdk
        wire_input: Any = (
            state
            if isinstance(state, str)
            else [{"role": "user", "type": "message", "content": [{"type": "input_json", "data": state}]}]
        )
        started = time.perf_counter()
        quiet = _IN_INFER.set(True)
        try:
            raw = self._client.decisions.with_raw_response.create(
                model=model_requested,
                input=wire_input,
                questions=wires,
                prompt_cache_options={"mode": "explicit"},
            )
            body = _json_body(raw.http_response)
        # Subclasses first: a timeout is a connection error. `e.body` holds only the inner `error`
        # object, so usage is read from the whole response.
        except sdk.APIResponseValidationError as e:
            raise BackendError("invalid_response", sent=True, usage_usd=self._usd(_openai_tokens(_json_body(e.response)))) from None
        except sdk.APIStatusError as e:
            raise BackendError(
                f"http_{e.status_code}",
                sent=True,
                retryable=e.status_code in RETRY_STATUSES,
                retry_after_s=retry_after_s(e.response.headers),
                usage_usd=self._usd(_openai_tokens(_json_body(e.response))),
            ) from None
        except sdk.APITimeoutError:
            raise BackendError("timeout", sent=None, retryable=True) from None
        except sdk.APIConnectionError:
            raise BackendError("connect", sent=None, retryable=True) from None
        except sdk.OpenAIError:
            raise BackendError("invalid_request", sent=False) from None
        finally:
            _IN_INFER.reset(quiet)
        return body, round((time.perf_counter() - started) * 1000, 2)


class CompiledBackend:
    """A model file from `s1 compile`, as a backend: in this process, offline, at no cost.

    It answers the one question it was compiled for, whatever `model_requested` says, and reports its
    own name (`compiled-` and 12 hex digits of the file's hash) as `model_served`. A state unlike its
    training texts is a `BackendError` with the code `unfamiliar_input`, which `run_batch` records as an
    item without an answer.
    """

    accepts_json_state = True
    reserve_overhead_tokens = 0.0

    def __init__(self, model: CompiledModel | str | Path) -> None:
        self.model = model if isinstance(model, CompiledModel) else load_compiled(model)
        self._bins: list[tuple[int, int, int]] = []

    def traffic(self, alpha: float = 0.01, *, seed: int | None = None) -> TrafficMonitor:
        """Whether the states asked so far, taken as one batch, look like the ones the model's policy was
        certified on. Three small numbers are kept for each state, and nothing of its text. `seed` repeats an
        earlier result, whose `seed` it was."""
        return batch_traffic(self.model, self._bins, alpha=alpha, seed=seed)

    def check_question(self, question: QuestionModel) -> None:
        asked = question_id(question)
        if asked != self.model.question_id:
            raise ValueError(f"the compiled model answers only the question {self.model.question_id}, as it was worded then, and this is {asked}")

    def state_token_bound(self, state: StateValue) -> float:
        """No tokens are billed, so a long state reserves nothing."""
        return 0.0

    def infer(self, state: StateValue, question: QuestionModel, *, model_requested: str) -> BackendResponse:
        self.check_question(question)
        start = time.perf_counter()
        decision = self.model.decide(state)
        latency = (time.perf_counter() - start) * 1000.0
        self._bins.append(traffic_bins(decision, self.model.classes))
        if decision.answer is None:
            raise BackendError(UNFAMILIAR, sent=False)
        return BackendResponse(model_served=self.model.name, answer=decision.answer, cost_usd=0.0, latency_ms=round(latency, 3))
