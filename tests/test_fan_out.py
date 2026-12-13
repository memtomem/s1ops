"""`run_batch(fan_out=True)` / `s1 probe --fan-out`: several questions in one request, under the rules of one
question asked alone.

Records equal the ones asked alone (but for `latency_ms`, the request's), one reservation and one settlement per
request, a failure of one question leaves its siblings, and a response that cannot be used as a whole is settled as
one question's `invalid_response` would be.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import httpx2
import pytest

from s1ops.cli import main as cli_main
from s1ops.contracts.questions import ChoiceQuestion, NoulQuestion, ScoreQuestion, question_id
from s1ops.contracts.records import canonical_state, read_records
from s1ops.ledger.journal import BudgetExceeded, Ledger, LedgerUnusable, read as ledger_read, token_bound
from s1ops.monitor import backends as backends_mod
from s1ops.monitor import runner
from s1ops.monitor.backends import HttpSystemOneBackend, OpenAIDecisionsBackend
from s1ops.monitor.runner import (
    BackendError,
    DeterministicMockBackend,
    FanOutResult,
    check_fan_out,
    probe_tasks,
    run_batch,
)
from tests.test_openai_backend import echo_url, usage  # noqa: F401  (echo_url is a fixture)

RAW = "RAW STATE TEXT"
NOUL = {"type": "noul", "instructions": "Is it about money?"}
CHOICE = {"type": "choice", "instructions": "Which?", "criteria": {"a": "A", "b": "B"}}
SCORE = {"type": "score", "instructions": "How much?", "criteria": ["low", "mid", "high"]}
QUESTIONS = {"n": NOUL, "c": CHOICE, "s": SCORE}
STATES = [
    {"item_id": 7, "state": "plain text", "labels": {"n": True, "c": "a"}, "split": "test"},
    {"item_id": "two", "dataset": "d2", "state": {"k": ["v", 1]}, "questions": ["s", "n"], "labels": {"s": 2}},
    {"item_id": "three", "state": [{"a": 1}], "label": False, "questions": ["n"]},
]


def _strip(records: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "latency_ms"} for r in records]


def _events(journal: Path) -> list[dict]:
    return [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []


def _run(tmp_path: Path, backend, *, states=None, questions=None, cap_usd: float = 1.0, name="journal.jsonl", **options):
    journal = tmp_path / name
    emitted: list[dict] = []
    with Ledger(journal, cap_usd=cap_usd) as ledger:
        records = run_batch(
            states if states is not None else [{"item_id": "i", "state": RAW}],
            questions or {"a": NOUL, "b": CHOICE, "c": SCORE},
            backend=backend,
            ledger=ledger,
            model_requested="m",
            fan_out=True,
            on_record=emitted.append,
            sleep=lambda s: None,
            **options,
        )
    assert records == emitted
    return records, _events(journal), journal


class Fan:
    """A custom fan-out backend that returns queued results (or raises queued errors)."""

    max_fan_out = 400

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.calls: list[int] = []

    def infer(self, state, question, *, model_requested):  # pragma: no cover - fan_out never calls it
        raise AssertionError("infer called under fan_out")

    def infer_many(self, state, questions, *, model_requested):
        self.calls.append(len(questions))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(reply):
            reply = reply(questions)
        if isinstance(reply, BaseException):
            raise reply
        return reply


def result(*outcomes, model="m-1", cost=1e-7, latency=3.0) -> FanOutResult:
    return FanOutResult(outcomes=tuple(outcomes), model_served=model, cost_usd=cost, latency_ms=latency)


P = {"p": 0.6}
C = {"choice": "a", "probabilities": {"a": 0.7, "b": 0.3}, "confidence": 0.7}
S = {"score": 1.0, "probabilities": {"0": 0.2, "1": 0.6, "2": 0.2}, "confidence": 0.6}


# --- the mock: records asked together equal the ones asked alone ----------------------------------------------


def test_mock_fan_out_records_equal_asked_alone_but_for_latency(tmp_path: Path) -> None:
    out = {}
    attempts = {}
    for fan_out in (False, True):
        n = [0]
        with Ledger(tmp_path / f"{fan_out}.jsonl", cap_usd=1.0) as ledger:
            out[fan_out] = run_batch(
                STATES,
                QUESTIONS,
                backend=DeterministicMockBackend(),
                ledger=ledger,
                model_requested="m-1",
                fan_out=fan_out,
                on_attempt=lambda: n.__setitem__(0, n[0] + 1),
            )
        attempts[fan_out] = n[0]
    assert _strip(out[True]) == _strip(out[False])
    assert len(out[True]) == 6 and attempts == {False: 6, True: 3}
    # One request per row: its answers share the request's latency.
    assert len({r["latency_ms"] for r in out[True][:3]}) == 1 and len({r["latency_ms"] for r in out[True][3:5]}) == 1
    assert [r["item_id"] for r in out[True]] == ["7", "7", "7", "two", "two", "three"]
    # A row's `questions` filter keeps the questions file's order (n before s).
    assert [r.get("label") for r in out[True]] == [True, "a", None, None, 2, False]
    assert out[True][0]["split"] == "test" and "split" not in out[True][3]
    assert [r["dataset"] for r in out[True]] == ["default"] * 3 + ["d2"] * 2 + ["default"]


def test_a_row_past_max_fan_out_is_split_into_requests_in_order(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(DeterministicMockBackend, "max_fan_out", 2)
    records, events, _ = _run(tmp_path, DeterministicMockBackend(), questions=QUESTIONS, states=[STATES[0]])
    reserves = [e for e in events if e["event"] == "reserve"]
    tasks = probe_tasks(QUESTIONS, probe_mode=False)
    qids = [question_id(t.question) for t in tasks]
    assert [e["question_ids"] for e in reserves] == [qids[:2], qids[2:]]
    assert [r["question_id"] for r in records] == qids


def test_one_reservation_counts_the_state_and_the_overhead_once(tmp_path: Path) -> None:
    price = 3.3e-7
    tasks = probe_tasks({"a": NOUL, "b": CHOICE, "c": SCORE}, probe_mode=False)
    est = token_bound(RAW) + sum(token_bound(json.dumps(t.question.wire_dict())) for t in tasks) + 17.5
    _, events, _ = _run(tmp_path, DeterministicMockBackend(), worst_usd_per_token=price, reserve_overhead_tokens=17.5)
    (reserve,) = [e for e in events if e["event"] == "reserve"]
    assert reserve["worst_usd"] == max(1e-6, round(est * price, 8))
    assert reserve["question_ids"] == [question_id(t.question) for t in tasks] and "question_id" not in reserve
    (settle,) = [e for e in events if e["event"] == "settle"]
    assert settle["outcome"] == "measured" and settle["model_served"] == "m"


def test_asked_alone_the_ledger_events_keep_their_shape(tmp_path: Path) -> None:
    with Ledger(tmp_path / "j.jsonl", cap_usd=1.0) as ledger:
        run_batch([{"item_id": "i", "state": "s"}], {"a": NOUL, "b": CHOICE}, backend=DeterministicMockBackend(), ledger=ledger, model_requested="m")
    events = _events(tmp_path / "j.jsonl")
    reserves = [e for e in events if e["event"] == "reserve"]
    assert len(reserves) == 2 and all("question_id" in e and "question_ids" not in e for e in reserves)
    assert [sorted(e) for e in reserves] == [["dataset", "event", "id", "item_id", "model_requested", "question_id", "ts", "v", "worst_usd"]] * 2


@pytest.mark.parametrize("state", ["x" * 200_000, {"k": "가" * 50_000}, [{"a": "b" * 100_000}]], ids=["text", "object", "array"])
def test_mock_costs_the_state_once_so_a_large_request_never_overruns(tmp_path: Path, state) -> None:
    questions = {f"q{i}": {"type": "noul", "instructions": f"Is it number {i}?"} for i in range(32)}
    records, events, _ = _run(tmp_path, DeterministicMockBackend(), states=[{"item_id": "i", "state": state}], questions=questions)
    assert len(records) == 32 and all(r["model_served"] == "m" for r in records)
    tokens = token_bound(canonical_state(state)) + sum(
        token_bound(json.dumps(NoulQuestion(instructions=f"Is it number {i}?").wire_dict())) for i in range(32)
    )
    (reserve,) = [e for e in events if e["event"] == "reserve"]
    (settle,) = [e for e in events if e["event"] == "settle"]
    assert settle["usd"] == round(tokens * 1e-7, 8) and settle["usd"] <= reserve["worst_usd"]


def test_four_hundred_questions_go_in_one_mock_request(tmp_path: Path) -> None:
    questions = {f"q{i}": {"type": "noul", "instructions": f"Is it number {i}?"} for i in range(401)}
    records, events, _ = _run(tmp_path, DeterministicMockBackend(), questions=questions)
    assert len(records) == 401
    assert [len(e["question_ids"]) for e in events if e["event"] == "reserve"] == [400, 1]


# --- one answered request -------------------------------------------------------------------------------------


def test_each_question_keeps_its_own_outcome_and_the_request_settles_once(tmp_path: Path) -> None:
    fan = Fan(result(P, BackendError("refusal", sent=True), {"score": 9, "probabilities": {}, "confidence": 1}))
    records, events, _ = _run(tmp_path, fan)
    assert [r["model_served"] for r in records] == ["m-1", None, None]
    assert [r.get("error_code") for r in records] == [None, "refusal", "invalid_response"]
    assert records[0]["latency_ms"] == 3.0 and all("latency_ms" not in r and "p" not in r for r in records[1:])
    settles = [e for e in events if e["event"] == "settle"]
    assert [(e["outcome"], e["usd"], e.get("model_served")) for e in settles] == [("measured", 1e-7, "m-1")]


@pytest.mark.parametrize(("cost", "outcome"), [(1e-7, "measured"), (None, "unknown")])
def test_a_request_with_no_readable_answer_settles_as_one_unusable_answer(tmp_path: Path, cost, outcome) -> None:
    refusal = BackendError("refusal", sent=True)
    records, events, _ = _run(tmp_path, Fan(result(refusal, refusal, refusal, cost=cost)))
    assert [r["error_code"] for r in records] == ["refusal"] * 3
    (settle,) = [e for e in events if e["event"] == "settle"]
    assert settle["outcome"] == outcome and "model_served" not in settle


@pytest.mark.parametrize("outcomes", [(P, C), (P, C, S, P)], ids=["short", "long"])
@pytest.mark.parametrize(("cost", "outcome"), [(1e-7, "measured"), (None, "unknown")])
def test_not_one_outcome_per_question_fails_every_question(tmp_path: Path, outcomes, cost, outcome) -> None:
    fan = Fan(result(*outcomes, cost=cost))
    records, events, _ = _run(tmp_path, fan, max_retries=3)
    assert [r["error_code"] for r in records] == ["invalid_response"] * 3 and fan.calls == [3]
    assert [e["outcome"] for e in events if e["event"] == "settle"] == [outcome]


@pytest.mark.parametrize("model", [None, "", " m", "m\n", 5, "x" * 200])
@pytest.mark.parametrize("answers", ["answered", "refused"])
def test_a_model_name_no_record_could_hold_fails_every_question(tmp_path: Path, model, answers) -> None:
    outcomes = (P, C, S) if answers == "answered" else (BackendError("refusal", sent=True),) * 3
    records, events, _ = _run(tmp_path, Fan(result(*outcomes, model=model)))
    assert [r["error_code"] for r in records] == ["invalid_response"] * 3
    (settle,) = [e for e in events if e["event"] == "settle"]
    assert settle["outcome"] == "measured" and "model_served" not in settle


def test_a_result_that_is_not_a_fan_out_result_is_unusable(tmp_path: Path) -> None:
    records, events, _ = _run(tmp_path, Fan({"outcomes": (P, C, S)}))
    assert [r["error_code"] for r in records] == ["invalid_response"] * 3
    assert [e["outcome"] for e in events if e["event"] == "settle"] == ["unknown"]


@pytest.mark.parametrize("cost", [None, math.nan, -1.0])
def test_a_cost_the_ledger_refuses_stops_with_no_record(tmp_path: Path, cost) -> None:
    seen: list[dict] = []
    with pytest.raises(ValueError, match="^usd must be a finite non-negative number$"):
        with Ledger(tmp_path / "j.jsonl", cap_usd=1.0) as ledger:
            run_batch(
                [{"item_id": "i", "state": "s"}], {"a": NOUL, "b": CHOICE}, backend=Fan(result(P, C, cost=cost)),
                ledger=ledger, model_requested="m", fan_out=True, on_record=seen.append,
            )
    assert seen == [] and [e["event"] for e in _events(tmp_path / "j.jsonl")] == ["reserve"]


def test_what_a_backend_puts_in_an_answer_never_reaches_a_record(tmp_path: Path) -> None:
    fan = Fan(result({"p": 0.5, "state": RAW, "item_id": RAW, "label": RAW}, RAW, BackendError("refusal", sent=True)))
    records, events, journal = _run(tmp_path, fan)
    assert records[0]["p"] == 0.5 and "state" not in records[0] and records[0]["item_id"] == "i" and "label" not in records[0]
    assert [r.get("error_code") for r in records] == [None, "invalid_response", "refusal"]
    assert RAW not in json.dumps(records) and RAW not in journal.read_text()


# --- settlement boundaries, retries and stops -----------------------------------------------------------------


def test_interrupt_while_reading_back_the_second_answer_charges_the_reservation(tmp_path: Path, monkeypatch) -> None:
    real = runner._readable
    seen = []

    def readable(record):
        seen.append(record)
        if len(seen) == 2:
            raise KeyboardInterrupt
        return real(record)

    monkeypatch.setattr(runner, "_readable", readable)
    emitted: list[dict] = []
    with pytest.raises(KeyboardInterrupt):
        with Ledger(tmp_path / "j.jsonl", cap_usd=1.0) as ledger:
            run_batch([{"item_id": "i", "state": "s"}], {"a": NOUL, "b": CHOICE}, backend=Fan(result(P, C)),
                      ledger=ledger, model_requested="m", fan_out=True, on_record=emitted.append)
    assert emitted == [] and [e["outcome"] for e in ledger_read(tmp_path / "j.jsonl").settlements] == ["unknown"]


def test_interrupt_inside_settle_is_not_settled_twice(tmp_path: Path, monkeypatch) -> None:
    with Ledger(tmp_path / "j.jsonl", cap_usd=1.0) as ledger:
        calls = []

        def settle(reservation, usd=None, *, outcome, **meta):
            calls.append(outcome)
            raise KeyboardInterrupt

        monkeypatch.setattr(ledger, "settle", settle)
        with pytest.raises(KeyboardInterrupt):
            run_batch([{"item_id": "i", "state": "s"}], {"a": NOUL, "b": CHOICE}, backend=Fan(result(P, C)),
                      ledger=ledger, model_requested="m", fan_out=True)
    assert calls == ["measured"]


def test_a_failed_request_is_retried_whole_and_then_answers(tmp_path: Path) -> None:
    fan = Fan(BackendError("http_503", sent=True, retryable=True), result(P, C, S))
    n = [0]
    records, events, _ = _run(tmp_path, fan, max_retries=2, on_attempt=lambda: n.__setitem__(0, n[0] + 1))
    assert fan.calls == [3, 3] and n[0] == 2
    assert [r["model_served"] for r in records] == ["m-1"] * 3
    assert [e["outcome"] for e in events if e["event"] == "settle"] == ["unknown", "measured"]


def test_a_request_that_keeps_failing_gives_every_question_its_code(tmp_path: Path) -> None:
    fan = Fan(BackendError("http_503", sent=True, retryable=True))
    records, events, _ = _run(tmp_path, fan, max_retries=1)
    assert fan.calls == [3, 3] and [r["error_code"] for r in records] == ["http_503"] * 3
    assert all(r["model_served"] is None and "latency_ms" not in r for r in records)


def test_an_unsent_request_is_charged_nothing(tmp_path: Path) -> None:
    records, events, _ = _run(tmp_path, Fan(BackendError("invalid_request", sent=False)))
    assert [r["error_code"] for r in records] == ["invalid_request"] * 3
    assert [(e["outcome"], e["usd"]) for e in events if e["event"] == "settle"] == [("unsent", 0.0)]


def test_a_question_s_own_failure_is_not_retried_even_if_retryable(tmp_path: Path) -> None:
    fan = Fan(result(P, BackendError("http_503", sent=True, retryable=True), C))
    slept: list[float] = []
    journal = tmp_path / "j.jsonl"
    with Ledger(journal, cap_usd=1.0) as ledger:
        records = run_batch([{"item_id": "i", "state": "s"}], {"a": NOUL, "b": NOUL, "c": CHOICE}, backend=fan, ledger=ledger,
                            model_requested="m", fan_out=True, max_retries=3, sleep=slept.append)
    assert fan.calls == [3] and slept == [] and [r.get("error_code") for r in records] == [None, "http_503", None]
    assert [e["outcome"] for e in _events(journal) if e["event"] == "settle"] == ["measured"]


def test_a_first_reservation_refused_keeps_no_record(tmp_path: Path) -> None:
    fan = Fan(result(P, C, S))
    emitted: list[dict] = []
    journal = tmp_path / "j.jsonl"
    with pytest.raises(BudgetExceeded):
        with Ledger(journal, cap_usd=1e-9) as ledger:
            run_batch([{"item_id": "i", "state": "s"}], {"a": NOUL}, backend=fan, ledger=ledger, model_requested="m",
                      fan_out=True, on_record=emitted.append)
    assert fan.calls == [] and emitted == [] and _events(journal) == []


def test_a_refused_retry_records_the_paid_failure_then_stops(tmp_path: Path) -> None:
    fan = Fan(BackendError("http_503", sent=True, retryable=True, usage_usd=5e-4))
    emitted: list[dict] = []
    journal = tmp_path / "j.jsonl"
    with pytest.raises(BudgetExceeded):
        with Ledger(journal, cap_usd=1.5e-3) as ledger:
            run_batch([{"item_id": "i", "state": "s" * 1000}], {"a": NOUL, "b": CHOICE}, backend=fan, ledger=ledger,
                      model_requested="m", fan_out=True, max_retries=3, on_record=emitted.append, sleep=lambda s: None)
    assert fan.calls == [2] and [r["error_code"] for r in emitted] == ["http_503"] * 2
    assert [e["event"] for e in _events(journal)] == ["reserve", "settle"]


def test_an_overrun_stops_after_the_request_s_records_without_retrying(tmp_path: Path) -> None:
    fan = Fan(BackendError("http_503", sent=True, retryable=True, usage_usd=0.5), result(P, C))
    emitted: list[dict] = []
    slept: list[float] = []
    with pytest.raises(LedgerUnusable):
        with Ledger(tmp_path / "j.jsonl", cap_usd=1.0) as ledger:
            run_batch([{"item_id": "i", "state": "s"}, {"item_id": "j", "state": "s"}], {"a": NOUL, "b": CHOICE},
                      backend=fan, ledger=ledger, model_requested="m", fan_out=True, max_retries=3,
                      on_record=emitted.append, sleep=slept.append)
    assert fan.calls == [2] and slept == [] and [r["error_code"] for r in emitted] == ["http_503"] * 2


# --- refused before anything is reserved ----------------------------------------------------------------------


class NoFan:
    def infer(self, state, question, *, model_requested):  # pragma: no cover
        raise AssertionError


class BadFan(Fan):
    def __init__(self, **attrs) -> None:
        super().__init__(result(P))
        for k, v in attrs.items():
            setattr(self, k, v)


@pytest.mark.parametrize(
    ("backend", "message"),
    [
        (NoFan(), "cannot ask several questions in one request"),
        (BadFan(infer_many=5), "cannot ask several questions in one request"),
        (BadFan(max_fan_out=True), "max_fan_out must be a positive integer, got True"),
        (BadFan(max_fan_out=0), "max_fan_out must be a positive integer, got 0"),
        (BadFan(max_fan_out=-1), "max_fan_out must be a positive integer, got -1"),
        (BadFan(max_fan_out=1.5), "max_fan_out must be a positive integer, got 1.5"),
        (BadFan(max_fan_out=None), "max_fan_out must be a positive integer, got None"),
    ],
)
def test_a_backend_that_cannot_fan_out_is_refused_before_any_reservation(tmp_path: Path, backend, message) -> None:
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, backend)
    assert _events(tmp_path / "journal.jsonl") == []


def test_probe_mode_is_refused_before_any_reservation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot be combined with probe_mode"):
        _run(tmp_path, Fan(result(P)), questions={"a": NOUL}, probe_mode=True)
    assert _events(tmp_path / "journal.jsonl") == []


def test_a_later_request_the_backend_cannot_send_is_refused_before_the_first(tmp_path: Path) -> None:
    class Sized(Fan):
        def check_fan_out(self, state, questions):
            if len(state) > 3:
                raise ValueError("too large")

    fan = Sized(result(P, C, S))
    with pytest.raises(ValueError, match="^row 2: too large$"):
        _run(tmp_path, fan, states=[{"item_id": "i", "state": "abc"}, {"item_id": "j", "state": "abcd"}])
    assert fan.calls == [] and _events(tmp_path / "journal.jsonl") == []


# --- TypeSafe /v1/systemone -----------------------------------------------------------------------------------


class Server:
    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.bodies: list[dict] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, BaseException):
            raise reply
        return reply


def systemone(answers: dict, *, model: str = "jev-1.13.0", tokens: int | None = 40) -> httpx2.Response:
    use = {"input_tokens": tokens, "output_tokens": 1} if tokens is not None else {"output_tokens": 1}
    return httpx2.Response(200, json={"model": model, "usage": use, "answers": answers})


TS_NOUL = {"type": "noul", "noul": 0.8}
TS_CHOICE = {"type": "choice", "choice": "a", "probabilities": {"a": 0.9, "b": 0.1}, "confidence": 0.9}


def _systemone(server: Server) -> HttpSystemOneBackend:
    return HttpSystemOneBackend(usd_per_input_token=1e-7, api_key="k", base_url="https://api.test", transport=httpx2.MockTransport(server))


def test_systemone_asks_every_question_by_position_once(tmp_path: Path) -> None:
    server = Server(systemone({"q0": TS_NOUL, "q1": TS_CHOICE}))
    records, events, _ = _run(tmp_path, _systemone(server), questions={"user_name_one": NOUL, "user_name_two": CHOICE})
    (body,) = server.bodies
    assert sorted(body["questions"]) == ["q0", "q1"] and body["state"] == RAW
    assert body["questions"]["q0"] == NoulQuestion(**{k: v for k, v in NOUL.items() if k != "type"}).wire_dict()
    assert "user_name_one" not in json.dumps(body)
    assert [r["p"] if "p" in r else r["choice"] for r in records] == [0.8, "a"]
    assert [(e["outcome"], e["usd"]) for e in events if e["event"] == "settle"] == [("measured", 40 * 1e-7)]


def test_systemone_a_missing_or_mismatched_answer_fails_that_question(tmp_path: Path) -> None:
    server = Server(systemone({"q0": TS_CHOICE, "q2": TS_NOUL}))
    records, events, _ = _run(tmp_path, _systemone(server), questions={"a": NOUL, "b": CHOICE, "c": NOUL})
    assert [r.get("error_code") for r in records] == ["invalid_response", "invalid_response", None]
    assert [e["outcome"] for e in events if e["event"] == "settle"] == ["measured"]


def test_systemone_an_answer_the_sdk_rejects_fails_the_whole_request(tmp_path: Path) -> None:
    server = Server(systemone({"q0": TS_NOUL, "q1": {"type": "noul", "noul": "bad"}}))
    records, events, _ = _run(tmp_path, _systemone(server), questions={"a": NOUL, "b": NOUL})
    assert [r["error_code"] for r in records] == ["invalid_response"] * 2
    assert [(e["outcome"], e["usd"]) for e in events if e["event"] == "settle"] == [("measured", 40 * 1e-7)]


def test_systemone_no_usage_fails_every_question_unknown_and_unretried(tmp_path: Path) -> None:
    server = Server(systemone({"q0": TS_NOUL, "q1": TS_NOUL}, tokens=None))
    records, events, _ = _run(tmp_path, _systemone(server), questions={"a": NOUL, "b": NOUL}, max_retries=3)
    assert [r["error_code"] for r in records] == ["invalid_usage"] * 2 and len(server.bodies) == 1
    assert [e["outcome"] for e in events if e["event"] == "settle"] == ["unknown"]


def test_systemone_size_is_the_compact_utf8_request_checked_before_any_reservation(tmp_path: Path, monkeypatch) -> None:
    questions = [NoulQuestion(instructions="가나?"), NoulQuestion(instructions="다?")]
    wire = sum(len(json.dumps(q.wire_dict(), ensure_ascii=False, separators=(",", ":")).encode()) for q in questions)
    state = "한" * 10
    limit = len(canonical_state(state).encode()) + wire
    monkeypatch.setattr(backends_mod, "_SYSTEMONE_MAX_BYTES", limit)
    b = _systemone(Server(systemone({})))
    b.check_fan_out(state, questions)  # exactly at the limit
    monkeypatch.setattr(backends_mod, "_SYSTEMONE_MAX_BYTES", limit - 1)
    with pytest.raises(ValueError, match="exceeds the System One"):
        b.check_fan_out(state, questions)
    tasks = probe_tasks({"a": questions[0], "b": questions[1]}, probe_mode=False)
    with pytest.raises(ValueError, match="^row 2: "):
        check_fan_out([{"item_id": "i", "state": "x"}, {"item_id": "j", "state": state}], tasks, b)


# --- OpenAI /v1/decisions -------------------------------------------------------------------------------------


def decisions(answers: list, *, model: str = "gpt-6-luna-2026-10-06", use: dict | None = None) -> httpx2.Response:
    return httpx2.Response(200, json={"model": model, "answers": answers, "usage": usage(40) if use is None else use})


def _openai(server: Server) -> OpenAIDecisionsBackend:
    return OpenAIDecisionsBackend(usd_per_input_token=1e-7, api_key="k", http_client=httpx2.Client(transport=httpx2.MockTransport(server)))


PRED = {"type": "predicate", "probability": 0.3}


def test_openai_matches_answers_by_name_in_any_order(tmp_path: Path) -> None:
    server = Server(decisions([{"name": "q1", **PRED, "probability": 0.9}, {"name": "q0", **PRED}]))
    records, events, _ = _run(tmp_path, _openai(server), questions={"x": NOUL, "y": NOUL})
    (body,) = server.bodies
    assert [q["name"] for q in body["questions"]] == ["q0", "q1"] and body["input"] == RAW
    assert [r["p"] for r in records] == [0.3, 0.9]
    assert [e["outcome"] for e in events if e["event"] == "settle"] == ["measured"]


def test_openai_a_refusal_or_a_missing_or_repeated_name_fails_that_question(tmp_path: Path) -> None:
    answers = [{"name": "q0", "type": "refusal"}, {"name": "q2", **PRED}, {"name": "q2", **PRED}, {"name": "q3", **PRED}]
    records, events, _ = _run(tmp_path, _openai(Server(decisions(answers))), questions={f"x{i}": NOUL for i in range(4)})
    assert [r.get("error_code") for r in records] == ["refusal", "invalid_response", "invalid_response", None]
    assert [e["outcome"] for e in events if e["event"] == "settle"] == ["measured"]


def test_openai_no_usage_fails_every_question_unknown_and_unretried(tmp_path: Path) -> None:
    server = Server(decisions([{"name": "q0", **PRED}, {"name": "q1", **PRED}], use=usage(40, cache_write_tokens=3)))
    records, events, _ = _run(tmp_path, _openai(server), questions={"a": NOUL, "b": NOUL}, max_retries=3)
    assert [r["error_code"] for r in records] == ["invalid_usage"] * 2 and len(server.bodies) == 1
    assert [e["outcome"] for e in events if e["event"] == "settle"] == ["unknown"]


def test_fan_out_logs_never_carry_the_state(echo_url, caplog) -> None:  # noqa: F811
    from tests.test_openai_backend import SECRET, _live_backends

    caplog.set_level("DEBUG")
    for b in _live_backends(echo_url):
        try:
            b.infer_many(SECRET, [NoulQuestion(instructions="Q?"), NoulQuestion(instructions="R?")], model_requested="m")
        except BackendError:
            pass
        finally:
            b.close()
    assert SECRET not in caplog.text


# --- s1 probe --fan-out ---------------------------------------------------------------------------------------


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    q, s = tmp_path / "q.json", tmp_path / "s.jsonl"
    q.write_text(json.dumps(QUESTIONS))
    s.write_text("".join(json.dumps(row) + "\n" for row in STATES))
    return {"q": q, "s": s, "o": tmp_path / "o.jsonl", "l": tmp_path / "l.jsonl"}


def _probe(f: dict[str, Path], *extra: str, out: Path | None = None, ledger: Path | None = None) -> int:
    return cli_main(["probe", str(f["q"]), "--states", str(f["s"]), "-o", str(out or f["o"]), "--ledger", str(ledger or f["l"]), *extra])


def test_cli_fan_out_needs_no_expand_probes_and_leaves_the_output(files, capsys) -> None:
    files["o"].write_text("previous\n")
    assert _probe(files, "--fan-out") == 1
    assert capsys.readouterr().err.strip() == "s1: --fan-out asks each question as written: add --no-expand-probes"
    assert files["o"].read_text() == "previous\n" and not files["l"].exists()


def test_cli_a_backend_that_cannot_fan_out_is_refused_before_the_files_open(files, capsys, monkeypatch) -> None:
    monkeypatch.setattr(DeterministicMockBackend, "max_fan_out", 0)
    files["o"].write_text("previous\n")
    assert _probe(files, "--fan-out", "--no-expand-probes") == 1
    assert "s1: --fan-out: " in capsys.readouterr().err
    assert files["o"].read_text() == "previous\n" and not files["l"].exists()


def test_cli_fan_out_records_equal_asked_alone_and_count_this_run_s_requests(files, capsys, tmp_path) -> None:
    alone = tmp_path / "alone.jsonl"
    assert _probe(files, "--no-expand-probes", out=alone) == 0
    first = json.loads(capsys.readouterr().out)
    assert "n_requests" not in first
    assert _probe(files, "--no-expand-probes", "--fan-out") == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_requests"] == 3 and summary["n_records"] == 6 and summary["n_failed"] == 0
    read = lambda p: _strip([json.loads(line) for line in p.read_text().splitlines()])  # noqa: E731
    assert read(files["o"]) == read(alone)
    assert len(read_records(files["o"])) == 6
    # The same ledger again: only this run's requests are counted.
    assert _probe(files, "--no-expand-probes", "--fan-out") == 0
    assert json.loads(capsys.readouterr().out)["n_requests"] == 3


def test_cli_a_question_s_own_failure_is_counted_and_the_run_succeeds(files, capsys, monkeypatch) -> None:
    real = DeterministicMockBackend.infer_many

    def one_refused(self, state, questions, *, model_requested):
        r = real(self, state, questions, model_requested=model_requested)
        return FanOutResult((BackendError("refusal", sent=True), *r.outcomes[1:]), r.model_served, r.cost_usd, r.latency_ms)

    monkeypatch.setattr(DeterministicMockBackend, "infer_many", one_refused)
    assert _probe(files, "--no-expand-probes", "--fan-out") == 0
    assert json.loads(capsys.readouterr().out)["n_failed"] == 3


def test_cli_an_overrun_keeps_the_records_already_written(files, capsys, monkeypatch) -> None:
    real = DeterministicMockBackend.infer_many

    def costly(self, state, questions, *, model_requested):
        r = real(self, state, questions, model_requested=model_requested)
        return FanOutResult(r.outcomes, r.model_served, 0.5, r.latency_ms)

    monkeypatch.setattr(DeterministicMockBackend, "infer_many", costly)
    assert _probe(files, "--no-expand-probes", "--fan-out") == 1
    err = capsys.readouterr().err
    assert err.startswith("s1: ") and "3 records kept in" in err
    assert len(files["o"].read_text().splitlines()) == 3


# --- review round 1 -------------------------------------------------------------------------------------------


def test_asked_alone_records_and_ledger_events_equal_the_baseline_from_before_fan_out() -> None:
    from tests.single_path_scenarios import run_all

    baseline = json.loads((Path(__file__).parent / "data" / "single_path_baseline.json").read_text())
    assert run_all() == baseline


@pytest.mark.parametrize("raised", [False, True], ids=["outcome", "request"])
def test_a_code_that_is_not_a_code_never_reaches_a_record(tmp_path: Path, raised) -> None:
    error = BackendError(RAW, sent=True)
    fan = Fan(error) if raised else Fan(result(P, error, S))
    records, _, journal = _run(tmp_path, fan)
    expected = ["invalid_response"] * 3 if raised else [None, "invalid_response", None]
    assert [r.get("error_code") for r in records] == expected
    assert RAW not in json.dumps(records) and RAW not in journal.read_text()


@pytest.mark.parametrize("latency", [RAW, {"state": RAW}, math.nan, -1.0, True, None, 10**400])
def test_a_latency_that_is_not_a_number_fails_every_question(tmp_path: Path, latency) -> None:
    records, events, journal = _run(tmp_path, Fan(result(P, C, S, latency=latency)))
    assert [r["error_code"] for r in records] == ["invalid_response"] * 3
    assert RAW not in json.dumps(records) and RAW not in journal.read_text()
    assert [e["outcome"] for e in events if e["event"] == "settle"] == ["measured"]


@pytest.mark.parametrize("bad", [{"latency": -1.0}, {"model": RAW}], ids=["latency", "served"])
def test_a_bad_request_field_voids_a_question_s_own_failure_too(tmp_path: Path, bad) -> None:
    fan = Fan(result(P, BackendError("refusal", sent=True), S, **bad))
    records, events, journal = _run(tmp_path, fan, max_retries=2)
    assert fan.calls == [3]
    assert [r["error_code"] for r in records] == ["invalid_response"] * 3
    settled = [e for e in events if e["event"] == "settle"]
    assert [e["outcome"] for e in settled] == ["measured"] and "model_served" not in settled[0]
    assert RAW not in journal.read_text()


class Alone:
    """One question at a time, with a response or an error given."""

    def __init__(self, reply) -> None:
        self.reply = reply

    def infer(self, state, question, *, model_requested):
        if isinstance(self.reply, BaseException):
            raise self.reply
        return runner.BackendResponse(**self.reply)


@pytest.mark.parametrize(
    "alone, together",
    [
        ({"model_served": RAW, "answer": P, "cost_usd": 1e-7, "latency_ms": 3.0}, result(P, model=RAW)),
        ({"model_served": "m-1", "answer": P, "cost_usd": 1e-7, "latency_ms": -1.0}, result(P, latency=-1.0)),
        (BackendError(RAW, sent=True, usage_usd=1e-7), result(BackendError(RAW, sent=True))),
        (BackendError(7, sent=True, usage_usd=1e-7), result(BackendError(7, sent=True))),
    ],
    ids=["served", "latency", "code-text", "code-int"],
)
def test_asked_alone_and_together_record_a_bad_field_alike(tmp_path: Path, alone, together) -> None:
    states, questions = [{"item_id": "i", "state": "s"}], {"a": NOUL}
    with Ledger(tmp_path / "one.jsonl", cap_usd=1.0) as ledger:
        single = run_batch(states, questions, backend=Alone(alone), ledger=ledger, model_requested="m")
    packed, _, _ = _run(tmp_path, Fan(together), states=states, questions=questions, name="many.jsonl")
    assert single == packed
    assert single[0]["error_code"] == "invalid_response"


@pytest.mark.parametrize("fan_out", [False, True])
@pytest.mark.parametrize("exc", [RuntimeError("hook"), KeyboardInterrupt()], ids=["error", "interrupt"])
def test_an_attempt_hook_that_raises_leaves_no_reservation_open(tmp_path: Path, fan_out, exc) -> None:
    fan = Fan(result(P, C))

    def hook():
        raise exc

    class Alone:
        calls = 0

        def infer(self, state, question, *, model_requested):  # pragma: no cover - never reached
            Alone.calls += 1

    backend = fan if fan_out else Alone()
    emitted: list[dict] = []
    journal = tmp_path / "j.jsonl"
    with pytest.raises(type(exc)):
        with Ledger(journal, cap_usd=1.0) as ledger:
            run_batch([{"item_id": "i", "state": "s"}], {"a": NOUL, "b": CHOICE}, backend=backend, ledger=ledger,
                      model_requested="m", fan_out=fan_out, on_record=emitted.append, on_attempt=hook)
    st = ledger_read(journal)
    assert [e["outcome"] for e in st.settlements] == ["unknown"] and st.outstanding == []
    assert emitted == [] and fan.calls == [] and Alone.calls == 0


@pytest.mark.parametrize(
    "reply",
    [BackendError("http_400", sent=True), result(P), result(P, C, S, P)],
    ids=["raised", "short", "long"],
)
def test_interrupt_while_reading_back_a_failure_record_charges_the_reservation(tmp_path: Path, monkeypatch, reply) -> None:
    real = runner._readable
    seen = []

    def readable(record):
        seen.append(record)
        if len(seen) == 2:
            raise KeyboardInterrupt
        return real(record)

    monkeypatch.setattr(runner, "_readable", readable)
    emitted: list[dict] = []
    with pytest.raises(KeyboardInterrupt):
        with Ledger(tmp_path / "j.jsonl", cap_usd=1.0) as ledger:
            run_batch([{"item_id": "i", "state": "s"}], {"a": NOUL, "b": CHOICE, "c": SCORE}, backend=Fan(reply),
                      ledger=ledger, model_requested="m", fan_out=True, on_record=emitted.append)
    assert emitted == [] and [e["outcome"] for e in ledger_read(tmp_path / "j.jsonl").settlements] == ["unknown"]


def test_openai_checks_the_state_before_converting_the_question() -> None:
    b = _openai(Server(decisions([])))
    bad_question = NoulQuestion(instructions="Q?", criteria={"true": "yes", "false": "no"})
    for call in (lambda: b.infer([1], bad_question, model_requested="m"), lambda: b.infer_many([1], [bad_question], model_requested="m")):
        with pytest.raises(BackendError) as info:
            call()
        assert info.value.error_code == "invalid_request" and info.value.sent is False


def test_every_logger_that_speaks_during_a_fan_out_request_is_quieted(echo_url, caplog, monkeypatch) -> None:  # noqa: F811
    from s1ops.monitor.backends import QUIET_LOGGERS
    from tests.test_openai_backend import SECRET, _live_backends

    questions = [NoulQuestion(instructions="Q?"), NoulQuestion(instructions="R?")]

    def ask_all() -> None:
        for b in _live_backends(echo_url):
            try:
                b.infer_many(SECRET, questions, model_requested="m")
            except BackendError:
                pass
            finally:
                b.close()

    with caplog.at_level("DEBUG"):
        ask_all()
    assert SECRET not in caplog.text
    caplog.clear()
    monkeypatch.setattr(backends_mod._DropDuringInfer, "filter", lambda self, record: True)
    with caplog.at_level("DEBUG"):
        ask_all()
    speakers = {r.name for r in caplog.records}
    assert SECRET in caplog.text  # the positive control: unfiltered, a fan-out request does log the state
    assert speakers <= set(QUIET_LOGGERS), sorted(speakers - set(QUIET_LOGGERS))


def _flaky(*replies):
    """Replace the mock's infer_many: raise or answer as queued, then answer."""
    real = DeterministicMockBackend.infer_many
    queue = list(replies)

    def infer_many(self, state, questions, *, model_requested):
        if queue:
            reply = queue.pop(0)
            if isinstance(reply, BaseException):
                raise reply
        return real(self, state, questions, model_requested=model_requested)

    return infer_many


def test_cli_counts_retries_and_unsent_attempts_of_this_run_only(files, capsys, monkeypatch) -> None:
    assert _probe(files, "--no-expand-probes", "--fan-out") == 0  # an earlier run on the same ledger
    capsys.readouterr()
    monkeypatch.setattr(DeterministicMockBackend, "infer_many", _flaky(
        BackendError("http_503", sent=True, retryable=True), BackendError("connect", sent=False, retryable=True)
    ))
    assert _probe(files, "--no-expand-probes", "--fan-out") == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_requests"] == 5 and summary["n_failed"] == 0 and summary["n_records"] == 6
    settles = [e["outcome"] for e in _events(files["l"]) if e["event"] == "settle"]
    assert settles[3:5] == ["unknown", "unsent"]


def test_cli_retries_exhausted_keep_the_failure_records(files, capsys, monkeypatch) -> None:
    monkeypatch.setattr(DeterministicMockBackend, "infer_many", _flaky(*[BackendError("http_503", sent=True, retryable=True)] * 2))
    assert _probe(files, "--no-expand-probes", "--fan-out", "--max-retries", "1") == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_requests"] == 4 and summary["n_failed"] == 3
    rows = [json.loads(line) for line in files["o"].read_text().splitlines()]
    assert [r.get("error_code") for r in rows] == ["http_503"] * 3 + [None] * 3


def test_cli_a_refused_retry_keeps_the_paid_failure_and_exits_1(files, capsys, monkeypatch) -> None:
    monkeypatch.setattr(DeterministicMockBackend, "infer_many", _flaky(BackendError("http_503", sent=True, retryable=True, usage_usd=1e-4)))
    assert _probe(files, "--no-expand-probes", "--fan-out", "--cap-usd", "3e-4") == 1
    err = capsys.readouterr().err
    assert err.startswith("s1: ") and "3 records kept in" in err
    rows = [json.loads(line) for line in files["o"].read_text().splitlines()]
    assert [r["error_code"] for r in rows] == ["http_503"] * 3


# --- review round 3 -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("many", [False, True], ids=["infer", "infer_many"])
def test_systemone_builds_the_questions_inside_the_timed_quiet_call(many, monkeypatch) -> None:
    seen = []
    real = NoulQuestion.wire_dict

    def wire_dict(self):
        seen.append(backends_mod._IN_INFER.get())
        return real(self)

    monkeypatch.setattr(NoulQuestion, "wire_dict", wire_dict)
    b = _systemone(Server(systemone({"q": TS_NOUL, "q0": TS_NOUL})))
    q = NoulQuestion(instructions="Q?")
    if many:
        b.infer_many("s", [q], model_requested="m")
    else:
        b.infer("s", q, model_requested="m")
    assert seen == [True]


def test_systemone_a_server_echoing_the_state_into_an_answer_fails_that_question(tmp_path: Path) -> None:
    echoed = {"type": "choice", "choice": RAW, "probabilities": {RAW: 1.0}, "confidence": 1.0}
    server = Server(systemone({"q0": echoed, "q1": TS_NOUL}))
    records, events, journal = _run(tmp_path, _systemone(server), questions={"a": CHOICE, "b": NOUL})
    assert [r.get("error_code") for r in records] == ["invalid_response", None] and records[1]["p"] == 0.8
    assert [e["outcome"] for e in events if e["event"] == "settle"] == ["measured"]
    assert RAW not in json.dumps(records) and RAW not in journal.read_text()


def test_openai_a_server_echoing_the_state_into_an_answer_fails_that_question(tmp_path: Path) -> None:
    echoed = {"name": "q0", "type": "choice", "choice": RAW, "probabilities": [{"value": RAW, "probability": 1.0}], "confidence": 1.0}
    server = Server(decisions([echoed, {"name": "q1", **PRED}, {"name": RAW, **PRED}]))
    records, events, journal = _run(tmp_path, _openai(server), questions={"a": CHOICE, "b": NOUL})
    assert [r.get("error_code") for r in records] == ["invalid_response", None] and records[1]["p"] == 0.3
    assert [e["outcome"] for e in events if e["event"] == "settle"] == ["measured"]
    assert RAW not in json.dumps(records) and RAW not in journal.read_text()
