"""Probe runs asked one question per request, for `tests/data/single_path_baseline.json`.

The baseline was written by this module running against `src/` at f3faec1, before `fan_out` existed
(`python -m tests.single_path_scenarios OUT` with that `src/` first on `PYTHONPATH`).
`tests/test_fan_out.py` runs it against the current code and compares the records and the ledger lines
byte for byte, as written, after replacing only each line's reservation id (renumbered in order of first
appearance) and timestamp value; a line without either is an error, not a pass.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

from s1ops.ledger.journal import BudgetExceeded, Ledger
from s1ops.monitor.runner import BackendError, BackendResponse, DeterministicMockBackend, run_batch

NOUL = {"type": "noul", "instructions": "Is it about money?"}
CHOICE = {"type": "choice", "instructions": "Which?", "criteria": {"a": "A", "b": "B"}}
SCORE = {"type": "score", "instructions": "How much?", "criteria": ["low", "mid", "high"]}
STATES = [
    {"item_id": 7, "state": "plain text", "labels": {"n": True, "c": "a"}, "split": "test"},
    {"item_id": "two", "dataset": "d2", "state": {"k": ["v", 1]}, "questions": ["s", "n"], "labels": {"s": 2}},
    {"item_id": "three", "state": [{"a": 1}], "label": False, "questions": ["n"]},
]


class Scripted:
    """Answers or fails in the order given, then repeats the last."""

    accepts_json_state = True

    def __init__(self, *replies) -> None:
        self.replies = list(replies)

    def infer(self, state, question, *, model_requested):
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, BaseException):
            raise reply
        return reply


def _ok(p: float = 0.6, cost: float = 1e-7) -> BackendResponse:
    return BackendResponse(model_served="m-1", answer={"p": p}, cost_usd=cost, latency_ms=2.5)


def _scenarios():
    yield "mock_expanded", dict(
        states=[{"item_id": 7, "state": "plain text", "labels": {"n": True}, "split": "test"}, STATES[2]],
        questions={"n": NOUL}, backend=DeterministicMockBackend(), probe_mode=True,
    )
    yield "mock_rows", dict(states=STATES, questions={"n": NOUL, "c": CHOICE, "s": SCORE}, backend=DeterministicMockBackend())
    yield "retry_then_answer", dict(
        states=[{"item_id": "i", "state": "s"}], questions={"n": NOUL}, max_retries=2,
        backend=Scripted(BackendError("http_503", sent=True, retryable=True), BackendError("timeout", sent=None, retryable=True), _ok()),
    )
    yield "retries_exhausted", dict(
        states=[{"item_id": "i", "state": "s"}, {"item_id": "j", "state": "t", "label": True}], questions={"n": NOUL}, max_retries=1,
        backend=Scripted(BackendError("http_500", sent=True, retryable=True, usage_usd=2e-7)),
    )
    yield "unsent_refusal_unreadable", dict(
        states=[{"item_id": i, "state": "s"} for i in ("a", "b", "c", "d")], questions={"n": NOUL},
        backend=Scripted(
            BackendError("invalid_request", sent=False),
            BackendError("refusal", sent=True, usage_usd=3e-7),
            BackendResponse(model_served="", answer={"p": 0.5}, cost_usd=1e-7, latency_ms=1.0),
            _ok(0.9),
        ),
    )
    yield "overrun_stops", dict(
        states=[{"item_id": "i", "state": "s" * 400}], questions={"n": NOUL}, max_retries=3, cap_usd=1e-3,
        backend=Scripted(BackendError("http_503", sent=True, retryable=True, usage_usd=6e-4)),
    )
    yield "budget_refused_retry", dict(
        states=[{"item_id": "i", "state": "s" * 400}], questions={"n": NOUL}, max_retries=3, cap_usd=7e-4,
        backend=Scripted(BackendError("http_503", sent=True, retryable=True, usage_usd=3e-4)),
    )


_ID = re.compile(r'"id": "([0-9a-f]{32})"')
_TS = re.compile(r'"ts": [0-9.e+-]+')


def run_all() -> dict:
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, kw in _scenarios():
            journal = Path(tmp) / f"{name}.jsonl"
            records: list[dict] = []
            stopped = None
            cap = kw.pop("cap_usd", 1.0)
            with Ledger(journal, cap_usd=cap) as ledger:
                try:
                    run_batch(model_requested="m", ledger=ledger, on_record=records.append, sleep=lambda s: None, **kw)
                except BudgetExceeded as e:
                    stopped = type(e).__name__
            ids: dict[str, str] = {}
            events = []
            for line in journal.read_text().splitlines():
                line, n_id = _ID.subn(lambda m: '"id": "%s"' % ids.setdefault(m.group(1), f"r{len(ids)}"), line)
                line, n_ts = _TS.subn('"ts": 0', line)
                if (n_id, n_ts) != (1, 1):
                    raise AssertionError(f"{name}: a ledger line without exactly one id and one ts: {line}")
                events.append(line)
            out[name] = {"records": [json.dumps(r, sort_keys=True) for r in records], "events": events, "stopped": stopped}
    return out


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(run_all(), indent=1, sort_keys=True) + "\n")
