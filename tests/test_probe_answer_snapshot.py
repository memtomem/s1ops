"""A record holds a copy of a backend's `probabilities`, not the backend's own mapping (#235).

A backend that reuses one mapping across calls and changes it in place must not change a record
`run_batch` already returned, asked alone or under `fan_out`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from s1ops.ledger.journal import Ledger
from s1ops.monitor.runner import BackendResponse, FanOutResult, run_batch

CHOICE = {"type": "choice", "instructions": "Which?", "criteria": {"a": "A", "b": "B"}}
SCORE = {"type": "score", "instructions": "How much?", "criteria": ["low", "high"]}
STATES = [{"item_id": "one", "state": "first"}, {"item_id": "two", "state": "second"}]
# What each call answers, in turn: the backend writes it into the one mapping it keeps.
TURNS = [{"0": 0.7, "1": 0.3}, {"0": 0.1, "1": 0.9}]


def _answer(question_type: str, probs: dict) -> dict:
    top = max(probs, key=probs.get)
    pick = {"choice": "a" if top == "0" else "b"} if question_type == "choice" else {"score": float(top)}
    keys = {"0": "a", "1": "b"} if question_type == "choice" else {"0": "0", "1": "1"}
    return {**pick, "probabilities": {keys[k]: v for k, v in probs.items()}, "confidence": probs[top]}


class Reusing:
    """Returns one mapping for every answer, rewritten in place on each call."""

    def __init__(self) -> None:
        self.calls = 0
        self.shared: dict = {}

    def _next(self, question_type: str) -> dict:
        answer = _answer(question_type, TURNS[self.calls % len(TURNS)])
        self.calls += 1
        self.shared.clear()
        self.shared.update(answer["probabilities"])
        return {**answer, "probabilities": self.shared}

    def infer(self, state, question, *, model_requested):
        return BackendResponse(model_served="m-1", answer=self._next(question.type), cost_usd=1e-7, latency_ms=2.0)

    max_fan_out = 4

    def infer_many(self, state, questions, *, model_requested):
        # One mapping for the request too: every outcome shares it, as the question's own does.
        return FanOutResult(outcomes=(self._next(questions[0].type),), model_served="m-1", cost_usd=1e-7, latency_ms=2.0)


@pytest.mark.parametrize("fan_out", [False, True])
@pytest.mark.parametrize("question", [CHOICE, SCORE], ids=["choice", "score"])
def test_a_returned_record_keeps_the_probabilities_it_was_read_back_with(tmp_path: Path, question, fan_out) -> None:
    backend = Reusing()
    seen: list[dict] = []
    with Ledger(tmp_path / "journal.jsonl", cap_usd=1.0) as ledger:
        records = run_batch(
            STATES, {"q": question}, backend=backend, ledger=ledger, model_requested="m",
            fan_out=fan_out, on_record=lambda r: seen.append(dict(r["probabilities"])), sleep=lambda s: None,
        )
    assert backend.calls == 2
    assert [dict(r["probabilities"]) for r in records] == seen
    assert [r["confidence"] for r in records] == [0.7, 0.9]
    assert records[0]["probabilities"] is not backend.shared
    assert records[0]["probabilities"] is not records[1]["probabilities"]
