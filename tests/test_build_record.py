"""`build_record`: one `s1-record/1` row for records made outside `s1 probe`, checked as every reader
checks it, and equal to the row `s1 probe` writes for the same call."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest

import s1
from s1ops.contracts.questions import question_id
from s1ops.contracts.records import (
    ANSWER_KEYS,
    RecordBuildError,
    RecordError,
    build_record,
    parse_record,
    read_records,
    select,
    state_sha256,
)
from s1ops.ledger.journal import Ledger
from s1ops.lint.loader import parse_question
from s1ops.monitor.runner import BackendError, DeterministicMockBackend, run_batch

QID = "q-0123456789abcdef"
ANSWERS = {
    "noul": {"p": 0.8},
    "choice": {"choice": "billing", "probabilities": {"billing": 0.7, "other": 0.3}, "confidence": 0.7},
    "score": {"score": 2, "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}, "confidence": 0.7},
}
LABELS = {"noul": True, "choice": "billing", "score": 2}


def _answered(primitive, **over):
    return build_record(
        **{
            "item_id": "t1",
            "question_id": QID,
            "primitive": primitive,
            "model_requested": "jev-1",
            "model_served": "jev-1.13.0",
            "answer": ANSWERS.get(primitive),
            **over,
        }
    )


def _refusal(**over) -> str:
    with pytest.raises(ValueError) as e:
        _answered("noul", **over)
    assert str(e.value).startswith("cannot build a record: ")
    return str(e.value)[len("cannot build a record: "):]


# --- what a row holds -------------------------------------------------------------------------------


@pytest.mark.parametrize("primitive", ["noul", "choice", "score"])
def test_a_row_reads_back_and_groups(tmp_path, primitive) -> None:
    rows = [
        _answered(primitive, item_id=f"t{i}", label=LABELS[primitive], split="eval", state=f"text {i}", latency_ms=i)
        for i in range(3)
    ]
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    records = read_records(path)
    assert [(r.item_id, r.dataset, r.split, r.label, r.model_served) for r in records] == [
        (f"t{i}", "default", "eval", LABELS[primitive], "jev-1.13.0") for i in range(3)
    ]
    assert [r.raw["state_sha256"] for r in records] == [state_sha256(f"text {i}") for i in range(3)]
    # model_requested names an alias the server resolved, as a live server reports it.
    (group,) = select(records, allow_model_mismatch=True).groups
    assert group.key == (QID, "jev-1.13.0", primitive)
    assert group.n == 3


def test_the_row_keeps_only_the_answer_keys_and_never_state() -> None:
    row = _answered("noul", answer={"p": 0.8, "state": "secret", "label": False, "item_id": "x", "dataset": "y"}, state="secret")
    assert row == {
        "schema": "s1-record/1",
        "dataset": "default",
        "item_id": "t1",
        "state_sha256": state_sha256("secret"),
        "question_id": QID,
        "primitive": "noul",
        "model_requested": "jev-1",
        "model_served": "jev-1.13.0",
        "p": 0.8,
    }
    assert "secret" not in json.dumps(row)


def test_answer_fields_are_written_under_the_module_own_key_strings() -> None:
    class Key(str):
        pass

    row = _answered("noul", answer={Key("p"): 0.8})
    assert [type(k) for k in row] == [str] * len(row)
    with pytest.raises(ValueError, match="probabilities must map strings to numbers"):
        _answered("score", answer={"score": 2, "probabilities": {0: 0.1, 1: 0.2, 2: 0.7}, "confidence": 0.7})


def test_a_structured_state_is_hashed_as_s1_probe_hashes_it() -> None:
    state = {"ticket": "where is my order", "tags": ["late", 2]}
    assert _answered("noul", state=state)["state_sha256"] == state_sha256(state)
    assert _answered("noul", state_sha256="a" * 64)["state_sha256"] == "a" * 64
    assert "state_sha256" not in _answered("noul")


def test_a_failed_call_has_its_own_shape() -> None:
    row = build_record(
        item_id="t1", question_id=QID, primitive="choice", model_requested="jev-1", model_served=None,
        error_code="timeout", label="billing", dataset=None,
    )  # fmt: skip
    assert row == {
        "schema": "s1-record/1", "dataset": None, "item_id": "t1", "question_id": QID, "primitive": "choice",
        "model_requested": "jev-1", "model_served": None, "error_code": "timeout", "label": "billing",
    }  # fmt: skip
    assert parse_record(row).model_served is None


def test_label_none_is_written_and_an_absent_label_is_not() -> None:
    assert _answered("noul", label=None)["label"] is None
    assert "label" not in _answered("noul")


def test_the_builder_is_exported_from_s1_and_s1ops() -> None:
    import s1ops

    assert s1.build_record is build_record is s1ops.build_record
    assert "build_record" in s1ops.__all__


# --- refusals -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("over", "reason"),
    [
        ({"state": "x", "state_sha256": "a" * 64}, "give state or state_sha256, not both"),
        ({"state_sha256": "A" * 64}, "state_sha256"),
        ({"latency_ms": math.nan}, "latency_ms must be a finite number >= 0, got float"),
        ({"latency_ms": -1}, "latency_ms must be a finite number >= 0, got int"),
        ({"latency_ms": True}, "latency_ms must be a finite number >= 0, got True"),
        ({"latency_ms": 10**400}, "latency_ms must be a finite number >= 0, got int"),
        ({"latency_ms": {"state": "text"}}, "latency_ms must be a finite number >= 0, got dict of length 1"),
        ({"answer": {"p": 1.5}}, "p"),
        ({"answer": {}}, "missing answer keys ['p']"),
        ({"answer": None}, "an answered call needs an answer mapping, got None"),
        ({"error_code": "timeout"}, "an answered call has no error_code"),
        ({"label": "true"}, "noul label must be a JSON boolean"),
        ({"model_served": "jev 1"}, "model_served must be a model name"),
        ({"model_served": ""}, "model_served must be a model name"),
        ({"item_id": 7}, "item_id must be a string, got int"),
        ({"item_id": ""}, "item_id must be a non-empty string"),
        ({"answer": {"p": "0.5"}}, "p must be a number, got str of length 3"),
        ({"primitive": "rank", "answer": {"p": 0.5}}, "primitive must be one of"),
        ({"state": 3}, "'state' must be a string, JSON object, or array, got int"),
    ],
)
def test_what_no_reader_would_take_is_refused(over, reason) -> None:
    primitive = over.pop("primitive", "noul")
    with pytest.raises(ValueError) as e:
        _answered(primitive, **over)
    assert reason in str(e.value)


def test_a_probability_sum_off_one_is_refused() -> None:
    with pytest.raises(ValueError, match="probabilities sum to 0.5"):
        _answered("choice", answer={"choice": "billing", "probabilities": {"billing": 0.25, "other": 0.25}, "confidence": 0.25})


@pytest.mark.parametrize(
    "over",
    [
        {"item_id": "t" + chr(0xD800)},
        {"split": "e" + chr(0xDC00)},
        {"answer": {"choice": "yes", "probabilities": {"yes": 1.0, chr(0xD83D) + chr(0xDE00): 0.0}, "confidence": 1.0}},
    ],
)
def test_a_lone_surrogate_anywhere_is_refused_without_showing_it(over) -> None:
    primitive = "choice" if "answer" in over else "noul"
    with pytest.raises(ValueError) as e:
        _answered(primitive, **over)
    assert "lone surrogate (U+D" in str(e.value)
    assert all(not 0xD800 <= ord(c) <= 0xDFFF for c in str(e.value))


def test_a_state_the_hash_cannot_take_is_refused_without_showing_it() -> None:
    with pytest.raises(ValueError) as e:
        _answered("noul", state="private " + chr(0xD800))
    assert "private" not in str(e.value)


PRIVATE = "PRIVATE_TICKET_TEXT"


@pytest.mark.parametrize(
    "over",
    [
        {"latency_ms": {"state": PRIVATE}},
        {"answer": {"p": {"state": PRIVATE}}},
        {"answer": {"p": [PRIVATE]}},
        {"label": {"state": PRIVATE}},
        {"item_id": [PRIVATE]},
        {"split": {"x": PRIVATE}},
        {"model_served": PRIVATE + " v1"},
        {"state": {"bad": float("nan"), "text": PRIVATE}},
    ],
)
def test_a_refusal_never_shows_what_a_field_held(over) -> None:
    with pytest.raises(ValueError) as e:
        _answered("noul", **over)
    assert PRIVATE not in str(e.value)


def test_a_refusal_may_quote_a_scalar_the_caller_passed_but_never_state() -> None:
    # The promise is narrower than "no value": a choice or label passed is the reader's own sentence.
    with pytest.raises(ValueError) as e:
        _answered(
            "choice",
            answer={"choice": "TICKET", "probabilities": {"billing": 1.0}, "confidence": 1.0},
            state=PRIVATE,
        )
    assert "'TICKET'" in str(e.value) and PRIVATE not in str(e.value)


def test_odd_inputs_are_refusals_not_crashes() -> None:
    np = pytest.importorskip("numpy")
    for primitive in (np.array(["noul"]), np.array(["noul", "choice"]), ["noul"]):
        with pytest.raises(RecordBuildError):
            build_record(
                item_id="t1", question_id=QID, primitive=primitive, model_requested="jev-1",
                model_served="jev-1.13.0", answer={"p": 0.5},
            )  # fmt: skip


def test_a_probability_key_that_subclasses_str_is_written_as_str() -> None:
    np = pytest.importorskip("numpy")
    row = _answered("score", answer={"score": 2, "probabilities": {np.str_("0"): 0.3, np.str_("2"): 0.7}, "confidence": 0.7})
    assert [type(k) for k in row["probabilities"]] == [str, str]


def test_a_probability_mapping_is_read_once() -> None:
    from collections.abc import Mapping

    class Shifty(Mapping):
        reads = 0

        def __getitem__(self, key):
            Shifty.reads += 1
            return 1.0 if Shifty.reads == 1 else 5.0  # what a second read would copy

        def __iter__(self):
            return iter(["yes"])

        def __len__(self):
            return 1

        def items(self):
            return [("yes", self["yes"])]

    row = _answered("choice", answer={"choice": "yes", "probabilities": Shifty(), "confidence": 1.0})
    assert row["probabilities"] == {"yes": 1.0}


def test_a_failed_call_error_code_that_is_text_is_not_shown() -> None:
    with pytest.raises(ValueError) as e:
        build_record(
            item_id="t1", question_id=QID, primitive="noul", model_requested="jev-1", model_served=None,
            error_code=f"server echoed: {PRIVATE}",
        )  # fmt: skip
    assert PRIVATE not in str(e.value)


def test_a_field_holding_itself_is_refused_at_once() -> None:
    loop: list = []
    loop.append(loop)
    for over in ({"answer": {"p": loop}}, {"label": loop}, {"split": loop}, {"latency_ms": loop}):
        with pytest.raises(ValueError):
            _answered("noul", **over)


def test_a_refusal_is_a_record_error_without_a_line() -> None:
    with pytest.raises(RecordError) as e:
        _answered("noul", answer={"p": 2})
    assert isinstance(e.value, RecordBuildError) and e.value.line is None
    assert str(e.value) == "cannot build a record: p must be in [0, 1], got 2.0"


def test_the_model_name_rule_is_stricter_than_the_reader() -> None:
    # The reader takes any non-empty model name; the builder holds it to MODEL_NAME, as the shipped backends do.
    row = dict(_answered("noul"), model_served="jev 1")
    assert parse_record(row).model_served == "jev 1"
    assert "model_served must be a model name" in _refusal(model_served="jev 1")


@pytest.mark.parametrize(
    ("over", "reason"),
    [
        ({"answer": {"p": 0.5}}, "a failed call (model_served None) has no answer"),
        ({}, "a failed call (model_served None) needs an error_code such as 'timeout'"),
        ({"error_code": "server said: no"}, "got str of length 15"),
        ({"error_code": "timeout", "latency_ms": 3.0}, "a failed call (model_served None) has no latency_ms"),
        ({"error_code": "timeout", "label": 1}, "noul label must be a JSON boolean, got 1"),
    ],
)
def test_a_failed_call_is_held_to_its_shape(over, reason) -> None:
    with pytest.raises(ValueError) as e:
        build_record(item_id="t1", question_id=QID, primitive="noul", model_requested="jev-1", model_served=None, **over)
    assert reason in str(e.value)


@pytest.mark.parametrize(("primitive", "label"), [("choice", 3), ("score", "2"), ("score", True)])
def test_a_failed_call_label_is_held_to_its_primitive_type(primitive, label) -> None:
    with pytest.raises(ValueError, match=f"{primitive} label must be"):
        build_record(
            item_id="t1", question_id=QID, primitive=primitive, model_requested="jev-1", model_served=None,
            error_code="timeout", label=label,
        )  # fmt: skip


# --- the same row `s1 probe` writes -------------------------------------------------------------------

QUESTIONS = {
    "refund": {"type": "noul", "instructions": "Does the customer ask for a refund?"},
    "topic": {"type": "choice", "instructions": "Which topic?", "criteria": {"billing": "Billing", "other": "Other"}},
    "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["low", "medium", "high"]},
}


class Recording:
    """The mock backend, keeping each response so the test can rebuild the row from it; `fail` names the
    questions whose calls time out."""

    accepts_json_state = True

    def __init__(self, fail: frozenset[tuple[str, str]] = frozenset()) -> None:
        self.mock = DeterministicMockBackend()
        self.fail = fail
        self.seen: dict[tuple[str, str], object] = {}

    def infer(self, state, question, *, model_requested):
        qid = question_id(question)
        key = (json.dumps(state, sort_keys=True), qid)
        if key in self.fail:
            raise BackendError("timeout", sent=True)
        resp = self.mock.infer(state, question, model_requested=model_requested)
        # A backend's own key order, which `run_batch` keeps and `build_record` must too.
        resp = dataclasses.replace(resp, answer=dict(reversed(list(resp.answer.items()))))
        self.seen[key] = resp
        return resp


def test_the_row_equals_the_one_s1_probe_writes(tmp_path: Path) -> None:
    qids = {name: question_id(parse_question(name, raw, frozenset()).question) for name, raw in QUESTIONS.items()}
    states = [
        {"item_id": 7, "state": "refund please", "split": "eval", "labels": {"refund": True, "topic": "billing"}},
        {"dataset": "tickets", "item_id": "a2", "state": {"body": "slow app", "tags": ["x"]}, "label": None},
        {"dataset": "tickets", "item_id": "a3", "state": "hello", "questions": ["topic", "urgency"], "labels": {"urgency": 2}},
    ]
    backend = Recording(
        fail=frozenset({
            (json.dumps("refund please"), qids["urgency"]),
            (json.dumps("refund please"), qids["topic"]),  # labeled for this item: the failed row keeps it
            (json.dumps("hello"), qids["topic"]),
        })
    )
    with Ledger(tmp_path / "journal.jsonl", cap_usd=1.0) as ledger:
        written = run_batch(states, QUESTIONS, backend=backend, ledger=ledger, model_requested="m-1")
    assert len(written) == 8  # 3 + 3 + the third row's 2

    by_name = {qid: name for name, qid in qids.items()}
    rebuilt = []
    rows_by_item = {(s.get("dataset", "default"), str(s["item_id"])): s for s in states}
    for rec in written:
        item = rows_by_item[(rec["dataset"], rec["item_id"])]
        name = by_name[rec["question_id"]]
        common = {
            "item_id": str(item["item_id"]),
            "question_id": rec["question_id"],
            "primitive": QUESTIONS[name]["type"],
            "model_requested": "m-1",
            "dataset": item.get("dataset", "default"),
            "split": item.get("split"),
            "state": item["state"],
        }
        if "label" in item:
            common["label"] = item["label"]
        elif name in item.get("labels", {}):
            common["label"] = item["labels"][name]
        if rec["model_served"] is None:
            rebuilt.append(build_record(**common, model_served=None, error_code="timeout"))
        else:
            resp = backend.seen[(json.dumps(item["state"], sort_keys=True), rec["question_id"])]
            rebuilt.append(
                build_record(**common, model_served=resp.model_served, answer=resp.answer, latency_ms=resp.latency_ms)
            )
    assert rebuilt == written
    assert [list(r) for r in rebuilt] == [list(r) for r in written]  # key order too
    (failed_labeled,) = [r for r in written if r["model_served"] is None and "label" in r and r["label"] is not None]
    assert (failed_labeled["item_id"], failed_labeled["label"], list(failed_labeled)[-1]) == ("7", "billing", "label")
    assert [json.dumps(r, sort_keys=True) for r in rebuilt] == [json.dumps(r, sort_keys=True) for r in written]
    answered = {(r["primitive"], r["model_served"] is not None) for r in written}
    assert answered == {(p, ok) for p in ("noul", "choice", "score") for ok in (True, False)} - {("noul", False)}
    assert {k for r in written if r["model_served"] is not None for k in r} >= set(ANSWER_KEYS["score"])
