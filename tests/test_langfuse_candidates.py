"""`build_langfuse_events`' annotation candidates hold only a labelaudit flag's scalar fields (#218)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from s1ops.bridges.langfuse import CANDIDATE_KEYS, annotation_candidate, build_langfuse_events
from s1ops.contracts.records import read_records
from s1ops.demo import generate_workspace
from s1ops.improve.labelaudit import Flag

BASE = {"dataset": "d", "item_id": "i1", "question_id": "q1"}


@pytest.fixture(scope="module")
def records(tmp_path_factory: pytest.TempPathFactory) -> list:
    ws = generate_workspace(tmp_path_factory.mktemp("ws") / "ws")
    return read_records(ws["records"])[:3]


def test_a_labelaudit_flag_is_a_candidate_as_it_is(records: list) -> None:
    flag = Flag(dataset="d", item_id="i1", question_id="q1", label="yes", predicted="no", score=0.93)
    assert tuple(flag.as_dict()) == CANDIDATE_KEYS
    out = build_langfuse_events(records, run_name="r", annotation_candidates=[flag.as_dict()])
    (item,) = out["annotation_queue_items"]
    assert item["metadata"] == flag.as_dict()
    assert (item["dataset"], item["item_id"], item["question_id"]) == ("d", "i1", "q1")
    assert out["summary"]["n_annotation_queue_items"] == 1


def test_no_candidates_leaves_the_queue_empty(records: list) -> None:
    assert build_langfuse_events(records)["annotation_queue_items"] == []
    assert build_langfuse_events(records, annotation_candidates=[])["annotation_queue_items"] == []


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        ({"state": "TOP SECRET"}, "'state'"),
        ({"context": {"state": "NESTED SECRET"}}, "'context'"),
        ({"note": "REVIEWER NOTE"}, "'note'"),
    ],
)
def test_a_key_outside_the_flag_is_refused_without_its_value(records: list, extra: dict, said: str) -> None:
    with pytest.raises(ValueError) as err:
        build_langfuse_events(records, annotation_candidates=[BASE, {**BASE, **extra}])
    msg = str(err.value)
    assert "annotation candidate 2" in msg and said in msg
    assert "SECRET" not in msg and "REVIEWER" not in msg


def test_a_top_level_state_says_why(records: list) -> None:
    with pytest.raises(ValueError, match="a state is never exported"):
        build_langfuse_events(records, annotation_candidates=[{**BASE, "state": "x"}])


@pytest.mark.parametrize(
    ("value", "said"),
    [
        ({"state": "NESTED SECRET"}, "must be a scalar, got dict"),
        (["NESTED SECRET"], "must be a scalar, got list"),
        (math.nan, "not a finite number"),
        (math.inf, "not a finite number"),
        ("ab\ud800", "lone surrogate (U+D800)"),
    ],
)
def test_a_value_that_is_not_a_plain_scalar_is_refused(value: object, said: str) -> None:
    with pytest.raises(ValueError) as err:
        annotation_candidate(1, {**BASE, "label": value})
    assert said in str(err.value) and "SECRET" not in str(err.value)


@pytest.mark.parametrize(
    "item",
    [
        {"dataset": "d", "question_id": "q1"},
        {"dataset": "d", "item_id": "", "question_id": "q1"},
        {"dataset": "d", "item_id": 7, "question_id": "q1"},
        {"dataset": "d", "item_id": "i1"},
    ],
)
def test_item_id_and_question_id_are_required_strings(item: dict) -> None:
    with pytest.raises(ValueError, match="must be a non-empty string"):
        annotation_candidate(1, item)


def test_a_candidate_that_is_not_a_mapping_or_has_odd_keys_is_refused() -> None:
    with pytest.raises(ValueError, match="must be a mapping, got list"):
        annotation_candidate(1, ["SECRET"])
    with pytest.raises(ValueError, match="key of type int"):
        annotation_candidate(1, {**BASE, 3: "x"})
    with pytest.raises(ValueError) as err:
        annotation_candidate(1, {**BASE, "SECRET\nTEXT": 1})
    assert "SECRET" not in str(err.value)


def test_a_refused_candidate_writes_no_file(tmp_path: Path, records: list) -> None:
    from s1ops.bridges.langfuse import export_langfuse_file

    out = tmp_path / "lf.json"
    with pytest.raises(ValueError):
        export_langfuse_file(out, records, annotation_candidates=[{**BASE, "state": "x"}])
    assert not out.exists()
    export_langfuse_file(out, records, annotation_candidates=[BASE])
    assert json.loads(out.read_text())["annotation_queue_items"][0]["metadata"] == BASE
