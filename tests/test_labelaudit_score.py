"""The label ranking's score (`1 - p[label]` where the model disagrees), its order with and without
label turns, and the marker that tells its scores from those of 0.25.0 and earlier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops.bridges.langfuse import build_langfuse_events
from s1ops.cli import main as cli_main
from s1ops.contracts.records import parse_record, read_records
from s1ops.improve.labelaudit import SCORE_RULE, build_sheet, default_balance, disagreement, patch_labels, rank, score_sheet
from s1ops.web.app import create_app

RULE = "self-confidence/1"


def _row(item: str, label, *, q: str = "q-0123456789abcdef", **answer) -> dict:
    primitive = "noul" if "p" in answer else "score" if "score" in answer else "choice"
    if primitive != "noul":
        answer["confidence"] = max(answer["probabilities"].values())
    return {"schema": "s1-record/1", "dataset": "d", "item_id": item, "question_id": q, "primitive": primitive,
            "model_requested": "m", "model_served": "m", "label": label, **answer}


def _choice(item: str, label: str, probs: dict[str, float], choice: str | None = None, **kw) -> dict:
    return _row(item, label, choice=choice or max(probs, key=probs.get), probabilities=probs, **kw)


@pytest.mark.parametrize(
    ("row", "expected", "predicted"),
    [
        pytest.param(_row("i", False, p=0.9), 0.9, "True", id="noul"),
        pytest.param(_row("i", True, p=0.9), 0.0, "True", id="noul-agrees"),
        pytest.param(_row("i", False, p=0.5), 0.5, "True", id="noul-at-half"),
        pytest.param(_choice("i", "b", {"a": 0.6, "b": 0.1, "c": 0.3}), 0.9, "a", id="choice"),
        pytest.param(_choice("i", "a", {"a": 0.4, "b": 0.35, "c": 0.25}), 0.0, "a", id="choice-agrees-though-unsure"),
        # The returned option is the answer, also where it is not the most probable one.
        pytest.param(_choice("i", "a", {"a": 0.6, "b": 0.4}, choice="b"), 0.4, "b", id="choice-not-the-mode"),
        # A score's answer is its most probable level; the served `score` is an expectation.
        pytest.param(_row("i", 1, score=1.0, probabilities={"0": 0.45, "1": 0.1, "2": 0.45}), 0.9, "0", id="score"),
    ],
)
def test_the_score_is_one_minus_the_labels_probability(row: dict, expected: float, predicted: str) -> None:
    flag = disagreement(row)
    assert flag is not None
    assert (flag.score, flag.predicted, flag.score_rule) == (pytest.approx(expected, abs=1e-12), predicted, RULE)


@pytest.mark.parametrize("row", [_row("i", False, p=0.9), _choice("i", "b", {"a": 0.9, "b": 0.1}), _row("i", 1, score=0.1, probabilities={"0": 0.9, "1": 0.1})])
def test_a_temperature_is_applied_before_the_score(row: dict) -> None:
    # T = 2 on (0.9, 0.1): sqrt(0.9) : sqrt(0.1) = 3 : 1.
    assert disagreement(row, 2.0).score == pytest.approx(0.75, abs=1e-12)


def test_calibration_does_not_change_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Where calibration favors the label the model did not give, the recorded answer still decides."""
    monkeypatch.setattr("s1ops.improve.labelaudit._calibrated", lambda fit, record: {True: 0.2, False: 0.8})
    against, agrees = disagreement(_row("i", False, p=0.9)), disagreement(_row("i", True, p=0.9))
    assert (against.score, against.predicted) == (pytest.approx(0.2, abs=1e-12), "True")
    assert (agrees.score, agrees.predicted) == (0.0, "True")


def test_an_unlikely_label_outranks_a_wide_margin() -> None:
    wide = _choice("a", "c", {"a": 0.8, "b": 0.0, "c": 0.2})  # margin 0.6, score 0.8
    unlikely = _choice("b", "c", {"a": 0.5, "b": 0.48, "c": 0.02})  # margin 0.48, score 0.98
    assert [f.item_id for f in rank([wide, unlikely])] == ["b", "a"]


def _many() -> list[dict]:
    """Label `x` holds the three most suspect records; `y` two weaker ones; `z` agrees. The `y` scores
    tie, and the later one has the likelier answer, which must not break the tie."""
    p = {"x": [0.01, 0.02, 0.03], "y": [0.2, 0.2]}
    rows = [_choice(f"{lab}{i}", lab, {"x": 0.0, "y": 0.0, "w": 0.2 if (lab, i) == ("y", 0) else 0.0, "z": 0.6 if (lab, i) == ("y", 0) else 1 - v, lab: v}) for lab, vs in p.items() for i, v in enumerate(vs)]
    return [*reversed(rows), *(_choice(f"z{i}", "z", {"x": 0.1, "y": 0.1, "w": 0.0, "z": 0.8}) for i in range(4))]


TURNS = ["x0", "y0", "z0", "x1", "y1", "z1", "x2", "z2", "z3"]
BY_SCORE = ["x0", "x1", "x2", "y0", "y1", "z0", "z1", "z2", "z3"]


def test_three_or_more_options_are_ranked_by_score_unless_told_otherwise() -> None:
    assert [f.item_id for f in rank(_many())] == BY_SCORE
    assert [f.item_id for f in rank(_many(), balance=True)] == TURNS
    assert [f.item_id for f in rank(_many(), balance=False)] == BY_SCORE


TWO_TURNS, TWO_BY_SCORE = ["f1", "s1", "f2", "s2", "f3", "s3"], ["s1", "s2", "f1", "f3", "f2", "s3"]


@pytest.mark.parametrize(
    ("two", "flags", "order", "balance"),
    [
        (False, [], BY_SCORE, False),
        (False, ["--balance"], TURNS, True),
        (False, ["--no-balance"], BY_SCORE, False),
        (True, [], TWO_TURNS, True),
        (True, ["--balance"], TWO_TURNS, True),
        (True, ["--no-balance"], TWO_BY_SCORE, False),
    ],
)
def test_the_commands_the_sheet_and_the_web_keep_one_order(tmp_path: Path, capsys, two: bool, flags: list[str], order: list[str], balance: bool) -> None:
    rec, states, key = tmp_path / "records.jsonl", tmp_path / "states.jsonl", tmp_path / "key.json"
    rec.write_text("".join(json.dumps(r) + "\n" for r in (_two("noul") if two else _many())))
    states.write_text("".join(json.dumps({"dataset": "d", "item_id": i, "state": "t"}) + "\n" for i in order))
    assert cli_main(["labelaudit", "rank", str(rec), *flags]) == 0
    out = json.loads(capsys.readouterr().out)
    top = out["top"]
    assert out["balance"] is balance
    assert [f["item_id"] for f in top] == order and {f["score_rule"] for f in top} == {RULE}
    argv = ["labelaudit", "sheet", str(rec), "--states", str(states), "-o", str(tmp_path / "s.md"), "-k", str(key), "--top", "4", "--controls", "2"]
    assert cli_main([*argv, *flags]) == 0
    doc = json.loads(key.read_text())
    assert {i["item_id"] for i in doc["items"] if i["arm"] == "flag"} == set(order[:4])
    assert doc["balance"] is balance and {i["score_rule"] for i in doc["items"]} == {RULE}
    assert "score" not in (tmp_path / "s.md").read_text() and "balance" not in (tmp_path / "s.md").read_text()
    if not flags:
        web = TestClient(create_app(tmp_path)).get("/api/labelaudit").json()
        assert (web["top_flags"], web["balance"]) == (top, balance)


def _two(kind: str) -> list[dict]:
    """Two classes; the label `True` / `b` / 1 holds the two most suspect records, and all but one of the rest agree."""
    def row(item: str, second: bool, p: float) -> dict:
        if kind == "noul":
            return _row(item, second, p=p)
        if kind == "choice":
            return _choice(item, "b" if second else "a", {"a": 1 - p, "b": p})
        return _row(item, int(second), score=p, probabilities={"0": 1 - p, "1": p})
    return [row("s1", True, 0.01), row("s2", True, 0.02), row("f1", False, 0.7), row("f3", False, 0.4), row("f2", False, 0.1), row("s3", True, 0.9)]


@pytest.mark.parametrize("kind", ["noul", "choice", "score"])
def test_two_options_keep_their_turns_and_their_ties_by_item(kind: str) -> None:
    # f3's label is less believed than f2's; with turns that does not order them.
    assert [f.item_id for f in rank(_two(kind))] == TWO_TURNS
    assert rank(_two(kind)) == rank(_two(kind), balance=True)
    assert [f.item_id for f in rank(_two(kind), balance=False)] == TWO_BY_SCORE


def test_agreements_follow_by_how_little_the_label_is_believed() -> None:
    sure, unsure = _choice("a", "x", {"x": 0.9, "y": 0.1, "z": 0.0}), _choice("b", "x", {"x": 0.4, "y": 0.3, "z": 0.3})
    wrong = _choice("c", "y", {"x": 0.5, "y": 0.45, "z": 0.05})  # likelier than `b`'s label, and still a disagreement
    assert [(f.item_id, f.score) for f in rank([sure, unsure, wrong])] == [("c", pytest.approx(0.55)), ("b", 0.0), ("a", 0.0)]
    assert [f.item_id for f in rank([sure, unsure, wrong], balance=True)] == ["a", "c", "b"]


def test_the_belief_that_orders_agreements_is_the_calibrated_one() -> None:
    # Raw, `z` believes its label more (0.6 against 0.5); its own group's T = 4 leaves it at about 0.40, `a` keeps 0.5.
    z = _choice("z", "x", {"x": 0.6, "y": 0.2, "z": 0.2})
    a = _choice("a", "x", {"x": 0.5, "y": 0.25, "z": 0.25}, q="q-fedcba9876543210")
    fits = {(z["question_id"], "m"): 4.0, (a["question_id"], "m"): 1.0}
    for rows in ([a, z], [z, a]):  # neither the file's order nor the ids'
        assert [f.item_id for f in rank(rows)] == ["a", "z"]
        assert [f.item_id for f in rank(rows, fits)] == ["z", "a"]


def test_one_wide_question_ends_the_turns_of_a_pooled_file_and_an_unranked_one_does_not() -> None:
    wide = _choice("w", "c", {"a": 0.5, "b": 0.3, "c": 0.2}, q="q-fedcba9876543210")
    by_score = [f.item_id for f in rank([*_two("noul"), wide], balance=False)]
    assert [f.item_id for f in rank([*_two("noul"), wide])] == by_score
    assert [f.item_id for f in rank([wide, *_two("noul")])] == by_score  # wherever it stands in the file
    assert [f.item_id for f in rank([*_two("noul"), {**wide, "label": None}])] == [f.item_id for f in rank(_two("noul"))]
    # What the commands and the web ask, on records: the same answer.
    parsed = lambda *extra: [parse_record(r, n) for n, r in enumerate([*_two("noul"), *extra], 1)]
    assert (default_balance(parsed()), default_balance(parsed(wide)), default_balance(parsed({**wide, "label": None}))) == (True, False, True)


def test_without_turns_a_pooled_file_is_ranked_by_score_across_questions() -> None:
    wide = [_choice(f"wide{p}", "b", {"a": 0.5, "b": p, "c": 0.5 - p}, q="q-fedcba9876543210") for p in (0.2, 0.01)]
    assert [f.item_id for f in rank([_row("noul", False, p=0.95), *wide], balance=False)] == ["wide0.01", "noul", "wide0.2"]


def test_a_key_from_before_the_marker_still_scores_and_patches() -> None:
    records = [parse_record(r, n) for n, r in enumerate(_many(), 1)]
    sheet = build_sheet(records, {("d", i): "t" for i in TURNS}, 4, 2)
    old = {k: v for k, v in sheet.key.items() if k != "balance"}
    old["items"] = [{k: v for k, v in item.items() if k != "score_rule"} for item in old["items"]]
    done = sheet.form.replace("Answer: ", "Answer: z")
    assert score_sheet(done, old) == score_sheet(done, sheet.key)
    assert patch_labels(records, done, old).rows == patch_labels(records, done, sheet.key).rows


def test_a_langfuse_candidate_carries_the_marker_or_none(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps(_many()[0]) + "\n")
    new = rank(_many()[:1])[0].as_dict()
    old = {k: v for k, v in new.items() if k != "score_rule"}
    items = build_langfuse_events(read_records(path), annotation_candidates=[new, old])["annotation_queue_items"]
    assert new["score_rule"] == SCORE_RULE and [i["metadata"] for i in items] == [new, old]
