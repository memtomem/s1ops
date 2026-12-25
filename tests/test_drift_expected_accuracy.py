"""`s1 drift --calibrated` reports each side's expected accuracy: the mean calibrated probability of
its answered records' most probable answers. It reads no label and no policy, and a raw comparison has none.

The fixtures that pin a value have unequal confidences, sides whose means differ and raw probabilities that
differ from the calibrated ones, so the wrong side, distribution or denominator gives another number."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops.cli import main as cli_main
from s1ops.contracts.records import parse_record
from s1ops.contracts.schemas import PolicyEntry
from s1ops.monitor.drift import audit_drift
from s1ops.runtime.routing import route_record
from s1ops.web.app import create_app

KEYS = {"choice": ("A", "B", "C"), "score": ("0", "1", "2")}


def _base(primitive: str, item: int, served: str | None) -> dict:
    return {
        "schema": "s1-record/1", "item_id": f"i{item}", "question_id": "q", "primitive": primitive,
        "model_requested": served or "m", "model_served": served,
    }


def _noul(item: int, raw: float, calib: float, *, served: str = "m", label: bool | None = None, **calib_extra) -> dict:
    row = {**_base("noul", item, served), "p": raw, "calib": {"p": calib, **calib_extra}}
    if label is not None:
        row["label"] = label
    return row


def _categorical(primitive: str, item: int, raw: tuple, calib: tuple, *, label: str | int | None = None) -> dict:
    keys = KEYS[primitive]
    dist, top = dict(zip(keys, raw)), keys[raw.index(max(raw))]
    answer = {"choice": top} if primitive == "choice" else {"score": int(top)}
    row = {**_base(primitive, item, "m"), **answer, "confidence": max(raw), "probabilities": dist,
           "calib": {"probabilities": dict(zip(keys, calib))}}
    if label is not None:
        row["label"] = label
    return row


def _failed(item: int, primitive: str = "noul") -> dict:
    return _base(primitive, item, None)


def _question(ref: list[dict], cur: list[dict], **kw) -> dict:
    return audit_drift(ref, cur, **kw)["questions"][0]


def _expected(q: dict) -> tuple[float | None, float | None]:
    return q["expected_accuracy_ref"], q["expected_accuracy_cur"]


NOUL_REF = [_noul(0, 0.97, 0.9), _noul(1, 0.05, 0.2), _noul(2, 0.61, 0.5), _noul(3, 0.22, 0.35)]
NOUL_CUR = [_noul(0, 0.02, 0.1), _noul(1, 0.71, 0.6)]


def test_a_raw_comparison_has_none() -> None:
    assert _expected(_question(NOUL_REF, NOUL_CUR)) == (None, None)
    assert _expected(_question(NOUL_REF, NOUL_CUR, use_calib=False)) == (None, None)
    # The same records have one as soon as the comparison is calibrated: the mode decides, not the data.
    assert None not in _expected(_question(NOUL_REF, NOUL_CUR, use_calib=True))


def test_a_noul_answer_counts_the_probability_of_its_own_side() -> None:
    q = _question(NOUL_REF, NOUL_CUR, use_calib=True)
    # max(p, 1 - p) of the calibrated p: 0.9, 0.8, 0.5, 0.65 and 0.9, 0.6. At exactly 0.5 either answer counts 0.5.
    assert _expected(q) == (0.7125, 0.75)
    # The mean of p itself, which the quantiles report for noul, is another number on both sides,
    assert (q["quantiles_ref"]["mean"], q["quantiles_cur"]["mean"]) == (0.4875, 0.35)
    # and so is the same statistic of the raw probabilities.
    raw = [[max(r["p"], 1 - r["p"]) for r in side] for side in (NOUL_REF, NOUL_CUR)]
    assert _expected(q) != tuple(round(sum(c) / len(c), 6) for c in raw)


@pytest.mark.parametrize("primitive", ["choice", "score"])
def test_a_choice_or_score_answer_counts_its_top_probability(primitive: str) -> None:
    ref = [
        _categorical(primitive, 0, (0.9, 0.06, 0.04), (0.7, 0.2, 0.1)),
        _categorical(primitive, 1, (0.1, 0.8, 0.1), (0.25, 0.5, 0.25)),
        _categorical(primitive, 2, (0.5, 0.3, 0.2), (0.4, 0.4, 0.2)),  # a tied top counts the tied value
    ]
    cur = [_categorical(primitive, 0, (0.2, 0.2, 0.6), (0.05, 0.05, 0.9)), _categorical(primitive, 1, (0.7, 0.2, 0.1), (0.6, 0.3, 0.1))]
    q = _question(ref, cur, use_calib=True)
    assert _expected(q) == (round((0.7 + 0.5 + 0.4) / 3, 6), 0.75) == (0.533333, 0.75)
    # For these primitives the drift score is that top probability, so the quantiles' mean is the same number.
    assert _expected(q) == (q["quantiles_ref"]["mean"], q["quantiles_cur"]["mean"])
    assert _expected(q) != (round((0.9 + 0.8 + 0.5) / 3, 6), round((0.6 + 0.7) / 2, 6))


def test_a_distribution_that_sums_to_almost_one_counts_its_normalized_top() -> None:
    """A stored distribution may sum to 1 within the reader's tolerance; the record counts what the
    reader makes of it, 0.6 / 0.99, as every other drift statistic does."""
    ref = [_categorical("choice", 0, (0.9, 0.06, 0.04), (0.6, 0.3, 0.09))]
    cur = [_categorical("choice", 0, (0.2, 0.2, 0.6), (0.05, 0.05, 0.9))]
    q = _question(ref, cur, use_calib=True)
    assert _expected(q) == (0.606061, 0.9) == (q["quantiles_ref"]["mean"], q["quantiles_cur"]["mean"])


@pytest.mark.parametrize("primitive", ["choice", "score"])
def test_the_calibrated_top_counts_where_the_recorded_answer_is_another(primitive: str) -> None:
    """The recorded `choice` / `score` is the raw top, the first class here; the calibrated top is another."""
    ref = [_categorical(primitive, 0, (0.5, 0.3, 0.2), (0.2, 0.7, 0.1))]
    cur = [_categorical(primitive, 0, (0.6, 0.3, 0.1), (0.3, 0.1, 0.6))]
    assert _expected(_question(ref, cur, use_calib=True)) == (0.7, 0.6)


def test_the_mean_is_rounded_once() -> None:
    # 0.7000004 as a mean; each value rounded first would give 0.700001.
    ref = [_noul(0, 0.9, 0.6000006), _noul(1, 0.9, 0.7000006), _noul(2, 0.9, 0.8000001)]
    assert _expected(_question(ref, NOUL_CUR, use_calib=True)) == (0.7, 0.75)


def test_each_question_has_its_own() -> None:
    def other(rows: list[dict]) -> list[dict]:
        return [{**r, "question_id": "q2"} for r in rows]

    ref = [*NOUL_REF, *other([_noul(0, 0.9, 0.8)])]
    cur = [*NOUL_CUR, *other([_noul(0, 0.9, 0.7), _noul(1, 0.2, 0.4)])]
    by_question = {q["question_id"]: _expected(q) for q in audit_drift(ref, cur, use_calib=True)["questions"]}
    assert by_question == {"q": (0.7125, 0.75), "q2": (0.8, 0.65)}


def test_a_fall_changes_no_status_alert_or_note() -> None:
    """Reported, never alerted on: both sides sit in one PSI bin, and three records a side are too
    few for the Kolmogorov-Smirnov test, so nothing else speaks either."""
    ref, cur = [_noul(i, 0.99, 0.97) for i in range(3)], [_noul(i, 0.99, 0.93) for i in range(3)]
    q = _question(ref, cur, use_calib=True)
    assert _expected(q) == (0.97, 0.93)
    assert (q["status"], q["alerts"], q["notes"]) == ("OK", [], [])
    assert (q["psi"], q["ks_statistic"]) == (0.0, 1.0) and q["ks_p_value"] >= 0.05


def _labeled(rows: list[dict], labels: list) -> list[dict]:
    out = []
    for row, label in zip(rows, labels):
        row = {k: v for k, v in row.items() if k != "label"}
        out.append(row if label is None else {**row, "label": label})
    return out


def test_labels_change_nothing() -> None:
    """No label is read: unlabeled answers count, and a label that says the answer is wrong changes nothing."""
    right_ref, right_cur = [r["calib"]["p"] >= 0.5 for r in NOUL_REF], [r["calib"]["p"] >= 0.5 for r in NOUL_CUR]
    bare = _expected(_question(NOUL_REF, NOUL_CUR, use_calib=True))
    variants = {
        "every answer right": (right_ref, right_cur),
        "every answer wrong": ([not x for x in right_ref], [not x for x in right_cur]),
        "labels on some": ([True, None, False, None], [None, True]),
    }
    for name, (ref_labels, cur_labels) in variants.items():
        q = _question(_labeled(NOUL_REF, ref_labels), _labeled(NOUL_CUR, cur_labels), use_calib=True)
        assert _expected(q) == bare == (0.7125, 0.75), name


def test_labels_change_nothing_for_a_choice() -> None:
    ref = [_categorical("choice", 0, (0.9, 0.06, 0.04), (0.7, 0.2, 0.1)), _categorical("choice", 1, (0.1, 0.8, 0.1), (0.25, 0.5, 0.25))]
    cur = [_categorical("choice", 0, (0.2, 0.2, 0.6), (0.05, 0.05, 0.9))]
    bare = _expected(_question(ref, cur, use_calib=True))
    for ref_labels, cur_labels in ((["A", "B"], ["C"]), (["C", "A"], ["B"]), ([None, "C"], [None])):
        assert _expected(_question(_labeled(ref, ref_labels), _labeled(cur, cur_labels), use_calib=True)) == bare == (0.6, 0.9)


def test_a_record_of_the_fit_sample_counts() -> None:
    cur = [_noul(0, 0.02, 0.1), _noul(1, 0.71, 0.6, in_fit_sample=True)]
    assert _expected(_question(NOUL_REF, cur, use_calib=True)) == (0.7125, 0.75)
    ref = [*NOUL_REF[:3], _noul(3, 0.22, 0.35, in_fit_sample=True)]
    assert _expected(_question(ref, NOUL_CUR, use_calib=True)) == (0.7125, 0.75)


def test_a_policy_changes_nothing() -> None:
    """The field is of the most probable answer, not of what a policy decides: this band blocks an
    answer whose calibrated p is 0.6, a `false` of probability 0.4, and the record still counts 0.6."""
    pol = PolicyEntry(question_id="q", model_served="m", primitive="noul", mode="escalation_band", split="eval", n=1,
                      band_lo=0.7, band_hi=0.8, calibrated=True)
    row = _noul(0, 0.93, 0.6)
    routed = route_record(pol, parse_record(row, 1))
    assert (routed.action, routed.escalated, routed.predicted) == ("BLOCK", False, False)
    ref, cur = [row, _noul(1, 0.4, 0.75)], [row]
    with_policy, without = _question(ref, cur, policies=[pol], use_calib=True), _question(ref, cur, use_calib=True)
    assert _expected(with_policy) == _expected(without) == (0.675, 0.6)
    # The policy was read: only with it does the report have an escalation rate.
    assert with_policy["escalation_rate_cur"] == 0.0 and without["escalation_rate_cur"] is None


def test_a_side_without_an_answer_has_none() -> None:
    q = _question([_failed(0), _failed(1)], NOUL_CUR, use_calib=True)
    assert _expected(q) == (None, 0.75) and (q["n_ref"], q["n_ref_answered"]) == (2, 0)
    q = _question(NOUL_REF, [_failed(0)], use_calib=True)
    assert _expected(q) == (0.7125, None)


def test_a_failed_record_is_left_out_of_the_mean() -> None:
    q = _question([*NOUL_REF, _failed(4)], [_failed(2), *NOUL_CUR, _failed(3)], use_calib=True)
    assert _expected(q) == (0.7125, 0.75) and (q["n_ref"], q["n_cur"]) == (5, 4)


def test_a_question_pools_its_models_by_record() -> None:
    # Three records of one model at 0.9 and one of another at 0.5: 0.8 over the records, 0.7 over the models.
    cur = [_noul(0, 0.8, 0.9, served="a"), _noul(1, 0.8, 0.1, served="a"), _noul(2, 0.8, 0.9, served="a"), _noul(3, 0.3, 0.5, served="b")]
    ref = [_noul(0, 0.8, 0.7, served="a"), _noul(1, 0.3, 0.4, served="b"), _noul(2, 0.3, 0.2, served="b")]
    q = _question(ref, cur, use_calib=True)
    assert (q["ref_models"], q["cur_models"]) == (["a", "b"], ["a", "b"])
    assert _expected(q) == (0.7, 0.8)


def _files(tmp_path: Path) -> tuple[str, str]:
    out = []
    for name, rows in (("records.jsonl", NOUL_REF), ("records_canary.jsonl", NOUL_CUR)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        out.append(str(tmp_path / name))
    return out[0], out[1]


def test_the_command_reports_it_only_when_calibrated(tmp_path: Path, capsys) -> None:
    ref, cur = _files(tmp_path)
    for flags, expected in (([], (None, None)), (["--raw-only"], (None, None)), (["--calibrated"], (0.7125, 0.75))):
        assert cli_main(["drift", ref, cur, *flags]) == 0
        assert _expected(json.loads(capsys.readouterr().out)["questions"][0]) == expected, flags


def test_the_workbench_compares_raw_and_serves_none(tmp_path: Path) -> None:
    _files(tmp_path)
    client = TestClient(create_app(tmp_path))
    report = client.get("/api/drift").json()
    assert report["distribution"] == "raw" and _expected(report["questions"][0]) == (None, None)
    assert client.get("/api/drift/histograms").json()["report"] == report
