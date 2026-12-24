"""The rows `build_record` returns go straight into what takes records (#344).

`select(rows)` failed with `'dict' object has no attribute 'model_served'`, and so did most of the
SDK. Each call here is held equal to the same call over the records read from the rows' file. The
file keeps each row's key order, as the rows do: one written with sorted keys orders a choice's
options by name, which decides a tie.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import s1ops as s1
from s1ops.bridges.langfuse import build_langfuse_events
from s1ops.bridges.openinference import build_openinference_spans
from s1ops.bridges.sharing import Quality
from s1ops.contracts.records import RecordError, as_records
from s1ops.improve.policy import CalibInputError, tuned_fit_sha256, tuned_rows

QUESTION = s1.NoulQuestion(instructions="Does the customer ask for a refund?")
QID = s1.question_id(QUESTION)
KEY = (QID, "m", "noul")


def _rows(tag: str, n: int = 40) -> list[dict]:
    rows = [
        s1.build_record(
            item_id=f"{tag}-{i}", dataset="d", question_id=QID, primitive="noul", model_requested="m", model_served="m",
            answer={"p": round(0.02 + 0.96 * i / (n - 1), 3)}, label=i % 5 != 0 if i >= n // 2 else i % 7 == 0, latency_ms=10 + i,
            state=f"text {tag} {i}", split="train",
        )
        for i in range(n)
    ]
    rows.append(s1.build_record(item_id=f"{tag}-failed", dataset="d", question_id=QID, primitive="noul", model_requested="m", model_served=None, error_code="timeout"))
    return rows


class _Once:
    """Rows that can be gone through once."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows: list[dict] | None = rows

    def __iter__(self):
        assert self.rows is not None, "read a second time"
        rows, self.rows = self.rows, None
        return iter(rows)


def _policy(rows) -> s1.PolicyEntry:
    return s1.tune_policy(s1.select(rows).groups[0], band=(0.3, 0.7))


def _groups(selection: s1.Selection) -> list:
    return [(g.key, g.classes, g.P.tolist(), g.y.tolist(), g.items, g.lines) for g in selection.groups] + [selection.as_dict()]


def _manifest(records) -> dict:
    fields = vars(s1.build_manifest(records, split="train", checkpoint="c", source_sha256="a" * 64))
    built = {**fields, "manifest": vars(fields["manifest"])} if "manifest" in fields else fields
    return json.loads(json.dumps(built, default=str), object_hook=lambda d: {k: v for k, v in d.items() if k != "created_at"})


# Fewer, less sure and slower than the rows under test, so drift's two sides are told apart.
TUNING = [{**row, "p": round(0.5 + (row["p"] - 0.5) / 4, 4), "latency_ms": 500} for row in _rows("tune", 20)[:-1]]
# One fit for every call: its time of fitting is written into what it is applied to.
FIT = s1.fit_group(s1.select(_rows("fit")).groups[0], method="temperature", split="cal")
CALLS = {
    "select": lambda records: _groups(s1.select(records)),
    "tuned_rows": lambda records: {k: [r.item for r in rows] for k, rows in tuned_rows(records).items()},
    "apply_fits": lambda records: s1.apply_fits(records, [FIT]).lines,
    "check_policies": lambda records: s1.check_policies(records, [_policy(TUNING)], {KEY: set()}),
    "audit_drift": lambda records: s1.audit_drift(TUNING, records, policies=[_policy(TUNING)]),
    "audit_drift, reference": lambda records: s1.audit_drift(records, TUNING),
    "sample_accepted": lambda records: s1.sample_accepted(records, _policy(TUNING), {("d", f"x-{i}"): f"text x {i}" for i in range(40)}, 3, seed=7).key,
    "build_manifest": _manifest,
    "Quality.summarize": Quality.summarize,
    "build_langfuse_events": lambda records: json.loads(json.dumps(build_langfuse_events(records, policies=[_policy(TUNING)]), sort_keys=True)),
    "build_openinference_spans": lambda records: json.loads(json.dumps(build_openinference_spans(records, policies=[_policy(TUNING)]), sort_keys=True)),
}


@pytest.mark.parametrize("name", sorted(CALLS))
def test_rows_give_what_their_file_gives(tmp_path: Path, name: str) -> None:
    rows = _rows("x")
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    before = json.dumps(rows)
    from_file = CALLS[name](s1.read_records(path))
    assert CALLS[name](rows) == from_file
    assert CALLS[name](_Once(rows)) == from_file
    assert json.dumps(rows) == before


@pytest.mark.parametrize("name", sorted(CALLS))
@pytest.mark.parametrize("bad, said", [({"p": 0.9}, "missing required keys"), (3, "expected a JSON object, got int")])
def test_what_is_no_record_is_said_with_its_position(name: str, bad: object, said: str) -> None:
    with pytest.raises(RecordError, match=said) as refused:
        CALLS[name]([*_rows("x")[:2], bad])
    assert refused.value.line == 3


def test_a_record_passes_through_and_the_two_can_be_mixed() -> None:
    record = s1.parse_record(_rows("x")[0], 9)
    passed, parsed = as_records([record, _rows("x")[1]])
    assert passed is record and (parsed.line, parsed.item_id) == (2, "x-1")


def test_a_row_is_selected_on_its_raw_probability() -> None:
    row = {**_rows("x")[-2], "calib": {"p": 0.5}}
    assert s1.select([row]).groups[0].P[0, 1] == row["p"] != 0.5


def test_a_choice_row_keeps_the_order_of_its_options() -> None:
    row = s1.build_record(item_id="a", question_id="q", primitive="choice", model_requested="m", model_served="m", label="A",
                          answer={"choice": "B", "probabilities": {"B": 0.5, "A": 0.5}, "confidence": 0.5})
    assert s1.select([row]).groups[0].classes == s1.select([s1.parse_record(row)]).groups[0].classes == ("B", "A")


def test_the_fit_of_calibrated_rows_is_read_from_rows() -> None:
    rows = [{**row, "calib": {"p": row["p"], "fit_sha256": "f" * 64}} for row in _rows("x")[:-1]]
    group = s1.select(rows).groups[0]
    assert tuned_fit_sha256(group, _Once(rows)) == "f" * 64
    with pytest.raises(CalibInputError, match="line 2 has no calibrated probabilities"):
        tuned_fit_sha256(group, [rows[0], _rows("x")[1]])
    with pytest.raises(CalibInputError, match="different fits"):
        tuned_fit_sha256(group, [rows[0], {**rows[1], "calib": {**rows[1]["calib"], "fit_sha256": "e" * 64}}])


def test_drift_keeps_its_sides_apart() -> None:
    (q,) = s1.audit_drift(TUNING, _rows("x"))["questions"]
    assert (q["n_ref"], q["n_cur"], q["latency_ref"]["p50_ms"], q["status"]) == (20, 41, 500, "CRITICAL")


@pytest.mark.parametrize("build", [build_langfuse_events, build_openinference_spans])
def test_an_exporter_reads_no_further_than_a_refusal(build) -> None:
    def rows():
        yield _rows("x")[0]
        raise AssertionError("read past the record that is refused")

    policy = s1.tune_policy(s1.select(TUNING).groups[0], band=(0.3, 0.7), calibrated=True)
    with pytest.raises(s1.RoutingInputError):  # the record has no calib
        build(rows(), policies=[policy])


def test_a_missing_calibration_is_refused_where_it_is_met() -> None:
    def rows():
        yield _rows("x")[0]
        raise AssertionError("read past the row that is refused")

    with pytest.raises(CalibInputError, match="line 1 has no calibrated probabilities"):
        tuned_fit_sha256(s1.select(TUNING).groups[0], rows())
