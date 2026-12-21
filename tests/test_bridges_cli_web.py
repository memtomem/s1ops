"""Tests for Langfuse/OpenInference safe-v1 exporters, unified CLI, and FastAPI Web Workbench."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from s1ops.bridges.langfuse import build_langfuse_events
from s1ops.bridges.openinference import (
    MultipleCurrenciesError,
    build_openinference_spans,
    normalize_status,
)
from s1ops.cli import main as cli_main
from s1ops.contracts.records import Record, parse_record, read_records
from s1ops.demo import generate_workspace
from s1ops.web.app import create_app


def test_bridges_safe_v1_and_currency_guard(tmp_path: Path) -> None:
    ws = generate_workspace(tmp_path / "ws")
    records = read_records(ws["records"])

    lf = build_langfuse_events(
        records[:10],
        run_name="test-run",
        annotation_candidates=[{"dataset": "d", "item_id": "i1", "question_id": "q1"}],
    )
    assert lf["redaction"] == "safe-v1"
    serialized_lf = json.dumps(lf)
    assert "SECRET_TEXT" not in serialized_lf
    assert len(lf["observations"]) == 10
    assert len(lf["scores"]) >= 30

    spans = build_openinference_spans(records[:10], run_name="test-run")
    assert len(spans) == 10
    assert spans[0]["span_kind"] == "GUARDRAIL"
    assert spans[0]["status_code"] == "OK"
    assert normalize_status("completed") == "OK"
    assert normalize_status("failed") == "ERROR"

    with pytest.raises(MultipleCurrenciesError):
        build_openinference_spans(
            records[:2],
            record_currencies={"a": "USD", "b": "KRW"},
        )


def test_cli_end_to_end_and_refusal_exit_codes(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ws = generate_workspace(ws_dir)

    # 1. lint rules & probe-audit return 0; lint check with --strict on warnings returns 1
    assert cli_main(["lint", "rules"]) == 0
    assert cli_main(["lint", "probe-audit", ws["probe_records"]]) == 0
    assert cli_main(["lint", "check", ws["questions"]]) == 0
    assert cli_main(["lint", "check", "--strict", ws["questions"]]) == 1

    # 2. fit on train records
    fit_out = tmp_path / "custom_fits.json"
    assert cli_main(["fit", ws["records_train"], "-o", str(fit_out)]) == 0

    # 3. apply on in-sample train records must refuse with exit code 2
    in_sample_out = tmp_path / "in_sample_applied.jsonl"
    assert cli_main(["apply", ws["records_train"], "--fit", str(fit_out), "-o", str(in_sample_out)]) == 2

    # 4. apply on mismatched model (kev-1.0 vs jev-1.13.0 fit) must refuse with exit code 3
    mismatch_out = tmp_path / "mismatch_applied.jsonl"
    assert cli_main(["apply", ws["records_kev"], "--fit", str(fit_out), "-o", str(mismatch_out)]) == 3

    # 5. apply on held-out records succeeds with exit code 0
    heldout_out = tmp_path / "heldout_applied.jsonl"
    assert cli_main(["apply", ws["records"], "--fit", str(fit_out), "-o", str(heldout_out)]) == 0

    # 6. audit, policy tune, slice, labelaudit, compare, judge, export
    assert cli_main(["audit", ws["records"], "--fit", ws["fits"], "--boot", "30"]) == 0
    pol_out = tmp_path / "pol.json"
    assert cli_main(["policy", "tune", ws["records"], "-o", str(pol_out), "--use-calib"]) == 0
    assert cli_main(["slice", "answerable", ws["records"], "--features", ws["features"]]) == 0
    assert cli_main(["slice", "mine", ws["records"], "--features", ws["features"]]) == 0
    assert cli_main(["labelaudit", "rank", ws["records"], "--fit", ws["fits"], "--top", "5"]) == 0
    assert cli_main(["compare", ws["records"], ws["records_kev"]]) == 0
    assert cli_main(["judge", "audit", ws["judge_grades"]]) == 0

    lf_out = tmp_path / "lf.json"
    px_out = tmp_path / "px.jsonl"
    assert cli_main(["export", "langfuse", ws["records"], "-o", str(lf_out), "--policy", str(pol_out)]) == 0
    assert cli_main(["export", "phoenix", ws["records"], "-o", str(px_out), "--policy", str(pol_out)]) == 0


def test_web_workbench_endpoints(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    generate_workspace(ws_dir)
    app = create_app(workspace_dir=ws_dir)
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "s1ops" in r_root.text

    r_ov = client.get("/api/overview")
    assert r_ov.status_code == 200
    assert r_ov.json()["n_records"] == 160

    r_aud = client.get("/api/audit?n_boot=30")
    assert r_aud.status_code == 200
    assert len(r_aud.json()["groups"]) == 1

    r_pol = client.get("/api/simulate-policy?tau_low=0.25&tau_high=0.75")
    assert r_pol.status_code == 200
    assert "active_band" in r_pol.json()

    r_lint = client.get("/api/lint")
    assert r_lint.status_code == 200
    assert r_lint.json()["n_findings"] > 0

    r_sl = client.get("/api/slices")
    assert r_sl.status_code == 200
    (group,) = r_sl.json()["groups"]
    assert len(group["error_slices"]) >= 1

    r_la = client.get("/api/labelaudit")
    assert r_la.status_code == 200
    assert len(r_la.json()["top_flags"]) > 0

    r_cmp = client.get("/api/compare")
    assert r_cmp.status_code == 200
    assert r_cmp.json()["judge"]["overall"]["n"] == 90


QID = "q-aaaaaaaaaaaaaaaa"
SHA, OTHER_SHA = "0" * 64, "1" * 64
ABSENT = object()


def _id_record(dataset: str | None = "sales", item_id: str = "i1", *, sha: object = SHA, qid: str = QID, model: str = "m") -> Record:
    row = {"schema": "s1-record/1", "dataset": dataset, "item_id": item_id, "question_id": qid, "primitive": "noul",
           "model_requested": model, "model_served": model, "p": 0.5}  # fmt: skip
    if sha is not ABSENT:
        row["state_sha256"] = sha
    return parse_record(row, 1)


def _ids(*records: Record, run: str = "run") -> list[tuple[str, str, str, str]]:
    """Each record's ids in one export: Langfuse trace and observation, Phoenix trace and span."""
    observations = build_langfuse_events(list(records), run_name=run)["observations"]
    spans = build_openinference_spans(list(records), run_name=run)
    return [(o["traceId"], o["id"], s["context"]["trace_id"], s["context"]["span_id"]) for o, s in zip(observations, spans, strict=True)]


def _differ(a: Record, b: Record) -> list[bool]:
    x, y = _ids(a, b)
    return [i != j for i, j in zip(x, y)]


# Literals from 0.23.0: an item exported again under its run name keeps the ids it had.
@pytest.mark.parametrize(
    ("record", "run", "ids"),
    [
        (_id_record(), "run", ("db2a960654d4bac2c28cb1092475bc42", "25619c13e9360737", "db2a960654d4bac2c28cb1092475bc42", "037ff1c3370d17be")),
        (_id_record(model="llama3:8b"), "run", ("db2a960654d4bac2c28cb1092475bc42", "002e01e4351c788d", "db2a960654d4bac2c28cb1092475bc42", "924a5793d01d2a3c")),
        (_id_record(), "2026-12-22T10:00", ("6e97a76303a10a1e2352058d9465dee2", "7d573a36a07941ff", "6e97a76303a10a1e2352058d9465dee2", "704e0fdb9359ed87")),
        (_id_record(None), "run", ("52e2a5e9acc5e857b5e70f9e27a72b61", "d6825ff44ad48451", "52e2a5e9acc5e857b5e70f9e27a72b61", "3ae4c12f460351ae")),
        (_id_record(sha=ABSENT), "run", ("8fb37252b55aebcba525781ad40aed7d", "25619c13e9360737", "8fb37252b55aebcba525781ad40aed7d", "ff4eaeb9bd47558d")),
        (_id_record(sha=None), "run", ("d3e617135582a6d55ba54cb301c44941", "25619c13e9360737", "d3e617135582a6d55ba54cb301c44941", "f4a7863bd93f26b0")),
        (_id_record(item_id="None"), "run", ("4a94f2a2f76f8162bd6f372b2ee1a9c7", "277fa2469e198f75", "4a94f2a2f76f8162bd6f372b2ee1a9c7", "7e361251f9b96ac4")),
    ],
    ids=["plain", "model colon", "run colon", "null dataset", "no state hash", "null state hash", "item None"],
)
def test_an_unambiguous_exported_id_is_what_it_was(record: Record, run: str, ids: tuple[str, str, str, str]) -> None:
    assert _ids(record, run=run) == [ids]


@pytest.mark.parametrize(
    ("record", "old"),
    [
        (_id_record("sales:eu"), ("08dc4f13b60e04237dac3d0d1e6e4297", "e8824c2c2d25e716", "08dc4f13b60e04237dac3d0d1e6e4297", "d7e54615784b16e3")),
        (_id_record(item_id="i:1"), ("aecf390245b33629efcdd0009fd02d60", "04231536575e3b9a", "aecf390245b33629efcdd0009fd02d60", "efeb95f3252659ca")),
        (_id_record("None"), ("52e2a5e9acc5e857b5e70f9e27a72b61", "d6825ff44ad48451", "52e2a5e9acc5e857b5e70f9e27a72b61", "3ae4c12f460351ae")),
    ],
    ids=["dataset colon", "item colon", "dataset None"],
)
def test_each_ambiguous_field_alone_changes_every_id(record: Record, old: tuple[str, str, str, str]) -> None:
    assert [new != was for new, was in zip(_ids(record)[0], old)] == [True] * 4


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (_id_record("a:b", "c"), _id_record("a", "b:c")),
        (_id_record("a:b", "c"), _id_record("a", "b:c", sha=OTHER_SHA)),
        (_id_record(None), _id_record("None")),
        (_id_record(None, "x:y"), _id_record("None", "x:y")),
    ],
    ids=["colon", "colon, other state", "null dataset", "null dataset, item colon"],
)
def test_two_items_never_share_an_exported_id(a: Record, b: Record) -> None:
    assert _differ(a, b) == [True] * 4


def test_exported_ids_of_many_items_are_distinct() -> None:
    values = ["a", "b", ":", "a:b", "b:a", "a:", ":a", "None", "[", '"', ",", 'a","b', '["a"']
    records = [_id_record(d, i) for d, i in itertools.product([None, *values], values)]
    for column in zip(*_ids(*records)):
        assert len(set(column)) == len(records)


def test_what_an_exported_id_depends_on_is_the_same_in_both_forms() -> None:
    for item in ("plain", "x:y"):
        # The state is part of every id but the Langfuse observation's.
        assert _differ(_id_record(item_id=item), _id_record(item_id=item, sha=OTHER_SHA)) == [True, False, True, True]
        assert _differ(_id_record(item_id=item, sha=None), _id_record(item_id=item, sha=ABSENT)) == [True, False, True, True]
        # A trace is one item: another question or model is another observation on it.
        assert _differ(_id_record(item_id=item), _id_record(item_id=item, qid="q-bbbbbbbbbbbbbbbb")) == [False, True, False, True]
        assert _differ(_id_record(item_id=item), _id_record(item_id=item, model="m2")) == [False, True, False, True]
        record = _id_record(item_id=item)
        assert [x != y for x, y in zip(_ids(record, run="r1")[0], _ids(record, run="r2")[0])] == [True] * 4


def test_a_question_id_with_a_colon_does_not_run_into_the_model() -> None:
    a, b = _id_record(qid="q:x", model="m"), _id_record(qid="q", model="x:m")
    assert _differ(a, b) == [False, True, False, True]
    plain = _ids(_id_record())[0]
    assert [ids[::2] for ids in _ids(a, b)] == [plain[::2]] * 2
