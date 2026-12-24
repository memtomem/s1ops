"""`s1 policy tune --band LO HI`: one noul group's escalation band given rather than swept, so a band
the web simulator shows (any band, not only the F1 one on the 0.10 grid) can be compiled."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from s1ops.cli import main as cli_main
from s1ops.contracts.records import read_records
from s1ops.contracts.schemas import load_policies
from s1ops.demo import generate_workspace
from s1ops.improve.calibrate import load_fits
from s1ops.runtime.gate import DecisionGate


@pytest.fixture(scope="module")
def ws(tmp_path_factory) -> dict[str, str]:
    return generate_workspace(tmp_path_factory.mktemp("ws"))


def _group(path: str, primitive: str) -> tuple[str, str]:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["primitive"] == primitive:
            return row["question_id"], row["model_served"]
    raise AssertionError(primitive)


def _tune(records: str, out: Path, *extra: str) -> int:
    return cli_main(["policy", "tune", records, "-o", str(out), *extra])


def _band(ws, out: Path, lo: str, hi: str, *extra: str) -> int:
    qid, model = _group(ws["records"], "noul")
    return _tune(ws["records"], out, "--question", qid, "--model", model, "--band", lo, hi, *extra)


def _without_created_at(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    for p in doc["policies"]:
        p.pop("created_at", None)
    doc.pop("created_at", None)
    return doc


def _error(capsys) -> str:
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("s1: ") and err.count("\n") == 1
    return err.rstrip("\n")


# ---- what it writes ----


def test_the_f1_band_given_writes_the_file_the_sweep_writes(ws, tmp_path, capsys) -> None:
    default, given = tmp_path / "default.json", tmp_path / "given.json"
    assert _tune(ws["records"], default) == 0
    swept = json.loads(default.read_text(encoding="utf-8"))["policies"]
    assert len(swept) == 1 and swept[0]["mode"] == "escalation_band"
    assert _band(ws, given, repr(swept[0]["band_lo"]), repr(swept[0]["band_hi"]), "--error-budget", "0.1") == 0
    assert _without_created_at(given) == _without_created_at(default)


@pytest.mark.parametrize("lo, hi", [("0.1", "0.9"), ("0.35", "0.55"), ("0", "1"), ("0.5", "0.5"), ("0", "0")])
def test_the_band_given_is_the_one_written_and_routed(ws, tmp_path, capsys, lo, hi) -> None:
    default, given = tmp_path / "default.json", tmp_path / "given.json"
    assert _tune(ws["records"], default) == 0
    capsys.readouterr()
    assert _band(ws, given, lo, hi) == 0
    printed = json.loads(capsys.readouterr().out)
    (policy,) = load_policies(given)
    assert (policy.mode, policy.band_lo, policy.band_hi) == ("escalation_band", float(lo), float(hi))
    assert printed["policies"] == [policy.to_dict()]
    # Every other field is what the F1 path writes; only the band, what it routes and the budget differ.
    before, after = _without_created_at(default)["policies"][0], _without_created_at(given)["policies"][0]
    differ = {k for k in before if before[k] != after.get(k)}
    assert differ <= {"band_lo", "band_hi", "metrics_on_split", "policy_sha256", "error_budget", "threshold"}
    assert before.keys() == after.keys()
    # The gate escalates exactly `lo <= p < hi`, and the counts in the file are what it does.
    gate = DecisionGate([policy])
    accepted = errors = 0
    for rec in read_records(ws["records"]):
        if rec.label is None:
            continue
        p = rec.raw["p"]
        d = gate.evaluate_noul(question_id=policy.question_id, model_served=policy.model_served, p_raw=p)
        assert d.escalated == (float(lo) <= p < float(hi))
        if not d.escalated:
            accepted += 1
            errors += d.predicted != rec.label
    m = policy.metrics_on_split
    assert (m["accepted"], m["errors"]) == (accepted, errors)


def test_a_band_is_judged_only_against_a_budget_that_was_given(ws, tmp_path, capsys) -> None:
    """The budget bounds no band, so the default one is nobody's choice (#341)."""
    held_out = str(Path(ws["records"]).with_name("records_holdout.jsonl"))
    rows = {}
    for name, extra in (("none", ()), ("default", ("--error-budget", "0.1")), ("wide", ("--error-budget", "0.9"))):
        out = tmp_path / f"{name}.json"
        assert _band(ws, out, "0.2", "0.8", *extra) == 0
        (policy,) = load_policies(out)
        assert policy.metrics_on_split["error_budget"] == policy.error_budget
        assert (policy.threshold is None) == (policy.error_budget is None)
        capsys.readouterr()
        assert cli_main(["policy", "check", held_out, "--policy", str(out), "--tuned-on", ws["records"]]) == 0
        (rows[name],) = json.loads(capsys.readouterr().out)["policies"]
    assert {k: (r["error_budget"], r["meets_budget"]) for k, r in rows.items()} == {
        "none": (None, None), "default": (0.1, False), "wide": (0.9, True)}
    # The counts and the bound are there either way.
    counts = [{k: r[k] for k in ("n", "accepted", "errors", "accepted_error", "accepted_error_upper")} for r in rows.values()]
    assert counts[0]["accepted"] > 0 and counts[0]["accepted_error_upper"] > 0.1 and counts[0] == counts[1] == counts[2]


def test_a_calibrated_band_names_its_fit(ws, tmp_path, capsys) -> None:
    out = tmp_path / "p.json"
    assert _band(ws, out, "0.2", "0.8", "--use-calib") == 0
    (policy,) = load_policies(out)
    (fit,) = [f for f in load_fits(ws["fits"]) if f.question_id == policy.question_id]
    assert policy.calibrated and policy.fit_sha256 == fit.fit_sha256
    assert (policy.band_lo, policy.band_hi) == (0.2, 0.8)


def test_a_mixed_file_writes_the_one_group_named(ws, tmp_path, capsys) -> None:
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text(Path(ws["records"]).read_text(encoding="utf-8") + Path(ws["records_categorical"]).read_text(encoding="utf-8"), encoding="utf-8")
    qid, model = _group(ws["records"], "noul")
    out = tmp_path / "p.json"
    assert _tune(str(mixed), out, "--question", qid, "--model", model, "--band", "0.3", "0.6") == 0
    assert [(p.question_id, p.primitive, p.band_lo, p.band_hi) for p in load_policies(out)] == [(qid, "noul", 0.3, 0.6)]


# ---- refusals: exit 1 (exit 2 is for an in-sample or trained item only), nothing written ----


@pytest.mark.parametrize(
    "lo, hi, extra, message",
    [
        ("0.9", "0.1", (), "s1: --band needs 0 <= LO <= HI <= 1, got 0.9 0.1"),
        ("-0.1", "0.5", (), "s1: --band needs 0 <= LO <= HI <= 1, got -0.1 0.5"),
        ("0.5", "1.5", (), "s1: --band needs 0 <= LO <= HI <= 1, got 0.5 1.5"),
        ("nan", "1", (), "s1: --band needs 0 <= LO <= HI <= 1, got nan 1.0"),
        ("0", "inf", (), "s1: --band needs 0 <= LO <= HI <= 1, got 0.0 inf"),
        ("0.2", "0.8", ("--max-escalation", "0.2"), "s1: --max-escalation sizes the F1 band, which --band replaces; pass one of them"),
        ("0.2", "0.8", ("--max-false-pass", "0.05"), "s1: --max-false-pass and --band each replace the F1 band; pass one of them"),
        ("0.2", "0.8", ("--noul-routing", "threshold"), "s1: --noul-routing threshold and --band each replace the F1 band; pass one of them"),
    ],
)
def test_a_bad_band_or_a_conflicting_option_is_refused(ws, tmp_path, capsys, lo, hi, extra, message) -> None:
    out = tmp_path / "p.json"
    assert _band(ws, out, lo, hi, *extra) == 1
    assert _error(capsys) == message
    assert not out.exists()


def test_noul_routing_band_is_the_default_and_allowed(ws, tmp_path, capsys) -> None:
    out = tmp_path / "p.json"
    assert _band(ws, out, "0.2", "0.8", "--noul-routing", "band") == 0


@pytest.mark.parametrize("named", [(), ("--question",), ("--model",)])
def test_the_group_must_be_named(ws, tmp_path, capsys, named) -> None:
    qid, model = _group(ws["records"], "noul")
    flags = {"--question": qid, "--model": model}
    out = tmp_path / "p.json"
    assert _tune(ws["records"], out, *[x for f in named for x in (f, flags[f])], "--band", "0.2", "0.8") == 1
    assert _error(capsys) == "s1: --band applies to one noul group; name it with --question and --model"
    assert not out.exists()


def test_a_group_the_file_lacks_is_refused(ws, tmp_path, capsys) -> None:
    qid, _ = _group(ws["records"], "noul")
    out = tmp_path / "p.json"
    assert _tune(ws["records"], out, "--question", qid, "--model", "nope", "--band", "0.2", "0.8") == 1
    assert _error(capsys).startswith(f"s1: no labeled groups matching --question {qid} --model nope in ")
    assert not out.exists()


@pytest.mark.parametrize("primitive", ["choice", "score"])
def test_a_choice_or_score_group_is_refused(ws, tmp_path, capsys, primitive) -> None:
    qid, model = _group(ws["records_categorical"], primitive)
    out = tmp_path / "p.json"
    assert _tune(ws["records_categorical"], out, "--question", qid, "--model", model, "--band", "0.2", "0.8") == 1
    assert _error(capsys) == f"s1: --band applies to a noul group, and {qid} ({model}) is {primitive}"
    assert not out.exists()


def test_one_number_is_a_usage_error(ws, tmp_path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        _tune(ws["records"], tmp_path / "p.json", "--band", "0.2")
    assert exc.value.code == 1
    assert _error(capsys) == "s1: argument --band: expected 2 arguments; see s1 policy tune -h"


def test_a_trained_item_is_still_exit_2(ws, tmp_path, capsys) -> None:
    qid, model = _group(ws["records"], "noul")
    rec = next(r for r in read_records(ws["records"]) if r.label is not None)
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({
        "schema": "s1-training-manifest/1", "checkpoint": model, "split": "train", "source_sha256": "0" * 64,
        "created_at": "2026-11-13T00:00:00+00:00", "inherited_items": [],
        "items": [{"dataset": rec.dataset, "item_id": rec.item_id, "question_id": qid, "label": rec.label}],
    }), encoding="utf-8")
    out = tmp_path / "p.json"
    assert _band(ws, out, "0.2", "0.8", "--training-manifest", str(manifest)) == 2
    assert not out.exists()


def test_promote_takes_no_band(capsys) -> None:
    """`s1 promote` tunes every group of the new model, and a band is one group's."""
    with pytest.raises(SystemExit) as exc:
        cli_main(["promote", "-h"])
    assert exc.value.code == 0
    assert "--band" not in capsys.readouterr().out
