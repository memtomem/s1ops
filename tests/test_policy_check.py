"""`s1 policy check`: a compiled policy on labeled records it was not tuned on and its fit was not
fitted on, counted by the one routing rule and bounded from above."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import replace
from itertools import cycle
from pathlib import Path

import pytest
from scipy.stats import binom

import s1ops
from s1ops.cli import main as cli_main
from s1ops.contracts.records import Record, RecordError, build_record, parse_record, read_records
from s1ops.contracts.schemas import PolicyEntry, load_policies, save_policies
from s1ops.demo import generate_workspace
from s1ops.improve.calibrate import FitApplyError, load_fits
from s1ops.improve.holdout import POLICY_CHECK_SCHEMA, HeldOutItemError, check_policies, read_tuned_on
from s1ops.improve.policy import clopper_pearson_upper
from s1ops.runtime.routing import ROUTING_RULE

NOUL, CHOICE = "q-30076be2728be682", "q-a70bd97f0b7f1055"
Q = "q-0000000000000000"
COUNTS = ("n", "accepted", "errors", "coverage", "accepted_error")
THRESHOLD = ("--error-budget", "0.1", "--noul-routing", "threshold")


@pytest.fixture(scope="module")
def ws(tmp_path_factory) -> dict[str, str]:
    return generate_workspace(tmp_path_factory.mktemp("ws"))


def _rows(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _key(policy: PolicyEntry) -> tuple[str, str, str]:
    return (policy.question_id, policy.model_served, policy.primitive)


def _nothing_tuned(policies: list[PolicyEntry]) -> dict:
    """The caller's word that no record overlaps, which is how a policy is run on its own split."""
    return {_key(p): frozenset() for p in policies}


def _tune(capsys, records: str | Path, out: Path, *args: str) -> list[PolicyEntry]:
    assert cli_main(["policy", "tune", str(records), "-o", str(out), *args]) == 0
    capsys.readouterr()
    return load_policies(out)


def _check(capsys, *argv: object) -> tuple[int, dict | None, str]:
    """Exit code, the printed report (on success) and stderr (one `s1:` line on a refusal)."""
    capsys.readouterr()
    rc = cli_main(["policy", "check", *map(str, argv)])
    out, err = capsys.readouterr()
    assert "Traceback" not in err
    if rc:
        assert out == "" and err.startswith("s1: ") and err.count("\n") == 1
        return rc, None, err
    assert err == ""
    return rc, json.loads(out), err


def _edited(policy: Path, out: Path, **changes: object) -> Path:
    """`policy` with its first row changed and its fingerprint dropped, which is how a hand edit loads."""
    doc = json.loads(policy.read_text(encoding="utf-8"))
    doc["policies"][0].update(changes)
    del doc["policies"][0]["policy_sha256"]
    out.write_text(json.dumps(doc), encoding="utf-8")
    return out


@pytest.fixture
def raw_policy(ws, tmp_path, capsys) -> Path:
    out = tmp_path / "policy_raw.json"
    _tune(capsys, ws["records"], out, *THRESHOLD)
    return out


@pytest.fixture
def cal_policy(ws, tmp_path, capsys) -> Path:
    out = tmp_path / "policy_cal.json"
    _tune(capsys, ws["records"], out, *THRESHOLD, "--use-calib")
    return out


# --- the counts are the ones `s1 policy tune` records -------------------------------------------


@pytest.mark.parametrize(
    "records, fits, args",
    [
        pytest.param("records", None, ("--error-budget", "0.1"), id="noul-band-raw"),
        pytest.param("records", "fits", ("--error-budget", "0.1", "--use-calib"), id="noul-band-calibrated"),
        pytest.param("records", None, ("--error-budget", "0.1", "--max-escalation", "0"), id="noul-empty-band-raw"),
        pytest.param("records", None, THRESHOLD, id="noul-threshold-raw"),
        pytest.param("records", "fits", (*THRESHOLD, "--use-calib"), id="noul-threshold-calibrated"),
        pytest.param("records_categorical", None, ("--error-budget", "0.1"), id="choice-and-score-raw"),
        pytest.param("records_categorical", "fits_categorical", ("--error-budget", "0.1", "--use-calib"), id="choice-and-score-calibrated"),
    ],
)
def test_on_its_own_tuning_split_a_policy_counts_what_tune_recorded(ws, tmp_path, capsys, records, fits, args) -> None:
    policies = _tune(capsys, ws[records], tmp_path / "policy.json", *args)
    assert policies
    report = check_policies(
        read_records(ws[records]),
        policies,
        _nothing_tuned(policies),
        fits=load_fits(ws[fits]) if fits else None,
    )
    for policy, row in zip(policies, report["policies"], strict=True):
        assert {k: row[k] for k in COUNTS} == {k: policy.metrics_on_split[k] for k in COUNTS}  # unrounded
        assert row["accepted"] > 0
        assert ("false_pass" in row) == (policy.primitive == "noul")


@pytest.mark.parametrize("primitive", ["choice", "score"])
def test_a_tie_at_the_top_is_escalated_though_it_reaches_the_threshold(tmp_path, capsys, primitive) -> None:
    names = ("a", "b", "c") if primitive == "choice" else ("0", "1", "2")

    def row(i: int, probabilities: list[float], label: int) -> dict:
        top = names[probabilities.index(max(probabilities))]
        answer = {"choice": top} if primitive == "choice" else {"score": int(top), "expected_score": sum(k * p for k, p in enumerate(probabilities))}
        return {
            "schema": "s1-record/1", "dataset": "d", "item_id": f"i{i}", "question_id": Q, "primitive": primitive,
            "model_requested": "m", "model_served": "m", "probabilities": dict(zip(names, probabilities)),
            "label": names[label] if primitive == "choice" else label, "confidence": max(probabilities), **answer,
        }

    # The second row ties at 0.45, over the threshold of 0.4 the other two give, and its first tied
    # class is its label: routed without the tie rule it would be a third accepted answer.
    records = _write(tmp_path / "r.jsonl", [row(0, [0.9, 0.05, 0.05], 0), row(1, [0.45, 0.45, 0.10], 0), row(2, [0.25, 0.40, 0.35], 1)])
    (policy,) = _tune(capsys, records, tmp_path / "policy.json", "--error-budget", "0.5")
    assert policy.threshold == pytest.approx(0.4) and policy.threshold < 0.45
    (got,) = check_policies(read_records(records), [policy], _nothing_tuned([policy]))["policies"]
    assert {k: got[k] for k in COUNTS} == {k: policy.metrics_on_split[k] for k in COUNTS}
    assert (got["n"], got["accepted"], got["errors"], got["coverage"]) == (3, 2, 0, 2 / 3)


@pytest.mark.parametrize("fits, extra", [(None, ()), ("fits", ("--use-calib",))], ids=["raw", "calibrated"])
def test_a_false_pass_policy_counts_what_tune_recorded(ws, tmp_path, capsys, fits, extra) -> None:
    (policy,) = _tune(capsys, ws["records"], tmp_path / "policy.json", "--max-false-pass", "0.05", *extra)
    tuned = policy.metrics_on_split
    assert "accepted" not in tuned  # it records its own counts, not the five above
    (row,) = check_policies(
        read_records(ws["records"]), [policy], _nothing_tuned([policy]), fits=load_fits(ws[fits]) if fits else None
    )["policies"]
    block = row["false_pass"]
    assert (block["n_false"], block["false_pass"], block["false_pass_rate"]) == (tuned["n_false"], tuned["false_pass"], tuned["false_pass_rate"])
    assert block["false_pass_upper"] == clopper_pearson_upper(block["false_pass"], block["n_false"], 0.05)
    # It never escalates, so it answers every record: wrong on a label-false one that passes and on
    # a label-true one it blocks.
    assert row["n"] == row["accepted"] == policy.n and row["coverage"] == 1.0
    assert row["errors"] == tuned["false_pass"] + (tuned["n_true"] - tuned["true_pass"])
    assert row["error_budget"] is None and row["meets_budget"] is None


# --- the report, against counts that share no code with the routing module ----------------------


def _counted(policy: PolicyEntry, rows: list[dict], source: str) -> dict:
    """A noul policy's counts read straight from rows, on `p` or on `calib.p`."""
    accepted = errors = n_false = false_pass = 0
    for row in rows:
        p = row["calib"]["p"] if source == "calib" else row["p"]
        if policy.mode == "escalation_band":
            escalated, answer = policy.band_lo <= p < policy.band_hi, p >= policy.band_hi
        else:
            escalated, answer = policy.threshold is None or max(p, 1 - p) < policy.threshold, p >= 0.5
        blocked = not escalated and not answer
        if not escalated:
            accepted += 1
            errors += answer != row["label"]
        if row["label"] is False:
            n_false += 1
            false_pass += not blocked
    return {"n": len(rows), "accepted": accepted, "errors": errors, "n_false": n_false, "false_pass": false_pass}


def _reported(row: dict) -> dict:
    return {"n": row["n"], "accepted": row["accepted"], "errors": row["errors"], "n_false": row["false_pass"]["n_false"], "false_pass": row["false_pass"]["false_pass"]}


@pytest.mark.parametrize("args", [THRESHOLD, ("--error-budget", "0.1")], ids=["threshold", "band"])
def test_the_report_counts_a_raw_policy_as_the_rows_read(ws, tmp_path, capsys, args) -> None:
    (policy,) = _tune(capsys, ws["records"], tmp_path / "policy.json", *args)
    rc, report, _ = _check(capsys, ws["records_holdout"], "--policy", tmp_path / "policy.json", "--tuned-on", ws["records"])
    assert rc == 0
    assert set(report) == {"schema", "alpha", "routing_rule", "records_sha256", "tuned_on_sha256", "policies", "no_policy"}
    assert (report["schema"], report["alpha"], report["routing_rule"]) == (POLICY_CHECK_SCHEMA, 0.05, ROUTING_RULE)
    assert POLICY_CHECK_SCHEMA == "s1-policy-check/1"
    assert report["records_sha256"] == _sha(ws["records_holdout"])
    assert report["tuned_on_sha256"] == _sha(ws["records"]) == policy.source_sha256
    assert report["no_policy"] == []
    (row,) = report["policies"]
    want = _counted(policy, _rows(ws["records_holdout"]), "raw")
    assert _reported(row) == want and want["n"] == 320 and want["accepted"] > 0
    assert row["coverage"] == want["accepted"] / 320 and row["accepted_error"] == want["errors"] / want["accepted"]
    assert row["accepted_error_upper"] == clopper_pearson_upper(want["errors"], want["accepted"], 0.05)
    assert row["meets_budget"] is (row["accepted_error_upper"] <= policy.error_budget)
    assert (row["policy_sha256"], row["mode"], row["error_budget"]) == (policy.policy_sha256, policy.mode, policy.error_budget)
    assert (row["calibrated"], row["fit_sha256"], row["fit_applied"]) == (False, None, None)


def test_a_calibrated_policy_is_counted_on_what_s1_apply_writes(ws, tmp_path, capsys, cal_policy) -> None:
    (policy,) = load_policies(cal_policy)
    applied = tmp_path / "applied.jsonl"
    assert cli_main(["apply", ws["records_holdout"], "--fit", ws["fits"], "-o", str(applied)]) == 0
    rc, report, _ = _check(capsys, ws["records_holdout"], "--policy", cal_policy, "--tuned-on", ws["records"], "--fit", ws["fits"])
    assert rc == 0
    (row,) = report["policies"]
    calibrated, raw = _counted(policy, _rows(applied), "calib"), _counted(policy, _rows(applied), "raw")
    assert _reported(row) == calibrated
    assert calibrated["accepted"] != raw["accepted"]  # so it was the calibrated distribution that was routed
    (fit,) = load_fits(ws["fits"])
    assert row["calibrated"] is True and row["fit_applied"] == row["fit_sha256"] == policy.fit_sha256 == fit.fit_sha256


# --- the bound ----------------------------------------------------------------------------------


def _noul(i: int, p: float, label: bool, **extra: object) -> Record:
    row = {"schema": "s1-record/1", "dataset": "d", "item_id": f"i{i}", "question_id": Q, "primitive": "noul",
           "model_requested": "m", "model_served": "m", "p": p, "label": label, **extra}
    return parse_record(row, i + 1)


def _policy(**kw: object) -> PolicyEntry:
    base = dict(question_id=Q, model_served="m", primitive="noul", mode="error_budget", split="eval", n=1, threshold=0.9, error_budget=0.1)
    return PolicyEntry(**{**base, **kw})


def _one(records: list[Record], policy: PolicyEntry, **kw: object) -> dict:
    (row,) = check_policies(records, [policy], _nothing_tuned([policy]), **kw)["policies"]
    return row


@pytest.mark.parametrize("accepted, meets", [(28, False), (29, True)])
def test_no_error_shows_a_ten_percent_budget_from_29_accepted_records(accepted, meets) -> None:
    row = _one([_noul(i, 0.99, True) for i in range(accepted)], _policy())
    assert (row["accepted"], row["errors"], row["accepted_error"]) == (accepted, 0, 0.0)
    assert row["accepted_error_upper"] == clopper_pearson_upper(0, accepted, 0.05) == pytest.approx(1 - 0.05 ** (1 / accepted))
    assert row["meets_budget"] is meets


def test_alpha_sets_the_confidence_of_each_bound() -> None:
    # 31 allowed, one of them label-false (the accepted error and the false pass), and 9 label-false blocked.
    records = [_noul(i, 0.99, i != 0) for i in range(31)] + [_noul(i, 0.01, False) for i in range(31, 40)]
    wide, narrow = _one(records, _policy(), alpha=0.01), _one(records, _policy(), alpha=0.2)
    for row, alpha in ((wide, 0.01), (narrow, 0.2)):
        assert (row["accepted"], row["errors"]) == (40, 1)
        assert row["accepted_error_upper"] == clopper_pearson_upper(1, 40, alpha)
        assert row["false_pass"] == {"n_false": 10, "false_pass": 1, "false_pass_rate": 0.1, "false_pass_upper": clopper_pearson_upper(1, 10, alpha)}
    assert wide["accepted_error_upper"] > narrow["accepted_error_upper"] > 1 / 40
    assert wide["false_pass"]["false_pass_upper"] > narrow["false_pass"]["false_pass_upper"] > 1 / 10


def _most_errors_within(accepted: int, budget: float, alpha: float) -> int:
    """The bound grows with the errors, so the counts that meet the budget are 0 .. this one."""
    most = -1
    while most < accepted and clopper_pearson_upper(most + 1, accepted, alpha) <= budget:
        most += 1
    return most


@pytest.mark.parametrize("accepted", [29, 60, 150, 400, 1000])
@pytest.mark.parametrize("risk", [0.1001, 0.11, 0.15, 0.3])
def test_a_policy_over_its_budget_is_shown_to_meet_it_in_at_most_alpha_of_samples(accepted, risk) -> None:
    most = _most_errors_within(accepted, 0.10, 0.05)
    assert 0 <= most < accepted
    assert binom.cdf(most, accepted, risk) <= 0.05  # exact: no sample is drawn


@pytest.mark.parametrize("accepted", [29, 60, 150])
def test_the_verdict_turns_at_the_error_count_the_bound_turns_at(accepted) -> None:
    most = _most_errors_within(accepted, 0.10, 0.05)

    def verdict(errors: int) -> bool:
        row = _one([_noul(i, 0.99, i >= errors) for i in range(accepted)], _policy())
        assert (row["accepted"], row["errors"]) == (accepted, errors)
        return row["meets_budget"]

    assert verdict(most) is True and verdict(most + 1) is False


def test_the_verdict_is_null_without_a_budget_or_an_accepted_record() -> None:
    records = [_noul(0, 0.99, True), _noul(1, 0.02, False)]
    nothing = _one(records, _policy(threshold=None))
    assert (nothing["n"], nothing["accepted"], nothing["errors"], nothing["coverage"]) == (2, 0, 0, 0.0)
    assert (nothing["accepted_error"], nothing["accepted_error_upper"], nothing["meets_budget"]) == (None, None, None)
    cap = _one(records, _policy(mode="escalation_band", threshold=None, error_budget=None, band_lo=0.5, band_hi=0.5))
    assert (cap["accepted"], cap["errors"], cap["accepted_error"]) == (2, 0, 0.0)
    assert cap["accepted_error_upper"] == clopper_pearson_upper(0, 2, 0.05) and cap["meets_budget"] is None


def test_a_policy_without_records_reports_counts_of_zero_and_no_rate() -> None:
    policy = _policy()
    assert check_policies([], [policy], _nothing_tuned([policy])) == {
        "alpha": 0.05,
        "routing_rule": ROUTING_RULE,
        "no_policy": [],
        "policies": [
            {
                "question_id": Q, "model_served": "m", "primitive": "noul", "policy_sha256": policy.policy_sha256,
                "mode": "error_budget", "calibrated": False, "fit_sha256": None, "fit_applied": None, "error_budget": 0.1,
                "n": 0, "accepted": 0, "errors": 0,
                "coverage": None, "accepted_error": None, "accepted_error_upper": None, "meets_budget": None,
                "false_pass": {"n_false": 0, "false_pass": 0, "false_pass_rate": None, "false_pass_upper": None},
            }
        ],
    }
    only_true = _one([_noul(0, 0.99, True)], policy)
    assert only_true["false_pass"] == {"n_false": 0, "false_pass": 0, "false_pass_rate": None, "false_pass_upper": None}


# --- what the SDK is given ----------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 1.5, float("nan"), float("inf"), 10**400, True, "0.05", None])
def test_the_sdk_refuses_an_alpha_outside_the_open_unit_interval(alpha) -> None:
    with pytest.raises(ValueError, match=r"alpha must be in \(0, 1\)"):
        check_policies([], [_policy()], _nothing_tuned([_policy()]), alpha=alpha)


def test_the_sdk_refuses_two_policies_for_one_group(tmp_path) -> None:
    twice = [_policy(), _policy(threshold=0.8)]
    with pytest.raises(ValueError, match="more than one policy"):
        check_policies([], twice, _nothing_tuned(twice))
    with pytest.raises(ValueError, match="more than one policy"):
        read_tuned_on(tmp_path / "never-opened.jsonl", twice)


def test_the_sdk_needs_the_tuned_items_of_every_policy() -> None:
    policy = _policy()
    with pytest.raises(ValueError, match="no tuned items given"):
        check_policies([_noul(0, 0.99, True)], [policy], {})
    assert check_policies([_noul(0, 0.99, True)], [policy], {_key(policy): []})["policies"][0]["n"] == 1


def test_tuned_items_may_be_the_pairs_json_holds() -> None:
    policy = _policy()
    with pytest.raises(HeldOutItemError, match=r"^line 2: item \('d', 'i1'\)") as refused:
        check_policies([_noul(0, 0.99, True), _noul(1, 0.99, True)], [policy], {_key(policy): [["d", "i1"]]})
    assert (refused.value.line, refused.value.path) == (2, None)


def test_the_sdk_needs_the_fit_of_a_calibrated_policy(ws) -> None:
    policy = _policy(calibrated=True, fit_sha256="0" * 16)
    for fits in (None, [], load_fits(ws["fits"])):  # the demo's fit is for another group
        with pytest.raises(ValueError, match="no fit for it was given"):
            check_policies([], [policy], _nothing_tuned([policy]), fits=fits)


def test_a_policy_recording_another_fit_is_refused_though_it_has_no_record(ws, cal_policy) -> None:
    (policy,), (fit,) = load_policies(cal_policy), load_fits(ws["fits"])
    other = replace(policy, fit_sha256="0" * 16)
    with pytest.raises(ValueError, match=f"was tuned through fit '{'0' * 16}', but the fit given is '{fit.fit_sha256}'"):
        check_policies([], [other], _nothing_tuned([other]), fits=[fit])  # no row would ever be routed


def test_the_policies_may_come_from_an_iterator(ws, raw_policy) -> None:
    (policy,) = load_policies(raw_policy)
    with pytest.raises(ValueError, match="names a tuning file with SHA-256 0000"):
        read_tuned_on(ws["records"], iter([replace(policy, source_sha256="0" * 64)]))
    tuned, _ = read_tuned_on(ws["records"], iter([policy]))
    held_out = read_records(ws["records_holdout"])
    assert check_policies(held_out, iter([policy]), tuned) == check_policies(held_out, [policy], tuned)
    with pytest.raises(HeldOutItemError):
        check_policies(read_records(ws["records"]), iter([policy]), tuned)


@pytest.mark.parametrize("calibrated", [False, True], ids=["raw", "calibrated"])
def test_a_deeply_nested_field_nothing_reads_is_no_failure(ws, tmp_path, capsys, raw_policy, cal_policy, calibrated) -> None:
    rows = _rows(ws["records_holdout"])
    nested: list = []
    for _ in range(650):
        nested = [nested]
    rows[0]["extra"] = nested
    args = ["--policy", cal_policy if calibrated else raw_policy, "--tuned-on", ws["records"]]
    if calibrated:
        args += ["--fit", ws["fits"]]
    rc, report, err = _check(capsys, _write(tmp_path / "deep.jsonl", rows), *args)
    assert rc == 0, err
    assert report["policies"] == _check(capsys, ws["records_holdout"], *args)[1]["policies"]


@pytest.mark.parametrize("calibrated", [False, True], ids=["raw", "calibrated"])
def test_records_read_without_their_answers_are_read_again(ws, raw_policy, cal_policy, calibrated) -> None:
    (policy,) = load_policies(cal_policy if calibrated else raw_policy)
    fits = load_fits(ws["fits"]) if calibrated else None
    tuned, _ = read_tuned_on(ws["records"], [policy])
    held_out, bare = (read_records(ws["records_holdout"], require_answer=a) for a in (True, False))
    assert {r.label for r in bare} == {None}  # the parse leaves the labels its rows hold out
    assert check_policies(bare, [policy], tuned, fits=fits) == check_policies(held_out, [policy], tuned, fits=fits)
    with pytest.raises(HeldOutItemError, match="line 1: "):
        check_policies(read_records(ws["records"], require_answer=False), [policy], tuned, fits=fits)
    if calibrated:
        with pytest.raises(FitApplyError):
            check_policies(read_records(ws["records_train"], require_answer=False), [policy], tuned, fits=fits)


def test_a_record_read_with_a_wider_tolerance_is_refused_though_no_policy_covers_it(ws, tmp_path) -> None:
    row = {**_noul(0, 0.9, True).raw, "primitive": "choice", "choice": "A", "confidence": 0.7,
           "probabilities": {"A": 0.7, "B": 0.35}, "label": "A"}
    del row["p"]
    path = _write(tmp_path / "wide.jsonl", [row])
    records = read_records(path, sum_tol=0.1)
    with pytest.raises(RecordError, match="wide.jsonl: line 1: .*sum"):
        check_policies(records, [_policy()], _nothing_tuned([_policy()]))


def test_the_package_exports_the_check() -> None:
    assert (s1ops.check_policies, s1ops.read_tuned_on, s1ops.HeldOutItemError) == (check_policies, read_tuned_on, HeldOutItemError)


# --- held out from the tuning sample ------------------------------------------------------------


def test_a_record_the_policy_was_tuned_on_is_refused_with_its_file_and_line(ws, tmp_path, capsys, raw_policy) -> None:
    mixed = _write(tmp_path / "mixed.jsonl", _rows(ws["records_holdout"])[:5] + _rows(ws["records"])[:1])
    rc, _, err = _check(capsys, mixed, "--policy", raw_policy, "--tuned-on", ws["records"])
    assert rc == 2
    assert err.startswith(f"s1: {mixed}: line 6: item ('fin-guard-eval', 'eval-0000')") and "was tuned on" in err


def test_the_tuning_records_under_another_name_are_refused(ws, tmp_path, capsys, raw_policy) -> None:
    copy = tmp_path / "copy.jsonl"
    copy.write_bytes(Path(ws["records"]).read_bytes())
    rc, _, err = _check(capsys, copy, "--policy", raw_policy, "--tuned-on", ws["records"])
    assert rc == 2 and err.startswith(f"s1: {copy}: line 1: ")


def test_the_same_file_as_both_is_refused_before_it_is_read(ws, tmp_path, capsys, raw_policy) -> None:
    link = tmp_path / "link.jsonl"
    link.symlink_to(ws["records"])
    # A trailing `/` or `/.` is dropped when the file is opened, so it names the same file.
    for records in (ws["records"], link, ws["records"] + "/", ws["records"] + "/."):
        rc, _, err = _check(capsys, records, "--policy", raw_policy, "--tuned-on", ws["records"])
        assert rc == 2 and f"{records} is the file given as --tuned-on" in err


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a FIFO")
@pytest.mark.parametrize("suffix", ["", "/", "/."])
def test_one_fifo_given_as_both_is_refused_without_waiting_for_a_writer(tmp_path, capsys, raw_policy, suffix) -> None:
    fifo = tmp_path / "records.fifo"
    os.mkfifo(fifo)
    result: list[int] = []
    worker = threading.Thread(
        target=lambda: result.append(cli_main(["policy", "check", str(fifo), "--policy", str(raw_policy), "--tuned-on", str(fifo) + suffix])),
        daemon=True,
    )
    worker.start()
    worker.join(timeout=20)
    assert not worker.is_alive(), "the command opened the FIFO, which no one writes to"
    assert result == [2]


def _serve(fifo: Path, data: bytes, done: threading.Event) -> None:
    fifo.write_bytes(data)
    while not done.is_set():  # an empty stream to any later open, as `<(cat f)` gives
        try:
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            done.wait(0.01)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a FIFO")
def test_each_records_file_is_read_once(ws, tmp_path, capsys, raw_policy) -> None:
    _, want, _ = _check(capsys, ws["records_holdout"], "--policy", raw_policy, "--tuned-on", ws["records"])
    done = threading.Event()
    fifos = {}
    for name in ("records_holdout", "records"):
        fifos[name] = tmp_path / f"{name}.fifo"
        os.mkfifo(fifos[name])
        threading.Thread(target=_serve, args=(fifos[name], Path(ws[name]).read_bytes(), done), daemon=True).start()
    try:
        rc, got, _ = _check(capsys, fifos["records_holdout"], "--policy", raw_policy, "--tuned-on", fifos["records"])
    finally:
        done.set()
    assert rc == 0 and got == want


def test_another_records_file_is_not_the_one_the_policy_names(ws, capsys, raw_policy) -> None:
    rc, _, err = _check(capsys, ws["records_holdout"], "--policy", raw_policy, "--tuned-on", ws["records_train"])
    assert rc == 1
    assert err.startswith(f"s1: {ws['records_train']}: ")
    assert _sha(ws["records"]) in err and _sha(ws["records_train"]) in err


def test_the_demo_policy_names_no_tuning_file(ws, capsys) -> None:
    (policy,) = load_policies(ws["policy"])
    assert policy.source_sha256 == "" and policy.calibrated
    rc, _, err = _check(capsys, ws["records_holdout"], "--policy", ws["policy"], "--tuned-on", ws["records"], "--fit", ws["fits"])
    assert rc == 1 and "names no tuning file" in err


def test_a_policy_for_a_group_its_tuning_file_lacks_is_refused(ws, tmp_path, capsys, raw_policy) -> None:
    moved = _edited(raw_policy, tmp_path / "moved.json", model_served="jev-9")
    rc, _, err = _check(capsys, ws["records_holdout"], "--policy", moved, "--tuned-on", ws["records"])
    assert rc == 1 and "no answered, labeled record of the group" in err and "jev-9" in err


def test_a_missing_tuning_file_is_named(ws, tmp_path, capsys, raw_policy) -> None:
    rc, _, err = _check(capsys, ws["records_holdout"], "--policy", raw_policy, "--tuned-on", tmp_path / "nope.jsonl")
    assert rc == 1 and "records file the policy was tuned on not found" in err and "nope.jsonl" in err


# --- held out from the fit's sample -------------------------------------------------------------


def test_a_calibrated_policy_needs_its_fits_file(ws, capsys, cal_policy) -> None:
    rc, _, err = _check(capsys, ws["records_holdout"], "--policy", cal_policy, "--tuned-on", ws["records"])
    assert rc == 1 and "pass --fit" in err and NOUL in err


def test_a_fits_file_is_refused_when_no_selected_policy_is_calibrated(ws, capsys, raw_policy) -> None:
    rc, _, err = _check(capsys, ws["records_holdout"], "--policy", raw_policy, "--tuned-on", ws["records"], "--fit", ws["fits"])
    assert rc == 1 and err.startswith("s1: --fit calibrates")


def test_a_fits_file_without_the_policys_group_is_refused(ws, capsys, cal_policy) -> None:
    rc, _, err = _check(capsys, ws["records_holdout"], "--policy", cal_policy, "--tuned-on", ws["records"], "--fit", ws["fits_categorical"])
    assert rc == 1 and "no fit for it was given" in err


def test_a_record_the_fit_was_fitted_on_is_refused_with_its_file_and_line(ws, tmp_path, capsys, cal_policy) -> None:
    mixed = _write(tmp_path / "mixed.jsonl", _rows(ws["records_holdout"])[:5] + _rows(ws["records_train"])[:1])
    rc, _, err = _check(capsys, mixed, "--policy", cal_policy, "--tuned-on", ws["records"], "--fit", ws["fits"])
    assert rc == 2
    assert err.startswith(f"s1: {mixed}: line 6: the fit given for this record's group was fitted on its item")
    assert "--allow-in-sample" not in err  # `s1 apply`'s override, which this command does not have
    # The same for a policy that records no fit: it is checked with the fit given, whose sample this is.
    unhashed = _edited(cal_policy, tmp_path / "unhashed.json", fit_sha256=None)
    rc, _, err = _check(capsys, mixed, "--policy", unhashed, "--tuned-on", ws["records"], "--fit", ws["fits"])
    assert rc == 2 and err.startswith(f"s1: {mixed}: line 6: the fit given")


def test_the_sdk_keeps_the_fits_own_refusal(ws, cal_policy) -> None:
    (policy,) = load_policies(cal_policy)
    records = read_records(ws["records_holdout"])[:5] + read_records(ws["records_train"])[:1]
    with pytest.raises(FitApplyError) as refused:
        check_policies(records, [policy], _nothing_tuned([policy]), fits=load_fits(ws["fits"]))
    assert refused.value.kind == "in_sample" and str(refused.value.path) == ws["records_train"]


def test_a_raw_policy_takes_a_record_its_models_fit_was_fitted_on(ws, tmp_path, capsys, raw_policy) -> None:
    mixed = _write(tmp_path / "mixed.jsonl", _rows(ws["records_holdout"])[:5] + _rows(ws["records_train"])[:1])
    rc, report, _ = _check(capsys, mixed, "--policy", raw_policy, "--tuned-on", ws["records"])
    assert rc == 0 and report["policies"][0]["n"] == 6


def test_a_fit_other_than_the_one_the_policy_records_is_refused(ws, tmp_path, capsys, cal_policy) -> None:
    other = tmp_path / "fits_platt.json"
    assert cli_main(["fit", ws["records_train"], "--method", "platt", "-o", str(other)]) == 0
    (policy,), (fit,) = load_policies(cal_policy), load_fits(other)
    assert fit.fit_sha256 != policy.fit_sha256
    rc, _, err = _check(capsys, ws["records_holdout"], "--policy", cal_policy, "--tuned-on", ws["records"], "--fit", other)
    assert rc == 1 and policy.fit_sha256 in err and fit.fit_sha256 in err


def test_an_empty_fit_fingerprint_matches_no_fit(ws, tmp_path, capsys, cal_policy) -> None:
    blank = _edited(cal_policy, tmp_path / "blank.json", fit_sha256="")
    rc, _, err = _check(capsys, ws["records_holdout"], "--policy", blank, "--tuned-on", ws["records"], "--fit", ws["fits"])
    assert rc == 1 and "was tuned through fit ''" in err


def test_a_policy_recording_no_fit_is_checked_with_the_fit_given(ws, tmp_path, capsys, cal_policy) -> None:
    _, want, _ = _check(capsys, ws["records_holdout"], "--policy", cal_policy, "--tuned-on", ws["records"], "--fit", ws["fits"])
    unhashed = _edited(cal_policy, tmp_path / "unhashed.json", fit_sha256=None)
    rc, got, _ = _check(capsys, ws["records_holdout"], "--policy", unhashed, "--tuned-on", ws["records"], "--fit", ws["fits"])
    assert rc == 0
    (row,), (hashed,) = got["policies"], want["policies"]
    (fit,) = load_fits(ws["fits"])
    assert row["fit_sha256"] is None and row["fit_applied"] == fit.fit_sha256
    assert {k: row[k] for k in COUNTS} == {k: hashed[k] for k in COUNTS}


def test_a_calib_the_records_carry_is_never_read(ws, tmp_path, capsys, raw_policy, cal_policy) -> None:
    stored = cycle([{"p": "bad", "in_fit_sample": True}, None, "text", {"p": 0.5, "fit_sha256": "", "in_fit_sample": 1}, {}])
    marked = _write(tmp_path / "marked.jsonl", [{**row, "calib": calib} for row, calib in zip(_rows(ws["records_holdout"]), stored)])
    for policy, fit in ((raw_policy, ()), (cal_policy, ("--fit", ws["fits"]))):
        _, want, _ = _check(capsys, ws["records_holdout"], "--policy", policy, "--tuned-on", ws["records"], *fit)
        rc, got, _ = _check(capsys, marked, "--policy", policy, "--tuned-on", ws["records"], *fit)
        assert rc == 0 and got["policies"] == want["policies"]


# --- what is checked, and what is only listed ---------------------------------------------------


def _manifest(capsys, records: str | Path, split: str, out: Path) -> Path:
    assert cli_main(["trainset", "export", str(records), "--split", split, "--checkpoint", "jev-1.13.0", "-o", str(out)]) == 0
    capsys.readouterr()
    return out


def test_an_item_the_model_trained_on_is_refused_in_a_checked_group(ws, tmp_path, capsys, raw_policy) -> None:
    manifest = _manifest(capsys, ws["records_holdout"], "test", tmp_path / "manifest.json")
    rc, _, err = _check(capsys, ws["records_holdout"], "--policy", raw_policy, "--tuned-on", ws["records"], "--training-manifest", manifest)
    assert rc == 2 and "jev-1.13.0" in err


def test_a_trained_item_in_a_group_that_is_not_scored_is_no_refusal(ws, tmp_path, capsys, raw_policy) -> None:
    manifest = _manifest(capsys, ws["records_categorical"], "eval", tmp_path / "manifest.json")
    mixed = _write(tmp_path / "mixed.jsonl", _rows(ws["records_holdout"]) + _rows(ws["records_categorical"]))
    base = (mixed, "--policy", raw_policy, "--tuned-on", ws["records"], "--training-manifest", manifest)
    rc, report, _ = _check(capsys, *base)  # the choice and score groups hold the trained items and have no policy
    assert rc == 0 and report["policies"][0]["n"] == 320
    assert sorted((g["primitive"], g["n"]) for g in report["no_policy"]) == [("choice", 150), ("score", 150)]
    rc, report, _ = _check(capsys, *base, "--question", NOUL)  # and here they are filtered out
    assert rc == 0 and report["no_policy"] == []


def test_a_file_of_a_calibrated_and_a_raw_policy_is_checked_group_by_group(ws, tmp_path, capsys) -> None:
    # One tuning file with two models' answers on the same items, and so two policies that both name it.
    tuning = _write(tmp_path / "tuning.jsonl", _rows(ws["records"]) + _rows(ws["records_kev"]))
    _tune(capsys, tuning, tmp_path / "jev.json", *THRESHOLD, "--use-calib", "--model", "jev-1.13.0")
    _tune(capsys, tuning, tmp_path / "kev.json", *THRESHOLD, "--model", "kev-1.0")
    doc = json.loads((tmp_path / "jev.json").read_text(encoding="utf-8"))
    doc["policies"] += json.loads((tmp_path / "kev.json").read_text(encoding="utf-8"))["policies"]
    both = tmp_path / "both.json"
    both.write_text(json.dumps(doc), encoding="utf-8")
    holdout = _rows(ws["records_holdout"])
    heldout = _write(tmp_path / "heldout.jsonl", holdout + [{**row, "model_requested": "kev-1.0", "model_served": "kev-1.0"} for row in holdout])
    base = (heldout, "--policy", both, "--tuned-on", tuning)

    rc, report, _ = _check(capsys, *base, "--fit", ws["fits"])
    assert rc == 0 and report["no_policy"] == []
    jev, kev = report["policies"]
    (fit,) = load_fits(ws["fits"])
    assert (jev["model_served"], jev["calibrated"], jev["n"], jev["fit_applied"]) == ("jev-1.13.0", True, 320, fit.fit_sha256)
    assert (kev["model_served"], kev["calibrated"], kev["n"], kev["fit_applied"]) == ("kev-1.0", False, 320, None)
    assert _reported(kev) == _counted(load_policies(tmp_path / "kev.json")[0], holdout, "raw")

    # With the calibrated policy filtered out, no fits file is needed and its group is not listed.
    rc, only, _ = _check(capsys, *base, "--model", "kev-1.0")
    assert rc == 0 and only["policies"] == [kev] and only["no_policy"] == []

    # The jev group answered items its model trained on: refused where it is scored, not where it is filtered out.
    manifest = _manifest(capsys, ws["records_holdout"], "test", tmp_path / "manifest.json")
    rc, _, err = _check(capsys, *base, "--fit", ws["fits"], "--training-manifest", manifest)
    assert rc == 2 and "jev-1.13.0" in err
    rc, report, _ = _check(capsys, *base, "--model", "kev-1.0", "--training-manifest", manifest)
    assert rc == 0 and report["policies"] == [kev]


def test_no_policy_lists_only_groups_the_filters_keep(ws, tmp_path, capsys) -> None:
    tuning = _write(tmp_path / "tuning.jsonl", _rows(ws["records"]) + _rows(ws["records_categorical"]))
    policy = tmp_path / "policy.json"
    assert len(_tune(capsys, tuning, policy, "--error-budget", "0.1")) == 3

    def fresh(rows: list[dict]) -> list[dict]:
        return [{**row, "dataset": "fresh"} for row in rows]

    heldout = _write(tmp_path / "heldout.jsonl", _rows(ws["records_holdout"]) + fresh(_rows(ws["records_categorical"])) + fresh(_rows(ws["records_kev"])))
    kev = {"question_id": NOUL, "model_served": "kev-1.0", "primitive": "noul", "n": 160}  # a model no policy is for
    base = (heldout, "--policy", policy, "--tuned-on", tuning)

    rc, report, _ = _check(capsys, *base)
    assert rc == 0 and [row["n"] for row in report["policies"]] == [320, 150, 150] and report["no_policy"] == [kev]
    rc, report, _ = _check(capsys, *base, "--question", NOUL)
    assert rc == 0 and [row["model_served"] for row in report["policies"]] == ["jev-1.13.0"] and report["no_policy"] == [kev]
    rc, report, _ = _check(capsys, *base, "--question", CHOICE)  # the noul groups have a policy or none: neither is listed
    assert rc == 0 and [row["primitive"] for row in report["policies"]] == ["choice"] and report["no_policy"] == []
    rc, _, err = _check(capsys, *base, "--model", "kev-1.0")
    assert rc == 1 and "no policy matching --model kev-1.0" in err


def test_records_of_no_selected_policy_are_nothing_to_check(ws, capsys, raw_policy) -> None:
    rc, _, err = _check(capsys, ws["records_kev"], "--policy", raw_policy, "--tuned-on", ws["records"])
    assert rc == 1 and "no labeled records" in err and ws["records_kev"] in err


@pytest.mark.parametrize("alpha", ["0", "1", "nan", "-0.5", "inf"])
def test_alpha_outside_the_open_unit_interval_is_refused(ws, capsys, raw_policy, alpha) -> None:
    rc, _, err = _check(capsys, ws["records_holdout"], "--policy", raw_policy, "--tuned-on", ws["records"], f"--alpha={alpha}")
    assert rc == 1 and "--alpha must be in (0, 1)" in err


# --- --require-budget --------------------------------------------------------------------------------


def _gate(capsys, *argv: object) -> tuple[int, dict, str]:
    """As `_check`, for a command that prints its report whatever its exit code."""
    capsys.readouterr()
    rc = cli_main(["policy", "check", *map(str, argv), "--require-budget"])
    out, err = capsys.readouterr()
    return rc, json.loads(out), err


def _held_out(path: Path, n: int, wrong: int, p: float = 0.99) -> Path:
    return _write(path, [
        build_record(item_id=f"new{i}", question_id="q-new", primitive="noul", model_requested="m", model_served="m",
                     dataset="new", answer={"p": p}, label=i >= wrong)
        for i in range(n)
    ])


@pytest.fixture
def made(tmp_path) -> Path:
    """A yes/no policy that accepts 0.9 and up within 10% error, tuned on `tuned.jsonl`."""
    tuned = _write(tmp_path / "tuned.jsonl", [
        build_record(item_id="t", question_id="q-new", primitive="noul", model_requested="m", model_served="m",
                     dataset="old", answer={"p": 0.99}, label=True)])
    policy = _policy(question_id="q-new", model_served="m", source_sha256=_sha(tuned))
    save_policies([policy], tmp_path / "made.json")
    return tmp_path


@pytest.mark.parametrize("n, wrong, p, code, why", [
    (29, 0, 0.99, 0, None),
    (28, 0, 0.99, 5, "0 of 28 accepted are wrong, upper bound 0.101466, budget 0.1"),
    (29, 1, 0.99, 5, "1 of 29 accepted are wrong"),
    (29, 0, 0.5, 5, "none of 29 records accepted"),
])
def test_require_budget_passes_only_what_was_shown(made, capsys, n, wrong, p, code, why) -> None:
    held = _held_out(made / "held.jsonl", n, wrong, p)
    argv = (held, "--policy", made / "made.json", "--tuned-on", made / "tuned.jsonl")
    plain = _check(capsys, *argv)
    assert plain[0] == 0 and plain[2] == ""
    rc, report, err = _gate(capsys, *argv)
    assert rc == code and report == plain[1]
    if why is None:
        assert err == ""
    else:
        assert err.startswith("s1: not shown to meet its error budget: q-new (m): ") and why in err and err.count("\n") == 1


def test_require_budget_fails_a_policy_without_a_budget_or_a_record_and_names_only_those(made, capsys) -> None:
    source = _sha(made / "tuned.jsonl")
    rows = [json.loads(line) for line in (made / "tuned.jsonl").read_text().splitlines()]
    tuned = _write(made / "tuned.jsonl", rows + [dict(rows[0], question_id=q) for q in ("q-none", "q-empty")])
    assert _sha(tuned) != source
    kw = {"model_served": "m", "source_sha256": _sha(tuned)}
    save_policies([_policy(question_id="q-new", **kw), _policy(question_id="q-none", error_budget=None, **kw),
                   _policy(question_id="q-empty", **kw)], made / "made.json")
    held = _held_out(made / "held.jsonl", 40, 0)
    rc, report, err = _gate(capsys, held, "--policy", made / "made.json", "--tuned-on", tuned)
    assert rc == 5 and [r["meets_budget"] for r in report["policies"]] == [True, None, None]
    assert "q-new" not in err and "q-none (m): the policy has no error budget; q-empty (m): no labeled record here" in err
