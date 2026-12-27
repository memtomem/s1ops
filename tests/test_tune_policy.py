"""`s1ops.tune_policy`: the policy `s1 policy tune` writes for a group, without the command (#325).

The wheel leaves the CLI out, so this function is how a pip install gets from records to a
`policy.json`. The command runs the same compiler, so the first tests hold the two equal over the demo's files;
the ones after them hold the function to values worked out by hand, which a change to both
would not move.
"""

from __future__ import annotations

import inspect
import json
import pickle
import re
from dataclasses import replace
from pathlib import Path

import pytest

import s1
import s1ops
from s1ops.cli import build_parser
from s1ops.cli import main as cli_main
from s1ops.contracts.records import parse_record, read_records, read_records_hashed, select
from s1ops.contracts.schemas import load_policies, save_policies
from s1ops.demo import generate_workspace
from s1ops.improve.policy import tuned_fit_sha256, tuned_rows
from s1ops.improve.tune import ERROR_BUDGET, NoCutoffError, tune_policy
from s1ops.runtime.gate import DecisionGate

QID = "q-0000000000000000"
FIT = "f" * 64


@pytest.fixture(scope="module")
def ws(tmp_path_factory) -> dict[str, str]:
    files = generate_workspace(tmp_path_factory.mktemp("ws"))
    mixed = Path(files["records"]).with_name("records_mixed.jsonl")
    mixed.write_text(
        Path(files["records"]).read_text(encoding="utf-8") + Path(files["records_categorical"]).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return {**files, "records_mixed": str(mixed)}


def _rows_of(path: Path) -> list[dict]:
    return [{k: v for k, v in row.items() if k != "created_at"} for row in json.loads(path.read_text(encoding="utf-8"))["policies"]]


def _sdk_rows(records_path: str, *, use_calib: bool = False, noul_only: dict | None = None, **options) -> list[dict]:
    """What a pip install does: read, select, tune each group, as `s1 policy tune` selects them."""
    records, sha = read_records_hashed(records_path, use_calib=use_calib)
    tuned = tuned_rows(records)
    out = []
    for group in select(records, allow_model_mismatch=True).groups:
        extra = dict(noul_only or {}) if group.primitive == "noul" else {}
        fit = tuned_fit_sha256(group, tuned[group.key]) if use_calib else None
        policy = tune_policy(group, calibrated=use_calib, fit_sha256=fit, source_sha256=sha, **options, **extra)
        out.append({k: v for k, v in policy.to_dict().items() if k != "created_at"})
    return out


CASES = [
    ("records", [], {}, {}),
    ("records_categorical", [], {}, {}),
    ("records_mixed", [], {}, {}),
    ("records", ["--error-budget", "0.2", "--cost-s1", "0.001", "--cost-sys2", "0.05"], dict(error_budget=0.2, cost_s1=0.001, cost_sys2=0.05), {}),
    ("records", ["--max-escalation", "0.1"], dict(max_escalation=0.1), {}),
    ("records", ["--max-escalation", "0"], dict(max_escalation=0.0), {}),
    ("records_mixed", ["--noul-routing", "threshold"], dict(noul_routing="threshold"), {}),
    ("records_mixed", ["--noul-routing", "threshold", "--use-cp-upper", "--cp-alpha", "0.2"], dict(noul_routing="threshold", use_cp_upper=True, cp_alpha=0.2), {}),
    ("records_mixed", ["--max-false-pass", "0.1"], {}, dict(max_false_pass=0.1)),
    ("records", ["--max-false-pass", "0.3", "--use-cp-upper"], dict(use_cp_upper=True), dict(max_false_pass=0.3)),
    ("records_holdout", ["--certify", "0.95", "--noul-routing", "threshold", "--error-budget", "0.2"], dict(certify=0.95, noul_routing="threshold", error_budget=0.2), {}),
    ("records_holdout", ["--certify", "0.95", "--noul-routing", "threshold", "--error-budget", "0.001"], dict(certify=0.95, noul_routing="threshold", error_budget=0.001), {}),
    ("records_categorical", ["--certify", "0.9", "--error-budget", "0.3"], dict(certify=0.9, error_budget=0.3), {}),
    ("records_categorical", ["--certify", "0.9", "--certify-method", "count", "--error-budget", "0.3"], dict(certify=0.9, certify_method="count", error_budget=0.3), {}),
]


@pytest.mark.parametrize("use_calib", [False, True])
@pytest.mark.parametrize("name, argv, options, noul_only", CASES)
def test_the_function_returns_the_rows_the_command_writes(ws, tmp_path: Path, capsys, name, argv, options, noul_only, use_calib) -> None:
    if use_calib and (name == "records_holdout" or "--certify" in argv):
        pytest.skip("the held-out file has no calib, and a certificate refuses the demo's in-sample one")
    out = tmp_path / "policy.json"
    assert cli_main(["policy", "tune", ws[name], "-o", str(out), *argv, *(["--use-calib"] if use_calib else [])]) == 0, capsys.readouterr().err
    written = _rows_of(out)
    assert written
    made = _sdk_rows(ws[name], use_calib=use_calib, noul_only=noul_only, **options)
    assert len(made) == len(written)
    for a, b in zip(made, written):
        assert a.keys() == b.keys()
        for key in a:
            assert a[key] == b[key], (a["question_id"], key)


def test_a_band_given_is_the_band_the_command_writes(ws, tmp_path: Path) -> None:
    records, sha = read_records_hashed(ws["records"])
    group = select(records, allow_model_mismatch=True).groups[0]
    out = tmp_path / "policy.json"
    assert cli_main(["policy", "tune", ws["records"], "-o", str(out), "--band", "0.2", "0.8", "--question", group.question_id, "--model", group.model_served]) == 0
    made = tune_policy(group, band=(0.2, 0.8), source_sha256=sha).to_dict()
    del made["created_at"]
    assert [made] == _rows_of(out)
    assert (made["mode"], made["band_lo"], made["band_hi"]) == ("escalation_band", 0.2, 0.8)


# --- values worked out by hand -------------------------------------------------------------------


def _group(*groups: tuple[int, float, bool], calib: dict[float, float] | None = None, use_calib: bool = False):
    """`(count, p, label)` noul rows as the one group they select; `calib` maps a raw p to its calibrated one."""
    flat = [(p, label) for count, p, label in groups for _ in range(count)]
    rows = []
    for n, (p, label) in enumerate(flat):
        row = {"schema": "s1-record/1", "dataset": "d", "item_id": f"i{n}", "question_id": QID, "primitive": "noul",
               "model_requested": "m", "model_served": "m", "p": p, "label": label}
        if calib is not None:
            row["calib"] = {"p": calib[p], "fit_sha256": FIT}
        rows.append(row)
    records = [parse_record(row, n + 1, use_calib=use_calib) for n, row in enumerate(rows)]
    (group,) = select(records).groups
    return group, records


# Confidence max(p, 1 - p): 0.95 right x4, 0.9 wrong x1, 0.8 right x3, 0.6 wrong x2.
TEN = ((4, 0.95, True), (1, 0.9, False), (3, 0.2, False), (2, 0.6, False))


def test_a_noul_threshold_is_the_lowest_within_the_budget() -> None:
    group, _ = _group(*TEN)
    policy = tune_policy(group, error_budget=0.2, noul_routing="threshold")
    # 1 wrong of 5 at 0.9 and 1 of 8 at 0.8 are within 0.2; 3 of 10 at 0.6 is not.
    assert (policy.mode, policy.threshold, policy.band_lo, policy.band_hi) == ("error_budget", 0.8, None, None)
    assert (policy.question_id, policy.model_served, policy.primitive, policy.split, policy.n) == (QID, "m", "noul", "eval", 10)
    assert (policy.calibrated, policy.fit_sha256, policy.source_sha256, policy.trainrun_id) == (False, None, "", None)
    m = policy.metrics_on_split
    assert (m["selection"], m["n"], m["accepted"], m["errors"], m["accepted_error"], m["coverage"]) == ("error_budget", 10, 8, 1, 0.125, 0.8)
    assert "certificate" not in m


def test_a_band_given_routes_as_given() -> None:
    group, _ = _group(*TEN)
    policy = tune_policy(group, band=(0.3, 0.7))
    assert (policy.mode, policy.band_lo, policy.band_hi) == ("escalation_band", 0.3, 0.7)
    m = policy.metrics_on_split
    # Allowed: 0.95 x4 right, 0.9 wrong. Blocked: 0.2 x3 right. Escalated: 0.6 x2.
    assert (m["accepted"], m["errors"]) == (8, 1)
    gate = DecisionGate([policy])
    assert [gate.evaluate_noul(question_id=QID, model_served="m", p_raw=p).action for p in (0.7, 0.69, 0.3, 0.29)] == ["ALLOW", "ESCALATE", "ESCALATE", "BLOCK"]


def test_a_false_pass_cap_is_one_cutoff() -> None:
    group, _ = _group(*TEN)
    policy = tune_policy(group, max_false_pass=0.25)
    # Of six label-false items, three pass at 0.6 and one at 0.9.
    assert (policy.mode, policy.band_lo, policy.band_hi, policy.threshold, policy.error_budget) == ("escalation_band", 0.9, 0.9, None, None)
    m = policy.metrics_on_split
    assert (m["selection"], m["n_false"], m["false_pass"], m["n_true"], m["true_pass"]) == ("max_false_pass", 6, 1, 4, 4)


def test_the_default_noul_policy_is_an_f1_band_and_a_categorical_one_a_threshold(ws) -> None:
    by_primitive = {}
    for name in ("records", "records_categorical"):
        for group in select(read_records(ws[name]), allow_model_mismatch=True).groups:
            by_primitive[group.primitive] = tune_policy(group)
    assert by_primitive["noul"].mode == "escalation_band"
    assert by_primitive["noul"].metrics_on_split["coverage"] >= 1 - 0.35
    for primitive in ("choice", "score"):
        policy = by_primitive[primitive]
        assert (policy.mode, policy.band_lo, policy.band_hi, policy.error_budget) == ("error_budget", None, None, 0.10)
        assert policy.threshold is None or policy.metrics_on_split["accepted_error"] <= 0.10


def test_a_calibrated_group_is_tuned_on_its_calibrated_probabilities() -> None:
    # Raw: 0.9 is wrong. Calibrated: the same items say 0.6, so the threshold moves down to 0.8.
    rows = ((4, 0.95, True), (2, 0.9, False), (4, 0.8, True))
    calib = {0.95: 0.95, 0.9: 0.6, 0.8: 0.8}
    raw, _ = _group(*rows, calib=calib)
    calibrated, records = _group(*rows, calib=calib, use_calib=True)
    assert tune_policy(raw, error_budget=0.0, noul_routing="threshold").threshold == 0.95
    fit = tuned_fit_sha256(calibrated, tuned_rows(records)[calibrated.key])
    assert fit == FIT
    policy = tune_policy(calibrated, error_budget=0.0, noul_routing="threshold", calibrated=True, fit_sha256=fit)
    assert (policy.threshold, policy.calibrated, policy.fit_sha256) == (0.8, True, FIT)
    assert policy.metrics_on_split["accepted"] == 8


def test_the_policy_made_is_written_read_and_routed(tmp_path: Path) -> None:
    group, _ = _group(*TEN)
    policy = tune_policy(group, error_budget=0.2, noul_routing="threshold", source_sha256="a" * 64)
    save_policies([policy], tmp_path / "policy.json")
    (read,) = load_policies(tmp_path / "policy.json")
    assert read == policy and read.policy_sha256 == policy.policy_sha256
    gate = DecisionGate.from_files(tmp_path / "policy.json")
    assert [gate.evaluate_noul(question_id=QID, model_served="m", p_raw=p).action for p in (0.95, 0.8, 0.79, 0.21, 0.2)] == ["ALLOW", "ALLOW", "ESCALATE", "ESCALATE", "BLOCK"]


# --- defaults and refusals -----------------------------------------------------------------------


def test_the_defaults_are_the_command_s() -> None:
    args = build_parser().parse_args(["policy", "tune", "records.jsonl", "-o", "policy.json"])
    defaults = {name: p.default for name, p in inspect.signature(tune_policy).parameters.items() if p.default is not inspect.Parameter.empty}
    for name in ("error_budget", "cp_alpha", "cost_s1", "cost_sys2", "use_cp_upper", "max_escalation", "max_false_pass", "certify", "band"):
        assert defaults[name] == getattr(args, name), name
    assert (defaults["cp_alpha"], defaults["cost_s1"], defaults["cost_sys2"]) == (0.05, 0.00004, 0.004)
    assert defaults["error_budget"] is None and ERROR_BUDGET == 0.10  # not given: 0.10, or none for a band given
    assert args.noul_routing is None and defaults["noul_routing"] == "band"


def test_the_f1_band_escalates_at_most_35_percent_unless_told() -> None:
    # Seven of twenty sit at 0.5, four of them true: escalating them is the best F1, and 35% of the group.
    group, _ = _group((7, 0.95, True), (6, 0.05, False), (4, 0.5, True), (3, 0.5, False))
    escalated = lambda policy: round(1 - policy.metrics_on_split["coverage"], 6)  # noqa: E731
    assert escalated(tune_policy(group)) == escalated(tune_policy(group, max_escalation=0.35)) == 0.35
    assert escalated(tune_policy(group, max_escalation=0.34)) == 0.0


def _choice_group(*groups: tuple[int, float, str]):
    """`(count, confidence in A, label)` choice rows over A and B as the one group they select."""
    flat = [(c, label) for count, c, label in groups for _ in range(count)]
    rows = [
        {"schema": "s1-record/1", "dataset": "d", "item_id": f"i{n}", "question_id": QID, "primitive": "choice", "model_requested": "m",
         "model_served": "m", "choice": "A" if c >= 0.5 else "B", "probabilities": {"A": c, "B": round(1 - c, 2)}, "confidence": max(c, round(1 - c, 2)), "label": label}
        for n, (c, label) in enumerate(flat)
    ]
    (group,) = select([parse_record(row, n + 1) for n, row in enumerate(rows)]).groups
    return group


def test_a_choice_threshold_is_the_lowest_within_the_budget_and_a_tie_is_escalated() -> None:
    # Top probability 0.9 right x6, 0.8 wrong x1, 0.7 right x2, 0.6 wrong x3; two ties at 0.5.
    group = _choice_group((6, 0.9, "A"), (1, 0.8, "B"), (2, 0.3, "B"), (3, 0.6, "B"), (2, 0.5, "A"))
    policy = tune_policy(group, error_budget=0.15)
    # 1 wrong of 7 at 0.8 and 1 of 9 at 0.7 are within 0.15; 4 of 12 at 0.6 is not.
    assert (policy.primitive, policy.mode, policy.threshold, policy.band_lo, policy.band_hi, policy.n) == ("choice", "error_budget", 0.7, None, None, 14)
    m = policy.metrics_on_split
    assert (m["accepted"], m["errors"]) == (9, 1)
    assert tune_policy(group, error_budget=0.0).threshold == 0.9
    # Options for a noul group are taken and ignored, as the command takes them for a mixed file.
    for ignored in (dict(noul_routing="threshold"), dict(max_escalation=0.2)):
        assert tune_policy(group, error_budget=0.15, **ignored).policy_sha256 == policy.policy_sha256


def test_a_whole_number_is_written_as_the_command_writes_it(tmp_path: Path) -> None:
    """`0` and `0.0` are two fingerprints, and argparse hands the command floats."""
    group, records = _group(*TEN)
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r.raw) + "\n" for r in records), encoding="utf-8")
    for argv, options in (
        (["--band", "0", "1", *["--question", QID, "--model", "m"]], dict(band=(0, 1))),
        (["--noul-routing", "threshold", "--error-budget", "0"], dict(noul_routing="threshold", error_budget=0)),
        (["--noul-routing", "threshold", "--error-budget", "1"], dict(noul_routing="threshold", error_budget=1)),
        (["--max-false-pass", "0"], dict(max_false_pass=0)),
        (["--max-escalation", "1", "--cost-s1", "0", "--cost-sys2", "1"], dict(max_escalation=1, cost_s1=0, cost_sys2=1)),
    ):
        out = tmp_path / "policy.json"
        assert cli_main(["policy", "tune", str(path), "-o", str(out), *argv]) == 0
        (written,) = load_policies(out)
        made = tune_policy(group, **options)
        assert made.policy_sha256 == written.policy_sha256, argv
        assert json.dumps(made.metrics_on_split, sort_keys=True) == json.dumps(written.metrics_on_split, sort_keys=True), argv
        assert json.dumps([made.threshold, made.error_budget, made.band_lo, made.band_hi]) == json.dumps([written.threshold, written.error_budget, written.band_lo, written.band_hi])


@pytest.mark.parametrize("primitive, probabilities, label", [("choice", {"A": 1}, "A"), ("score", {"0": 1}, 0)])
def test_a_missing_calibration_is_said_before_the_metrics_are_counted(tmp_path: Path, capsys, primitive, probabilities, label) -> None:
    """The fit is looked up after the threshold is found and before the policy is routed: a group
    that routing refuses (one class) and that lacks `calib` has always been told about the `calib`."""
    answer = "choice" if primitive == "choice" else "score"
    rows = [{"schema": "s1-record/1", "dataset": "d", "item_id": f"i{n}", "question_id": QID, "primitive": primitive, "model_requested": "m",
             "model_served": "m", answer: label, "probabilities": probabilities, "confidence": 1, "label": label} for n in range(3)]
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert cli_main(["policy", "tune", str(path), "-o", str(tmp_path / "p.json"), "--use-calib"]) == 1
    assert capsys.readouterr().err == (
        f"s1: {path}: {QID} (m): line 1 has no calibrated probabilities (the `calib` that `s1 apply` writes); apply the fit to every record first\n"
    )


SELECT = ["--question", QID, "--model", "m"]
REFUSED = [
    (["--error-budget", "1.5"], dict(error_budget=1.5), "error_budget must be a number in [0, 1], got 1.5", "--error-budget must be a number in [0, 1], got 1.5"),
    (["--error-budget", "nan"], dict(error_budget=float("nan")), "error_budget must be a number in [0, 1], got nan", "--error-budget must be a number in [0, 1], got nan"),
    (["--cost-s1", "-1"], dict(cost_s1=-1.0), "cost_s1 must be a finite non-negative number, got -1.0", "--cost-s1 must be a finite non-negative number, got -1.0"),
    (["--cost-sys2", "inf"], dict(cost_sys2=float("inf")), "cost_sys2 must be a finite non-negative number, got inf", "--cost-sys2 must be a finite non-negative number, got inf"),
    (["--max-escalation", "2"], dict(max_escalation=2.0), "max_escalation must be a number in [0, 1], got 2.0", "--max-escalation must be a number in [0, 1], got 2.0"),
    (["--use-cp-upper", "--cp-alpha", "1"], dict(use_cp_upper=True, cp_alpha=1.0), "cp_alpha must be in (0, 1), got 1.0", "--cp-alpha must be in (0, 1), got 1.0"),
    (["--max-false-pass", "1"], dict(max_false_pass=1.0), "max_false_pass must be a number in [0, 1), got 1.0", "--max-false-pass must be a number in [0, 1), got 1.0"),
    (["--max-false-pass", "0.1", "--max-escalation", "0.2"], dict(max_false_pass=0.1, max_escalation=0.2),
     "max_escalation sizes the F1 band, which max_false_pass replaces; pass one of them", "--max-escalation sizes the F1 band, which --max-false-pass replaces; pass one of them"),
    (["--max-false-pass", "0.1", "--noul-routing", "threshold"], dict(max_false_pass=0.1, noul_routing="threshold"),
     "noul_routing='threshold' and max_false_pass each replace the F1 band; pass one of them", "--noul-routing threshold and --max-false-pass each replace the F1 band; pass one of them"),
    (["--noul-routing", "threshold", "--max-escalation", "0.2"], dict(noul_routing="threshold", max_escalation=0.2),
     "max_escalation sizes the F1 band, which noul_routing='threshold' replaces; pass one of them", "--max-escalation sizes the F1 band, which --noul-routing threshold replaces; pass one of them"),
    (["--certify", "95", "--noul-routing", "threshold"], dict(certify=95.0, noul_routing="threshold"),
     "certify must be a confidence level in [0.5, 1), such as 0.95, got 95.0", "--certify must be a confidence level in [0.5, 1), such as 0.95, got 95.0"),
    (["--certify", "0.95"], dict(certify=0.95),
     "certify covers a threshold, and a noul group is routed by the F1 band; pass noul_routing='threshold'", "--certify covers a threshold, and a noul group is routed by the F1 band; add --noul-routing threshold"),
    (["--certify", "0.95", "--noul-routing", "threshold", "--error-budget", "0"], dict(certify=0.95, noul_routing="threshold", error_budget=0.0),
     "certify needs an error_budget in [1e-06, 1), got 0.0", "--certify needs an --error-budget in [1e-06, 1), got 0.0"),
    (["--certify", "0.95", "--noul-routing", "threshold", "--use-cp-upper"], dict(certify=0.95, noul_routing="threshold", use_cp_upper=True),
     "certify chooses the error_budget threshold itself and does not cover use_cp_upper; pass one of them", "--certify chooses the --error-budget threshold itself and does not cover --use-cp-upper; pass one of them"),
    (["--certify", "0.95", "--max-false-pass", "0.1"], dict(certify=0.95, max_false_pass=0.1),
     "certify chooses the error_budget threshold itself and does not cover max_false_pass; pass one of them", "--certify chooses the --error-budget threshold itself and does not cover --max-false-pass; pass one of them"),
    (["--certify", "0.95", "--band", "0.2", "0.8", *SELECT], dict(certify=0.95, band=(0.2, 0.8)),
     "certify chooses the error_budget threshold itself and does not cover band; pass one of them", "--certify chooses the --error-budget threshold itself and does not cover --band; pass one of them"),
    (["--band", "0.8", "0.2", *SELECT], dict(band=(0.8, 0.2)), "band needs 0 <= lo <= hi <= 1, got 0.8 0.2", "--band needs 0 <= LO <= HI <= 1, got 0.8 0.2"),
    (["--band", "0.2", "1.2", *SELECT], dict(band=(0.2, 1.2)), "band needs 0 <= lo <= hi <= 1, got 0.2 1.2", "--band needs 0 <= LO <= HI <= 1, got 0.2 1.2"),
    (["--band", "0.2", "0.8", "--max-escalation", "0.2", *SELECT], dict(band=(0.2, 0.8), max_escalation=0.2),
     "max_escalation sizes the F1 band, which band replaces; pass one of them", "--max-escalation sizes the F1 band, which --band replaces; pass one of them"),
    (["--band", "0.2", "0.8", "--max-false-pass", "0.1", *SELECT], dict(band=(0.2, 0.8), max_false_pass=0.1),
     "max_false_pass and band each replace the F1 band; pass one of them", "--max-false-pass and --band each replace the F1 band; pass one of them"),
    (["--band", "0.2", "0.8", "--noul-routing", "threshold", *SELECT], dict(band=(0.2, 0.8), noul_routing="threshold"),
     "noul_routing='threshold' and band each replace the F1 band; pass one of them", "--noul-routing threshold and --band each replace the F1 band; pass one of them"),
]


@pytest.mark.parametrize("argv, options, said, command_said", REFUSED)
def test_what_the_command_refuses_the_function_refuses(tmp_path: Path, capsys, argv, options, said, command_said) -> None:
    group, records = _group(*TEN)
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r.raw) + "\n" for r in records), encoding="utf-8")
    assert cli_main(["policy", "tune", str(path), "-o", str(tmp_path / "policy.json"), *argv]) == 1
    assert capsys.readouterr().err == f"s1: {command_said}\n"
    assert not (tmp_path / "policy.json").exists()
    with pytest.raises(ValueError) as refused:
        tune_policy(group, **options)
    assert str(refused.value) == said


@pytest.mark.parametrize(
    "options, said",
    [
        (dict(noul_routing="cutoff"), "noul_routing must be 'band' or 'threshold'"),
        (dict(fit_sha256=FIT), "pass calibrated=True with it"),
        (dict(band=0.5), "band must be a (lo, hi) pair"),
        (dict(band={0: 0.9, 1: 0.1}), "band must be a (lo, hi) pair"),
        (dict(band=(0.2, 0.5, 0.8)), "band must be a (lo, hi) pair"),
        (dict(error_budget=10**400), "error_budget must be a number in [0, 1]"),
        (dict(cost_s1=10**400), "cost_s1 must be a finite non-negative number"),
        (dict(use_cp_upper=True, cp_alpha=10**400), "cp_alpha must be in (0, 1)"),
        (dict(error_budget=True), "error_budget must be a number"),
        (dict(certify=0.95, noul_routing="threshold", calibrated=True), "certify needs the fit"),
        (dict(certify=0.95, noul_routing="threshold", certify_method="holm"), "certify_method must be 'shares' or 'count'"),
        (dict(certify_method="count"), "pass certify with it"),
        (dict(noul_routing="threshold", certify_method="shares"), "pass certify with it"),
        (dict(fit_sha256=64, calibrated=True), "fit_sha256 must be a string, got int"),
        (dict(use_cp_upper="false"), "use_cp_upper must be True or False, got 'false'"),
        (dict(calibrated="false"), "calibrated must be True or False, got 'false'"),
        (dict(calibrated=1), "calibrated must be True or False, got 1"),
        (dict(source_sha256=None), "source_sha256 must be a string, got NoneType"),
        (dict(trainrun_id="run-1"), "trainrun_id must be the id of a training-run record"),
        (dict(trainrun_id="run-1", max_false_pass=0.25), "trainrun_id must be the id of a training-run record"),
        (dict(trainrun_id="tr-" + "A" * 16), "trainrun_id must be the id of a training-run record"),
        (dict(source_sha256="a" + chr(0xD800)), "source_sha256 holds a lone surrogate (U+D800)"),
        (dict(calibrated=True, fit_sha256=chr(0xDFFF)), "fit_sha256 holds a lone surrogate (U+DFFF)"),
    ],
)
def test_an_argument_only_the_function_takes_is_checked(options, said) -> None:
    group, _ = _group(*TEN)
    with pytest.raises(ValueError, match=re.escape(said)):
        tune_policy(group, **options)


def test_a_group_that_is_none_or_empty_is_refused() -> None:
    group, _ = _group(*TEN)
    with pytest.raises(ValueError, match=re.escape("group must be a Group, as select(...) returns it, got NoneType")):
        tune_policy(None)
    empty = replace(group, P=group.P[:0], y=group.y[:0], items=(), splits=(), lines=())
    with pytest.raises(ValueError, match="group holds no records to tune on"):
        tune_policy(empty)


@pytest.mark.parametrize("options", [dict(band=(0.2, 0.8)), dict(max_false_pass=0.1)])
def test_a_noul_option_is_refused_for_a_categorical_group(ws, options) -> None:
    group = select(read_records(ws["records_categorical"]), allow_model_mismatch=True).groups[0]
    with pytest.raises(ValueError, match=f"applies to a noul group, and this one is {group.primitive}"):
        tune_policy(group, **options)


def test_no_cutoff_is_its_own_error_and_survives_pickling(tmp_path: Path, capsys) -> None:
    group, records = _group((5, 0.9, False), (5, 0.95, True))
    with pytest.raises(NoCutoffError) as refused:
        tune_policy(group, max_false_pass=0.01, use_cp_upper=True)
    e = refused.value
    assert str(e) == (
        "no cutoff keeps the Clopper-Pearson upper bound (alpha 0.05) at or under 0.01 with 5 label-false items; "
        "more label-false items, a larger max_false_pass or a larger cp_alpha may help"
    )
    again = pickle.loads(pickle.dumps(e))
    assert (type(again), str(again), again.n_false, again.max_false_pass, again.use_cp_upper, again.cp_alpha) == (NoCutoffError, str(e), 5, 0.01, True, 0.05)
    # The command says the same with its own option names, after the file and the group.
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r.raw) + "\n" for r in records), encoding="utf-8")
    assert cli_main(["policy", "tune", str(path), "-o", str(tmp_path / "p.json"), "--max-false-pass", "0.01", "--use-cp-upper"]) == 1
    assert capsys.readouterr().err == (
        f"s1: {path}: {QID} (m): no cutoff keeps the Clopper-Pearson upper bound (alpha 0.05) at or under 0.01 with 5 "
        "label-false items; more label-false items, a larger --max-false-pass or a larger --cp-alpha may help\n"
    )


def test_a_false_pass_refusal_comes_before_a_missing_calibration(tmp_path: Path, capsys) -> None:
    """The order the command has always had: the cutoff is looked for first, the fit read after."""
    rows = [{"schema": "s1-record/1", "dataset": "d", "item_id": f"i{n}", "question_id": QID, "primitive": "noul",
             "model_requested": "m", "model_served": "m", "p": 0.9, "label": True} for n in range(4)]
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert cli_main(["policy", "tune", str(path), "-o", str(tmp_path / "p.json"), "--max-false-pass", "0.1", "--use-calib"]) == 1
    assert capsys.readouterr().err == f"s1: {path}: {QID} (m): no label-false items: nothing bounds the false-pass rate\n"


def test_the_default_budget_is_recorded_for_every_policy_but_a_band_given() -> None:
    noul, _ = _group(*TEN)
    choice = _choice_group((6, 0.9, "A"), (1, 0.8, "B"))
    for group, options in ((noul, {}), (noul, dict(noul_routing="threshold")), (choice, {})):
        left_out, given = tune_policy(group, **options), tune_policy(group, error_budget=0.1, **options)
        assert left_out.error_budget == 0.1 and left_out.policy_sha256 == given.policy_sha256
        assert left_out.metrics_on_split == given.metrics_on_split
    band = tune_policy(noul, band=(0.3, 0.7))
    assert (band.error_budget, band.threshold, band.metrics_on_split["error_budget"]) == (None, None, None)
    judged = tune_policy(noul, band=(0.3, 0.7), error_budget=0.1)
    assert judged.error_budget == 0.1 and judged.threshold == tune_policy(noul).threshold is not None
    assert (judged.band_lo, judged.band_hi) == (band.band_lo, band.band_hi) == (0.3, 0.7)


def test_an_unused_alpha_is_neither_checked_nor_converted() -> None:
    group, _ = _group(*TEN)
    plain = tune_policy(group, noul_routing="threshold")
    assert tune_policy(group, noul_routing="threshold", cp_alpha=10**400).policy_sha256 == plain.policy_sha256
    assert tune_policy(group, band=[0.3, 0.7]).policy_sha256 == tune_policy(group, band=(0.3, 0.7)).policy_sha256


@pytest.mark.parametrize("options", [dict(noul_routing="threshold"), dict(max_false_pass=0.25), dict(band=(0.3, 0.7))])
def test_a_training_run_named_is_written_and_read_back(tmp_path: Path, options) -> None:
    group, _ = _group(*TEN)
    policy = tune_policy(group, trainrun_id="tr-0123456789abcdef", **options)
    save_policies([policy], tmp_path / "policy.json")
    assert load_policies(tmp_path / "policy.json")[0].trainrun_id == "tr-0123456789abcdef"


def test_the_function_and_the_hashing_reader_are_exported() -> None:
    for name in ("tune_policy", "read_records_hashed", "NoCutoffError"):
        assert name in s1ops.__all__
        assert getattr(s1ops, name) is getattr(s1, name)
    assert s1ops.tune_policy is tune_policy and s1ops.read_records_hashed is read_records_hashed
    assert issubclass(NoCutoffError, ValueError)
