"""`certify_threshold` and `s1 policy tune --certify`: a threshold whose true accepted error is within
the budget at a stated confidence, although it is chosen on the records it is judged on."""

from __future__ import annotations

import json
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

from s1ops import certify_threshold, select_threshold
from s1ops.cli import main as cli_main
from s1ops.contracts.schemas import load_policies
from s1ops.runtime.gate import DecisionGate

QID = "q-0000000000000000"


def _sample(*groups: tuple[int, int, float]) -> tuple[list[float], list[bool]]:
    """`(right, wrong, confidence)` groups."""
    conf = [c for right, wrong, c in groups for _ in range(right + wrong)]
    return conf, [ok for right, wrong, _ in groups for ok in [True] * right + [False] * wrong]


def _exact_reference(conf, correct, budget: Fraction, alpha: Fraction, n_classes: int):
    """The documented procedure in exact arithmetic, one threshold at a time."""
    grid = [Fraction(i, 100) for i in range(100, 100 // n_classes - 1, -1)]
    chosen, run = None, 0
    for t in grid:
        kept = [ok for c, ok in zip(conf, correct) if c >= float(t)]
        n, wrong = len(kept), len(kept) - sum(kept)
        p = sum(comb(n, k) * budget**k * (1 - budget) ** (n - k) for k in range(wrong + 1))
        if p <= alpha / len(grid) * (run + 1):
            chosen, run = float(t), run + 1
        else:
            run = 0
    return chosen


@pytest.mark.parametrize("n_classes", [2, 3, 7])
def test_matches_the_procedure_in_exact_arithmetic(n_classes: int) -> None:
    rng = np.random.default_rng(n_classes)
    found = 0
    for _ in range(25):
        n = int(rng.integers(40, 260))
        conf = rng.integers(100 // n_classes + 1, 101, n) / 100
        correct = rng.random(n) < 0.86 + 0.14 * conf
        got = certify_threshold(conf, correct, 0.125, confidence_level=0.875, n_classes=n_classes)
        assert got.threshold == _exact_reference(conf, correct, Fraction(1, 8), Fraction(1, 8), n_classes)
        if got.threshold is not None:
            found += 1
            kept = conf >= got.threshold
            assert (got.accepted, got.errors) == (kept.sum(), (~correct[kept]).sum())
    assert 0 < found < 25  # both outcomes were compared


@pytest.mark.parametrize("budget", [1e-4, 0.01, 0.05, 0.1, 0.3])
@pytest.mark.parametrize("n_classes", [2, 4])
def test_min_accepted_is_the_fewest_right_answers_that_certify(budget: float, n_classes: int) -> None:
    need = certify_threshold([], [], budget, n_classes=n_classes).min_accepted
    # All at confidence 1.0: every candidate accepts them, and the first test has one share.
    assert certify_threshold([1.0] * need, [True] * need, budget, n_classes=n_classes).threshold is not None
    assert certify_threshold([0.995] * (need - 1), [True] * (need - 1), budget, n_classes=n_classes).threshold is None


def test_the_true_error_is_over_budget_no_more_often_than_stated() -> None:
    """The simulation docs/REFERENCE.md reports: a model wrong 10.5 % of the time whatever its
    confidence, so at a 0.10 budget every threshold is a wrong one."""
    rng = np.random.default_rng(20261222)
    runs, chose = 400, {"point": 0, "cp": 0, "certified": 0}
    for _ in range(runs):
        conf = rng.integers(50, 101, 500) / 100
        correct = rng.random(500) >= 0.105
        chose["point"] += select_threshold(conf, correct, 0.10) is not None
        chose["cp"] += select_threshold(conf, correct, 0.10, use_cp_upper=True) is not None
        chose["certified"] += certify_threshold(conf, correct, 0.10).threshold is not None
    assert chose["certified"] <= runs * 0.05 < chose["cp"] < chose["point"]
    assert chose["point"] >= runs * 0.5


@pytest.mark.parametrize("budget", [0.02, 0.1, 0.4])
def test_the_error_on_the_records_themselves_is_within_the_budget_at_every_level(budget: float) -> None:
    rng = np.random.default_rng(7)
    for level in (0.5, 0.6, 0.95):
        for _ in range(60):
            conf = rng.integers(50, 101, 200) / 100
            got = certify_threshold(conf, rng.random(200) >= budget * rng.uniform(0.2, 1.4), budget, confidence_level=level)
            assert got.threshold is None or got.errors / got.accepted <= budget


def test_min_accepted_at_an_exact_boundary() -> None:
    # share is exactly 2**-29, which the logarithms put just past 29.
    got = certify_threshold([1.0] * 29, [True] * 29, 0.5, confidence_level=1 - 51 * 2**-29)
    assert (got.threshold, got.min_accepted) == (0.5, 29)


def test_records_that_are_wrong_together_break_the_guarantee() -> None:
    """The simulation docs/REFERENCE.md reports: 50 queries with 20 records each, the same 10.5 %
    error overall, but a query's records share its error rate."""
    rng = np.random.default_rng(20261223)
    runs, together, alone = 400, 0, 0
    for _ in range(runs):
        conf = rng.integers(50, 101, 1000) / 100
        rate = np.repeat(rng.beta(0.105, 0.895, 50), 20)
        together += certify_threshold(conf, rng.random(1000) >= rate, 0.10).threshold is not None
        alone += certify_threshold(conf, rng.random(1000) >= 0.105, 0.10).threshold is not None
    assert alone <= runs * 0.05 < runs * 0.10 < together


@pytest.mark.parametrize(("level", "n_classes"), [(0.95, 2), (0.5, 2), (0.999, 2), (0.95, 20)])
@pytest.mark.parametrize("budget", [0.02, 0.05, 0.1])
def test_nearest_plans_a_little_more_than_a_four_in_five_chance_takes(budget: float, level: float, n_classes: int) -> None:
    compared = 0
    for right, wrong in ((60, 0), (100, 2), (97, 3), (190, 10), (400, 30)):
        got = certify_threshold(*_sample((right, wrong, 0.9)), budget, confidence_level=level, n_classes=n_classes)
        rate = (wrong + 1) / (right + wrong + 2)
        if got.nearest is None:
            assert got.threshold is not None or rate >= budget
            continue
        near = got.nearest
        assert (near.threshold, near.accepted, near.errors) == (0.9, right + wrong, wrong)
        assert near.accepted_needed >= got.min_accepted
        share = (1 - level) / got.thresholds_tested  # what one threshold's own test has
        n = np.arange(1, near.accepted_needed + 1)
        allowed = binom.ppf(share, n, budget)
        allowed -= binom.cdf(allowed, n, budget) > share
        reached = np.flatnonzero(binom.cdf(allowed, n, rate) >= 0.8)
        assert len(reached) and near.accepted_needed <= 1.6 * n[reached[0]] + 1
        compared += 1
    assert compared


def test_nearest_never_plans_fewer_than_any_certificate_takes() -> None:
    got = certify_threshold([0.9], [True], 0.995)
    assert got.nearest is not None and got.nearest.accepted_needed == got.min_accepted == 2


@pytest.mark.parametrize(("wrong", "threshold"), [(987, 0.8), (988, 0.9)])
def test_nearest_passes_over_a_threshold_that_needs_over_a_million_answers(wrong: int, threshold: float) -> None:
    # 0.8 accepts a thousand times what 0.9 does and needs 935,788 answers, then 1,110,566.
    got = certify_threshold(*_sample((10, 0, 0.9), (9990 - wrong, wrong, 0.8)), 0.10)
    assert got.nearest is not None and got.nearest.threshold == threshold


def test_nearest_is_the_threshold_that_takes_the_fewest_records() -> None:
    # The lower error of 0.9 is worth its smaller share only when 0.8 is close to the budget.
    for groups, want in (
        (((20, 0, 0.9), (76, 4, 0.8)), (0.8, 100, 4)),
        (((20, 0, 0.9), (72, 8, 0.8)), (0.9, 20, 0)),
    ):
        got = certify_threshold(*_sample(*groups), 0.10)
        assert got.threshold is None and got.nearest is not None
        assert (got.nearest.threshold, got.nearest.accepted, got.nearest.errors) == want


@pytest.mark.parametrize(
    ("groups", "budget"),
    [
        ((), 0.1),
        (((5, 0, 0.9),), 0.1),  # all right, but too few to say the error is under the budget
        (((160, 40, 0.9),), 0.1),  # over the budget
        (((9001, 999, 0.9),), 0.1001),  # under it by too little to show with a million answers
        (((60, 0, 0.9),), 1e-6),
    ],
)
def test_nearest_is_none_when_nothing_is_near(groups: tuple, budget: float) -> None:
    got = certify_threshold(*_sample(*groups), budget)
    assert (got.threshold, got.nearest) == (None, None)


def test_a_certified_threshold_has_no_nearest() -> None:
    got = certify_threshold([0.9] * 100, [True] * 100, 0.1)
    assert got.threshold is not None and got.nearest is None


def test_a_failed_threshold_does_not_pass_its_share_on() -> None:
    # 1.0 fails (all wrong); the shares restart below it.
    conf, correct = _sample((0, 5, 1.0), (400, 0, 0.9))
    got = certify_threshold(conf, correct, 0.10)
    assert (got.threshold, got.accepted, got.errors) == (0.5, 405, 5)


@pytest.mark.parametrize(
    "kwargs",
    [{"budget": b} for b in (0, 1, -0.1, float("nan"), True, "0.1", 1e-19)]
    + [{"confidence_level": c} for c in (0, 0.49, 1, 95, float("nan"), True)]
    + [{"n_classes": k} for k in (1, 2.0, True)],
)
def test_refuses_arguments_that_state_no_guarantee(kwargs: dict) -> None:
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        certify_threshold([0.9], [True], **{"budget": 0.1, **kwargs})


def test_refuses_the_samples_select_threshold_refuses() -> None:
    for conf, correct in (([0.9, 0.8], [True]), ([1.2], [True]), ([float("nan")], [True]), ([0.9], [2])):
        with pytest.raises(ValueError):
            certify_threshold(conf, correct, 0.1)


# The command.


def _noul(path: Path, *groups: tuple[int, float, bool], **extra) -> str:
    rows = [(p, label) for count, p, label in groups for _ in range(count)]
    path.write_text(
        "".join(
            json.dumps({"schema": "s1-record/1", "dataset": "d", "item_id": f"i{i}", "question_id": QID, "primitive": "noul",
                        "model_requested": "m", "model_served": "m", "p": p, "label": label, **extra}) + "\n"
            for i, (p, label) in enumerate(rows)
        ),
        encoding="utf-8",
    )  # fmt: skip
    return str(path)


def _tune(records: str, out: Path, *extra: str) -> int:
    return cli_main(["policy", "tune", records, "-o", str(out), *extra])


CERTIFY = ("--noul-routing", "threshold", "--certify", "0.95")


def test_a_certified_policy_is_written_and_the_gate_routes_by_it(tmp_path: Path, capsys) -> None:
    records = _noul(tmp_path / "r.jsonl", (200, 0.95, True), (200, 0.05, False), (60, 0.6, True), (60, 0.6, False))
    out = tmp_path / "policy.json"
    assert _tune(records, out, *CERTIFY) == 0
    (policy,) = load_policies(out)
    assert (policy.mode, policy.error_budget) == ("error_budget", 0.1)
    assert policy.threshold == 0.61
    m = policy.metrics_on_split
    assert (m["accepted"], m["errors"]) == (400, 0)
    assert m["certificate"] == {"confidence_level": 0.95, "certified": True, "thresholds_tested": 51, "min_accepted": 66}
    assert json.loads(capsys.readouterr().out)["policies"][0]["metrics_on_split"] == m
    gate = DecisionGate([policy])
    actions = [gate.evaluate_noul(question_id=QID, model_served="m", p_raw=p).action for p in (0.95, 0.05, 0.6)]
    assert actions == ["ALLOW", "BLOCK", "ESCALATE"]


def test_too_few_records_escalate_everything_and_say_how_many_are_needed(tmp_path: Path) -> None:
    records = _noul(tmp_path / "r.jsonl", (60, 0.95, True))
    out = tmp_path / "policy.json"
    assert _tune(records, out, *CERTIFY) == 0
    (policy,) = load_policies(out)
    assert policy.threshold is None
    assert policy.metrics_on_split["certificate"]["certified"] is False
    assert policy.metrics_on_split["certificate"]["min_accepted"] == 66
    # A true answer at 0.95 passes every threshold down to 0.5; the highest that accepts it is named.
    near = certify_threshold([0.95] * 60, [True] * 60, 0.1).nearest
    assert near is not None and near.accepted_needed == 153
    assert policy.metrics_on_split["certificate"]["nearest"] == {"threshold": 0.95, "accepted": 60, "errors": 0, "records_needed": 160}
    assert DecisionGate([policy]).evaluate_noul(question_id=QID, model_served="m", p_raw=0.99).action == "ESCALATE"


def test_a_choice_group_tests_down_to_an_even_split_of_its_options(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    path.write_text(
        "".join(
            json.dumps({"schema": "s1-record/1", "dataset": "d", "item_id": f"i{i}", "question_id": QID, "primitive": "choice",
                        "model_requested": "m", "model_served": "m", "choice": "a", "confidence": 0.4,
                        "probabilities": {"a": 0.4, "b": 0.3, "c": 0.3}, "label": "a"}) + "\n"
            for i in range(200)
        ),
        encoding="utf-8",
    )  # fmt: skip
    out = tmp_path / "policy.json"
    assert _tune(str(path), out, "--certify", "0.95") == 0
    (policy,) = load_policies(out)
    assert policy.threshold == 0.33
    assert policy.metrics_on_split["certificate"]["thresholds_tested"] == 68


def test_a_failed_certificate_says_when_no_threshold_is_near(tmp_path: Path) -> None:
    out = tmp_path / "policy.json"
    assert _tune(_noul(tmp_path / "r.jsonl", (60, 0.95, True), (60, 0.95, False)), out, *CERTIFY) == 0
    assert load_policies(out)[0].metrics_on_split["certificate"]["nearest"] is None


def test_the_records_needed_count_the_ties_no_threshold_accepts(tmp_path: Path) -> None:
    def row(i: int, a: float, b: float) -> str:
        return json.dumps({"schema": "s1-record/1", "dataset": "d", "item_id": f"i{i}", "question_id": QID, "primitive": "choice",
                           "model_requested": "m", "model_served": "m", "choice": "a", "confidence": a,
                           "probabilities": {"a": a, "b": b}, "label": "a"}) + "\n"  # fmt: skip

    path, out = tmp_path / "r.jsonl", tmp_path / "policy.json"
    path.write_text("".join(row(i, *((0.95, 0.05) if i < 60 else (0.5, 0.5))) for i in range(120)), encoding="utf-8")
    assert _tune(str(path), out, "--certify", "0.95") == 0
    (policy,) = load_policies(out)
    assert policy.n == 120
    # 153 accepted answers, and half of these records are accepted: 306, rounded up.
    assert policy.metrics_on_split["certificate"]["nearest"]["records_needed"] == 310


def test_a_policy_tuned_without_the_option_holds_no_certificate(tmp_path: Path) -> None:
    out = tmp_path / "policy.json"
    assert _tune(_noul(tmp_path / "r.jsonl", (100, 0.9, True)), out, "--noul-routing", "threshold") == 0
    assert "certificate" not in load_policies(out)[0].metrics_on_split


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        (("--certify", "95"), "--certify must be a confidence level"),
        (("--certify", "nan"), "--certify must be a confidence level"),
        (("--certify", "0.95"), "add --noul-routing threshold"),
        ((*CERTIFY, "--error-budget", "0"), "--certify needs an --error-budget"),
        ((*CERTIFY, "--error-budget", "1e-19"), "--certify needs an --error-budget"),
        ((*CERTIFY, "--use-cp-upper"), "does not cover --use-cp-upper"),
        (("--certify", "0.95", "--max-false-pass", "0.1"), "does not cover --max-false-pass"),
        (("--certify", "0.95", "--band", "0.2", "0.8", "--question", QID, "--model", "m"), "does not cover --band"),
    ],
)
def test_refusals(tmp_path: Path, capsys, extra: tuple[str, ...], said: str) -> None:
    out = tmp_path / "policy.json"
    assert _tune(_noul(tmp_path / "r.jsonl", (100, 0.9, True)), out, *extra) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.startswith("s1: ") and captured.err.count("\n") == 1
    assert said in captured.err
    assert not out.exists()


def test_a_calibration_a_certificate_cannot_stand_on_is_refused(tmp_path: Path, capsys) -> None:
    records = _noul(tmp_path / "r.jsonl", (100, 0.9, True), calib={"p": 0.9, "in_fit_sample": True, "fit_sha256": "0" * 16})
    out = tmp_path / "policy.json"
    assert _tune(records, out, *CERTIFY, "--use-calib") == 2
    assert f"{records}: line 1: --certify needs records the calibration was not fitted on" in capsys.readouterr().err
    assert not out.exists()
    assert _tune(_noul(tmp_path / "r.jsonl", (100, 0.9, True), calib={"p": 0.9}), out, *CERTIFY, "--use-calib") == 1
    assert "--certify needs calibrated records that name their fit" in capsys.readouterr().err
    assert not out.exists()
    # Tuned on the raw probabilities, the calibration plays no part.
    assert _tune(records, out, *CERTIFY) == 0
