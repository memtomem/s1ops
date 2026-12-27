"""`certify_threshold` and `s1 policy tune --certify`: a threshold whose true accepted error is within
the budget at a stated confidence, although it is chosen on the records it is judged on."""

from __future__ import annotations

import json
import math
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

from s1ops import certify_threshold, select_threshold
from s1ops.cli import main as cli_main
from s1ops.contracts.schemas import load_policies
from s1ops.improve.policy import NearestThreshold, _certify_shares, _fewest_right
from s1ops.improve.tune import _nearest_shown
from s1ops.runtime.gate import DecisionGate

QID = "q-0000000000000000"


def _sample(*groups: tuple[int, int, float]) -> tuple[list[float], list[bool]]:
    """`(right, wrong, confidence)` groups."""
    conf = [c for right, wrong, c in groups for _ in range(right + wrong)]
    return conf, [ok for right, wrong, _ in groups for ok in [True] * right + [False] * wrong]


def _shares(m: int) -> list[Fraction]:
    """The documented split: half equally, half from 0.99 down, each step 0.7 times the one above."""
    steps = [Fraction(7, 10) ** k for k in range(m - 1)]
    return [Fraction(1, 2 * m)] + [Fraction(1, 2 * m) + step / sum(steps) / 2 for step in steps]


def _exact_reference(conf, correct, budget: Fraction, alpha: Fraction, n_classes: int):
    """The documented procedure in exact arithmetic, one threshold at a time."""
    grid = [Fraction(i, 100) for i in range(100, 100 // n_classes - 1, -1)]
    chosen, handed = None, Fraction(0)
    for t, share in zip(grid, _shares(len(grid))):
        kept = [ok for c, ok in zip(conf, correct) if c >= float(t)]
        n, wrong = len(kept), len(kept) - sum(kept)
        p = sum(comb(n, k) * budget**k * (1 - budget) ** (n - k) for k in range(wrong + 1))
        level = alpha * share + handed
        if p <= level:
            chosen, handed = float(t), level
        else:
            handed = Fraction(0)
    return chosen


@pytest.mark.parametrize(("n_classes", "tests"), [(2, 51), (3, 68), (7, 87), (100, 100), (101, 101), (5000, 101)])
def test_the_shares_are_the_documented_ones_and_spend_the_level_once(n_classes: int, tests: int) -> None:
    assert certify_threshold([], [], 0.1, n_classes=n_classes).thresholds_tested == tests
    exact = _shares(tests)
    assert sum(exact) == 1 and min(exact) > 0 and exact[1] == max(exact)
    assert _certify_shares(tests) == pytest.approx([float(x) for x in exact], rel=1e-12)


@pytest.mark.parametrize("n_classes", [2, 3, 7, 101])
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
@pytest.mark.parametrize("level", [0.5, 0.95, 0.999])
def test_min_accepted_is_the_fewest_right_answers_that_certify(budget: float, n_classes: int, level: float) -> None:
    options = {"n_classes": n_classes, "confidence_level": level}
    need = certify_threshold([], [], budget, **options).min_accepted
    # 0.99 has the largest share, and is the first to accept these.
    assert certify_threshold([0.995] * need, [True] * need, budget, **options).threshold is not None
    assert certify_threshold([0.995] * (need - 1), [True] * (need - 1), budget, **options).threshold is None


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


@pytest.mark.parametrize("budget", [0.5, 0.1, 0.05, 0.01, 0.005])
def test_the_fewest_right_answers_at_and_beside_an_exact_boundary(budget: float) -> None:
    """The logarithms land on either side of a level that `n` right answers reach exactly."""
    for n in range(1, 200):
        level = float(binom.cdf(0, n, budget))
        assert _fewest_right(level, budget) == n
        assert _fewest_right(math.nextafter(level, 0), budget) == n + 1


def test_min_accepted_where_the_largest_share_is_met_exactly() -> None:
    level = 0.9601844230650303  # 48 right answers have just the level 0.99 is tested at
    for confidence_level, need in ((level, 48), (math.nextafter(level, 1), 49)):
        got = certify_threshold([0.99] * 48, [True] * 48, 0.1, confidence_level=confidence_level)
        assert (got.min_accepted, got.threshold is not None) == (need, need == 48)


def test_the_level_spent_on_high_thresholds_keeps_the_promise() -> None:
    """Answers from 0.90 up are wrong just more often than the budget, and those below just less often, so
    every threshold down to 0.63 is a wrong one, and the good ones below seldom pass and hide it."""
    rng = np.random.default_rng(20261224)
    grid = np.arange(50, 101)
    rate = np.where(grid >= 90, 0.1005, 0.0998)
    true_error = np.cumsum(rate[::-1])[::-1] / np.arange(len(grid), 0, -1)
    wrong_from = 63
    assert ((true_error > 0.10) == (grid >= wrong_from)).all()
    runs, wrong = 2000, 0
    for _ in range(runs):
        i = rng.integers(0, len(grid), 1500)
        t = certify_threshold(grid[i] / 100, rng.random(1500) >= rate[i], 0.10).threshold
        wrong += t is not None and round(t * 100) >= wrong_from
    assert 0 < wrong <= runs * 0.05  # 189 if each threshold from 0.90 up had the whole level


def test_what_the_split_wins_and_what_it_costs() -> None:
    # The equal split of 0.25.0 took 66 right answers wherever they were.
    assert certify_threshold([0.995] * 46, [True] * 46, 0.10).threshold == 0.5
    assert certify_threshold([0.6] * 66, [True] * 66, 0.10).threshold is None
    assert certify_threshold([0.6] * 73, [True] * 73, 0.10).threshold == 0.5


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
        share = (1 - level) * float(_shares(got.thresholds_tested)[10])  # what 0.90's own test has
        assert near.accepted_needed >= _fewest_right(share, budget) >= got.min_accepted
        n = np.arange(1, near.accepted_needed + 1)
        allowed = binom.ppf(share, n, budget)
        allowed -= binom.cdf(allowed, n, budget) > share
        reached = np.flatnonzero(binom.cdf(allowed, n, rate) >= 0.8)
        assert len(reached) and near.accepted_needed <= 1.6 * n[reached[0]] + 1
        compared += 1
    assert compared


# The formula plans high for a small share, so only 0.99, with the largest, is held close to 0.8.
@pytest.mark.parametrize(("confidence", "most"), [(0.99, 0.83), (0.9, 0.92), (0.6, 0.92)])
@pytest.mark.parametrize("budget", [0.02, 0.05, 0.1])
def test_a_sample_of_the_planned_size_passes_about_four_times_in_five(budget: float, confidence: float, most: float) -> None:
    compared = 0
    for right, wrong in ((38, 0), (190, 0), (100, 2), (97, 3), (190, 10), (400, 30)):
        near = certify_threshold(*_sample((right, wrong, confidence)), budget).nearest
        if near is None:
            continue
        assert near.threshold == confidence
        level = 0.05 * float(_shares(51)[100 - round(confidence * 100)])
        n = near.accepted_needed
        allowed = binom.ppf(level, n, budget)
        allowed -= binom.cdf(allowed, n, budget) > level
        assert 0.75 <= binom.cdf(allowed, n, (wrong + 1) / (right + wrong + 2)) <= most
        compared += 1
    assert compared


def test_nearest_never_plans_fewer_than_its_own_threshold_takes() -> None:
    # One right answer certifies 0.99 at this budget, and 0.9, with its smaller share, takes two.
    got = certify_threshold([0.9], [True], 0.995)
    assert got.nearest is not None and (got.min_accepted, got.nearest.threshold, got.nearest.accepted_needed) == (1, 0.9, 2)


@pytest.mark.parametrize(("wrong", "threshold"), [(986, 0.8), (987, 0.9)])
def test_nearest_passes_over_a_threshold_that_needs_over_a_million_answers(wrong: int, threshold: float) -> None:
    # 0.8 accepts a thousand times what 0.9 does and needs 880,493 answers, then over a million.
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


def test_a_failed_threshold_hands_nothing_on() -> None:
    # 0.99 passes and hands its level to 0.98, which fails. 0.97 would pass with that level, not with its own.
    conf, correct = _sample((46, 0, 0.99), (0, 1, 0.98), (15, 0, 0.97))
    got = certify_threshold(conf, correct, 0.10)
    assert (got.threshold, got.accepted, got.errors) == (0.99, 46, 0)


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
    assert m["certificate"] == {"confidence_level": 0.95, "certified": True, "thresholds_tested": 51, "min_accepted": 46}
    assert json.loads(capsys.readouterr().out)["policies"][0]["metrics_on_split"] == m
    gate = DecisionGate([policy])
    actions = [gate.evaluate_noul(question_id=QID, model_served="m", p_raw=p).action for p in (0.95, 0.05, 0.6)]
    assert actions == ["ALLOW", "BLOCK", "ESCALATE"]


def test_too_few_records_escalate_everything_and_say_how_many_are_needed(tmp_path: Path) -> None:
    records = _noul(tmp_path / "r.jsonl", (50, 0.95, True))
    out = tmp_path / "policy.json"
    assert _tune(records, out, *CERTIFY) == 0
    (policy,) = load_policies(out)
    assert policy.threshold is None
    assert policy.metrics_on_split["certificate"]["certified"] is False
    assert policy.metrics_on_split["certificate"]["min_accepted"] == 46
    # A true answer at 0.95 passes every threshold down to 0.5; the highest that accepts it is named.
    near = certify_threshold([0.95] * 50, [True] * 50, 0.1).nearest
    assert near is not None and near.accepted_needed == 144
    assert policy.metrics_on_split["certificate"]["nearest"] == {"threshold": 0.95, "accepted": 50, "errors": 0, "records_needed": 150}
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
    path.write_text("".join(row(i, *((0.95, 0.05) if i < 50 else (0.5, 0.5))) for i in range(100)), encoding="utf-8")
    assert _tune(str(path), out, "--certify", "0.95") == 0
    (policy,) = load_policies(out)
    assert policy.n == 100
    # 144 accepted answers, and half of these records are accepted: 288, rounded up.
    assert policy.metrics_on_split["certificate"]["nearest"]["records_needed"] == 290


def _tuned_nearest(tmp_path: Path, budget: str, right: int, wrong: int, ties: int = 0) -> dict:
    """`certificate.nearest` as `policy.json` holds it: two-option answers at 0.95, and ties at 0.5."""
    def row(i: int) -> str:
        a, label = (0.5, "a") if i >= right + wrong else (0.95, "a" if i < right else "b")
        return json.dumps({"schema": "s1-record/1", "dataset": "d", "item_id": f"i{i}", "question_id": QID, "primitive": "choice",
                           "model_requested": "m", "model_served": "m", "choice": "a", "confidence": a,
                           "probabilities": {"a": a, "b": 1 - a}, "label": label}) + "\n"  # fmt: skip

    path, out = tmp_path / "r.jsonl", tmp_path / "policy.json"
    path.write_text("".join(row(i) for i in range(right + wrong + ties)), encoding="utf-8")
    assert _tune(str(path), out, "--certify", "0.95", "--error-budget", budget) == 0
    (policy,) = load_policies(out)
    assert policy.threshold is None
    # The note is no part of the fingerprint.
    doc = json.loads(out.read_text(encoding="utf-8"))
    sha = doc["policies"][0]["policy_sha256"]
    doc["policies"][0]["metrics_on_split"]["certificate"]["nearest"].pop("note", None)
    out.write_text(json.dumps(doc), encoding="utf-8")
    assert load_policies(out)[0].policy_sha256 == sha == policy.policy_sha256
    return policy.metrics_on_split["certificate"]["nearest"]


@pytest.mark.parametrize(
    ("budget", "right", "wrong", "ties", "records_needed", "noted"),
    [
        ("0.05", 179, 8, 0, 120_000, True),  # an error close to the budget (#345)
        ("0.02", 50, 0, 0, 450_000, True),  # no error at all, among few answers
        ("0.02", 50, 0, 5000, 45_000_000, True),
        ("0.1", 50, 0, 5000, 15_000, False),  # 144 accepted answers: it is the ties that take the records
    ],
)
def test_a_plan_too_large_to_be_practical_says_so_and_keeps_its_number(
    tmp_path: Path, budget: str, right: int, wrong: int, ties: int, records_needed: int, noted: bool
) -> None:
    nearest = _tuned_nearest(tmp_path, budget, right, wrong, ties)
    assert (nearest["accepted"], nearest["errors"], nearest["records_needed"]) == (right + wrong, wrong, records_needed)
    assert ("note" in nearest) is noted
    if noted:
        assert "too many labels" in nearest["note"] and "If few answers were accepted" in nearest["note"]


def test_the_note_starts_past_ten_thousand_accepted_answers() -> None:
    def shown(needed: int) -> dict:
        got = _nearest_shown(NearestThreshold(threshold=0.9, accepted=100, errors=1, accepted_needed=needed), 100)
        assert got is not None
        return got

    assert shown(10_000) == {"threshold": 0.9, "accepted": 100, "errors": 1, "records_needed": 10_000}
    assert set(shown(10_001)) == {"threshold", "accepted", "errors", "records_needed", "note"}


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


# `method="count"`: the whole level, from the first threshold that accepts enough answers.


def _count_reference(conf, correct, budget: Fraction, alpha: Fraction, n_classes: int):
    """The documented procedure in exact arithmetic: (threshold, thresholds tested)."""
    fewest = next(n for n in range(1, 10_000) if (1 - budget) ** n <= alpha)
    chosen, tested = None, 0
    for i in range(100, 100 // n_classes - 1, -1):
        kept = [ok for c, ok in zip(conf, correct) if c >= i / 100]
        n, wrong = len(kept), len(kept) - sum(kept)
        if n < Fraction(3, 2) * fewest:
            continue
        tested += 1
        if sum(comb(n, k) * budget**k * (1 - budget) ** (n - k) for k in range(wrong + 1)) > alpha:
            break
        chosen = i / 100
    return chosen, tested


@pytest.mark.parametrize("n_classes", [2, 3, 7, 101])
def test_count_matches_the_procedure_in_exact_arithmetic(n_classes: int) -> None:
    rng = np.random.default_rng(100 + n_classes)
    found = differs = 0
    for _ in range(25):
        n = int(rng.integers(20, 260))
        conf = rng.integers(100 // n_classes + 1, 101, n) / 100
        correct = rng.random(n) < 0.84 + 0.14 * conf
        got = certify_threshold(conf, correct, 0.125, confidence_level=0.875, n_classes=n_classes, method="count")
        assert (got.threshold, got.thresholds_tested) == _count_reference(conf, correct, Fraction(1, 8), Fraction(1, 8), n_classes)
        differs += got.threshold != certify_threshold(conf, correct, 0.125, confidence_level=0.875, n_classes=n_classes).threshold
        if got.threshold is not None:
            found += 1
            kept = conf >= got.threshold
            assert (got.accepted, got.errors, got.nearest) == (kept.sum(), (~correct[kept]).sum(), None)
    assert 0 < found < 25 and differs


@pytest.mark.parametrize("budget", [0.01, 0.05, 0.1, 0.3])
@pytest.mark.parametrize("level", [0.5, 0.95, 0.999])
@pytest.mark.parametrize("confidence", [1.0, 0.995, 0.6])
def test_count_needs_the_same_number_of_right_answers_wherever_they_are(budget: float, level: float, confidence: float) -> None:
    options = {"confidence_level": level, "method": "count"}
    need = certify_threshold([], [], budget, **options).min_accepted
    assert need == math.ceil(1.5 * _fewest_right(1 - level, budget))
    assert certify_threshold([confidence] * need, [True] * need, budget, **options).threshold == 0.5
    assert certify_threshold([confidence] * (need - 1), [True] * (need - 1), budget, **options).threshold is None


def test_count_stops_at_the_first_failure_and_shares_goes_on() -> None:
    conf, correct = _sample((40, 10, 0.99), (400, 0, 0.8))
    got = certify_threshold(conf, correct, 0.10, method="count")
    assert (got.threshold, got.thresholds_tested, got.min_accepted) == (None, 1, 44)
    assert certify_threshold(conf, correct, 0.10).threshold == 0.5


def test_count_tests_nothing_above_its_start() -> None:
    # 43 answers at 0.99, one too few to start, hold more errors than any test there would pass.
    conf, correct = _sample((38, 5, 0.99), (300, 0, 0.8))
    got = certify_threshold(conf, correct, 0.10, method="count")
    assert (got.threshold, got.accepted, got.errors, got.thresholds_tested) == (0.5, 343, 5, 31)


def _first_eligible_passes(q: list[Fraction], r: list[Fraction], n: int, start_at: int, budget: Fraction, alpha: Fraction) -> Fraction:
    """The exact chance that the first threshold to accept `start_at` of `n` records passes the test of
    size exactly `alpha`, randomized at its boundary (it passes at least as often as the real one).
    Cells from the top down: mass `q`, error rate `r`."""

    def pmf(k: int, m: int, p: Fraction) -> Fraction:
        return comb(m, k) * p**k * (1 - p) ** (m - k)

    def passes(m: int, wrong: int) -> Fraction:
        below = sum((pmf(k, m, budget) for k in range(wrong)), Fraction(0))
        return min(Fraction(1), max(Fraction(0), (alpha - below) / pmf(wrong, m, budget)))

    state, left, total = {(0, 0): Fraction(1)}, Fraction(1), Fraction(0)
    for mass, rate in zip(q, r):
        share, left, after = mass / left, left - mass, {}
        for (m, wrong), chance in state.items():
            for k in range(n - m + 1):
                for e in range(k + 1):
                    step = chance * pmf(k, n - m, share) * pmf(e, k, rate)
                    if m + k >= start_at:
                        total += step * passes(m + k, wrong + e)
                    else:
                        after[m + k, wrong + e] = after.get((m + k, wrong + e), Fraction(0)) + step
        state = after
    return total


def test_a_start_that_depends_on_the_records_keeps_the_level() -> None:
    """The claim of docs/CERTIFY_COUNT.md, without rounding or simulation: where every threshold is at or over
    the budget, no order of the error rates lets the first one tested pass more often than the level."""
    half, quarter = Fraction(1, 2), Fraction(1, 4)
    assert _first_eligible_passes([half, half], [3 * quarter, quarter], 4, 3, half, quarter) == Fraction(31, 128)
    assert _first_eligible_passes([half, half], [half, half], 4, 3, half, quarter) == quarter
    # Outside the claim: the first threshold is under the budget, and here passing it is no mistake.
    assert _first_eligible_passes([half, half], [Fraction(0), Fraction(1)], 4, 3, half, quarter) == Fraction(5, 16)

    rng, budget, alpha, close = np.random.default_rng(20261227), Fraction(1, 5), Fraction(1, 10), 0
    for _ in range(60):
        cuts = sorted(rng.choice(np.arange(1, 10), 2, replace=False).tolist())
        q = [Fraction(b - a, 10) for a, b in zip([0, *cuts], [*cuts, 10])]
        r, errors, mass = [], Fraction(0), Fraction(0)
        for m in q:  # as low as chance has it, but never so low that this threshold is under the budget
            mass += m
            r.append(min(Fraction(1), max(Fraction(int(rng.integers(0, 5)), 10), (budget * mass - errors) / m)))
            errors += m * r[-1]
        got = _first_eligible_passes(q, r, 7, int(rng.integers(2, 6)), budget, alpha)
        assert got <= alpha
        close += got > alpha * Fraction(9, 10)
    assert close


def test_count_keeps_the_promise_where_error_swings_and_the_start_moves() -> None:
    """Every threshold is just over the budget, steps are narrow, and good and bad ones alternate."""
    rng = np.random.default_rng(20261228)
    grid = np.arange(100, 49, -1)
    rate = np.where(np.arange(51) % 2, 0.02, 0.19)
    rate[-1] = 0.12
    assert (np.cumsum(rate) / np.arange(1, 52) > 0.10).all()
    runs, wrong, starts = 2000, 0, set()
    for _ in range(runs):
        i = rng.integers(0, 51, 400)
        got = certify_threshold(grid[i] / 100, rng.random(400) >= rate[i], 0.10, method="count")
        wrong += got.threshold is not None
        starts.add(int(np.flatnonzero(np.cumsum(np.bincount(i, minlength=51)) >= got.min_accepted)[0]))
    assert 0 < wrong <= runs * 0.05 and len(starts) > 3


def test_count_plans_from_what_it_tested() -> None:
    # The start fails. 0.8 alone would have passed, and is no plan: it needs no more records.
    got = certify_threshold(*_sample((47, 3, 0.99), (900, 10, 0.8)), 0.10, method="count")
    assert got.threshold is None and got.nearest is not None
    assert (got.nearest.threshold, got.nearest.accepted, got.nearest.errors) == (0.99, 50, 3)
    # Too few records to start: every threshold is a candidate, planned at least the number that starts.
    got = certify_threshold([0.95] * 20, [True] * 20, 0.10, method="count")
    assert got.nearest is not None and got.nearest.accepted_needed >= got.min_accepted == 44
    assert certify_threshold([0.9], [True], 0.995, method="count").nearest.accepted_needed == 2
    # Here the approximation and one answer more than were seen both say two, and the tests start at three.
    got = certify_threshold([0.9], [True], 0.95, confidence_level=0.96, method="count")
    assert got.nearest is not None and got.min_accepted == got.nearest.accepted_needed == 3


def test_count_never_plans_for_fewer_answers_than_failed() -> None:
    planned = 0
    for budget in (0.02, 0.05, 0.1, 0.3, 0.6, 0.9, 0.999):
        for level in (0.5, 0.8, 0.95, 0.999):
            for n in (1, 5, 30, 89, 150, 400, 1500):
                for wrong in {0, 1, round(n * budget / 3), round(n * budget / 2), round(n * budget * 0.9)}:
                    if wrong > n:
                        continue
                    got = certify_threshold(*_sample((n - wrong, wrong, 0.9)), budget, confidence_level=level, method="count")
                    if got.nearest is not None:
                        planned += 1
                        assert got.nearest.accepted_needed > got.nearest.accepted, (budget, level, n, wrong)
    assert planned > 50
    got = certify_threshold([0.9] * 100, [True] + [False] * 99, 0.999, method="count")
    assert got.nearest is not None and got.nearest.accepted_needed == 101


@pytest.mark.parametrize("method", ["Count", "", None, True, ["count"]])
def test_an_unknown_method_is_refused(method) -> None:
    with pytest.raises(ValueError, match="method must be 'shares' or 'count'"):
        certify_threshold([0.9], [True], 0.1, method=method)


def test_the_policy_names_the_method_only_when_it_is_count(tmp_path: Path) -> None:
    records, out = _noul(tmp_path / "r.jsonl", (45, 0.8, True)), tmp_path / "policy.json"
    seen = {}
    for method in ("shares", "count"):
        assert _tune(records, out, *CERTIFY, "--certify-method", method) == 0
        (seen[method],) = load_policies(out)
    assert _tune(records, out, *CERTIFY) == 0
    (default,) = load_policies(out)
    assert default.metrics_on_split == seen["shares"].metrics_on_split and "method" not in default.metrics_on_split["certificate"]
    assert seen["shares"].threshold is None and seen["count"].threshold == 0.5
    assert seen["count"].metrics_on_split["certificate"] == {
        "confidence_level": 0.95, "certified": True, "thresholds_tested": 31, "min_accepted": 44, "method": "count"
    }  # fmt: skip
    assert DecisionGate([seen["count"]]).evaluate_noul(question_id=QID, model_served="m", p_raw=0.8).action == "ALLOW"


def test_the_default_result_reads_as_it_did() -> None:
    fields = {"threshold", "confidence_level", "thresholds_tested", "accepted", "errors", "min_accepted", "nearest"}
    assert set(certify_threshold([0.9], [True], 0.1).as_dict()) == fields
    assert certify_threshold([0.9], [True], 0.1, method="count").as_dict()["method"] == "count"


@pytest.mark.parametrize("method", ["shares", "count"])
def test_the_method_without_a_level_is_refused(tmp_path: Path, capsys, method: str) -> None:
    out = tmp_path / "policy.json"
    assert _tune(_noul(tmp_path / "r.jsonl", (100, 0.9, True)), out, "--noul-routing", "threshold", "--certify-method", method) == 1
    assert capsys.readouterr().err == "s1: --certify-method says how --certify chooses the threshold; add --certify LEVEL\n"
    assert not out.exists()
