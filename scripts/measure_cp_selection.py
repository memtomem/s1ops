"""How often a threshold `s1 policy tune` picks is over its error budget on new records.

Run from a checkout: `uv run python scripts/measure_cp_selection.py`. It prints the numbers quoted
in `docs/REFERENCE.md` ("Held-Out Policy Check").

Part 1 is a simulation. A population gives each record a confidence, rounded to two decimals as
System 1 APIs round, and a chance of being right at that confidence, so the true accepted error of
every threshold is known, as a fraction: a threshold whose error is exactly the budget is within
it. Each run draws `n` records, lets `select_threshold` pick a threshold by the point estimate
(the default) and by the Clopper-Pearson upper bound (`--use-cp-upper`), and asks whether the
picked threshold's TRUE accepted error is over the budget. A share is over all runs: a run that
picks no threshold (accept nothing) is not over the budget. One simulation with a fixed seed; the
draws can differ under another numpy.

Part 2 draws nothing. For a fixed policy whose true accepted error is over the budget, it is the
exact binomial probability that `s1 policy check` reports `meets_budget: true` on that many
accepted, held-out records.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.stats import binom

from s1ops.improve.policy import clopper_pearson_upper, select_threshold

SEED = 20261222
BUDGET, ALPHA, RUNS = Fraction(1, 10), 0.05, 2000
CENTS = range(50, 101)  # confidences 0.50 .. 1.00, in hundredths
CONFIDENCES = np.array([c / 100 for c in CENTS])
POPULATIONS = ("calibrated", "over-confident", "uninformative")


def chance_right(kind: str) -> list[Fraction]:
    """The chance of being right at each confidence; every confidence is equally common."""
    if kind == "calibrated":  # right as often as it says
        return [Fraction(c, 100) for c in CENTS]
    if kind == "over-confident":  # right less often than it says
        return [Fraction(c, 100) ** 2 for c in CENTS]
    if kind == "uninformative":  # confidence says nothing: every threshold has the same error, 0.11
        return [Fraction(89, 100) for _ in CENTS]
    raise ValueError(kind)


def true_accepted_error(kind: str) -> dict[int, Fraction]:
    """The accepted error of accepting every record at or above each confidence (in hundredths), exactly."""
    right = chance_right(kind)
    return {c: sum(1 - r for r in right[i:]) / len(right[i:]) for i, c in enumerate(CENTS)}


def simulate(kind: str, n: int) -> dict[str, tuple[float, float]]:
    """selection -> (share of runs over the budget, share of runs with no threshold)."""
    risk = true_accepted_error(kind)
    right = np.array([float(r) for r in chance_right(kind)])
    rng = np.random.default_rng([SEED, POPULATIONS.index(kind), n])
    over = {"point estimate": 0, "--use-cp-upper": 0}
    none = dict.fromkeys(over, 0)
    for _ in range(RUNS):
        at = rng.integers(0, len(CONFIDENCES), size=n)
        confidence, correct = CONFIDENCES[at], rng.random(n) < right[at]
        picked = {
            "point estimate": select_threshold(confidence, correct, float(BUDGET)),
            "--use-cp-upper": select_threshold(confidence, correct, float(BUDGET), use_cp_upper=True, alpha=ALPHA),
        }
        for name, threshold in picked.items():
            if threshold is None:
                none[name] += 1
            elif risk[round(threshold * 100)] > BUDGET:
                over[name] += 1
    return {name: (over[name] / RUNS, none[name] / RUNS) for name in over}


def wrongly_shown(accepted: int, error: float) -> float:
    """P(`meets_budget` is true) for a fixed policy with this true accepted error, exactly."""
    most = -1  # the bound grows with the errors: 0..most errors meet the budget, compared as the report compares it
    while most < accepted and clopper_pearson_upper(most + 1, accepted, ALPHA) <= float(BUDGET):
        most += 1
    return float(binom.cdf(most, accepted, error)) if most >= 0 else 0.0


def fewest_accepted_without_error() -> int:
    """The fewest accepted records, none of them wrong, whose bound is within the budget."""
    return next(m for m in range(1, 10_000) if clopper_pearson_upper(0, m, ALPHA) <= float(BUDGET))


def main() -> None:
    print(f"budget {float(BUDGET)}, alpha {ALPHA}, {RUNS} runs per row, seed {SEED}, numpy {np.__version__}")
    print("\n1. Share of runs whose picked threshold has a true accepted error over the budget (and share picking none)")
    sizes = {"calibrated": (100, 300, 1000), "over-confident": (100, 300, 1000), "uninformative": (300, 1000, 3000)}
    for kind in POPULATIONS:
        within = [c for c, r in true_accepted_error(kind).items() if r <= BUDGET]
        where = f"thresholds from {min(within) / 100:.2f} up are within the budget" if within else "no threshold is within the budget"
        print(f"\n  {kind}: {where}")
        for n in sizes[kind]:
            row = "   ".join(f"{name}: {over:.3f} (none {none:.3f})" for name, (over, none) in simulate(kind, n).items())
            print(f"    n={n:5d}   {row}")

    print("\n2. Exact chance that a fixed policy over the budget is reported as meeting it on held-out records")
    for error in (0.11, 0.12, 0.15):
        row = "   ".join(f"accepted={m}: {wrongly_shown(m, error):.4f}" for m in (100, 300, 1000))
        print(f"    true accepted error {error:.2f}   {row}")
    print(f"\n3. Fewest accepted records that show a budget of {float(BUDGET)} with no error among them: {fewest_accepted_without_error()}")


if __name__ == "__main__":
    main()
