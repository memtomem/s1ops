"""`scripts/measure_cp_selection.py`: the populations' true errors are exact, so a threshold whose
error equals the budget counts as within it, and the numbers that need no simulation are pinned."""

from __future__ import annotations

from fractions import Fraction

from scripts.measure_cp_selection import BUDGET, fewest_accepted_without_error, true_accepted_error, wrongly_shown


def test_a_threshold_whose_error_is_exactly_the_budget_is_within_it() -> None:
    risk = true_accepted_error("calibrated")
    # (1 - 0.80) / 2: a float sum over the 21 confidences gives 0.10000000000000006, over the budget.
    assert risk[80] == Fraction(1, 10) == BUDGET
    assert min(c for c, r in risk.items() if r <= BUDGET) == 80
    assert risk[79] > BUDGET


def test_the_populations_are_the_ones_the_reference_describes() -> None:
    assert set(true_accepted_error("uninformative").values()) == {Fraction(11, 100)}
    over = true_accepted_error("over-confident")
    assert min(c for c, r in over.items() if r <= BUDGET) == 90 and over[100] == 0


def test_the_exact_numbers_the_reference_quotes() -> None:
    assert fewest_accepted_without_error() == 29
    shown = [wrongly_shown(m, error) for error in (0.11, 0.12, 0.15) for m in (100, 300, 1000)]
    assert round(max(shown), 4) == 0.0131 and max(shown) <= 0.05
