"""Part A of bench/PROTOCOL.md: a confidence threshold under an error budget.

The scored fold of one case is the population: samples are drawn from it with replacement, each
rule picks a threshold on a sample, and what that threshold accepts of the whole fold is its true
accepted error and its coverage, known exactly.

A rule that promises to stay within the budget at a confidence level breaks the promise when more
than the rest of the repeats are over it. Coverage is compared between rules that keep theirs.

The rival is MAPIE's `BinaryClassificationController`; it is imported only when it is measured.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable, Sequence
from fractions import Fraction

import numpy as np

import s1ops as s1

from bench.common import BenchInputError, Case

BUDGETS = (0.05, 0.10)
SIZES = (200, 400, 800, 1600)
REPEATS = 1000
LEVEL = 0.95
S1OPS = ("s1ops", "s1ops cp-upper", "s1ops certify", "s1ops certify count")
MAPIE = ("mapie", "mapie fixed")
COLUMNS = (*S1OPS, *MAPIE)
# The columns that promise a true error within the budget in at least LEVEL of the samples.
PROMISES = ("s1ops certify", "s1ops certify count", *MAPIE)
MEASURES = ("over_budget", "wrote", "coverage")

# (confidence, correct, budget, n_classes) -> the threshold, or None to accept nothing
Rule = Callable[[np.ndarray, np.ndarray, float, int], float | None]


def _s1ops() -> dict[str, Rule]:
    if not hasattr(s1, "certify_threshold"):
        raise BenchInputError(f"s1ops {s1.__version__} at {s1.__file__} has no certify_threshold: part A needs 0.25.0 or later")
    rules = dict(
        zip(
            S1OPS,
            (
                lambda x, y, budget, n_classes: s1.select_threshold(x, y, budget),
                lambda x, y, budget, n_classes: s1.select_threshold(x, y, budget, use_cp_upper=True),
                lambda x, y, budget, n_classes: s1.certify_threshold(x, y, budget, confidence_level=LEVEL, n_classes=n_classes).threshold,
                lambda x, y, budget, n_classes: s1.certify_threshold(x, y, budget, confidence_level=LEVEL, n_classes=n_classes, method="count").threshold,
            ),
            strict=True,
        )
    )
    if "method" not in inspect.signature(s1.certify_threshold).parameters:
        del rules["s1ops certify count"]  # `--source other` may be a release up to 0.27.0, which has one method
    return rules


def _mapie() -> dict[str, Rule]:
    from mapie.risk_control import BinaryClassificationController

    grid = np.linspace(0, 0.99, 100)  # its default

    def rule(method: str, candidates: np.ndarray) -> Rule:
        def threshold(x, y, budget, n_classes):
            controller = BinaryClassificationController(
                lambda X: X, "precision", 1 - budget, confidence_level=LEVEL, fwer_method=method, list_predict_params=candidates
            )
            best = controller.calibrate(np.c_[1 - x, x], y.astype(int)).best_predict_param
            return None if best is None else float(best)

        return threshold

    return dict(zip(MAPIE, (rule("bonferroni_holm", grid), rule("fixed_sequence", grid[::-1])), strict=True))


def answers(case: Case) -> tuple[np.ndarray, np.ndarray]:
    """Each scored record's top probability, and whether its answer is right: for noul `true` from
    p = 0.5 up, as s1ops routes it, otherwise the top class, the first of them on a tie."""
    group = case.score
    answer = group.P[:, 1] >= 0.5 if group.primitive == "noul" else group.P.argmax(1)
    return group.P.max(1), answer == group.y


def outcome(top: np.ndarray, right: np.ndarray, threshold: float | None, budget: float) -> tuple[bool, float]:
    """Whether what `threshold` accepts of the population is wrong more often than `budget`, and its
    share of the population. Counts are compared with the budget as a decimal, not rounded rates."""
    if threshold is None:
        return False, 0.0
    accepts = top >= threshold
    accepted, errors = int(accepts.sum()), int((accepts & ~right).sum())
    return accepted > 0 and Fraction(errors, accepted) > Fraction(str(budget)), accepted / len(top)


def measure(
    case: Case,
    *,
    budgets: Sequence[float] = BUDGETS,
    sizes: Sequence[int] = SIZES,
    repeats: int = REPEATS,
    rivals: bool = True,
) -> list[dict]:
    """One row per budget, size and column: `{"case", "budget", "n", "column", "thresholds",
    "over_budget", "wrote", "coverage"}`. `thresholds` holds each repeat's, in order, `None` where
    the rule accepts nothing; the three measures are in percent, over all repeats, and a repeat
    without a threshold is within the budget and covers nothing. A budget is a whole percent, which
    seeds its samples."""
    for budget in budgets:
        if not 0 < budget < 1 or round(budget * 100) / 100 != budget:
            raise BenchInputError(f"a budget must be a whole percent from 0.01 to 0.99, got {budget}")
    group = case.score
    top, right = answers(case)
    rules = {**_s1ops(), **(_mapie() if rivals else {})}
    out = []
    for budget in budgets:
        for n in sizes:
            thresholds: dict[str, list[float | None]] = {column: [] for column in rules}
            rng = np.random.default_rng([n, round(budget * 100)])
            for _ in range(repeats):
                drawn = rng.integers(0, group.n, n)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # MAPIE's, once per sample no threshold passes on
                    for column, rule in rules.items():
                        thresholds[column].append(rule(top[drawn], right[drawn], budget, group.P.shape[1]))
            for column, picked in thresholds.items():
                over, coverage = zip(*(outcome(top, right, t, budget) for t in picked), strict=True)
                values = (over, [t is not None for t in picked], coverage)
                out.append(
                    {"case": case.name, "budget": budget, "n": n, "column": column, "thresholds": picked}
                    | {name: 100 * float(np.mean(v)) for name, v in zip(MEASURES, values, strict=True)}
                )
    return out
