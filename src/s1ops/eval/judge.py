"""Rubric grader agreement audit against a reference judge (exact, within-1, quadratic κ, bias)."""

import math
import operator
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np

MAX_GRADE = 1000
"""The largest grade taken: kappa is computed from dense levels x levels matrices, about 40 MB at this one."""


def grade_row_problem(row: Mapping[str, object]) -> str | None:
    """Why a row of a grades file cannot be used, without quoting its values; None when it can.

    `judge` and `human` are integers in 0..`MAX_GRADE`; `criterion` is a string or absent.
    """
    grades = [row.get(k) for k in ("judge", "human")]
    if not all(isinstance(g, int) and not isinstance(g, bool) and g >= 0 for g in grades):
        return "'judge' and 'human' must be non-negative integers"
    if any(g > MAX_GRADE for g in grades):  # type: ignore[operator]
        return f"'judge' and 'human' must be at most {MAX_GRADE}"
    if not isinstance(row.get("criterion", ""), str):
        return "'criterion' must be a string"
    return None


@dataclass(frozen=True)
class Agreement:
    n: int
    exact: float
    within_one: float
    weighted_kappa: float
    """NaN when kappa is undefined (e.g. both graders give every item the same grade)."""
    bias: float
    pass_agreement: float | None = None
    passes_bar: bool = False

    def as_dict(self) -> dict:
        d = asdict(self)
        if math.isnan(self.weighted_kappa):
            d["weighted_kappa"] = None  # NaN is not valid JSON
        return d


def _quadratic_kappa(a: Sequence[int], b: Sequence[int], levels: int) -> float:
    """Cohen's kappa with quadratic weights; NaN when no disagreement is expected by chance, so it is
    undefined. In the order of scikit-learn's `cohen_kappa_score`, whose last bits it keeps:
    `passes_bar` compares the result with a limit."""
    if any(not isinstance(g, (int, float, np.integer, np.bool_)) or g != int(g) for grades in (a, b) for g in grades):
        raise ValueError("grades must be whole numbers")
    k = operator.index(levels)  # a NumPy integer would overflow in its own width below
    first, second = (np.asarray([int(g) for g in grades], dtype=np.int64) for grades in (a, b))
    observed = np.bincount(first * k + second, minlength=k * k).reshape(k, k).astype(float)
    expected = np.outer(observed.sum(axis=0), observed.sum(axis=1)) / observed.sum()
    weights = np.subtract.outer(np.arange(k), np.arange(k)) ** 2.0
    chance = (weights * expected).sum()
    return float(1 - (weights * observed).sum() / chance) if chance else math.nan


def agreement(
    jev: Sequence[int],
    reference: Sequence[int],
    levels: int,
    *,
    pass_level: int | None = None,
    min_kappa: float = 0.70,
    min_pass_agreement: float = 0.95,
) -> Agreement:
    """How two graders of the same items agree. `levels` is at most `MAX_GRADE` + 1 (ValueError)."""
    if len(jev) != len(reference) or not jev:
        raise ValueError("need two non-empty sequences of the same length")
    if levels < 2 or any(not 0 <= x < levels for x in (*jev, *reference)):
        raise ValueError(f"levels must be >= 2 and every grade in [0, {levels})")
    if levels > MAX_GRADE + 1:
        raise ValueError(f"levels must be at most {MAX_GRADE + 1}")
    n = len(jev)
    kappa = _quadratic_kappa(jev, reference, levels)
    exact = sum(a == b for a, b in zip(jev, reference)) / n
    within_one = sum(abs(a - b) <= 1 for a, b in zip(jev, reference)) / n
    bias = sum(a - b for a, b in zip(jev, reference)) / n
    pass_agree = None
    if pass_level is not None:
        pass_agree = sum((a >= pass_level) == (b >= pass_level) for a, b in zip(jev, reference)) / n
    passes = (kappa >= min_kappa) and (pass_agree is None or pass_agree >= min_pass_agreement)
    return Agreement(
        n=n,
        exact=exact,
        within_one=within_one,
        weighted_kappa=kappa,
        bias=bias,
        pass_agreement=pass_agree,
        passes_bar=passes,
    )


def by_criterion(
    rows: Iterable[tuple[str, int, int]],
    levels: int,
    *,
    pass_level: int | None = None,
    min_kappa: float = 0.70,
) -> dict[str, Agreement]:
    """`agreement` of each criterion's rows, so more than `MAX_GRADE` + 1 `levels` is a ValueError; no rows is an empty dict."""
    groups: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
    for criterion, j, r in rows:
        groups[criterion][0].append(j)
        groups[criterion][1].append(r)
    return {
        c: agreement(j, r, levels, pass_level=pass_level, min_kappa=min_kappa)
        for c, (j, r) in sorted(groups.items())
    }
