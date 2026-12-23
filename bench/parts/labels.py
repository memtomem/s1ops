"""Part C of bench/PROTOCOL.md: finding label errors.

Known labels of the scored fold are replaced by wrong ones, each tool ranks the records, and the
score is the share of the replaced labels among its top k, where k is the number replaced
(precision in percent, mean over the repeats). Labels that were already wrong count as misses for
every tool.

The rival is cleanlab's `get_label_quality_scores`; it is imported only when a rival is measured,
so the s1ops columns run without it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

import s1ops as s1
from s1ops.improve.labelaudit import rank

from bench.common import Case

RATES = (0.05, 0.10)
REPEATS = 50
FLIPS = ("random", "confusable")

# column -> (calibrated with the fitted temperature, class-balanced order)
S1OPS = {
    "s1ops": (False, True),
    "s1ops nobal": (False, False),
    "s1ops T": (True, True),
    "s1ops T nobal": (True, False),
}
# column -> (on the temperature-scaled probabilities, cleanlab's method)
CLEANLAB = {
    "cl self": (False, "self_confidence"),
    "cl margin": (False, "normalized_margin"),
    "cl T self": (True, "self_confidence"),
    "cl T margin": (True, "normalized_margin"),
}
COLUMNS = (*S1OPS, *CLEANLAB)


def temperature_of(case: Case) -> float:
    return s1.fit_group(case.fit, method="temperature", split="fit").params["temperature"]


def tempered(P: np.ndarray, temperature: float) -> np.ndarray:
    """`P` scaled by a temperature, for the rival: s1ops scales its own records inside `rank`."""
    logits = np.log(np.clip(P, 1e-6, 1)) / temperature
    Q = np.exp(logits - logits.max(1, keepdims=True))
    return Q / Q.sum(1, keepdims=True)


def confusable(case: Case) -> np.ndarray:
    """Row t: the probability of each other class as the wrong label of a record whose label is t,
    proportional to the mean probability the model gives that class on records labeled t."""
    P, y = case.score.P, case.score.y
    F = np.array([P[y == t].mean(0) + 1e-6 for t in range(P.shape[1])])
    np.fill_diagonal(F, 0)
    return F / F.sum(1, keepdims=True)


def flip(rng: np.random.Generator, y: np.ndarray, k: int, kind: str, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`k` labels of `y` replaced by another class: the rows chosen and the new labels. The rows are
    drawn first under either kind, so one repeat replaces the same rows' labels in both."""
    n_classes = len(F)
    chosen = rng.choice(len(y), k, replace=False)
    flipped = y.copy()
    if kind == "random":
        flipped[chosen] = (flipped[chosen] + rng.integers(1, n_classes, k)) % n_classes
    else:
        flipped[chosen] = [rng.choice(n_classes, p=F[t]) for t in flipped[chosen]]
    return chosen, flipped


def _cleanlab_scores() -> Callable:
    from cleanlab.rank import get_label_quality_scores

    return get_label_quality_scores


def measure(
    case: Case,
    kind: str = "random",
    *,
    rates: Sequence[float] = RATES,
    repeats: int = REPEATS,
    rivals: bool = True,
) -> list[dict]:
    """One row per rate and column: `{"case", "flips", "rate", "k", "column", "hits", "precision"}`.
    `hits` is the number of replaced labels in the top k of each repeat, in order; `precision` is
    their mean share in percent."""
    if kind not in FLIPS:
        raise ValueError(f"flips must be one of {FLIPS}, got {kind!r}")
    group = case.score
    n = group.n
    temperature = temperature_of(case)
    F = confusable(case)
    quality = _cleanlab_scores() if rivals else None
    scaled = tempered(group.P, temperature) if rivals else None
    columns = COLUMNS if rivals else tuple(S1OPS)
    out = []
    for rate in rates:
        k = round(rate * n)
        hits: dict[str, list[int]] = {column: [] for column in columns}
        for repeat in range(repeats):
            rng = np.random.default_rng([repeat, k])
            chosen, y = flip(rng, group.y, k, kind, F)
            # An item is `(dataset, item_id)`: an id alone can name two.
            wrong = {group.items[i] for i in chosen}
            relabeled = [{**row, "label": group.classes[j]} for row, j in zip(case.rows, y)]
            for column, (calibrated, balance) in S1OPS.items():
                top = rank(relabeled, temperature if calibrated else None, balance=balance)[:k]
                hits[column].append(sum((flag.dataset, flag.item_id) in wrong for flag in top))
            if rivals:
                for column, (calibrated, method) in CLEANLAB.items():
                    scores = quality(y, scaled if calibrated else group.P, method=method)
                    top = np.argsort(scores, kind="stable")[:k]
                    hits[column].append(sum(group.items[i] in wrong for i in top))
        for column in columns:
            out.append(
                {
                    "case": case.name,
                    "flips": kind,
                    "rate": rate,
                    "k": k,
                    "column": column,
                    "hits": hits[column],
                    # Each repeat's share first, then the mean, then percent: another order of the
                    # same arithmetic can differ in the last bit.
                    "precision": 100 * float(np.mean([h / k for h in hits[column]])),
                }
            )
    return out
