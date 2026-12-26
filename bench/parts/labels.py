"""Part C of bench/PROTOCOL.md: finding label errors.

Known labels of the scored fold are replaced by wrong ones, each tool ranks the records, and the
score is the share of the replaced labels among its top k, where k is the number replaced
(precision in percent, mean over the repeats). Only a label the benchmark replaced is a hit: a
label that was wrong before is unknown to it, so a tool that finds one is charged a miss.

The rival is cleanlab's `get_label_quality_scores`; it is imported only when a rival is measured,
so the s1ops columns run without it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

import s1ops as s1
from s1ops.improve.labelaudit import rank

from bench.common import BenchInputError, Case

RATES = (0.05, 0.10)
REPEATS = 50
FLIPS = ("random", "confusable")

# column -> (calibrated with the fitted temperature, the order: None is s1ops' own default, False by score alone)
S1OPS = {
    "s1ops": (False, None),
    "s1ops nobal": (False, False),
    "s1ops T": (True, None),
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
    proportional to the mean probability the model gives that class on records labeled t. The row
    of a class no scored record is labeled with is zeros: no label of that class is replaced."""
    P, y = case.score.P, case.score.y
    F = np.zeros((P.shape[1], P.shape[1]))
    labeled = np.unique(y)
    for t in labeled:
        F[t] = P[y == t].mean(0) + 1e-6
    np.fill_diagonal(F, 0)
    F[labeled] /= F[labeled].sum(1, keepdims=True)
    return F


def flip(rng: np.random.Generator, y: np.ndarray, k: int, n_classes: int, F: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """`k` labels of `y` replaced by another class: the rows chosen and the new labels. Without `F`
    the new label is any other class with equal chance; with it, a class drawn from `F`'s row of
    the old label. The rows are drawn first either way, so one repeat replaces the same rows."""
    chosen = rng.choice(len(y), k, replace=False)
    flipped = y.copy()
    if F is None:
        flipped[chosen] = (flipped[chosen] + rng.integers(1, n_classes, k)) % n_classes
    else:
        flipped[chosen] = [rng.choice(n_classes, p=F[t]) for t in flipped[chosen]]
    return chosen, flipped


def relabel(case: Case, y: np.ndarray) -> list[dict]:
    """The scored rows with the labels `y` names, as records for `rank`."""
    return [{**row, "label": case.score.classes[j]} for row, j in zip(case.rows, y)]


def s1ops_hits(relabeled: Sequence[dict], wrong: set, k: int, temperature: float | None, balance: bool | None) -> int:
    """How many of the first `k` records s1ops ranks are in `wrong`, a set of `(dataset, item_id)`:
    an id alone can name two items."""
    # Left out, not passed as None, which 0.26.0 and earlier would read as False.
    top = (rank(relabeled, temperature) if balance is None else rank(relabeled, temperature, balance=balance))[:k]
    return sum((flag.dataset, flag.item_id) in wrong for flag in top)


def cleanlab_hits(quality: Callable, items: Sequence, wrong: set, k: int, y: np.ndarray, P: np.ndarray, method: str) -> int:
    """The same for the `k` records cleanlab scores lowest; `items[i]` is row i's `(dataset, item_id)`."""
    top = np.argsort(quality(y, P, method=method), kind="stable")[:k]
    return sum(items[i] in wrong for i in top)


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
    n, n_classes = group.P.shape
    for rate in rates:
        if round(rate * n) < 1:
            raise BenchInputError(f"{case.name}: a rate of {rate} replaces no label of {n} scored records")
    temperature = temperature_of(case)
    F = confusable(case) if kind == "confusable" else None
    quality = _cleanlab_scores() if rivals else None
    scaled = tempered(group.P, temperature) if rivals else None
    columns = COLUMNS if rivals else tuple(S1OPS)
    out = []
    for rate in rates:
        k = round(rate * n)
        hits: dict[str, list[int]] = {column: [] for column in columns}
        for repeat in range(repeats):
            rng = np.random.default_rng([repeat, k])
            chosen, y = flip(rng, group.y, k, n_classes, F)
            wrong = {group.items[i] for i in chosen}
            relabeled = relabel(case, y)
            for column, (calibrated, balance) in S1OPS.items():
                hits[column].append(s1ops_hits(relabeled, wrong, k, temperature if calibrated else None, balance))
            if rivals:
                for column, (calibrated, method) in CLEANLAB.items():
                    hits[column].append(cleanlab_hits(quality, group.items, wrong, k, y, scaled if calibrated else group.P, method))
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
