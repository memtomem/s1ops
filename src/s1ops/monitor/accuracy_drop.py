"""Did accuracy fall? An estimate for the current answers, learned from the reference side's labels.

A small logistic model learns, from the labeled reference answers of one model, how likely an answer is right
given its probabilities and the option it names. The current answers are then scored by that model; none of
their labels is read. `audit_drift` reports the outcome per question and model and does nothing with it.

The rule and its constants were frozen before the final test in `docs/REFERENCE.md`: do not tune them on those
files again. One thing changed after it: a reference answer whose option no label names is scored too, as a current
one is, since leaving it out of one side alone made an unchanged file look worse than itself.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

FOLDS = 5
RIDGE = 3.0
SMOOTHING = 10.0
"""An option's accuracy on the reference counts as many answers more, at the overall accuracy."""
MIN_DROP = 0.015
"""A smaller estimated drop is never a suspicion."""
Z_LIMIT = 1.959963984540054
KS_ALPHA = 0.025
"""The limits on z (one-sided 2.5 %) and on the KS p add up to at most 5 % false alarms when nothing changed."""
MIN_REF_LABELED = 300
"""The fewest labeled reference answers the rule was measured with."""
MIN_REF_LEARNED = 240
"""Of them, the fewest whose option some label names: the test with a fifth of the topics missing from the reference."""
MIN_REF_PER_OPTION = 3.75
"""The fewest labeled reference answers for each option of the question. With fewer, an answer is often of an
option only its own label names, so the answers learned from are right more often than the current ones: at 300
answers over 150 options, simulations without any change suspected a drop in up to 17 % of draws."""
MIN_CUR = 100
"""The fewest current answers; the final test had 300 or more."""

_EPS = 1e-3


@dataclass(frozen=True)
class Estimate:
    drop_suspected: bool
    accuracy_ref: float
    accuracy_cur: float
    drop: float
    z: float | None
    """The drop over its standard error; `None` when the estimates of each side are all equal."""


def limits() -> dict[str, Any]:
    """The report's `accuracy_drop` block."""
    return {
        "min_drop": MIN_DROP, "z": Z_LIMIT, "ks_alpha": KS_ALPHA,
        "min_ref_labeled": MIN_REF_LABELED, "min_ref_labeled_per_option": MIN_REF_PER_OPTION,
        "min_ref_learned": MIN_REF_LEARNED, "min_cur": MIN_CUR,
    }  # fmt: skip


def answers_of(probs: np.ndarray, noul: bool) -> np.ndarray:
    """Each row's answer, as a column number: its largest probability, the first of a tie. A noul `p` of exactly
    0.5 is true, as in `s1 audit` and the gate."""
    return (probs[:, 1] >= 0.5).astype(int) if noul else probs.argmax(axis=1)


def _logit(p: Any) -> Any:
    return np.log(p / (1 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def _features(probs: np.ndarray) -> np.ndarray:
    """Log-odds of the top probability, its log gap to the second, and the entropy."""
    s = np.sort(probs, axis=1)
    top, second = s[:, -1], s[:, -2]
    return np.column_stack([
        np.log(top + _EPS) - np.log(1 - top + _EPS),
        np.log(top + _EPS) - np.log(second + _EPS),
        -(probs * np.log(probs + 1e-9)).sum(axis=1),
    ])


class _RightModel:
    """Ridge logistic regression: is the answer right? The option answered enters as its own accuracy,
    smoothed, and without the answer itself while fitting."""

    def __init__(self, features: np.ndarray, answers: np.ndarray, right: np.ndarray, named: np.ndarray) -> None:
        n = np.bincount(answers, minlength=len(named))
        n_right = np.bincount(answers, right, minlength=len(named))
        p = np.clip(right.mean(), 0.02, 0.98)
        self.named = named
        self.option = _logit(np.clip((n_right + SMOOTHING * p) / (n + SMOOTHING), 0.02, 0.98))
        others = (n_right[answers] - right + SMOOTHING * p) / (n[answers] - 1 + SMOOTHING)
        x = np.column_stack([features, _logit(np.clip(others, 0.02, 0.98))])
        self.mean, self.scale = x.mean(axis=0), x.std(axis=0) + 1e-6
        self.low, self.high = x.min(axis=0), x.max(axis=0)
        x = np.column_stack([(x - self.mean) / self.scale, np.ones(len(x))])
        penalty = RIDGE * np.eye(x.shape[1])
        penalty[-1, -1] = 1e-6
        w = np.zeros(x.shape[1])
        w[-1] = _logit(p)

        def loss(w: np.ndarray) -> float:
            z = x @ w
            return float(np.logaddexp(0, z).sum() - right @ z + w @ penalty @ w / 2)

        # Newton's method. A full step can overshoot when nearly every answer is right, so one that makes the
        # loss worse (by more than rounding) is halved until it does not.
        now = loss(w)
        for _ in range(100):
            q = _sigmoid(x @ w)
            hessian = (x * (q * (1 - q) + 1e-9)[:, None]).T @ x + penalty
            step = np.linalg.solve(hessian, x.T @ (right - q) - penalty @ w)
            while (after := loss(w + step)) > now + 1e-9 * (1 + abs(now)) and np.abs(step).max() >= 1e-6:
                step = step / 2
            w, now = w + step, after
            if np.abs(step).max() < 1e-6:
                break
        self.w = w

    def __call__(self, features: np.ndarray, answers: np.ndarray) -> np.ndarray:
        x = np.clip(np.column_stack([features, self.option[answers]]), self.low, self.high)
        x[~self.named[answers], -1] = self.mean[-1]  # an option no reference label names says nothing
        return _sigmoid(((x - self.mean) / self.scale) @ self.w[:-1] + self.w[-1])


def named_options(labels: np.ndarray, n_options: int) -> np.ndarray:
    """Which options some reference label names. Whether an answer of another one is ever right is unknown, so
    such reference answers are not learned from, only scored."""
    return np.bincount(labels, minlength=n_options) > 0


def estimate_drop(ref_probs: np.ndarray, ref_labels: np.ndarray, cur_probs: np.ndarray, ks_p: float, noul: bool = False) -> Estimate:
    """The estimate and the rule, for one model's answers to one question.

    Rows are answers and columns options, the same on both sides; labels are column numbers.
    `noul` says that the two columns are false and true (`answers_of`). The final test took a noul `p` of exactly
    0.5 as false; every other row is answered as it was there.
    `ks_p` is the Kolmogorov-Smirnov p of the two sides' drift scores. A reference answer is scored by the
    model of the folds that did not hold it; a current one, and a reference one that no fold holds because no
    label names its option, by the mean of the five. The folds are drawn by
    position from a fixed seed, so the same rows in the same order give the same numbers."""
    ref_answers, cur_answers = answers_of(ref_probs, noul), answers_of(cur_probs, noul)
    named = named_options(ref_labels, ref_probs.shape[1])
    keep = named[ref_answers]
    ref_features = _features(ref_probs)
    features, answers = ref_features[keep], ref_answers[keep]
    right = (answers == ref_labels[keep]).astype(float)
    fold = np.random.default_rng(0).permutation(len(right)) % FOLDS
    held_out, left_out, cur = np.empty(len(right)), [], []
    cur_features = _features(cur_probs)
    for k in range(FOLDS):
        held = fold == k
        model = _RightModel(features[~held], answers[~held], right[~held], named)
        held_out[held] = model(features[held], answers[held])
        left_out.append(model(ref_features[~keep], ref_answers[~keep]))
        cur.append(model(cur_features, cur_answers))
    ref, now = np.concatenate([held_out, np.mean(left_out, axis=0)]), np.mean(cur, axis=0)
    accuracy_ref, accuracy_cur = float(ref.mean()), float(now.mean())
    drop = accuracy_ref - accuracy_cur
    error = float(np.sqrt(ref.var(ddof=1) / len(ref) + now.var(ddof=1) / len(now)))
    z = drop / error if error > 0 else None
    suspected = drop >= MIN_DROP and (z is None or z >= Z_LIMIT or ks_p <= KS_ALPHA)
    return Estimate(suspected, accuracy_ref, accuracy_cur, drop, z)


def same_options(classes: Sequence[Any], names: Iterable[Sequence[Any]]) -> bool:
    """Whether every row has exactly the options `classes`, in any order. Checked before `option_matrix`, whose
    size is the rows times the options: one odd record with thousands would otherwise be paid for by all."""
    first, wanted = tuple(classes), set(classes)
    return all(tuple(n) == first or (len(n) == len(first) and set(n) == wanted) for n in names)


def option_matrix(classes: Sequence[Any], rows: Sequence[tuple[Sequence[Any], Sequence[float]]]) -> np.ndarray:
    """The rows' probabilities by option, in the order of `classes`, which every row has (`same_options`)."""
    out = np.empty((len(rows), len(classes)))
    first = tuple(classes)
    for i, (names, probs) in enumerate(rows):
        if tuple(names) == first:
            out[i] = probs
        else:
            by_name = dict(zip(names, probs))
            out[i] = [by_name[c] for c in first]
    return out
