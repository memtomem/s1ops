"""Did accuracy fall? An estimate for the current answers, learned from the reference side's labels.

A small logistic model learns, from the labeled reference answers of one model, how likely an answer is right
given its probabilities and the option it names. The current answers are then scored by that model; none of
their labels is read. `audit_drift` reports the outcome per question and model and does nothing with it.

The rule and its constants were frozen before the final test in `docs/REFERENCE.md` (2026-12-31): do not tune them on its
files, and test again, on others, after a change.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from s1ops.contracts._validation import TypedDict

FOLDS = 5
RIDGE = 3.0
MIN_DROP = 0.015
"""A smaller estimated drop is never a suspicion."""
Z_LIMIT = 1.959963984540054
KS_ALPHA = 0.025
"""Each limit is 2.5 % on its own (z one-sided), so about 5 % false alarms together when nothing changed. The one on
z is an approximation; `docs/REFERENCE.md` has what was measured."""
MIN_REF_LABELED = 300
"""The fewest labeled reference answers the rule was measured with."""
MAX_LEFT_OUT = 0.2
"""The largest share of either side's answers that may name an option no reference label names. Nothing is known of
them, so with more, a model that answers such an option ever more often would look as good as before. A fifth is
the furthest that was tested."""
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
    """The drop over its standard error; `None` when all the estimates, of both sides, are equal to within 1e-12."""


class AccuracyDropLimits(TypedDict):
    """The limits `accuracy_drop` was judged by: this module's constants."""

    min_drop: float
    z: float
    ks_alpha: float
    min_ref_labeled: int
    min_ref_labeled_per_option: float
    max_left_out: float
    min_cur: int


def limits() -> AccuracyDropLimits:
    """The report's `accuracy_drop` block."""
    return {
        "min_drop": MIN_DROP, "z": Z_LIMIT, "ks_alpha": KS_ALPHA,
        "min_ref_labeled": MIN_REF_LABELED, "min_ref_labeled_per_option": MIN_REF_PER_OPTION,
        "max_left_out": MAX_LEFT_OUT, "min_cur": MIN_CUR,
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
    """Ridge logistic regression: is the answer right? From the features, and an effect of the option answered
    that starts at none, so an option seen seldom, or never, says little or nothing."""

    def __init__(self, features: np.ndarray, answers: np.ndarray, right: np.ndarray, n_options: int) -> None:
        self.low, self.high = features.min(axis=0), features.max(axis=0)
        self.mean, self.scale = features.mean(axis=0), features.std(axis=0) + 1e-6
        x = self._inputs(features)
        penalty = np.full(x.shape[1], RIDGE)
        penalty[-1] = 1e-6

        def by_option(values: np.ndarray) -> np.ndarray:
            return np.bincount(answers, values, minlength=n_options)

        def loss(w: np.ndarray, u: np.ndarray) -> float:
            z = x @ w + u[answers]
            with np.errstate(under="ignore"):  # a sure answer's term is 0, also for a caller that raises on underflow
                terms = np.logaddexp(0, z)
            return float(terms.sum() - right @ z + (penalty @ w**2 + RIDGE * u @ u) / 2)

        # Newton's method. The options' block of the Hessian is diagonal, so it is eliminated: the cost grows with
        # the rows and the options, not their product. A full step can overshoot when nearly every answer is
        # right, so one that makes the loss worse (by more than rounding) is halved until it does not.
        w, u = np.zeros(x.shape[1]), np.zeros(n_options)
        w[-1] = _logit(np.clip(right.mean(), 0.02, 0.98))
        now = loss(w, u)
        for _ in range(100):
            q = _sigmoid(x @ w + u[answers])
            v = q * (1 - q) + 1e-9
            slope_w, slope_u = x.T @ (right - q) - penalty * w, by_option(right - q) - RIDGE * u
            diagonal = by_option(v) + RIDGE
            cross = np.column_stack([by_option(v * column) for column in x.T])
            shared = cross / diagonal[:, None]
            step_w = np.linalg.solve((x * v[:, None]).T @ x + np.diag(penalty) - cross.T @ shared, slope_w - shared.T @ slope_u)
            step_u = slope_u / diagonal - shared @ step_w
            size = max(np.abs(step_w).max(), np.abs(step_u).max())
            while (after := loss(w + step_w, u + step_u)) > now + 1e-9 * (1 + abs(now)) and size >= 1e-6:
                step_w, step_u, size = step_w / 2, step_u / 2, size / 2
            w, u, now = w + step_w, u + step_u, after
            if size < 1e-6:
                break
        self.w, self.u = w, u

    def _inputs(self, features: np.ndarray) -> np.ndarray:
        scaled = (np.clip(features, self.low, self.high) - self.mean) / self.scale
        return np.column_stack([scaled, np.ones(len(features))])

    def __call__(self, features: np.ndarray, answers: np.ndarray) -> np.ndarray:
        return _sigmoid(self._inputs(features) @ self.w + self.u[answers])


def named_options(labels: np.ndarray, n_options: int) -> np.ndarray:
    """Which options some reference label names. Whether an answer of another one is ever right is unknown, so
    such reference answers are not learned from, only scored."""
    return np.bincount(labels, minlength=n_options) > 0


def estimate_drop(ref_probs: np.ndarray, ref_labels: np.ndarray, cur_probs: np.ndarray, ks_p: float, noul: bool = False) -> Estimate:
    """The estimate and the rule, for one model's answers to one question.

    Rows are answers and columns options, the same on both sides; labels are column numbers.
    `noul` says that the two columns are false and true (`answers_of`).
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
        model = _RightModel(features[~held], answers[~held], right[~held], len(named))
        held_out[held] = model(features[held], answers[held])
        left_out.append(model(ref_features[~keep], ref_answers[~keep]))
        cur.append(model(cur_features, cur_answers))
    ref, now = np.concatenate([held_out, np.mean(left_out, axis=0)]), np.mean(cur, axis=0)
    accuracy_ref, accuracy_cur = float(ref.mean()), float(now.mean())
    drop = accuracy_ref - accuracy_cur
    # Under "nothing changed" both sides have one spread, so it is taken from both. A few current answers alone can
    # hold none of a rare kind, and then look surer of their mean than they are.
    both = np.concatenate([ref, now])
    error = float(np.sqrt(both.var(ddof=1) * (1 / len(ref) + 1 / len(now))))
    z = drop / error if np.ptp(both) > 1e-12 else None
    suspected = z is not None and drop >= MIN_DROP and (z >= Z_LIMIT or ks_p <= KS_ALPHA)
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
