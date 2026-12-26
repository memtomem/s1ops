"""Part E of bench/PROTOCOL.md: the accuracy of live answers, estimated without their labels.

Chunks of records are drawn with replacement from the scored fold of one case, evenly (`none`) or
with part D's two shifts. Every column estimates each chunk's accuracy, which the benchmark knows
from the labels. The score is the mean absolute error, in points.

s1ops is read through its public report: `expected_accuracy_cur` of a calibrated `audit_drift`.
The rival is NannyML's CBPE, imported only when it is measured. Neither sees a chunk's labels. The
review columns do: they are the accuracy of a random sample of the chunk, drawn here with NumPy
(`s1 policy sample` draws something else, the decisions a policy accepted).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence

import numpy as np

import s1ops as s1
from s1ops.contracts.records import Record, RecordError, parse_record
from s1ops.improve.calibrate import FitError

from bench.common import BenchInputError, Case
from bench.parts.drift import SHIFTS, weights

CHUNK = 500
REPEATS = 200
REVIEWS = (100, 200)
S1OPS = "s1ops"
CONSTANT = "fit accuracy"
CBPE = "cbpe"
FIELD = "expected_accuracy_cur"


def answers(P: np.ndarray) -> np.ndarray:
    """The class a record is judged by: the top one, the first of them on a tie, as in part D's
    `weights`, so a record drawn as wrongly answered is counted as wrong."""
    return P.argmax(1)


def calibrated_records(case: Case) -> list[Record]:
    """The scored rows, without their labels, through the temperature fitted on the fit fold, as
    `s1 apply` calibrates them."""
    try:
        fit = s1.fit_group(case.fit, method="temperature", split="fit")
        # As records with their line in the file: `apply_fits` takes plain rows from 0.26.0 on only, and numbers them anew.
        unlabeled = [
            parse_record({k: v for k, v in row.items() if k != "label"}, line)
            for row, line in zip(case.rows, case.score.lines, strict=True)
        ]
        return s1.apply_fits(unlabeled, [fit]).records
    except (FitError, RecordError) as error:
        raise BenchInputError(f"{case.name}: {error}") from None


def expected_accuracy(chunk: Sequence[Record]) -> float:
    """What a calibrated drift report says of `chunk` as its current side. The number is of that side
    alone, so the reference is one record and no permutation test is run."""
    (question,) = s1.audit_drift(chunk[:1], chunk, use_calib=True, psi_resamples=0)["questions"]
    if FIELD not in question:
        raise BenchInputError(f"s1ops {s1.__version__} at {s1.__file__} reports no {FIELD}: part E needs one that does, which no release up to 0.26.0 is")
    value = question[FIELD]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise BenchInputError(f"s1ops {s1.__version__} at {s1.__file__} gave {value!r} as {FIELD}, which is no accuracy")
    return value


def fit_side(case: Case) -> tuple[np.ndarray, np.ndarray]:
    """The fit fold's probabilities and labels in the scored fold's class order: each fold has the order
    of its own first row, and the first class of a tie depends on it."""
    column = [case.fit.classes.index(c) for c in case.score.classes]
    return case.fit.P[:, column], np.argsort(column)[case.fit.y]


def cbpe_estimates(case: Case, drawn: np.ndarray) -> np.ndarray:
    """NannyML's CBPE with its defaults: fitted on the fit fold's raw probabilities and labels, asked for
    the accuracy of each row of `drawn`, laid end to end as chunks of that size. It is given no label
    of a chunk. Two classes take its binary form whatever the primitive: 0.13.1 fails on two in the other."""
    import nannyml as nml
    import pandas as pd

    # Its own names for the classes: any text can be an option, and an array of text drops a trailing NUL.
    names = np.array([f"c{k}" for k in range(len(case.score.classes))])
    if len(names) == 2:
        kind = {"problem_type": "classification_binary", "y_pred_proba": "p"}
    else:
        kind = {"problem_type": "classification_multiclass", "y_pred_proba": {str(name): f"p_{name}" for name in names}}

    def columns(P: np.ndarray) -> dict[str, np.ndarray]:
        if len(names) == 2:
            return {"p": P[:, 1], "answer": answers(P)}
        return {**{f"p_{name}": P[:, k] for k, name in enumerate(names)}, "answer": names[answers(P)]}

    P, y = fit_side(case)
    reference = {**columns(P), "label": y if len(names) == 2 else names[y]}
    try:
        estimator = nml.CBPE(metrics=["accuracy"], y_pred="answer", y_true="label", chunk_size=drawn.shape[1], **kind)
        estimator.fit(pd.DataFrame(reference))
        result = estimator.estimate(pd.DataFrame(columns(case.score.P[drawn.ravel()])))
        values = np.asarray(result.filter(period="analysis").to_df()["accuracy", "value"], dtype=float)
    except Exception as error:  # its own exceptions, and those of what it calls, may not survive pickling
        raise BenchInputError(f"{case.name}: CBPE gave no estimate: {type(error).__name__}: {error}") from None
    if len(values) != len(drawn) or not np.isfinite(values).all():
        raise BenchInputError(f"{case.name}: CBPE gave {int(np.isfinite(values).sum())} estimates for {len(drawn)} chunks")
    return values


def measure(case: Case, *, shifts: Sequence[str] = SHIFTS, repeats: int = REPEATS, rivals: bool = True) -> list[dict]:
    """One row per shift and column: `{"case", "shift", "column", "errors", "mae", "bias"}`. `errors`
    holds each chunk's estimate minus its accuracy, in points and in order; `mae` is the mean of their
    absolute values and `bias` their mean."""
    chances = weights(case)
    records = calibrated_records(case)
    right = answers(case.score.P) == case.score.y
    P, y = fit_side(case)
    constant = float((answers(P) == y).mean())
    out = []
    for shift in shifts:
        rng = np.random.default_rng([7, SHIFTS.index(shift)])  # the first run's draws, in its order
        drawn = rng.choice(case.score.n, (repeats, CHUNK), p=chances[shift])
        accuracy = right[drawn].mean(1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # hundreds of chunks repeat the libraries' notices
            estimates = {S1OPS: np.array([expected_accuracy([records[i] for i in chunk]) for chunk in drawn])}
            estimates[CONSTANT] = np.full(repeats, constant)
            for m in REVIEWS:
                estimates[f"{m} reviews"] = np.array([right[chunk][rng.permutation(CHUNK)[:m]].mean() for chunk in drawn])
            if rivals:
                estimates[CBPE] = cbpe_estimates(case, drawn)
        for column, estimate in estimates.items():
            errors = 100 * (estimate - accuracy)
            out.append({"case": case.name, "shift": shift, "column": column, "errors": errors.tolist(),
                        "mae": float(np.abs(errors).mean()), "bias": float(errors.mean())})
    return out
