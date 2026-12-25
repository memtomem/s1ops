"""Part D of bench/PROTOCOL.md: noticing that a stream of answers changed.

Both sides are drawn with replacement from the scored fold of one case: the reference evenly, the
current side evenly too (`none`, where an alert is a false alarm) or with some records likelier
than others (a shift, where an alert is a detection). The score is the share of repeats a tool
raises an alert in, in percent.

Every tool gives its verdict through its public API: s1ops by the `status` of `audit_drift`,
Evidently by the test of its `ValueDrift` metric, NannyML by the alerts of
`UnivariateDriftCalculator`. A rival is imported only when it is measured, and one at a time: each
has an environment of its own (bench/README.md).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence

import numpy as np

from s1ops.contracts.records import Record, RecordError, parse_record
from s1ops.monitor.drift import audit_drift

from bench.common import BenchInputError, Case

SIZES = (100, 300, 1000)
REPEATS = 500
SHIFTS = ("none", "low-conf", "errors")
# The columns each rival adds, its default line first.
RIVALS = {"evidently": ("evidently",), "nannyml": ("nannyml", "nannyml JS>0.1")}
# NannyML's default needs a record for each of its ten chunks.
FEWEST = {"evidently": 1, "nannyml": 10}


def scores_of(case: Case) -> np.ndarray:
    """What the rivals are given, one number per scored record: the number s1ops' drift compares,
    `p` for noul and the top probability otherwise."""
    group = case.score
    return group.P[:, 1] if group.primitive == "noul" else group.P.max(1)


def weights(case: Case) -> dict[str, np.ndarray]:
    """Each shift's chance of drawing each scored record. `low-conf`: records under the median top
    probability three times as likely (other inputs, calibration holds). `errors`: wrongly answered
    records twice as likely (accuracy falls, calibration breaks); the answer is the class with the
    top probability, the first of them on a tie."""
    group = case.score
    top = group.P.max(1)
    low, wrong = top < np.median(top), group.P.argmax(1) != group.y
    for shift, likelier in (("low-conf", low), ("errors", wrong)):
        if likelier.all() or not likelier.any():
            raise BenchInputError(f"{case.name}: the {shift} shift would draw every scored record with one chance, so it is no shift")
    out = {"none": np.ones(group.n), "low-conf": np.where(low, 3.0, 1.0), "errors": np.where(wrong, 2.0, 1.0)}
    return {shift: w / w.sum() for shift, w in out.items()}


def s1ops_alert(reference: Sequence[Record], current: Sequence[Record]) -> bool:
    (question,) = audit_drift(reference, current)["questions"]
    return question["status"] != "OK"


def _evidently() -> list[Callable[[np.ndarray, np.ndarray], bool]]:
    import pandas as pd
    from evidently import Report
    from evidently.metrics import ValueDrift

    def default(x: np.ndarray, y: np.ndarray) -> bool:
        report = Report([ValueDrift(column="score")], include_tests=True)
        (test,) = report.run(pd.DataFrame({"score": y}), pd.DataFrame({"score": x})).dict()["tests"]
        status = test["status"].value
        if status not in ("SUCCESS", "FAIL"):
            raise BenchInputError(f"Evidently's drift test gave no verdict: {status}")
        return status == "FAIL"

    return [default]


def _nannyml() -> list[Callable[[np.ndarray, np.ndarray], bool]]:
    import nannyml as nml
    import pandas as pd
    from nannyml.exceptions import CalculatorException

    def alert(x: np.ndarray, y: np.ndarray, **options) -> bool:
        calculator = nml.UnivariateDriftCalculator(column_names=["score"], continuous_methods=["jensen_shannon"], **options)
        try:
            result = calculator.fit(pd.DataFrame({"score": x})).calculate(pd.DataFrame({"score": y}))
        except CalculatorException as error:
            raise BenchInputError(f"NannyML gave no verdict: {error}") from None
        chunks = list(result.filter(period="analysis").to_df()["score", "jensen_shannon", "alert"])
        # A chunk it failed to compute is NaN there, which is no verdict and not a quiet one.
        if not chunks or any(pd.isna(chunk) for chunk in chunks):
            raise BenchInputError("NannyML gave no verdict for a chunk of the current side")
        return any(chunks)

    # Its default: both sides in ten chunks (a size ten does not divide makes more), and an alert in any chunk of the current side counts.
    # The second line: the current side whole, against a constant.
    whole = {"chunk_number": 1, "thresholds": {"jensen_shannon": nml.thresholds.ConstantThreshold(upper=0.1)}}
    return [alert, lambda x, y: alert(x, y, **whole)]


def rival_alerts(rival: str) -> dict[str, Callable[[np.ndarray, np.ndarray], bool]]:
    """column -> whether that rival raises an alert for (reference scores, current scores)."""
    return dict(zip(RIVALS[rival], {"evidently": _evidently, "nannyml": _nannyml}[rival](), strict=True))


def records_of(case: Case) -> list[Record]:
    """The scored rows as records. `audit_drift` checks a stored `calib` even when it compares raw
    probabilities, so one it would refuse is refused here, by its line in the file and as an error
    a worker process can hand back (a `RecordError` of s1ops 0.25.0 or earlier does not survive pickling).

    Each record is given the model that answered as the one requested: `audit_drift` warns of any other
    name on the current side whatever the scores are, and a repeat that drew one would count as an alert."""
    try:
        for row, line in zip(case.rows, case.score.lines, strict=True):
            parse_record(row, line, use_calib=True)
        return [
            parse_record({**row, "model_requested": row["model_served"]}, line)
            for row, line in zip(case.rows, case.score.lines, strict=True)
        ]
    except RecordError as error:
        raise BenchInputError(f"{case.name}: {error}") from None


def draw(rng: np.random.Generator, n: int, chances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows of one repeat's two sides: the reference is drawn first, evenly."""
    return rng.integers(0, len(chances), n), rng.choice(len(chances), n, p=chances)


def measure(
    case: Case,
    *,
    sizes: Sequence[int] = SIZES,
    repeats: int = REPEATS,
    rival: str | None = "evidently",
) -> list[dict]:
    """One row per size, shift and column: `{"case", "n", "shift", "column", "alerts", "rate"}`.
    `alerts` holds each repeat's verdict in order, 1 for an alert; `rate` is their share in percent."""
    if rival and min(sizes) < FEWEST[rival]:
        raise BenchInputError(f"{rival} needs at least {FEWEST[rival]} records per side, got a size of {min(sizes)}")
    chances = weights(case)
    scores = scores_of(case)
    records = records_of(case)
    rivals = rival_alerts(rival) if rival else {}
    out = []
    for n in sizes:
        for number, shift in enumerate(SHIFTS):
            alerts: dict[str, list[int]] = {column: [] for column in ("s1ops", *rivals)}
            rng = np.random.default_rng([n, number])
            for _ in range(repeats):
                reference, current = draw(rng, n, chances[shift])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # thousands of runs repeat the libraries' notices
                    alerts["s1ops"].append(int(s1ops_alert([records[i] for i in reference], [records[i] for i in current])))
                    for column, alert in rivals.items():
                        alerts[column].append(int(alert(scores[reference], scores[current])))
            for column, raised in alerts.items():
                out.append({"case": case.name, "n": n, "shift": shift, "column": column, "alerts": raised, "rate": 100 * float(np.mean(raised))})
    return out
