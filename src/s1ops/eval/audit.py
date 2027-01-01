"""Audit one group: point metrics, bootstrap intervals, tie-mass, reliability tables, and before/after a fit."""

from typing import cast, overload

import numpy as np

from s1ops.contracts.records import Group
from s1ops.eval.metrics import (
    MIN_PER_BIN,
    Direction,
    EceFloors,
    PointMetrics,
    TieMass,
    TypedDict,
    bootstrap,
    direction,
    ece_floor,
    point_metrics,
    reliability,
    reliability_points,
    tie_mass,
)


class BootstrapSettings(TypedDict):
    reps: int
    seed: int
    level: float


class MetricIntervals(TypedDict, total=False):
    """A `[low, high]` pair per metric of `PointMetrics`. A report made without a bootstrap holds none."""

    accuracy: list[float]
    brier: list[float]
    log_loss: list[float]
    ece_width: list[float]
    ece_mass: list[float]
    confidence_gap: list[float]
    mae: list[float]


class ReliabilityRow(TypedDict):
    """One bin of a reliability table. `gap` is `mean_score - observed`."""

    lo: float
    hi: float
    n: int
    mean_score: float
    observed: float
    gap: float


class ReliabilityTables(TypedDict):
    """The bins that hold a record, by binning."""

    width: list[ReliabilityRow]
    mass: list[ReliabilityRow]


class AuditReport(TypedDict):
    """What `audit_group` returns without `after`, and with `FittedAuditReport` one entry of `s1 audit`'s `groups`.

    With `reps=0` there is no bootstrap: `before_ci` and `ece_floor` are empty and `direction` is `None`."""

    question_id: str
    model_served: str
    primitive: str
    n: int
    splits: list[str]
    bins: int
    bootstrap: BootstrapSettings
    before: PointMetrics
    before_ci: MetricIntervals
    direction: Direction | None
    ece_floor: EceFloors
    tie_mass: TieMass
    reliability: ReliabilityTables
    warnings: list[str]


class FittedAuditReport(AuditReport):
    """What `audit_group` returns with `after`: the same audit of the probabilities given, beside the first one.
    `delta_ci` holds the intervals of after minus before."""

    after: PointMetrics
    after_ci: MetricIntervals
    delta_ci: MetricIntervals
    direction_after: Direction | None
    ece_floor_after: EceFloors
    tie_mass_after: TieMass
    reliability_after: ReliabilityTables


def _tables(primitive: str, P: np.ndarray, y: np.ndarray, bins: int) -> ReliabilityTables:
    score, target = reliability_points(primitive, P, y)

    def rows(strategy: str) -> list[ReliabilityRow]:
        return [
            ReliabilityRow(lo=b.lo, hi=b.hi, n=b.n, mean_score=b.mean_score, observed=b.observed, gap=b.gap)
            for b in reliability(score, target, bins, strategy)
        ]

    return {"width": rows("width"), "mass": rows("mass")}


def _floor(primitive: str, P: np.ndarray, y: np.ndarray, bins: int, reps: int, seed: int) -> EceFloors:
    score, _ = reliability_points(primitive, P, y)
    return ece_floor(score, bins, reps, seed) if reps else {}


@overload
def audit_group(group: Group, *, bins: int = 10, reps: int = 1000, seed: int = 0, after: None = None) -> AuditReport: ...
@overload
def audit_group(group: Group, *, bins: int = 10, reps: int = 1000, seed: int = 0, after: np.ndarray) -> FittedAuditReport: ...
def audit_group(
    group: Group,
    *,
    bins: int = 10,
    reps: int = 1000,
    seed: int = 0,
    after: np.ndarray | None = None,
) -> AuditReport | FittedAuditReport:
    levels = list(group.classes) if group.primitive == "score" else None
    P, y, prim = group.P, group.y, group.primitive
    score_before, _ = reliability_points(prim, P, y)

    def stat(idx: np.ndarray) -> dict[str, float]:
        before = cast(dict[str, float], point_metrics(prim, P[idx], y[idx], bins, levels))
        out = {f"before.{k}": v for k, v in before.items()}
        if after is not None:
            post = cast(dict[str, float], point_metrics(prim, after[idx], y[idx], bins, levels))
            out.update({f"after.{k}": v for k, v in post.items()})
            out.update({f"delta.{k}": post[k] - before[k] for k in post})
        return out

    ci = bootstrap(stat, group.n, reps, seed) if reps else {}

    def section(prefix: str) -> MetricIntervals:
        return cast(MetricIntervals, {k.split(".", 1)[1]: list(v) for k, v in ci.items() if k.startswith(prefix + ".")})

    warnings = []
    if group.n < MIN_PER_BIN * bins:
        warnings.append(
            f"n={group.n} is below {MIN_PER_BIN}x{bins} bins: ECE is biased upward and the reliability table is noisy; "
            f"compare against ece_floor"
        )
    ties = tie_mass(score_before)
    if ties["max_tie_count"] >= max(10, int(0.15 * group.n)):
        warnings.append(
            f"tie cluster: {ties['max_tie_count']}/{group.n} ({ties['max_tie_share']:.1%}) answers tied at {ties['max_tie_value']:.4g}"
        )

    before = point_metrics(prim, P, y, bins, levels)
    out: AuditReport = {
        "question_id": group.question_id,
        "model_served": group.model_served,
        "primitive": prim,
        "n": group.n,
        "splits": sorted({s for s in group.splits if s is not None}),
        "bins": bins,
        "bootstrap": {"reps": reps, "seed": seed, "level": 0.95},
        "before": before,
        "before_ci": section("before"),
        "direction": direction(ci["before.confidence_gap"]) if ci else None,
        "ece_floor": _floor(prim, P, y, bins, reps, seed),
        "tie_mass": ties,
        "reliability": _tables(prim, P, y, bins),
        "warnings": warnings,
    }
    if after is None:
        return out
    score_after, _ = reliability_points(prim, after, y)
    return {
        **out,
        "after": point_metrics(prim, after, y, bins, levels),
        "after_ci": section("after"),
        "delta_ci": section("delta"),
        "direction_after": direction(ci["after.confidence_gap"]) if ci else None,
        "ece_floor_after": _floor(prim, after, y, bins, reps, seed),
        "tie_mass_after": tie_mass(score_after),
        "reliability_after": _tables(prim, after, y, bins),
    }
