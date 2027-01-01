"""Tests for evaluation metrics, calibration fitting, shadow comparison, and judge audit."""

from __future__ import annotations

import ast
import dataclasses
import math
import random
from pathlib import Path
from typing import Literal, NotRequired, get_overloads, get_type_hints

import numpy as np
import pytest
from pydantic import TypeAdapter

import s1ops
from s1ops.contracts.records import parse_record, select
from s1ops.eval.audit import AuditReport, BootstrapSettings, FittedAuditReport, MetricIntervals, ReliabilityRow, ReliabilityTables, audit_group
from s1ops.eval.compare import compare_records, holm, mcnemar_exact
from s1ops.eval.judge import MAX_GRADE, agreement, by_criterion
from s1ops.eval.metrics import Direction, EceFloor, EceFloors, PointMetrics, TieMass, brier, ece, ece_floor, log_loss, reliability, reliability_points, tie_mass
from s1ops.improve.calibrate import apply_to_record, fit_group, transform


def _make_overconfident_records(n: int = 80, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        z = rng.gauss(0.0, 1.2)
        p_true = 1.0 / (1.0 + math.exp(-z))
        y = rng.random() < p_true
        p_raw = 1.0 / (1.0 + math.exp(-z * 2.2))
        out.append(
            {
                "schema": "s1-record/1",
                "dataset": "synth",
                "item_id": f"it-{i}",
                "question_id": "q-abcdef0123456789",
                "primitive": "noul",
                "model_requested": "jev-1.13.0",
                "model_served": "jev-1.13.0",
                "p": round(p_raw, 6),
                "label": bool(y),
            }
        )
    return out


def test_metrics_ece_floor_and_tie_mass() -> None:
    scores = np.array([0.5] * 40 + [0.9] * 40, dtype=float)
    y = np.array([1, 0] * 20 + [1] * 36 + [0] * 4, dtype=int)
    P = np.column_stack([1.0 - scores, scores])

    assert brier("noul", P, y) < 0.25
    assert log_loss(P, y) < 0.70
    assert ece(scores, y.astype(float), bins=10, strategy="mass") >= 0.0

    tm = tie_mass(scores)
    assert tm["unique_values"] == 2
    assert tm["max_tie_count"] == 40

    fl = ece_floor(scores, bins=10, reps=100, seed=0)
    assert fl["mass"]["p95"] >= fl["mass"]["mean"] >= 0.0


def test_calibrate_temperature_reduces_nll_and_audits() -> None:
    raw_objs = _make_overconfident_records(100, seed=11)
    train_recs = [parse_record(o) for o in raw_objs[:60]]
    test_recs = [parse_record(o) for o in raw_objs[60:]]

    grp_train = select(train_recs).groups[0]
    fit = fit_group(grp_train, method="temperature", split="cal")
    assert fit.params["temperature"] > 1.1
    assert fit.nll_after <= fit.nll_before

    grp_test = select(test_recs).groups[0]
    after_P = transform(fit.method, fit.primitive, fit.params, grp_test.P)
    rep = audit_group(grp_test, bins=10, reps=50, seed=0, after=after_P)
    assert "after" in rep
    assert rep["after"]["log_loss"] <= rep["before"]["log_loss"]

    applied = apply_to_record(fit, test_recs[0])
    assert "calib" in applied and "p" in applied["calib"]


def _as(primitive: str, row: dict) -> dict:
    """An overconfident yes/no row as a two-option choice or a two-level score row."""
    if primitive == "noul":
        return row
    p, rest = row["p"], {k: v for k, v in row.items() if k not in ("p", "label")}
    names = ("no", "yes") if primitive == "choice" else ("0", "1")
    answer = names[p >= 0.5] if primitive == "choice" else int(p >= 0.5)
    label = names[row["label"]] if primitive == "choice" else int(row["label"])
    return {**rest, "primitive": primitive, primitive: answer, "label": label,
            "probabilities": {names[0]: 1 - p, names[1]: p}, "confidence": max(p, 1 - p)}


def _types(value: object) -> object:
    if isinstance(value, dict):
        return {k: _types(v) for k, v in value.items()}
    return [_types(v) for v in value] if isinstance(value, list) else type(value)


def _holds(kind: type, value: object) -> None:
    """`value` is a `kind` as declared, read by pydantic: every key, each value of its declared type, and equal
    all the way down once read, so no key it does not declare and nothing converted (an int where a float is
    declared is read as its float)."""
    adapter = TypeAdapter(kind)
    read = adapter.dump_python(adapter.validate_python(value, strict=True))
    assert read == value and _types(read) == _types(value)


METRICS = ("accuracy", "brier", "log_loss", "ece_width", "ece_mass", "confidence_gap")


def test_the_audit_report_s_types_are_the_ones_published() -> None:
    """What a caller's type checker reads. A field made wider here, such as `object`, would still hold
    every report, so the declarations themselves are written out."""
    report = {
        "question_id": str, "model_served": str, "primitive": str, "n": int, "splits": list[str], "bins": int,
        "bootstrap": BootstrapSettings, "before": PointMetrics, "before_ci": MetricIntervals, "direction": Direction | None,
        "ece_floor": EceFloors, "tie_mass": TieMass, "reliability": ReliabilityTables, "warnings": list[str],
    }
    fitted = {"after": PointMetrics, "after_ci": MetricIntervals, "delta_ci": MetricIntervals, "direction_after": Direction | None,
              "ece_floor_after": EceFloors, "tie_mass_after": TieMass, "reliability_after": ReliabilityTables}
    declared = {
        AuditReport: (report, set(report)), FittedAuditReport: (report | fitted, set(report | fitted)),
        PointMetrics: ({**dict.fromkeys(METRICS, float), "mae": NotRequired[float]}, set(METRICS)),
        MetricIntervals: (dict.fromkeys((*METRICS, "mae"), list[float]), set()),
        EceFloors: ({"width": EceFloor, "mass": EceFloor}, set()), EceFloor: ({"mean": float, "p95": float}, {"mean", "p95"}),
        ReliabilityTables: (dict.fromkeys(("width", "mass"), list[ReliabilityRow]), {"width", "mass"}),
        ReliabilityRow: (dict.fromkeys(("lo", "hi", "mean_score", "observed", "gap"), float) | {"n": int}, {"lo", "hi", "n", "mean_score", "observed", "gap"}),
        TieMass: ({"max_tie_value": float, "max_tie_count": int, "max_tie_share": float, "unique_values": int},
                  {"max_tie_value", "max_tie_count", "max_tie_share", "unique_values"}),
        BootstrapSettings: ({"reps": int, "seed": int, "level": float}, {"reps", "seed", "level"}),
    }
    for kind, (hints, required) in declared.items():
        assert get_type_hints(kind, include_extras=True) == hints, kind
        assert kind.__required_keys__ == required and kind.__optional_keys__ == set(hints) - required, kind
    assert Direction == Literal["over-confident", "under-confident", "no clear direction"]
    # What the function is declared to return: the first without `after`, the second with it.
    plain, with_after = (get_type_hints(o) for o in get_overloads(audit_group))
    assert (plain["after"], plain["return"], with_after["after"], with_after["return"]) == (type(None), AuditReport, np.ndarray, FittedAuditReport)
    assert get_type_hints(audit_group)["return"] == AuditReport | FittedAuditReport
    # Both are exported as every name is: at run time, and for a type checker under their own names.
    tree = ast.parse((Path(s1ops.__file__)).read_text(encoding="utf-8"))
    (block,) = [n for n in tree.body if isinstance(n, ast.If) and getattr(n.test, "id", None) == "TYPE_CHECKING"]
    bound = {a.asname or a.name: (i.module, a.name) for i in block.body if isinstance(i, ast.ImportFrom) for a in i.names}
    for name, kind in (("AuditReport", AuditReport), ("FittedAuditReport", FittedAuditReport)):
        assert getattr(s1ops, name) is kind and name in s1ops.__all__ and bound.get(name) == ("s1ops.eval.audit", name)


@pytest.mark.parametrize("primitive", ["noul", "choice", "score"])
@pytest.mark.parametrize("reps", [0, 20])
def test_every_audit_report_is_one(primitive, reps) -> None:
    rows = [{**_as(primitive, o), "split": "cal"} for o in _make_overconfident_records(60, seed=5)]
    group = select([parse_record(o) for o in rows]).groups[0]
    assert group.primitive == primitive
    softer = group.P ** 0.5 / (group.P ** 0.5).sum(axis=1, keepdims=True)
    plain, same, fitted = audit_group(group, reps=reps), audit_group(group, reps=reps, after=group.P), audit_group(group, reps=reps, after=softer)
    _holds(AuditReport, plain)
    for report in (same, fitted):
        _holds(FittedAuditReport, report)
        assert list(report)[:len(plain)] == list(plain)  # the first audit's keys, in its order, then the second's
    for report in (plain, same, fitted):
        assert report["splits"] == ["cal"] and all(type(w) is str for w in report["warnings"])
        assert (report["direction"] is None) == (reps == 0) == (report["before_ci"] == {}) == (report["ece_floor"] == {})
    metrics = {*METRICS, "mae"} if primitive == "score" else set(METRICS)
    assert set(plain["before"]) == set(fitted["after"]) == metrics
    assert {k: set(fitted[k]) for k in ("before_ci", "after_ci", "delta_ci")} == dict.fromkeys(("before_ci", "after_ci", "delta_ci"), metrics if reps else set())
    # A reliability table is the bins themselves, and a gap is the score's mean less the observed rate.
    for report, P in ((plain, group.P), (fitted, softer)):
        score, target = reliability_points(primitive, P, group.y)
        tables = report["reliability_after" if P is softer else "reliability"]
        for strategy in ("width", "mass"):
            bins = reliability(score, target, 10, strategy)
            assert bins and tables[strategy] == [
                {"lo": b.lo, "hi": b.hi, "n": b.n, "mean_score": b.mean_score, "observed": b.observed, "gap": b.mean_score - b.observed} for b in bins]
    if reps:
        # Each binning's floor is its own: the ECE of labels drawn from the scores, binned that way.
        score, _ = reliability_points(primitive, group.P, group.y)
        rng, drawn = np.random.default_rng(0), {"width": [], "mass": []}
        for _ in range(reps):
            target = (rng.random(len(score)) < score).astype(float)
            for strategy, values in drawn.items():
                values.append(ece(score, target, 10, strategy))
        assert drawn["width"] != drawn["mass"]
        assert plain["ece_floor"] == {k: {"mean": float(np.mean(v)), "p95": float(np.quantile(v, 0.95))} for k, v in drawn.items()}
    # Each after key holds its own side: the same probabilities change nothing, and other ones are audited as
    # their own group is (the bootstrap draws the same rows under one seed).
    assert same["after"] == plain["before"] and same["after_ci"] == plain["before_ci"] and same["direction_after"] == plain["direction"]
    assert all(pair == [0.0, 0.0] for pair in same["delta_ci"].values())
    alone = audit_group(dataclasses.replace(group, P=softer), reps=reps)
    assert fitted["before"] == plain["before"] and fitted["after"] != plain["before"]
    for after, before in (("after", "before"), ("after_ci", "before_ci"), ("direction_after", "direction"), ("ece_floor_after", "ece_floor"),
                          ("tie_mass_after", "tie_mass"), ("reliability_after", "reliability")):
        assert fitted[after] == alone[before], after
    if reps:
        assert any(pair != [0.0, 0.0] for pair in fitted["delta_ci"].values())


def test_shadow_compare_mcnemar_holm_and_judge() -> None:
    mc = mcnemar_exact([True] * 12 + [False] * 2, [False] * 12 + [True] * 2)
    assert mc["p"] < 0.02
    adj = holm({"q1": 0.01, "q2": 0.04, "q3": 0.20})
    assert adj["q1"] <= adj["q2"] <= adj["q3"]

    objs_a = _make_overconfident_records(30, seed=3)
    objs_b = [
        {
            **o,
            "model_requested": "kev-1.0",
            "model_served": "kev-1.0",
            "p": 0.55,
        }
        for o in objs_a
    ]
    cmp = compare_records(objs_a, objs_b)
    assert cmp["shared_pairs"] == 30
    assert len(cmp["questions"]) == 1

    jev_grades = [3, 1, 4, 2, 0]
    ref_grades = [3, 1, 3, 2, 1]
    ag = agreement(jev_grades, ref_grades, levels=5, pass_level=3)
    assert ag.n == 5
    assert ag.weighted_kappa > 0.5

    rows = [
        ("faithfulness", 3, 3),
        ("faithfulness", 1, 1),
        ("faithfulness", 4, 3),
        ("tone", 2, 2),
        ("tone", 0, 1),
    ]
    by_c = by_criterion(rows, levels=5, pass_level=2)
    assert "faithfulness" in by_c and "tone" in by_c


def test_judge_agreement_limits_the_levels() -> None:
    most = MAX_GRADE + 1
    assert most == 1001
    a, b = [0, 1, 2], [0, 1, 1]
    rows = [("tone", x, y) for x, y in zip(a, b)]
    assert by_criterion(rows, levels=most) == {"tone": agreement(a, b, levels=most)}
    for call in (lambda: agreement(a, b, levels=most + 1), lambda: by_criterion(rows, levels=most + 1)):
        with pytest.raises(ValueError, match="^levels must be at most 1001$"):
            call()
    assert by_criterion([], levels=most + 1) == {}
