"""The typed dictionaries the SDK's reports are: each declaration as published, and real reports read as it."""

import ast
import inspect
import json
import random
import sqlite3
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, NotRequired, get_args, get_overloads, get_type_hints

import numpy as np
import pytest

import s1ops as s1
from s1ops.contracts.records import ModelMismatch, SelectionCounts, read_records, select
from s1ops.contracts.snapshots import BackupDetails
from s1ops.contracts.store import (
    AnalysisBin,
    AnalysisPeriod,
    DecisionStore,
    LoggedCall,
    StoreAnalysis,
    StoredDataset,
    StoreDatasets,
    StoreGroup,
    StoreLogs,
    StoreReport,
    StoreTrace,
    TraceStep,
)
from s1ops.demo import generate_workspace
from s1ops.eval.compare import AdjustedMcNemar, CompareReport, FlippedItem, McNemar, QuestionComparison, compare_records, mcnemar_exact
from s1ops.improve.calibrate import AppliedFits, AppliedFitsSummary, UnfittedGroup
from s1ops.improve.holdout import CheckedPolicy, FalsePass, PolicyCheckReport, UncoveredGroup, check_policies
from s1ops.improve.livecheck import AcceptedEstimate, WrongDecision, estimate_accepted
from s1ops.monitor.accuracy_drop import AccuracyDropLimits
from s1ops.monitor.drift import (
    AccuracyDrop,
    DriftAudit,
    DriftReport,
    DriftReportDict,
    DriftSummary,
    KsTest,
    LatencySummary,
    PsiTest,
    Quantiles,
    audit_drift,
)
from s1ops.improve.policy import CertifiedThreshold, CertifiedThresholdDict, NearestThresholdDict
from s1ops.runtime.combined import CombinedDecision, CombinedDecisionDict, CombinedModel
from s1ops.runtime.compiled import CompiledDecision, CompiledDecisionDict, CompiledModel, TrafficMonitor, TrafficReport
from s1ops.runtime.gate import GateDecision, GateDecisionDict
from tests.test_combine import _open_policy, answers, by_hand
from tests.test_compiled import _model
from tests.test_drift_accuracy_drop import _pair
from tests.test_eval_and_calibrate import _holds as _read
from tests.test_policy_sample import answered, live, parsed, policy, states
from tests.test_trainrun_shown import BASELINE, R1, _id, _spread, run  # noqa: F401 (a fixture)

GROUP = {"question_id": str, "model_served": str, "primitive": str}
PREDICTED = bool | int | str
ROUTED = {"action": str, "escalated": bool, "reason": str | None, "predicted": PREDICTED | None, "answer": dict[str, Any] | None}
CALLS = {"calls": int, "labeled": int, "correct": int, "accepted": int, "mistakes": int, "reviewed": int}
DECLARED = {
    SelectionCounts: {"no_response": int, "unlabeled": int, "other_split": int, "model_mismatch": list[ModelMismatch]},
    ModelMismatch: {"question_id": str, "model_requested": str, "model_served": str, "n": int},
    CompareReport: {"schema": str, "shared_pairs": int, "primary_only": int, "shadow_only": int, "questions": list[QuestionComparison]},
    QuestionComparison: {
        "question_id": str, "primitive": str, "primary_model": str, "shadow_model": str, "n": int, "flip_rate": float,
        "mean_distance": float, "max_distance": float, "n_labeled": int, "primary_accuracy": float | None,
        "shadow_accuracy": float | None, "accuracy_delta": float | None, "mcnemar": AdjustedMcNemar | None, "replaceable": bool,
        "flipped_items": list[FlippedItem], "primary_trainrun_id": NotRequired[str | None], "shadow_trainrun_id": NotRequired[str | None],
    },
    McNemar: {"a_only": int, "b_only": int, "p": float},
    AdjustedMcNemar: {"a_only": int, "b_only": int, "p": float, "p_holm": float, "significant_05": bool},
    FlippedItem: {
        "dataset": str | None, "item_id": str, "question_id": str, "primitive": str, "distance": float, "flipped": bool,
        "primary_pred": PREDICTED, "shadow_pred": PREDICTED, "label": PREDICTED | None,
    },
    AppliedFitsSummary: {"calibrated": int, "passed_through": list[UnfittedGroup]},
    UnfittedGroup: {**GROUP, "n": int, "reason": str},
    PolicyCheckReport: {"alpha": float, "routing_rule": str, "policies": list[CheckedPolicy], "no_policy": list[UncoveredGroup]},
    CheckedPolicy: {
        **GROUP, "policy_sha256": str, "mode": str, "calibrated": bool, "fit_sha256": str | None, "fit_applied": str | None,
        "error_budget": float | None, "n": int, "accepted": int, "errors": int, "coverage": float | None,
        "accepted_error": float | None, "accepted_error_upper": float | None, "meets_budget": bool | None, "false_pass": NotRequired[FalsePass],
    },
    FalsePass: {"n_false": int, "false_pass": int, "false_pass_rate": float | None, "false_pass_upper": float | None},
    UncoveredGroup: {**GROUP, "n": int},
    AcceptedEstimate: {
        "schema": str, **GROUP, "policy_sha256": str, "fit_sha256": str | None, "routing_rule": str, "records_sha256": str | None,
        "error_budget": float | None, "alpha": float, "answered": int, "accepted": int, "coverage": float, "reviewed": int, "errors": int,
        "accepted_error": float, "accepted_errors_upper": int, "accepted_error_upper": float, "meets_budget": bool | None, "wrong": list[WrongDecision],
    },
    WrongDecision: {"dataset": str | None, "item_id": str, "predicted": str, "reviewed": str},
    CertifiedThresholdDict: {
        "threshold": float | None, "confidence_level": float, "thresholds_tested": int, "accepted": int, "errors": int,
        "min_accepted": int, "nearest": NearestThresholdDict | None, "method": NotRequired[str],
    },
    NearestThresholdDict: {"threshold": float, "accepted": int, "errors": int, "accepted_needed": int},
    DriftAudit: {
        "schema": str, "distribution": str, "psi_test": PsiTest, "ks_test": KsTest, "accuracy_drop": AccuracyDropLimits,
        "summary": DriftSummary, "questions": list[DriftReportDict],
    },
    PsiTest: {"method": str, "resamples": int, "seed": NotRequired[int], "alpha_warn": NotRequired[float], "alpha_critical": NotRequired[float]},
    KsTest: {"min_statistic": float, "alpha": float, "alerts": bool},
    AccuracyDropLimits: {
        "min_drop": float, "z": float, "ks_alpha": float, "min_ref_labeled": int, "min_ref_labeled_per_option": float,
        "max_left_out": float, "min_cur": int,
    },
    DriftSummary: {"n_questions": int, "ok": int, "warn": int, "critical": int},
    DriftReportDict: {
        "question_id": str, "primitive": str, "ref_models": list[str], "cur_models": list[str], "model_drift_detected": bool,
        "model_mismatch_count_cur": int, "n_ref": int, "n_cur": int, "n_ref_answered": int, "n_cur_answered": int,
        "failure_rate_ref": float, "failure_rate_cur": float, "psi": float, "psi_p_value": float | None, "js_divergence": float,
        "quantiles_ref": Quantiles, "quantiles_cur": Quantiles, "mean_entropy_ref": float, "mean_entropy_cur": float,
        "entropy_delta": float, "escalation_rate_ref": float | None, "escalation_rate_cur": float | None,
        "latency_ref": LatencySummary, "latency_cur": LatencySummary, "status": str, "alerts": list[str], "notes": list[str],
        "ks_statistic": float | None, "ks_p_value": float | None, "expected_accuracy_ref": float | None,
        "expected_accuracy_cur": float | None, "accuracy_drop": list[AccuracyDrop] | None,
    },
    Quantiles: {"p10": float, "p50": float, "p90": float, "mean": float},
    LatencySummary: {"p50_ms": float | None, "p95_ms": float | None, "mean_ms": float | None},
    AccuracyDrop: {
        "model_served": str, "verdict": str, "reason": str | None, "estimated_accuracy_ref": float | None,
        "estimated_accuracy_cur": float | None, "estimated_drop": float | None, "z": float | None, "ks_p_value": float | None,
        "n_ref_labeled": int, "n_ref_right": int | None, "n_ref_left_out": int | None, "n_cur": int, "n_cur_left_out": int | None,
    },
    TrafficReport: {"alarm": bool, "alarm_at": int | None, "signal": str | None, "texts": int, "alpha": float, "seed": int},
    StoreReport: {
        "revision": int, "attempted": int, "failed": int, "labeled": int, "groups_count": int, "updated_at": str | None,
        "dataset": NotRequired[str | None], "groups": list[StoreGroup],
    },
    StoreGroup: {
        **GROUP, "answered": int, "labeled": int, "correct": int, "measured": int, "dataset": NotRequired[str | None],
        "accuracy": float | None, "p95_ms": float | None,
    },
    StoreDatasets: {"items": list[StoredDataset], "more": bool},
    StoredDataset: {"id": int, "name": str | None},
    StoreAnalysis: {"through": int, "revision": int, "unknown": int, "current": AnalysisPeriod, "previous": AnalysisPeriod | None},
    AnalysisPeriod: {**CALLS, "start": int | None, "end": int | None, "bins": list[AnalysisBin]},
    AnalysisBin: {"bucket": int, **CALLS},
    StoreLogs: {"rows": list[LoggedCall], "total": int, "through": int},
    LoggedCall: {"id": int, "item_id": str, "model": str, "error_code": str | None, "latency": float | None, "trace_id": str | None},
    StoreTrace: {"trace_id": str | None, "total": int, "failed": int, "steps": list[TraceStep]},
    TraceStep: {
        "id": int, "item_id": str, "question_id": str, "primitive": str, "model_requested": str, "model_served": str | None,
        "error_code": NotRequired[str], "latency_ms": NotRequired[float], "choice": NotRequired[str], "score": NotRequired[float],
        "p": NotRequired[float], "confidence": NotRequired[float], "label": NotRequired[PREDICTED | None],
    },
    BackupDetails: {"version": int, "revision": int, "attempted": int, "sha256": str},
    GateDecisionDict: {
        **GROUP, "action": str, "escalated": bool, "predicted": PREDICTED, "p_raw": float, "p_calibrated": float | None, "p_effective": float,
        "policy_sha256": str | None, "probabilities": dict[str, float] | None, "expected_score": float | None,
    },
    CompiledDecisionDict: {**ROUTED, "familiarity": float, "model_served": str, "policy_sha256": str},
    CombinedDecisionDict: {**ROUTED, "model_served": str, "policy_sha256": str},
}
RETURNS = [
    (select(()).as_dict, SelectionCounts), (compare_records, CompareReport), (mcnemar_exact, McNemar), (AppliedFits.summary, AppliedFitsSummary),
    (check_policies, PolicyCheckReport), (estimate_accepted, AcceptedEstimate), (CertifiedThreshold.as_dict, CertifiedThresholdDict),
    (audit_drift, DriftAudit), (DriftReport.as_dict, DriftReportDict), (TrafficMonitor.as_dict, TrafficReport),
    (DecisionStore.datasets, StoreDatasets), (DecisionStore.analysis, StoreAnalysis), (DecisionStore.logs, StoreLogs),
    (DecisionStore.trace, StoreTrace), (DecisionStore.verify_backup, BackupDetails),
    (GateDecision.as_dict, GateDecisionDict), (CompiledDecision.as_dict, CompiledDecisionDict), (CombinedDecision.as_dict, CombinedDecisionDict),
]
PLAIN = {  # given back to a function or constructor that asks for a `dict`, where a type checker refuses a typed dictionary
    **dict.fromkeys((s1.NoulQuestion.wire_dict, s1.ChoiceQuestion.wire_dict, s1.ScoreQuestion.wire_dict, s1.to_openai_decision), dict[str, Any]),
    **dict.fromkeys((CompiledModel.answer, CombinedModel.answer, s1.build_record, s1.answer_from_logprobs, s1.record_from_chat_completion), dict[str, Any]),
    s1.PolicyEntry.to_dict: dict,
}
EXPORTED = (
    SelectionCounts, CompareReport, AppliedFitsSummary, PolicyCheckReport, AcceptedEstimate, CertifiedThresholdDict, DriftAudit, DriftReportDict,
    TrafficReport, StoreReport, StoreDatasets, StoreAnalysis, StoreLogs, StoreTrace, BackupDetails,
    GateDecisionDict, CompiledDecisionDict, CombinedDecisionDict,
)


@pytest.fixture(scope="module")
def ws(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("ws")
    generate_workspace(path)
    return path


def _declared_in(hint) -> list:
    """The typed dictionary a field holds, alone or inside a list, a `None` union or `NotRequired`."""
    return [hint] if hint in DECLARED else [kind for part in get_args(hint) for kind in _declared_in(part)]


def _in_order(kind, value) -> None:
    """Each dictionary's keys in the order its type declares them, all the way down."""
    assert list(value) == [k for k in DECLARED[kind] if k in value], kind
    for key, hint in DECLARED[kind].items():
        (inner,) = _declared_in(hint) or (None,)
        if inner is not None and value.get(key) is not None:
            for part in value[key] if isinstance(value[key], list) else [value[key]]:
                _in_order(inner, part)


def _holds(kind, value) -> None:
    _read(kind, value)
    _in_order(kind, value)


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("kind", DECLARED, ids=lambda kind: kind.__name__)
def test_a_declaration_is_the_one_published(kind) -> None:
    """A field made wider, such as `object`, would still hold every report."""
    hints = DECLARED[kind]
    published = get_type_hints(kind, include_extras=True)
    assert published == hints and list(published) == list(hints)
    optional = {k for k, v in hints.items() if getattr(v, "__origin__", None) is NotRequired}
    assert kind.__optional_keys__ == optional and kind.__required_keys__ == set(hints) - optional


def test_the_functions_are_declared_to_return_them() -> None:
    for function, kind in RETURNS:
        assert get_type_hints(function)["return"] is kind, function
    tree = ast.parse(Path(s1.__file__).read_text(encoding="utf-8"))
    (block,) = [n for n in tree.body if isinstance(n, ast.If) and getattr(n.test, "id", None) == "TYPE_CHECKING"]
    bound = {a.asname or a.name: (i.module, a.name) for i in block.body if isinstance(i, ast.ImportFrom) for a in i.names}
    for kind in EXPORTED:
        name = kind.__name__
        assert getattr(s1, name) is kind and name in s1.__all__ and bound.get(name) == (kind.__module__, name)


def test_what_goes_back_into_the_sdk_stays_a_plain_dict() -> None:
    for function, kind in PLAIN.items():
        assert get_type_hints(function)["return"] == kind, function


def test_every_comparison_is_one(ws) -> None:
    primary, shadow = _rows(ws / "records.jsonl"), _rows(ws / "records_kev.jsonl")
    bare = [[{k: v for k, v in row.items() if k != "label"} for row in rows] for rows in (primary, shadow)]
    labeled, unlabeled, empty = compare_records(primary, shadow), compare_records(*bare), compare_records([], [])
    for report in (labeled, unlabeled, empty):
        _holds(CompareReport, report)
    assert all(q["mcnemar"] is not None and q["flipped_items"] for q in labeled["questions"])
    assert unlabeled["questions"] and all(q["mcnemar"] is q["accuracy_delta"] is None for q in unlabeled["questions"])
    assert empty["questions"] == []
    # A limit computed with NumPy makes no NumPy verdict.
    _holds(CompareReport, compare_records(primary, shadow, max_flip_rate=np.float64(1), max_accuracy_drop=np.float64(1)))


def test_a_comparison_given_a_training_run_is_one(tmp_path, run) -> None:  # noqa: F811 (the fixture)
    rows = [_spread("h", 6, None, model) for model in (BASELINE, R1)]
    report = compare_records(*rows, training_runs=[run])
    _holds(CompareReport, report)
    (question,) = report["questions"]
    assert question["primary_trainrun_id"] is None and question["shadow_trainrun_id"] == _id(run)


def _dist(primitive: str, answer, model: str) -> dict:
    keys = ("a", "b") if primitive == "choice" else ("0", "1")
    at = keys.index(str(answer))
    return {
        "schema": "s1-record/1", "dataset": None, "item_id": "i", "question_id": "q-0000000000000000", "primitive": primitive,
        "model_requested": model, "model_served": model, primitive: answer, "confidence": 0.9,
        "probabilities": {k: 0.9 if n == at else 0.1 for n, k in enumerate(keys)}, "label": answer,
    }


@pytest.mark.parametrize(("primitive", "first", "second"), [("choice", "a", "b"), ("score", 0, 1)])
def test_a_flipped_choice_or_score_is_one(primitive, first, second) -> None:
    report = compare_records([_dist(primitive, first, "m1")], [_dist(primitive, second, "m2")])
    _holds(CompareReport, report)
    (item,) = report["questions"][0]["flipped_items"]
    assert (item["primary_pred"], item["shadow_pred"], item["label"], item["dataset"]) == (first, second, first, None)


def test_every_question_s_p_value_is_adjusted_over_all_of_them() -> None:
    """Two questions, one with 8 pairs only the first side has right and one with none: Holm doubles the smaller."""
    def rows(model: str, p: float) -> list[dict]:
        return [{"schema": "s1-record/1", "dataset": "d", "item_id": f"i{i}", "question_id": q, "primitive": "noul", "model_requested": model,
                 "model_served": model, "p": p if q.endswith("1") else 0.9, "label": True} for q in ("q-0000000000000002", "q-0000000000000001") for i in range(8)]

    first, second = compare_records(rows("m1", 0.9), rows("m2", 0.1))["questions"]
    assert first["mcnemar"] == {"a_only": 8, "b_only": 0, "p": 2 / 256, "p_holm": 4 / 256, "significant_05": True}
    assert second["mcnemar"] == {"a_only": 0, "b_only": 0, "p": 1.0, "p_holm": 1.0, "significant_05": False}


def test_every_selection_and_summary_is_one(ws) -> None:
    rows = _rows(ws / "records.jsonl")
    counts = select([{**row, "model_requested": "asked"} for row in rows]).as_dict()
    _holds(SelectionCounts, counts)
    assert counts["model_mismatch"]
    fits = s1.load_fits(ws / "fits.json")
    for given in (fits, []):
        applied = s1.apply_fits(read_records(ws / "records.jsonl"), given, allow_in_sample=True, pass_through_unfitted=True)
        _holds(AppliedFitsSummary, applied.summary())
        assert (applied.calibrated > 0) == bool(given) and (given or applied.passed_through)


def test_every_policy_check_is_one(ws) -> None:
    seen = []
    for policies, records in (("policy.json", "records.jsonl"), ("policy_categorical.json", "records_categorical.jsonl")):
        fits = [replace(fit, items=[]) for fit in s1.load_fits(ws / policies.replace("policy", "fits"))]
        for entry in s1.load_policies(ws / policies):
            key = (entry.question_id, entry.model_served, entry.primitive)
            for rows in (read_records(ws / records), []):
                report = check_policies(rows, [entry], {key: []}, fits=fits)
                _holds(PolicyCheckReport, report)
                (row,) = report["policies"]
                assert ("false_pass" in row) == (entry.primitive == "noul") and (row["coverage"] is None) == (not rows)
                seen.append((entry.primitive, bool(report["no_policy"])))
    assert {p for p, _ in seen} == {"noul", "choice", "score"} and any(left for _, left in seen)


@pytest.mark.parametrize("budget", [0.1, None])
def test_every_estimate_is_one(budget) -> None:
    rows = live()
    routed = policy() if budget is not None else policy(mode="escalation_band", threshold=None, error_budget=None, band_lo=0.1, band_hi=0.9)
    sample = s1.sample_accepted(parsed(rows), routed, states(rows), 20, seed=1)
    for wrong in ((), (1, 2)):
        report = estimate_accepted(answered(sample, wrong), sample.key)
        _holds(AcceptedEstimate, report)
        assert len(report["wrong"]) == len(wrong) and (report["meets_budget"] is None) == (budget is None)


def test_every_certificate_is_one() -> None:
    rng = random.Random(0)
    confidence = [rng.random() for _ in range(400)]
    correct = [rng.random() < c for c in confidence]
    shown = []
    for budget in (0.05, 0.6):
        for method in ("shares", "count"):
            report = s1.certify_threshold(confidence, correct, budget=budget, confidence_level=0.95, n_classes=2, method=method).as_dict()
            _holds(CertifiedThresholdDict, report)
            assert ("method" in report) == (method == "count")
            shown.append((report["threshold"] is None, report["nearest"] is None))
    assert set(shown) == {(True, False), (False, True)}


def test_every_drift_report_is_one(ws) -> None:
    files = ws / "records.jsonl", ws / "records_canary.jsonl"
    fits, policies = s1.load_fits(ws / "fits.json"), s1.load_policies(ws / "policy.json")
    calibrated = [s1.apply_fits(read_records(file), fits, allow_in_sample=True).records for file in (ws / "records.jsonl", ws / "records_holdout.jsonl")]
    for given, kw in ((files, {}), (files, {"psi_resamples": 0}), (calibrated, {"policies": policies, "use_calib": True})):
        report = audit_drift(*given, **kw)
        _holds(DriftAudit, report)
        assert report["questions"] and ("seed" in report["psi_test"]) == (kw.get("psi_resamples") != 0)
        for q in report["questions"]:
            assert (q["escalation_rate_ref"] is None) == (q["expected_accuracy_ref"] is None) == ("use_calib" not in kw)
    _holds(DriftAudit, audit_drift([], []))


@pytest.mark.parametrize("primitive", ["noul", "choice", "score"])
def test_every_part_of_a_drift_report_is_one_filled_and_empty(primitive) -> None:
    reference, current = _pair(primitive)
    timed = [{**row, "latency_ms": 5 + i} for i, row in enumerate(reference)]
    failed = [{**{k: row[k] for k in ("schema", "item_id", "question_id", "primitive", "model_requested")}, "model_served": None, "error_code": "timeout"} for row in current]
    full, few, empty = audit_drift(timed, current), audit_drift(timed[:20], current), audit_drift(timed, failed)
    for report in (full, few, empty):
        _holds(DriftAudit, report)
    (q,), (small,), (none,) = full["questions"], few["questions"], empty["questions"]
    assert q["accuracy_drop"][0]["estimated_drop"] is not None and q["latency_ref"]["p50_ms"] and q["latency_cur"]["p50_ms"] is None
    assert small["accuracy_drop"][0]["verdict"] == "not_run" and small["accuracy_drop"][0]["reason"]
    assert none["n_cur_answered"] == 0 and none["ks_statistic"] is none["psi_p_value"] is None


def test_every_traffic_report_is_one() -> None:
    model = _model()
    monitor = TrafficMonitor(model, alpha=0.5, seed=1)
    _holds(TrafficReport, monitor.as_dict())
    for _ in range(500):
        monitor.update(model.decide("refund"))
    _holds(TrafficReport, monitor.as_dict())
    assert monitor.as_dict()["alarm"] and monitor.as_dict()["signal"]


def test_a_store_s_report_is_none_only_for_a_since_that_was_given() -> None:
    first, second = (get_type_hints(f) for f in get_overloads(DecisionStore.report))
    assert (first["since"], first["return"]) == (type(None), StoreReport)
    assert (second["since"], second["return"]) == (int | None, StoreReport | None)
    assert get_type_hints(DecisionStore.report)["return"] == StoreReport | None
    given, *overloads = (inspect.signature(f).parameters for f in (DecisionStore.report, *get_overloads(DecisionStore.report)))
    assert given["since"].default is None
    for declared, since in zip(overloads, (None, inspect.Parameter.empty), strict=True):
        assert [(p.name, p.kind, p.default) for p in declared.values()] == [
            (p.name, p.kind, since if p.name == "since" else p.default) for p in given.values()]


def test_a_trace_holds_each_number_as_its_record_does(tmp_path) -> None:
    store = DecisionStore(tmp_path)
    asked = {"question_id": "q-0000000000000000", "primitive": "score", "model_requested": "m", "model_served": "m", "trace_id": "t"}
    rows = [s1.build_record(item_id=str(n), answer={"score": n, "probabilities": {"0": 0, "1": 1}, "confidence": n}, latency_ms=n, label=1, **asked)
            for n in (1, 1.0)]
    store.sync(rows)
    steps = store.trace(1, 1)["steps"]
    assert [repr(step) for step in steps] == [repr({"id": n, **{k: v for k, v in row.items() if k in TraceStep.__annotations__}}) for n, row in enumerate(rows, 1)]


def _calls(dataset: str | None) -> list[dict]:
    """An answer of each primitive in one trace, bare and with every optional field, and a failed call of its own."""
    answers = {
        "noul": ({"p": 0.25}, False), "choice": ({"choice": "a", "probabilities": {"a": 0.75, "b": 0.25}, "confidence": 0.75}, "b"),
        "score": ({"score": 1.0, "probabilities": {"0": 0.25, "1": 0.75}, "confidence": 0.75}, 1),
    }
    rows = []
    for n, (primitive, (answer, label)) in enumerate(answers.items()):
        asked = {"question_id": f"q-{n:016x}", "primitive": primitive, "model_requested": "m", "dataset": dataset}
        rows.append(s1.build_record(item_id="bare", model_served=f"m{n}", answer=answer, trace_id="t", **asked))
        rows.append(s1.build_record(item_id="full", model_served=f"m{n}", answer=answer, trace_id="t", label=label, latency_ms=5.0, **asked))
        rows.append(s1.build_record(item_id="null", model_served=f"m{n}", answer=answer, trace_id="t", label=None, latency_ms=2.5, **asked))
        rows.append(s1.build_record(item_id="failed", model_served=None, error_code="timeout", **asked))
    return rows


def test_every_read_of_a_store_is_one(tmp_path) -> None:
    store = DecisionStore(tmp_path / "store")
    empty = store.report()
    _holds(StoreReport, empty)
    _holds(StoreDatasets, store.datasets())
    assert empty["updated_at"] is None and empty["groups"] == []
    for dataset in ("d", None):
        store.sync(_calls(dataset))
        report = store.report()
        _holds(StoreReport, report)
        assert "dataset" not in report and all(("dataset" in g) == (dataset is None) for g in report["groups"])
    assert store.report(since=report["revision"]) is None
    datasets = store.datasets()
    _holds(StoreDatasets, datasets)
    assert [d["name"] for d in datasets["items"]] == ["d", None]
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE decisions SET received = NULL WHERE id = 1")  # as a store made before arrival times has it
    db.close()
    for ident, name in ((d["id"], d["name"]) for d in datasets["items"]):
        report = store.report(dataset_id=ident)
        _holds(StoreReport, report)
        assert report["dataset"] == name and all("dataset" not in g for g in report["groups"])
        for seconds in (0, 3600):
            analysis = store.analysis(ident, seconds=seconds, threshold=0.5)
            _holds(StoreAnalysis, analysis)
            assert (analysis["previous"] is None) == (analysis["current"]["start"] is None) == (not seconds)
            assert -1 in [b["bucket"] for b in analysis["current"]["bins"]] and analysis["current"]["mistakes"] == 1
            assert analysis["unknown"] == (name == "d")
        logs = store.logs(ident)
        _holds(StoreLogs, logs)
        assert {r["latency"] for r in logs["rows"]} == {None, 5.0, 2.5}
        seen = set()
        for row in logs["rows"]:
            trace = store.trace(ident, row["id"])
            _holds(StoreTrace, trace)
            assert trace["total"] == (1 if row["error_code"] else 9) and trace["trace_id"] == row["trace_id"]
            seen |= {key for step in trace["steps"] for key in step}
        assert seen == set(TraceStep.__annotations__)


def test_every_verified_backup_is_one(tmp_path) -> None:
    store = DecisionStore(tmp_path / "store")
    store.sync(_calls("d"))
    details = DecisionStore.verify_backup(DecisionStore.backup(tmp_path / "store", tmp_path / "backups"))
    _holds(BackupDetails, details)
    assert (details["version"], details["revision"], details["attempted"]) == (2, 1, 12)


@pytest.mark.parametrize("number", [float, np.float32, np.float64])
def test_every_gate_decision_is_one(ws, number) -> None:
    seen = set()
    for name in ("policy.json", "policy_categorical.json"):
        policies, fits = s1.load_policies(ws / name), s1.load_fits(ws / name.replace("policy", "fits"))
        for entry in policies:
            (fit,) = [f for f in fits if (f.question_id, f.model_served, f.primitive) == (entry.question_id, entry.model_served, entry.primitive)]
            for calibrated, fitted in ((False, False), (False, True), (True, True)):
                gate = s1.DecisionGate([replace(entry, calibrated=calibrated, fit_sha256=None)], [fit] if fitted else None)
                group = {"question_id": entry.question_id, "model_served": entry.model_served}
                if entry.primitive == "noul":
                    made = [gate.evaluate_noul(**group, p_raw=number(p)) for p in (0, 0.5, 1)]
                else:
                    evaluate = gate.evaluate_choice if entry.primitive == "choice" else gate.evaluate_score
                    first, *rest = map(str, fit.classes)
                    made = [evaluate(**group, probs_raw={first: number(p), **{c: number((1 - p) / len(rest)) for c in rest}}) for p in (1 / (1 + len(rest)), 1)]
                for decision in made:
                    shown = decision.as_dict()
                    _holds(GateDecisionDict, shown)
                    assert shown == asdict(decision) and type(shown["predicted"]) is type(decision.predicted)  # True == 1
                    assert (shown["p_calibrated"] is not None) == fitted
                    assert (shown["probabilities"] is None) == (entry.primitive == "noul") and (shown["expected_score"] is None) == (entry.primitive != "score")
                    seen.add((entry.primitive, shown["escalated"]))
    assert seen == {(p, e) for p in ("noul", "choice", "score") for e in (True, False)}


@pytest.mark.parametrize("primitive", ["noul", "choice", "score"])
def test_every_decision_of_a_model_file_is_one(primitive) -> None:
    compiled, strict, combined = _model(primitive), _model(primitive), CombinedModel(by_hand(primitive))
    strict.policy = replace(strict.policy, mode="error_budget", threshold=None, band_lo=None, band_hi=None)
    given = answers(primitive, *[[0.1, 0.9] if primitive == "noul" else [0.1, 0.1, 0.8]] * 2)
    accepts, refuses = _open_policy(combined), _open_policy(combined, None)
    for kind, decision, reason in (
        (CompiledDecisionDict, compiled.decide("refund money"), None),
        (CompiledDecisionDict, strict.decide("refund money"), "unsure"),
        (CompiledDecisionDict, compiled.decide("zxcv qwertyuiop"), "unfamiliar"),
        (CombinedDecisionDict, combined.decide(given, accepts), None),
        (CombinedDecisionDict, combined.decide(given, refuses), "unsure"),
        (CombinedDecisionDict, combined.decide({}, accepts), "source_missing"),
        (CombinedDecisionDict, combined.decide(given | {"m1": {}}, accepts), "source_invalid"),
    ):
        shown = decision.as_dict()
        _holds(kind, shown)
        assert shown == asdict(decision) and type(shown["predicted"]) is type(decision.predicted)  # True == 1
        assert (shown["reason"], shown["escalated"]) == (reason, reason is not None)
        assert (shown["answer"] is None) == (shown["predicted"] is None) == (reason not in (None, "unsure"))
