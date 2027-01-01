"""The typed dictionaries the SDK's reports are: each declaration as published, and real reports read as it."""

import ast
import json
import random
from dataclasses import replace
from pathlib import Path
from typing import NotRequired, get_args, get_type_hints

import numpy as np
import pytest

import s1ops as s1
from s1ops.contracts.records import ModelMismatch, SelectionCounts, read_records, select
from s1ops.demo import generate_workspace
from s1ops.eval.compare import AdjustedMcNemar, CompareReport, FlippedItem, McNemar, QuestionComparison, compare_records, mcnemar_exact
from s1ops.improve.calibrate import AppliedFits, AppliedFitsSummary, UnfittedGroup
from s1ops.improve.holdout import CheckedPolicy, FalsePass, PolicyCheckReport, UncoveredGroup, check_policies
from s1ops.improve.livecheck import AcceptedEstimate, WrongDecision, estimate_accepted
from s1ops.improve.policy import CertifiedThreshold, CertifiedThresholdDict, NearestThresholdDict
from tests.test_eval_and_calibrate import _holds as _read
from tests.test_policy_sample import answered, live, parsed, policy, states
from tests.test_trainrun_shown import BASELINE, R1, _id, _spread, run  # noqa: F401 (a fixture)

GROUP = {"question_id": str, "model_served": str, "primitive": str}
PREDICTED = bool | int | str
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
}
RETURNS = [
    (select(()).as_dict, SelectionCounts), (compare_records, CompareReport), (mcnemar_exact, McNemar), (AppliedFits.summary, AppliedFitsSummary),
    (check_policies, PolicyCheckReport), (estimate_accepted, AcceptedEstimate), (CertifiedThreshold.as_dict, CertifiedThresholdDict),
]
EXPORTED = (SelectionCounts, CompareReport, AppliedFitsSummary, PolicyCheckReport, AcceptedEstimate, CertifiedThresholdDict)


@pytest.fixture(scope="module")
def ws(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("ws")
    generate_workspace(path)
    return path


def _in_order(kind, value) -> None:
    """Each dictionary's keys in the order its type declares them, all the way down."""
    assert list(value) == [k for k in DECLARED[kind] if k in value], kind
    for key, hint in DECLARED[kind].items():
        for inner in (hint, *get_args(hint)):
            if inner in DECLARED and value.get(key) is not None:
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
    assert get_type_hints(kind, include_extras=True) == hints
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
