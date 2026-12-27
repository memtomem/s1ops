"""s1ops: Dedicated System 1 LLMOps SDK for Typed Decision Models."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

__version__ = "0.27.0"

if TYPE_CHECKING:
    from s1ops.contracts.snapshots import StoreError
    from s1ops.contracts.store import DecisionStore
    from s1ops.contracts.collection import SyncResult, sync_records
    from s1ops.contracts.questions import (
        ChoiceQuestion,
        NoulQuestion,
        QuestionModel,
        ScoreQuestion,
        parse_wire_question,
        question_id,
        to_openai_decision,
    )
    from s1ops.contracts.records import (
        Group,
        Record,
        RecordBuildError,
        RecordError,
        Selection,
        build_record,
        parse_record,
        read_records,
        read_records_hashed,
        select,
        state_sha256,
    )
    from s1ops.contracts.schemas import (
        PolicyEntry,
        PolicyFingerprintError,
        load_policies,
        save_policies,
    )
    from s1ops.eval.audit import audit_group
    from s1ops.eval.compare import CompareInputError, compare_records
    from s1ops.improve.calibrate import (
        AppliedFits,
        Fit,
        FitApplyError,
        FitError,
        apply_fits,
        fit_for,
        fit_group,
        load_fits,
        save_fits,
        transform,
    )
    from s1ops.improve.compiler import CompileError, CompileResult, compile_question
    from s1ops.improve.holdout import HeldOutItemError, check_policies, read_tuned_on
    from s1ops.improve.livecheck import AcceptedSample, SampleKeyError, estimate_accepted, sample_accepted
    from s1ops.improve.policy import CertifiedThreshold, NearestThreshold, certify_threshold, select_threshold
    from s1ops.improve.tune import NoCutoffError, tune_policy
    from s1ops.improve.trainrun import (
        TrainingDataError,
        TrainRun,
        TrainRunError,
        build_trainrun,
        load_trainrun,
        save_trainrun,
    )
    from s1ops.improve.trainset import (
        ManifestError,
        TrainedItemError,
        TrainingManifest,
        build_manifest,
        load_manifest,
        save_manifest,
    )
    from s1ops.ledger.journal import BudgetExceeded, Ledger, LedgerCorrupt, LedgerUnusable
    from s1ops.lint.lint import lint_path
    from s1ops.monitor.drift import (
        DriftInputError,
        DriftReport,
        audit_drift,
        jensen_shannon,
        psi,
    )
    from s1ops.monitor.backends import CompiledBackend, HttpSystemOneBackend, OpenAIDecisionsBackend
    from s1ops.monitor.runner import (
        Backend,
        BackendError,
        BackendResponse,
        DeterministicMockBackend,
        expand_probes,
        run_batch,
    )
    from s1ops.runtime.compiled import (
        CompiledDecision,
        CompiledModel,
        CompiledModelError,
        TrafficMonitor,
        UnfamiliarInputError,
        load_compiled,
    )
    from s1ops.runtime.gate import (
        DecisionGate,
        GateDecision,
        ModelServedMismatchError,
        PolicyIntegrityError,
    )
    from s1ops.runtime.routing import RoutingInputError

# Imported on first use (PEP 562): `from s1ops.runtime.gate import DecisionGate` then loads only
# the runtime path, not the fitting stack (scipy.optimize) or the web app.
_LAZY = {
    "ChoiceQuestion": "s1ops.contracts.questions",
    "NoulQuestion": "s1ops.contracts.questions",
    "QuestionModel": "s1ops.contracts.questions",
    "ScoreQuestion": "s1ops.contracts.questions",
    "parse_wire_question": "s1ops.contracts.questions",
    "question_id": "s1ops.contracts.questions",
    "to_openai_decision": "s1ops.contracts.questions",
    "Group": "s1ops.contracts.records",
    "Record": "s1ops.contracts.records",
    "RecordError": "s1ops.contracts.records",
    "Selection": "s1ops.contracts.records",
    "DecisionStore": "s1ops.contracts.store",
    "StoreError": "s1ops.contracts.snapshots",
    "SyncResult": "s1ops.contracts.collection",
    "sync_records": "s1ops.contracts.collection",
    "build_record": "s1ops.contracts.records",
    "parse_record": "s1ops.contracts.records",
    "read_records": "s1ops.contracts.records",
    "read_records_hashed": "s1ops.contracts.records",
    "select": "s1ops.contracts.records",
    "state_sha256": "s1ops.contracts.records",
    "PolicyEntry": "s1ops.contracts.schemas",
    "PolicyFingerprintError": "s1ops.contracts.schemas",
    "load_policies": "s1ops.contracts.schemas",
    "save_policies": "s1ops.contracts.schemas",
    "audit_group": "s1ops.eval.audit",
    "compare_records": "s1ops.eval.compare",
    "Fit": "s1ops.improve.calibrate",
    "FitError": "s1ops.improve.calibrate",
    "FitApplyError": "s1ops.improve.calibrate",
    "AppliedFits": "s1ops.improve.calibrate",
    "apply_fits": "s1ops.improve.calibrate",
    "fit_for": "s1ops.improve.calibrate",
    "fit_group": "s1ops.improve.calibrate",
    "load_fits": "s1ops.improve.calibrate",
    "save_fits": "s1ops.improve.calibrate",
    "transform": "s1ops.improve.calibrate",
    "CertifiedThreshold": "s1ops.improve.policy",
    "NearestThreshold": "s1ops.improve.policy",
    "certify_threshold": "s1ops.improve.policy",
    "select_threshold": "s1ops.improve.policy",
    "NoCutoffError": "s1ops.improve.tune",
    "tune_policy": "s1ops.improve.tune",
    "HeldOutItemError": "s1ops.improve.holdout",
    "check_policies": "s1ops.improve.holdout",
    "read_tuned_on": "s1ops.improve.holdout",
    "AcceptedSample": "s1ops.improve.livecheck",
    "SampleKeyError": "s1ops.improve.livecheck",
    "estimate_accepted": "s1ops.improve.livecheck",
    "sample_accepted": "s1ops.improve.livecheck",
    "ManifestError": "s1ops.improve.trainset",
    "TrainedItemError": "s1ops.improve.trainset",
    "TrainingManifest": "s1ops.improve.trainset",
    "build_manifest": "s1ops.improve.trainset",
    "load_manifest": "s1ops.improve.trainset",
    "save_manifest": "s1ops.improve.trainset",
    "TrainingDataError": "s1ops.improve.trainrun",
    "TrainRun": "s1ops.improve.trainrun",
    "TrainRunError": "s1ops.improve.trainrun",
    "build_trainrun": "s1ops.improve.trainrun",
    "load_trainrun": "s1ops.improve.trainrun",
    "save_trainrun": "s1ops.improve.trainrun",
    "lint_path": "s1ops.lint.lint",
    "DriftReport": "s1ops.monitor.drift",
    "audit_drift": "s1ops.monitor.drift",
    "jensen_shannon": "s1ops.monitor.drift",
    "psi": "s1ops.monitor.drift",
    "HttpSystemOneBackend": "s1ops.monitor.backends",
    "OpenAIDecisionsBackend": "s1ops.monitor.backends",
    "Backend": "s1ops.monitor.runner",
    "BackendError": "s1ops.monitor.runner",
    "BackendResponse": "s1ops.monitor.runner",
    "DeterministicMockBackend": "s1ops.monitor.runner",
    "expand_probes": "s1ops.monitor.runner",
    "run_batch": "s1ops.monitor.runner",
    "CompileError": "s1ops.improve.compiler",
    "CompileResult": "s1ops.improve.compiler",
    "compile_question": "s1ops.improve.compiler",
    "CompiledBackend": "s1ops.monitor.backends",
    "CompiledDecision": "s1ops.runtime.compiled",
    "CompiledModel": "s1ops.runtime.compiled",
    "CompiledModelError": "s1ops.runtime.compiled",
    "TrafficMonitor": "s1ops.runtime.compiled",
    "UnfamiliarInputError": "s1ops.runtime.compiled",
    "load_compiled": "s1ops.runtime.compiled",
    "DecisionGate": "s1ops.runtime.gate",
    "GateDecision": "s1ops.runtime.gate",
    "ModelServedMismatchError": "s1ops.runtime.gate",
    "PolicyIntegrityError": "s1ops.runtime.gate",
    "RecordBuildError": "s1ops.contracts.records",
    "CompareInputError": "s1ops.eval.compare",
    "DriftInputError": "s1ops.monitor.drift",
    "RoutingInputError": "s1ops.runtime.routing",
    "BudgetExceeded": "s1ops.ledger.journal",
    "Ledger": "s1ops.ledger.journal",
    "LedgerCorrupt": "s1ops.ledger.journal",
    "LedgerUnusable": "s1ops.ledger.journal",
}

__all__ = [
    "__version__",
    "NoulQuestion",
    "ChoiceQuestion",
    "ScoreQuestion",
    "QuestionModel",
    "question_id",
    "parse_wire_question",
    "to_openai_decision",
    "Record",
    "RecordError",
    "Group",
    "Selection",
    "DecisionStore",
    "StoreError",
    "SyncResult",
    "sync_records",
    "build_record",
    "parse_record",
    "read_records",
    "read_records_hashed",
    "select",
    "state_sha256",
    "PolicyEntry",
    "PolicyFingerprintError",
    "save_policies",
    "load_policies",
    "Fit",
    "FitError",
    "FitApplyError",
    "AppliedFits",
    "apply_fits",
    "fit_group",
    "transform",
    "load_fits",
    "save_fits",
    "fit_for",
    "audit_group",
    "compare_records",
    "CertifiedThreshold",
    "NearestThreshold",
    "certify_threshold",
    "select_threshold",
    "NoCutoffError",
    "tune_policy",
    "HeldOutItemError",
    "check_policies",
    "read_tuned_on",
    "AcceptedSample",
    "SampleKeyError",
    "estimate_accepted",
    "sample_accepted",
    "ManifestError",
    "TrainedItemError",
    "TrainingManifest",
    "build_manifest",
    "load_manifest",
    "save_manifest",
    "TrainingDataError",
    "TrainRun",
    "TrainRunError",
    "build_trainrun",
    "load_trainrun",
    "save_trainrun",
    "lint_path",
    "DriftReport",
    "audit_drift",
    "psi",
    "jensen_shannon",
    "Backend",
    "BackendError",
    "BackendResponse",
    "DeterministicMockBackend",
    "HttpSystemOneBackend",
    "OpenAIDecisionsBackend",
    "expand_probes",
    "run_batch",
    "CompileError",
    "CompileResult",
    "compile_question",
    "CompiledBackend",
    "CompiledDecision",
    "CompiledModel",
    "CompiledModelError",
    "TrafficMonitor",
    "UnfamiliarInputError",
    "load_compiled",
    "DecisionGate",
    "GateDecision",
    "ModelServedMismatchError",
    "PolicyIntegrityError",
    "RecordBuildError",
    "CompareInputError",
    "DriftInputError",
    "RoutingInputError",
    "BudgetExceeded",
    "Ledger",
    "LedgerCorrupt",
    "LedgerUnusable",
]


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
