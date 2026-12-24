"""Langfuse exporter for System 1 records, scores, dataset runs, and annotation queues.

Enforces `safe-v1` (body-free by default): item `state` text is never emitted.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from s1ops.contracts.records import Record, as_records, reparse, score_level, surrogate_problem
from s1ops.contracts.schemas import PolicyEntry, check_policies_usable
from s1ops.improve.trainrun import TrainRun, TrainRuns, TrainRunError, runs_by_checkpoint
from s1ops.runtime.routing import ROUTING_RULE, policy_distribution, route


def _id_seed(record: Record, fields: Sequence[str | None], *names: str) -> str:
    """The text an exported id is the hash of: `fields` joined with `:`, or, where that could be
    another item's text too, as a JSON array.

    The joined text can be read two ways when a `:` is in the dataset, the item id or one of
    `names` (the question id, where it is a field), and the dataset `"None"` reads as no dataset. A
    `:` in the run name or the model alone leaves one reading within an export, so those ids stay
    as they were. The two forms never meet: an array ends in `]`, a joined text in a state hash (or
    its absence) or a primitive."""
    ambiguous = record.dataset == "None" or any(":" in v for v in (record.dataset or "", record.item_id, *names))
    return json.dumps(fields) if ambiguous else ":".join(map(str, fields))


def _trace_id(record: Record, run_name: str = "s1ops-run") -> str:
    raw = _id_seed(record, [run_name, record.dataset, record.item_id, record.raw.get("state_sha256", "")])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _observation_id(record: Record, run_name: str = "s1ops-run") -> str:
    raw = _id_seed(
        record,
        [run_name, record.dataset, record.item_id, record.question_id, record.model_served, record.primitive],
        record.question_id,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _predict_info(
    record: Record,
    policy: PolicyEntry | None = None,
) -> dict[str, Any]:
    """Compute scalar p_raw, p_calib, brier, and policy_action for a Record."""
    raw_row = record.raw
    calib = raw_row.get("calib") if isinstance(raw_row.get("calib"), dict) else None

    if record.primitive == "noul":
        p_raw = float(raw_row["p"])
        # The parser checks calib.p, as drift sees it.
        p_cal = reparse(record, use_calib=True).probs[1] if calib and "p" in calib else None
        if policy is not None:
            # The distribution the policy was tuned on, whatever the record carries.
            classes, probs = policy_distribution(policy, record)
            p_eff = probs[1]
            routed = route(policy, classes, probs)
            action, predicted = routed.action, routed.predicted
        else:
            p_eff = p_cal if p_cal is not None else p_raw
            predicted = p_eff >= 0.5
            action = "ALLOW" if predicted else "BLOCK"
        brier_val: float | None = None
        if isinstance(record.label, bool):
            y = 1.0 if record.label else 0.0
            brier_val = (p_eff - y) ** 2

        return {
            "p_raw": round(p_raw, 6),
            "p_calib": round(p_cal, 6) if p_cal is not None else None,
            "p_effective": round(p_eff, 6),
            "predicted": predicted,
            "brier": round(brier_val, 6) if brier_val is not None else None,
            "policy_action": action,
            "routing_rule": ROUTING_RULE if policy is not None else None,
        }

    # choice or score
    probs_raw: dict[str, float] = dict(raw_row["probabilities"])
    has_cal = bool(calib) and "probabilities" in calib
    if has_cal:
        # Before dict(): the parser refuses a calib.probabilities that is not a distribution, or
        # whose keys differ from the raw ones, naming the file, as drift does.
        reparse(record, use_calib=True)
    probs_cal: dict[str, float] | None = dict(calib["probabilities"]) if has_cal else None
    if policy is None:
        probs_eff = probs_cal if probs_cal is not None else probs_raw
        predicted = max(probs_eff.items(), key=lambda kv: (kv[1], kv[0]))[0]
        action = f"SELECT:{predicted}"
    else:
        # The distribution the policy was tuned on, whatever the record carries, renormalized as
        # routed: p_effective and brier describe what was decided on, as the gate reports it.
        classes, probs = policy_distribution(policy, record)
        routed = route(policy, classes, probs)
        # Export labels as the record wrote them ("01" is not reported as "1").
        label_of = {score_level(k): k for k in probs_raw} if record.primitive == "score" else {k: k for k in probs_raw}
        probs_eff = {label_of[c]: q for c, q in zip(classes, probs)}
        predicted = label_of[routed.predicted]
        action = "ESCALATE" if routed.escalated else f"SELECT:{predicted}"
    p_raw = float(probs_raw[predicted])
    p_cal = float(probs_cal[predicted]) if probs_cal is not None else None
    p_eff = float(probs_eff[predicted])

    brier_val = None
    lbl_str = None if record.label is None else str(record.label)
    if record.primitive == "score" and record.label is not None:
        lbl_str = {score_level(k): k for k in probs_eff}.get(record.label)
    if lbl_str is not None and lbl_str in probs_eff:
        brier_val = sum(
            (float(p) - (1.0 if k == lbl_str else 0.0)) ** 2
            for k, p in probs_eff.items()
        )

    return {
        "p_raw": round(p_raw, 6),
        "p_calib": round(p_cal, 6) if p_cal is not None else None,
        "p_effective": round(p_eff, 6),
        "predicted": predicted,
        "brier": round(brier_val, 6) if brier_val is not None else None,
        "policy_action": action,
        "routing_rule": ROUTING_RULE if policy is not None else None,
    }


CANDIDATE_KEYS = ("dataset", "item_id", "question_id", "label", "predicted", "score", "score_rule")
"""What an annotation candidate may hold: the fields of a `labelaudit` flag (`Flag.as_dict()`).
`item_id` and `question_id` are required strings; every value is a scalar."""
_CANDIDATE_REQUIRED = ("item_id", "question_id")


def annotation_candidate(n: int, item: object) -> dict[str, Any]:
    """The queue metadata of the `n`-th (1-based) annotation candidate, checked for `safe-v1`.

    A candidate holds only `CANDIDATE_KEYS`, each a JSON scalar (`None`, a `bool`, an `int`, a
    finite `float`, or a string without a lone surrogate), so no `state` or other text a caller
    put in it, at any depth, reaches the export. Anything else is a `ValueError` naming the
    candidate and the key or type, never a value."""
    if not isinstance(item, Mapping):
        raise ValueError(f"annotation candidate {n} must be a mapping, got {type(item).__name__}")
    out: dict[str, Any] = {}
    for key, value in item.items():
        if not isinstance(key, str):
            raise ValueError(f"annotation candidate {n} has a key of type {type(key).__name__}")
        if key not in CANDIDATE_KEYS:
            if surrogate_problem("key", key) is not None or not key.isprintable() or len(key) > 64:
                raise ValueError(f"annotation candidate {n} has a key that is not one of {', '.join(CANDIDATE_KEYS)}")
            raise ValueError(
                f"annotation candidate {n} has key {key!r}, which is not one of {', '.join(CANDIDATE_KEYS)}"
                + (" (safe-v1: a state is never exported)" if key == "state" else "")
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"annotation candidate {n}: {key} is not a finite number")
        if value is not None and not isinstance(value, (str, bool, int, float)):
            raise ValueError(f"annotation candidate {n}: {key} must be a scalar, got {type(value).__name__}")
        if isinstance(value, str):
            problem = surrogate_problem(f"annotation candidate {n}: {key}", value)
            if problem is not None:
                raise ValueError(problem)
        out[key] = value
    for key in _CANDIDATE_REQUIRED:
        if not isinstance(out.get(key), str) or not out[key]:
            raise ValueError(f"annotation candidate {n}: {key} must be a non-empty string")
    return out


def build_langfuse_events(
    records: Iterable[Record | dict[str, Any]],
    *,
    run_name: str = "s1ops-eval",
    policies: list[PolicyEntry] | None = None,
    annotation_candidates: list[dict[str, Any]] | None = None,
    redaction: str = "safe-v1",
    training_runs: Sequence[TrainRun] | None = None,
) -> dict[str, Any]:
    """Build Langfuse-compatible batch ingestion events (safe-v1 body-free by default).

    `training_runs` are the `s1-trainrun/1` records of checkpoints among the records' models: the
    payload then carries each record as written (`training_runs`, by checkpoint), and every
    observation such a checkpoint answered names its run (`metadata.trainrun_id`). Each is checked
    as a record file is, so it holds the fields of `s1-trainrun/1` and no other, such as `state`.
    Without any, the payload has neither.

    `annotation_candidates` become annotation queue items, each checked by `annotation_candidate`
    before anything is built: only `CANDIDATE_KEYS`, scalar values, so a `state` at any depth is
    refused rather than dropped."""
    if redaction != "safe-v1":
        raise ValueError(
            f"Unsupported redaction profile {redaction!r}; s1ops enforces 'safe-v1' (body-free)"
        )
    candidates = [annotation_candidate(n, item) for n, item in enumerate(annotation_candidates or (), start=1)]
    runs: TrainRuns = {}
    records = as_records(records)  # read once, a record at a time unless the runs need them all first
    if training_runs:
        records = list(records)
        runs = runs_by_checkpoint(training_runs, [r.model_served for r in records], "the exported records")

    policy_map: dict[tuple[str, str, str], PolicyEntry] = {}
    if policies:
        policies = list(policies)  # read once: an iterator would be empty after the check
        check_policies_usable(policies)
        for pol in policies:
            policy_map[(pol.question_id, pol.model_served, pol.primitive)] = pol
            run = runs.get(pol.model_served)
            if run is not None and pol.trainrun_id not in (None, run.trainrun_id):
                # One name, two runs. A row holds only the name, so which of them answered is not known here,
                # and following the policy could put the wrong run on every observation.
                source = run.path if run.path is not None else "the training-run record"
                raise TrainRunError(
                    f"{source}: is run {run.trainrun_id} of {pol.model_served!r}, and the policy for question "
                    f"{pol.question_id} was tuned on run {pol.trainrun_id} of that name; "
                    "pass the record of the run that answered these records, and a policy tuned on that run's answers"
                )

    dataset_run_items: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []

    n_records = 0
    for r in records:
        n_records += 1
        if r.model_served is None:
            continue
        tid = _trace_id(r, run_name=run_name)
        oid = _observation_id(r, run_name=run_name)
        pol = policy_map.get((r.question_id, r.model_served, r.primitive))
        info = _predict_info(r, pol)

        obs = {
            "id": oid,
            "traceId": tid,
            "type": "GENERATION",
            "name": f"s1.{r.primitive}.{r.question_id}",
            "model": r.model_served,
            "input": {
                "dataset": r.dataset,
                "item_id": r.item_id,
                "state_sha256": r.raw.get("state_sha256"),
                "question_id": r.question_id,
                "primitive": r.primitive,
            },
            "output": {
                "p_raw": info["p_raw"],
                "p_calib": info["p_calib"],
                "predicted": info["predicted"],
                "policy_action": info["policy_action"],
            },
            "metadata": {
                "redaction": "safe-v1",
                "model_requested": r.model_requested,
                "latency_ms": r.raw.get("latency_ms"),
            },
        }
        if info["routing_rule"] is not None:
            obs["metadata"]["routing_rule"] = info["routing_rule"]
        if r.model_served in runs:
            obs["metadata"]["trainrun_id"] = runs[r.model_served].trainrun_id
        observations.append(obs)

        dataset_run_items.append(
            {
                "runName": run_name,
                "datasetName": r.dataset or "default",
                "datasetItemId": r.item_id,
                "traceId": tid,
                "observationId": oid,
            }
        )

        prefix = f"s1.{r.question_id}"
        scores.append(
            {
                "traceId": tid,
                "observationId": oid,
                "name": f"{prefix}.p_raw",
                "dataType": "NUMERIC",
                "value": info["p_raw"],
            }
        )
        if info["p_calib"] is not None:
            scores.append(
                {
                    "traceId": tid,
                    "observationId": oid,
                    "name": f"{prefix}.p_calib",
                    "dataType": "NUMERIC",
                    "value": info["p_calib"],
                }
            )
        if info["brier"] is not None:
            scores.append(
                {
                    "traceId": tid,
                    "observationId": oid,
                    "name": f"{prefix}.brier",
                    "dataType": "NUMERIC",
                    "value": info["brier"],
                }
            )
        scores.append(
            {
                "traceId": tid,
                "observationId": oid,
                "name": f"{prefix}.policy_action",
                "dataType": "CATEGORICAL",
                "stringValue": info["policy_action"],
            }
        )

    queue_items: list[dict[str, Any]] = []
    for safe_item in candidates:
        queue_items.append(
            {
                "queueName": f"{run_name}-labelaudit",
                "objectType": "OBSERVATION",
                "dataset": safe_item.get("dataset"),
                "item_id": safe_item["item_id"],
                "question_id": safe_item["question_id"],
                "metadata": safe_item,
            }
        )

    payload: dict[str, Any] = {
        "schema": "s1-langfuse-export/1",
        "redaction": "safe-v1",
        "run_name": run_name,
        "summary": {
            "n_records": n_records,
            "n_observations": len(observations),
            "n_scores": len(scores),
            "n_annotation_queue_items": len(queue_items),
        },
        "dataset_run_items": dataset_run_items,
        "observations": observations,
        "scores": scores,
        "annotation_queue_items": queue_items,
    }
    if runs:
        payload["summary"]["n_training_runs"] = len(runs)
        payload["training_runs"] = [dict(run.doc) for run in runs.values()]
    return payload


def export_langfuse_file(
    path: str | Path,
    records: Iterable[Record | dict[str, Any]],
    *,
    run_name: str = "s1ops-eval",
    policies: list[PolicyEntry] | None = None,
    annotation_candidates: list[dict[str, Any]] | None = None,
    training_runs: Sequence[TrainRun] | None = None,
) -> dict[str, Any]:
    """Write Langfuse export bundle to disk and return the payload."""
    payload = build_langfuse_events(
        records,
        run_name=run_name,
        policies=policies,
        annotation_candidates=annotation_candidates,
        redaction="safe-v1",
        training_runs=training_runs,
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
