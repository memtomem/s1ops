"""A policy `load_policies` refuses is refused wherever a policy made in memory is used or written.

`PolicyEntry` checks nothing when it is built, and routing reads a band only when the mode and both
bounds say so. A policy built by hand with its bounds the wrong way round was therefore routed by
`DecisionGate`: `band_lo=0.8, band_hi=0.2` allowed `p = 0.3`. The file's reader has always
refused such a row; these tests hold the writer, the gate and every report that takes policies to
the reader's rule.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from s1ops.bridges.langfuse import build_langfuse_events
from s1ops.bridges.openinference import build_openinference_spans
from s1ops.contracts.records import parse_record
from s1ops.contracts.schemas import POLICY_SCHEMA, PolicyEntry, check_policy, load_policies, policy_problem, save_policies
from s1ops.improve.holdout import check_policies, read_tuned_on
from s1ops.improve.livecheck import sample_accepted
from s1ops.monitor.drift import audit_drift
from s1ops.runtime.gate import DecisionGate

QID, MODEL = "q-0000000000000000", "m"
KEY = (QID, MODEL, "noul")


def _policy(**over) -> PolicyEntry:
    fields = dict(question_id=QID, model_served=MODEL, primitive="noul", mode="escalation_band", split="eval", n=10, band_lo=0.2, band_hi=0.8)
    return PolicyEntry(**{**fields, **over})


def _threshold(**over) -> PolicyEntry:
    return _policy(**{**dict(mode="error_budget", band_lo=None, band_hi=None, threshold=0.9, error_budget=0.1), **over})


def _records(tag: str = "i") -> list:
    rows = [
        {"schema": "s1-record/1", "dataset": "d", "item_id": f"{tag}{n}", "question_id": QID, "primitive": "noul",
         "model_requested": MODEL, "model_served": MODEL, "p": p, "label": p >= 0.5}
        for n, p in enumerate((0.95, 0.9, 0.7, 0.5, 0.3, 0.1, 0.05))
    ]
    return [parse_record(row, n + 1) for n, row in enumerate(rows)]


class _Floatable:
    def __float__(self) -> float:
        return 0.75


# What a hand may write, and the reader's word for it.
INVALID = {
    "reversed band": (_policy(band_lo=0.8, band_hi=0.2), "band_lo and band_hi must satisfy 0 <= band_lo <= band_hi <= 1"),
    "band outside the unit interval": (_policy(band_lo=2, band_hi=3), "band_lo and band_hi must satisfy 0 <= band_lo <= band_hi <= 1"),
    "band without its upper bound": (_policy(band_hi=None), "an escalation_band policy needs both band_lo and band_hi"),
    "mode that is none of the two": (_policy(mode="band"), "mode"),
    "another mode that is none": (_threshold(mode="threshold"), "mode"),
    "threshold as a percentage": (_threshold(threshold=90), "threshold"),
    "threshold that is not a number": (_threshold(threshold="0.9"), "threshold"),
    "budget policy with a band": (_threshold(band_lo=0.2, band_hi=0.8), "an error_budget policy has no band"),
    "raw policy naming a fit": (_threshold(fit_sha256="f" * 64), "an uncalibrated policy has no fit"),
    "no records": (_threshold(n=0), "n"),
    "primitive that is none": (_threshold(primitive="binary"), "primitive"),
    "categorical band": (_policy(primitive="choice"), "an escalation_band policy is noul-only"),
    "bound that is a NumPy scalar": (_policy(band_lo=np.float32(0.25)), "band_lo: must be a plain number, got float32"),
    "threshold that is a Decimal": (_threshold(threshold=Decimal("0.9")), "threshold: must be a plain number, got Decimal"),
    "bound that only converts to a float": (_policy(band_hi=_Floatable()), "band_hi: must be a plain number, got _Floatable"),
    "count that is a bool": (_threshold(n=True), "n: must be a plain number, got bool"),
}

SINKS = {
    "DecisionGate": lambda p: DecisionGate([p]),
    "save_policies": lambda p, path=None: save_policies([p], path),
    "check_policies": lambda p: check_policies(_records(), [p], {(p.question_id, p.model_served, p.primitive): set()}),
    "audit_drift": lambda p: audit_drift(_records("r"), _records("c"), policies=[p], psi_resamples=0),
    "build_langfuse_events": lambda p: build_langfuse_events(_records(), policies=[p]),
    "build_openinference_spans": lambda p: build_openinference_spans(_records(), policies=[p]),
    "sample_accepted": lambda p: sample_accepted(_records(), p, {}, 1, seed=0),
    # Before the file is looked for: the path names nothing.
    "read_tuned_on": lambda p: read_tuned_on("no-such-records.jsonl", [replace(p, source_sha256="a" * 64)]),
}


@pytest.mark.parametrize("sink", sorted(SINKS))
@pytest.mark.parametrize("case", sorted(INVALID))
def test_a_policy_the_reader_refuses_is_refused(tmp_path: Path, sink: str, case: str) -> None:
    policy, said = INVALID[case]
    with pytest.raises(ValueError) as refused:
        if sink == "save_policies":
            SINKS[sink](policy, tmp_path / "policy.json")
        else:
            SINKS[sink](policy)
    message = str(refused.value)
    assert message.startswith(f"policy for {QID} ({MODEL}): ") and said in message, message
    assert not (tmp_path / "policy.json").exists()


# Values no file can hold: only an entry made in memory has them.
MEMORY_ONLY = {"bound that is a NumPy scalar", "threshold that is a Decimal", "bound that only converts to a float", "count that is a bool"}


@pytest.mark.parametrize("case", sorted(set(INVALID) - MEMORY_ONLY))
def test_the_rule_is_the_reader_s(tmp_path: Path, case: str) -> None:
    """Each case, written as the file a hand would write, is refused by `load_policies` for the same reason."""
    policy, said = INVALID[case]
    assert said in policy_problem(policy)
    row = {name: getattr(policy, name) for name in policy.__dataclass_fields__ if name != "trainrun_id"}
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"schema": POLICY_SCHEMA, "policies": [row]}), encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        load_policies(path)
    assert said in str(refused.value) and str(refused.value).startswith(f"{path}: ")


@pytest.mark.parametrize("policy", [_policy(), _policy(band_lo=0.5, band_hi=0.5), _policy(band_lo=0, band_hi=1), _threshold(), _threshold(threshold=None), _threshold(threshold=1),
                                    _threshold(calibrated=True, fit_sha256="f" * 64), _threshold(calibrated=True), _threshold(trainrun_id="tr-" + "0" * 16)])
def test_a_policy_the_reader_takes_is_taken(tmp_path: Path, policy: PolicyEntry) -> None:
    assert policy_problem(policy) is None
    check_policy(policy)
    save_policies([policy], tmp_path / "policy.json")
    assert load_policies(tmp_path / "policy.json") == [policy]
    if not policy.calibrated:
        DecisionGate([policy]).evaluate_noul(question_id=QID, model_served=MODEL, p_raw=0.5)


def test_what_was_measured_before_the_check_is_now_refused() -> None:
    # On 06c3e59 this gate allowed p = 0.3 and p = 0.5.
    with pytest.raises(ValueError, match="band_lo and band_hi must satisfy"):
        DecisionGate([_policy(band_lo=0.8, band_hi=0.2)])


def test_a_refused_write_leaves_the_file_as_it_was(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    save_policies([_policy()], path)
    before = path.read_bytes()
    for entries in (
        [_policy(), _policy(band_lo=0.8, band_hi=0.2, model_served="other")],  # the second is refused, the first not written either
        [_policy(), _policy()],  # one group twice: the reader refuses that file
        [_policy(metrics_on_split={"rate": float("nan")})],  # the reader refuses NaN
        [_policy(metrics_on_split={"seen": {1, 2}})],  # not JSON
        [_policy(metrics_on_split={1: "a", "1": "b"})],  # two keys that JSON makes one
        [_policy(metrics_on_split={"pair": (1, 2)})],  # read back as a list
        [_policy(metrics_on_split={"made": (n for n in range(2))})],  # cannot be copied
        [_policy(metrics_on_split=_itself())],  # holds itself
        [_policy(source_sha256="\ud800")],  # not UTF-8
    ):
        with pytest.raises(ValueError):
            save_policies(entries, path)
        assert path.read_bytes() == before


def _itself() -> dict:
    metrics: dict = {}
    metrics["again"] = metrics
    return metrics


def test_a_write_is_the_bytes_it_was(tmp_path: Path) -> None:
    policies = [_policy(), _threshold(model_served="other", metrics_on_split={"n": 10, "name": "é", "nested": {"list": [1, 2.5, None, True]}})]
    save_policies(policies, tmp_path / "policy.json")
    doc = {"schema": POLICY_SCHEMA, "policies": [p.to_dict() for p in policies]}
    # In the platform's line endings, as the text-mode writer before it.
    text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    assert (tmp_path / "policy.json").read_bytes() == text.replace("\n", os.linesep).encode("utf-8")


@pytest.mark.parametrize("build", [build_langfuse_events, build_openinference_spans])
def test_policies_given_as_an_iterator_still_route(build) -> None:
    def actions(out) -> list:
        return sorted(json.dumps(out, sort_keys=True, default=str).split("policy_action")[1:])

    assert actions(build(_records(), policies=iter([_policy()]))) == actions(build(_records(), policies=[_policy()]))
    assert "ESCALATE" in json.dumps(build(_records(), policies=iter([_policy()])), default=str)


@pytest.mark.parametrize("sink", ["audit_drift", "build_langfuse_events", "build_openinference_spans"])
def test_two_policies_for_one_group_are_refused_where_one_used_to_win(sink: str) -> None:
    a, b = _policy(), _threshold()
    calls = {
        "audit_drift": lambda: audit_drift(_records("r"), _records("c"), policies=[a, b], psi_resamples=0),
        "build_langfuse_events": lambda: build_langfuse_events(_records(), policies=[a, b]),
        "build_openinference_spans": lambda: build_openinference_spans(_records(), policies=[a, b]),
    }
    with pytest.raises(ValueError, match="more than one policy for"):
        calls[sink]()


def test_what_is_not_a_policy_is_said_so() -> None:
    assert policy_problem({"mode": "error_budget"}) == "not a PolicyEntry, got dict"
    with pytest.raises(ValueError, match="not a PolicyEntry, got dict"):
        DecisionGate([{"mode": "error_budget"}])


def test_a_checked_policy_is_not_copied_or_changed() -> None:
    metrics = {"nested": {"deep": [1, 2, 3]}}
    policy = _policy(metrics_on_split=metrics)
    before = copy.deepcopy(policy)
    check_policy(policy)
    assert policy.metrics_on_split is metrics and policy == before


@pytest.mark.parametrize("options", [dict(), dict(noul_routing="threshold"), dict(band=(0, 1)), dict(max_false_pass=0.5), dict(noul_routing="threshold", error_budget=0)])
def test_what_tune_policy_makes_is_taken(tmp_path: Path, options) -> None:
    from s1ops.contracts.records import select
    from s1ops.improve.tune import tune_policy

    (group,) = select(_records()).groups
    policy = tune_policy(group, **options)
    check_policy(policy)
    save_policies([policy], tmp_path / "policy.json")
    assert load_policies(tmp_path / "policy.json") == [policy]
    DecisionGate([policy]).evaluate_noul(question_id=QID, model_served=MODEL, p_raw=0.5)
