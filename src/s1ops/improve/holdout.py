"""Held-out check of compiled policies (`s1 policy check`, `s1-policy-check/1`).

`s1 policy tune` records in `metrics_on_split` what a policy does on the records its threshold
or band was chosen on. `check_policies` counts the same things, by the same routing rule, on
records the policy was not tuned on and its fit was not fitted on, and bounds each rate from above
with an exact binomial bound.

Two overlaps are refused, each against what a file records rather than against a mark on a record:
the tuning sample, read from the records file the policy names by `source_sha256`
(`read_tuned_on`), and the fit's sample, by `apply_fits`, which calibrates the scored rows from
their raw probabilities. A `calib` a record already carries is never read.
"""

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import NotRequired

from s1ops.contracts._validation import PicklableError, TypedDict
from s1ops.contracts.records import GroupKey, ItemKey, Record, as_records, read_records_hashed, reparse, select
from s1ops.contracts.schemas import PolicyEntry, check_policy
from s1ops.improve.calibrate import Fit, FitError, apply_fits
from s1ops.improve.policy import clopper_pearson_upper, tuned_rows
from s1ops.runtime.routing import ROUTING_RULE, route_record

POLICY_CHECK_SCHEMA = "s1-policy-check/1"


class HeldOutItemError(PicklableError, ValueError):
    """A record that is not held out from its policy: the policy was tuned on its item. Carries the
    record's 1-based line and its file (`Record.path`, `None` for a record built by
    `parse_record`); the message starts with them, as a `FitApplyError`'s does. (An item the
    policy's fit was fitted on is `apply_fits`' own `FitApplyError`, kind `"in_sample"`.)"""

    def __init__(self, line: int, path: str | Path | None, message: str) -> None:
        self.line, self.path = line, path
        where = f"line {line}" if path is None else f"{path}: line {line}"
        super().__init__(f"{where}: {message}")


class FalsePass(TypedDict):
    """Of a yes/no policy's label-false records, those it did not block."""

    n_false: int
    false_pass: int
    false_pass_rate: float | None
    false_pass_upper: float | None


class CheckedPolicy(TypedDict):
    """One policy's row of a `PolicyCheckReport`. A rate, bound or verdict over no record is `None`."""

    question_id: str
    model_served: str
    primitive: str
    policy_sha256: str
    mode: str
    calibrated: bool
    fit_sha256: str | None
    fit_applied: str | None
    error_budget: float | None
    n: int
    accepted: int
    errors: int
    coverage: float | None
    accepted_error: float | None
    accepted_error_upper: float | None
    meets_budget: bool | None
    false_pass: NotRequired[FalsePass]
    """A `noul` policy's only."""


class UncoveredGroup(TypedDict):
    """A group of the records that no policy covers."""

    question_id: str
    model_served: str
    primitive: str
    n: int


class PolicyCheckReport(TypedDict):
    """What `check_policies` returns."""

    alpha: float
    routing_rule: str
    policies: list[CheckedPolicy]
    no_policy: list[UncoveredGroup]


def _key(policy: PolicyEntry) -> GroupKey:
    return (policy.question_id, policy.model_served, policy.primitive)


def _name(policy: PolicyEntry) -> str:
    return f"policy for {policy.question_id} ({policy.model_served})"


def _unique_keys(policies: Sequence[PolicyEntry]) -> list[GroupKey]:
    """One policy per group, as `load_policies` and `DecisionGate` require: the tuned items and the
    fit are looked up by the group key."""
    for policy in policies:
        check_policy(policy)
    keys = [_key(p) for p in policies]
    repeated = sorted(k for k, n in Counter(keys).items() if n > 1)
    if repeated:
        raise ValueError(f"more than one policy for {repeated}")
    return keys


def read_tuned_on(path: str | Path, policies: Iterable[PolicyEntry]) -> tuple[dict[GroupKey, frozenset[ItemKey]], str]:
    """The items each of `policies` was tuned on, read from the records file `s1 policy tune` was
    given, and that file's SHA-256.

    The file is read once. Every policy must name it (`source_sha256`), so a policy that records
    no tuning file, or another one, is refused, as is a policy whose group the file does not hold.
    The items are those of `select(..., allow_model_mismatch=True)`, which is what the tuner read:
    every answered, labeled record of the group.
    """
    policies = list(policies)  # an iterator would be empty after the first pass, and check nothing
    keys = _unique_keys(policies)
    records, sha = read_records_hashed(path)
    for policy in policies:
        if not policy.source_sha256:
            raise ValueError(
                f"{path}: the {_name(policy)} names no tuning file (its source_sha256 is empty, which "
                "`s1 policy tune` never writes), so no file can be shown to be the one it was tuned on"
            )
        if policy.source_sha256 != sha:
            raise ValueError(
                f"{path}: the {_name(policy)} names a tuning file with SHA-256 {policy.source_sha256}, "
                f"and this file's is {sha}; pass the records file `s1 policy tune` was given"
            )
    items = {grp.key: frozenset(grp.items) for grp in select(records, allow_model_mismatch=True).groups}
    for policy, key in zip(policies, keys):
        if key not in items:
            raise ValueError(f"{path}: no answered, labeled record of the group the {_name(policy)} was tuned on")
    return {key: items[key] for key in keys}, sha


def check_policies(
    records: Iterable[Record | dict],
    policies: Iterable[PolicyEntry],
    tuned: Mapping[GroupKey, Collection[ItemKey]],
    *,
    fits: Sequence[Fit] | None = None,
    alpha: float = 0.05,
) -> PolicyCheckReport:
    """What each of `policies` does on `records` it was not tuned on, with one-sided `1 - alpha`
    Clopper-Pearson upper bounds.

    `records`: the held-out records; the answered, labeled ones of a policy's group are counted.
    Each is parsed again from its `raw`, whatever options it was read with, and routing reads the
    probabilities from `raw` once more. So each needs a `raw` of its own, as `read_records` gives
    it: a dictionary reused for several rows would give them all the last one's probabilities.
    No argument, nor anything in it, may change during the call: no deep copy is made.
    `tuned`: for every policy's group key, the `(dataset, item_id)` pairs it was tuned on
    (`read_tuned_on`). A key that is missing is refused; an empty collection is the caller's word
    that nothing overlaps, and then nothing is compared. A record of a group that is among its
    items raises `HeldOutItemError`.
    `fits`: needed for a policy tuned on calibrated probabilities. Its rows are calibrated from
    their raw probabilities by `apply_fits`, which raises `FitApplyError` (kind `"in_sample"`) for
    an item the fit was fitted on. A raw policy's rows are routed as they are.

    Each row is routed by `route_record`, as the gate, drift and both exporters route. A fit other
    than the one a policy records (`fit_sha256`) is refused before any row is read, as the gate
    refuses it, whether or not the policy has a record here; a policy that records none takes the
    fit given. `fit_applied` in a row is the `fit_sha256` of the fit its group's records are
    calibrated with (`None` for a raw policy), also when there is no record to calibrate.

    Returns `{"alpha", "routing_rule", "policies": [...], "no_policy": [...]}`: one row per policy,
    in the order given (one whose group has no record here has `n: 0`), and the groups of `records`
    that no policy covers. A count over an empty denominator is 0; its rate, bound and verdict are
    `None`. `meets_budget` is `accepted_error_upper <= error_budget`, `None` for a policy without a
    budget. A noul row also holds `false_pass`: of the label-false records, those not blocked.
    """
    # Compared, never converted: an integer past the float range is refused like any other.
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    policies = list(policies)  # as in `read_tuned_on`
    keys = _unique_keys(policies)
    missing = [key for key in keys if key not in tuned]
    if missing:
        raise ValueError(f"no tuned items given for {missing}; pass each policy's tuning items, as `read_tuned_on` reads them")
    given = list(fits or [])
    repeated = sorted(k for k, n in Counter(x.key for x in given).items() if n > 1)
    if repeated:
        raise FitError(f"more than one fit for {repeated}")
    by_key = {x.key: x for x in given}
    for policy, key in zip(policies, keys):
        if not policy.calibrated:
            continue
        if key not in by_key:
            raise ValueError(
                f"{_name(policy)} was tuned on calibrated probabilities, and no fit for it was given; "
                "pass the fits.json it was tuned through"
            )
        # The gate's rule, here for a policy without a record too: its rows would never be routed.
        if policy.fit_sha256 is not None and by_key[key].fit_sha256 != policy.fit_sha256:
            raise ValueError(
                f"{_name(policy)} was tuned through fit {policy.fit_sha256!r}, but the fit given is "
                f"{by_key[key].fit_sha256!r}; pass the fits.json it was tuned through"
            )

    # A record may have been read by other rules than the ones here (`require_answer=False` leaves
    # its label out, which would drop it from the counts and the refusals below).
    records = [reparse(record) for record in as_records(records)]
    select(records, allow_model_mismatch=True)  # a repeated item, or classes that differ within a group
    rows = tuned_rows(records)
    checked: list[CheckedPolicy] = []
    for policy, key in zip(policies, keys):
        scored = rows.get(key, [])
        seen = frozenset((dataset, item_id) for dataset, item_id in tuned[key])
        for record in scored:
            if record.item in seen:
                raise HeldOutItemError(
                    record.line,
                    record.path,
                    f"item {record.item} (dataset, item_id) is among the records the {_name(policy)} "
                    "was tuned on; check a policy on records it was not tuned on",
                )
        fit = by_key[key] if policy.calibrated else None
        if fit is not None and scored:
            scored = apply_fits(scored, [fit]).records
        checked.append(_checked(policy, fit, scored, alpha))

    covered = set(keys)
    no_policy: list[UncoveredGroup] = [
        {"question_id": key[0], "model_served": key[1], "primitive": key[2], "n": len(rows[key])}
        for key in sorted(rows)
        if key not in covered
    ]
    return {"alpha": alpha, "routing_rule": ROUTING_RULE, "policies": checked, "no_policy": no_policy}


def _checked(policy: PolicyEntry, fit: Fit | None, records: Sequence[Record], alpha: float) -> CheckedPolicy:
    """One policy's row: `routed_metrics`' counts over `records`, and the bounds."""
    accepted = errors = n_false = false_pass = 0
    for record in records:
        routed = route_record(policy, record)
        if not routed.escalated:
            accepted += 1
            errors += routed.predicted != record.label
        if policy.primitive == "noul" and record.label is False:
            n_false += 1
            false_pass += routed.action != "BLOCK"
    n = len(records)
    upper = clopper_pearson_upper(errors, accepted, alpha) if accepted else None
    row: CheckedPolicy = {
        "question_id": policy.question_id,
        "model_served": policy.model_served,
        "primitive": policy.primitive,
        "policy_sha256": policy.policy_sha256,
        "mode": policy.mode,
        "calibrated": policy.calibrated,
        "fit_sha256": policy.fit_sha256,
        "fit_applied": None if fit is None else fit.fit_sha256,
        "error_budget": policy.error_budget,
        "n": n,
        "accepted": accepted,
        "errors": errors,
        "coverage": accepted / n if n else None,
        "accepted_error": errors / accepted if accepted else None,
        "accepted_error_upper": upper,
        "meets_budget": None if upper is None or policy.error_budget is None else bool(upper <= policy.error_budget),
    }
    if policy.primitive == "noul":
        row["false_pass"] = {
            "n_false": n_false,
            "false_pass": false_pass,
            "false_pass_rate": false_pass / n_false if n_false else None,
            "false_pass_upper": clopper_pearson_upper(false_pass, n_false, alpha) if n_false else None,
        }
    return row
