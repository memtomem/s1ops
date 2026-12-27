"""Compile one group's routing policy: what `s1 policy tune` writes for it, as a function.

`tune_policy` takes the `Group` to tune on and returns the `PolicyEntry`; `save_policies` writes
entries as `policy.json`, and `DecisionGate` routes with them. `s1 policy tune` runs the same
code (`compile_policy`) for every group it selects, so the command and the function cannot differ.

Not imported by the gate: a process that only routes loads none of this.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import replace

from s1ops.contracts.records import Group, surrogate_problem
from s1ops.contracts.schemas import PolicyEntry
from s1ops.eval.metrics import routed_confidence, top_label
from s1ops.improve.policy import (
    CERTIFY_METHODS,
    CERTIFY_MIN_BUDGET,
    DevRecord,
    NearestThreshold,
    Prices,
    certify_threshold,
    choose,
    select_false_pass_cutoff,
    select_threshold,
    sweep,
)
from s1ops.improve.policy import grid as band_grid
from s1ops.runtime.routing import routed_metrics

ERROR_BUDGET = 0.10
"""The budget when `error_budget` is not given. A band given takes none then."""
CP_ALPHA = 0.05
COST_S1 = 0.00004
COST_SYS2 = 0.004
MAX_ESCALATION = 0.35
"""The F1 band's largest escalated share when `max_escalation` is not given."""

_TRAINRUN_ID = re.compile(r"tr-[0-9a-f]{16}")


class NoCutoffError(ValueError):
    """No cutoff keeps the false-pass rate (or its upper bound) of a noul group within `max_false_pass`."""

    def __init__(self, max_false_pass: float, use_cp_upper: bool, cp_alpha: float, n_false: int) -> None:
        self.max_false_pass = max_false_pass
        self.use_cp_upper = use_cp_upper
        self.cp_alpha = cp_alpha
        self.n_false = n_false
        bound = f"the Clopper-Pearson upper bound (alpha {cp_alpha:g})" if use_cp_upper else "the false-pass rate"
        super().__init__(
            f"no cutoff keeps {bound} at or under {max_false_pass:g} with {n_false} label-false items; "
            "more label-false items, a larger max_false_pass or a larger cp_alpha may help"
        )

    def __reduce__(self):
        return (type(self), (self.max_false_pass, self.use_cp_upper, self.cp_alpha, self.n_false))


def _check_options(
    group: Group,
    *,
    error_budget: float,
    use_cp_upper: bool,
    cp_alpha: float,
    cost_s1: float,
    cost_sys2: float,
    max_escalation: float | None,
    max_false_pass: float | None,
    noul_routing: str,
    band: tuple[float, float] | None,
    certify: float | None,
    certify_method: str | None,
    calibrated: bool,
    source_sha256: str,
    trainrun_id: str | None,
) -> None:
    def number(value: object) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        try:
            return math.isfinite(value)
        except OverflowError:  # an integer past the float range
            return False

    # `"false"` is true: a flag is a bool, or the policy says what was not asked for.
    for name, value in (("use_cp_upper", use_cp_upper), ("calibrated", calibrated)):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be True or False, got {value!r}")
    if not isinstance(source_sha256, str):
        raise ValueError(f"source_sha256 must be a string, got {type(source_sha256).__name__}")
    # The reader's rule for the field: `load_policies` refuses a file with any other.
    if trainrun_id is not None and not (isinstance(trainrun_id, str) and _TRAINRUN_ID.fullmatch(trainrun_id)):
        raise ValueError(f"trainrun_id must be the id of a training-run record (tr- and 16 hexadecimal digits), got {trainrun_id!r}")
    for name, value in (("cost_s1", cost_s1), ("cost_sys2", cost_sys2)):
        if not (number(value) and value >= 0.0):
            raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    if noul_routing not in ("band", "threshold"):
        raise ValueError(f"noul_routing must be 'band' or 'threshold', got {noul_routing!r}")
    if max_escalation is not None and not (number(max_escalation) and 0.0 <= max_escalation <= 1.0):
        raise ValueError(f"max_escalation must be a number in [0, 1], got {max_escalation!r}")
    if use_cp_upper and not (number(cp_alpha) and 0.0 < cp_alpha < 1.0):
        raise ValueError(f"cp_alpha must be in (0, 1), got {cp_alpha!r}")
    if not (number(error_budget) and 0.0 <= error_budget <= 1.0):
        raise ValueError(f"error_budget must be a number in [0, 1], got {error_budget!r}")
    if max_false_pass is not None and not (number(max_false_pass) and 0.0 <= max_false_pass < 1.0):
        raise ValueError(f"max_false_pass must be a number in [0, 1), got {max_false_pass!r}")
    by_threshold = noul_routing == "threshold"
    noul = group.primitive == "noul"
    if certify_method is not None and (not isinstance(certify_method, str) or certify_method not in CERTIFY_METHODS):
        raise ValueError(f"certify_method must be 'shares' or 'count', got {certify_method!r}")
    if certify is None and certify_method is not None:
        raise ValueError("certify_method says how certify chooses the threshold; pass certify with it")
    if certify is not None:
        if not (number(certify) and 0.5 <= certify < 1.0):
            raise ValueError(f"certify must be a confidence level in [0.5, 1), such as 0.95, got {certify!r}")
        if not CERTIFY_MIN_BUDGET <= error_budget < 1.0:
            raise ValueError(f"certify needs an error_budget in [{CERTIFY_MIN_BUDGET:g}, 1), got {error_budget!r}")
        for name, given in (("use_cp_upper", use_cp_upper), ("max_false_pass", max_false_pass is not None), ("band", band is not None)):
            if given:
                raise ValueError(f"certify chooses the error_budget threshold itself and does not cover {name}; pass one of them")
        if noul and not by_threshold:
            raise ValueError("certify covers a threshold, and a noul group is routed by the F1 band; pass noul_routing='threshold'")
    if band is not None:
        # A pair in order: a mapping's keys would pass for its bounds.
        if not isinstance(band, (tuple, list)) or len(band) != 2:
            raise ValueError(f"band must be a (lo, hi) pair, got {band!r}")
        lo, hi = band
        if not (number(lo) and number(hi) and 0.0 <= lo <= hi <= 1.0):
            raise ValueError(f"band needs 0 <= lo <= hi <= 1, got {lo!r} {hi!r}")
        if max_escalation is not None:
            raise ValueError("max_escalation sizes the F1 band, which band replaces; pass one of them")
        if max_false_pass is not None:
            raise ValueError("max_false_pass and band each replace the F1 band; pass one of them")
        if by_threshold:
            raise ValueError("noul_routing='threshold' and band each replace the F1 band; pass one of them")
        if not noul:
            raise ValueError(f"band applies to a noul group, and this one is {group.primitive}")
    if max_false_pass is not None:
        if max_escalation is not None:
            raise ValueError("max_escalation sizes the F1 band, which max_false_pass replaces; pass one of them")
        if by_threshold:
            raise ValueError("noul_routing='threshold' and max_false_pass each replace the F1 band; pass one of them")
        if not noul:
            raise ValueError(f"max_false_pass applies to a noul group, and this one is {group.primitive}")
    if by_threshold and max_escalation is not None:
        raise ValueError("max_escalation sizes the F1 band, which noul_routing='threshold' replaces; pass one of them")


def tune_policy(
    group: Group,
    *,
    error_budget: float | None = None,
    use_cp_upper: bool = False,
    cp_alpha: float = CP_ALPHA,
    cost_s1: float = COST_S1,
    cost_sys2: float = COST_SYS2,
    max_escalation: float | None = None,
    max_false_pass: float | None = None,
    noul_routing: str = "band",
    band: tuple[float, float] | None = None,
    certify: float | None = None,
    certify_method: str | None = None,
    calibrated: bool = False,
    fit_sha256: str | None = None,
    source_sha256: str = "",
    trainrun_id: str | None = None,
) -> PolicyEntry:
    """The policy `s1 policy tune` writes for `group`, with the same options under the same names.

    `group` holds the labeled records to tune on, from `select(...)`. What routes it:

    - a choice or score group: the lowest tie-safe threshold on the top probability whose accepted
      error is within `error_budget` (`mode='error_budget'`; a tie at the top is always escalated);
    - a noul group, by default: the F1 escalation band, escalating at most `max_escalation`
      (0.35) of the group; `error_budget` does not bound it, and `metrics_on_split.accepted_error`
      says what it does;
    - a noul group with `noul_routing='threshold'`: the `error_budget` threshold on `max(p, 1 - p)`;
    - a noul group with `band=(lo, hi)`: that band (escalate when `lo <= p < hi`), as chosen in the
      Workbench's simulator. `error_budget` does not bound it, so one not given is recorded as
      `None`, as is the `threshold` it would have tuned: `check_policies` then gives no
      `meets_budget`. Give one to have the band judged against it;
    - a noul group with `max_false_pass`: one cutoff, the smallest at which at most that share of
      the label-false items pass (`NoCutoffError` when none does).

    `error_budget` is 0.10 when it is not given, but for a `band`. `use_cp_upper` judges the budget, or `max_false_pass`, by its Clopper-Pearson upper bound at
    `cp_alpha`, at each candidate on its own. `certify` (a confidence level such as 0.95) chooses the
    threshold with `certify_threshold` instead and records `metrics_on_split.certificate`;
    `certify_method` is that function's `method` (`"shares"` when it is not given).
    `cost_s1` and `cost_sys2` price the F1 band's sweep.

    The group does not say which distribution it holds, so the rest is the caller's word:

    - `calibrated=True` when the group was selected from records read with `use_calib=True`, every
      one of which has the `calib` that `apply_fits` writes (a record without one is read with its
      raw probabilities), and `fit_sha256`, the `Fit.fit_sha256` they were all calibrated through.
      `s1ops.improve.policy.tuned_fit_sha256(group, tuned_rows(records)[group.key])` checks both
      and returns it. The gate then routes the calibrated answer, and refuses another fit
      than the one named (a `fit_sha256` of `None` names none, and the gate takes any).
    - With `certify`, the records must be ones the calibration was not fitted on.
    - `source_sha256` is the hash of the records file (`read_records_hashed`), for
      `read_tuned_on` and `check_policies`, which take every answered, labeled record of the
      group in that file as tuned on: pass it only when `group` holds all of them.
    - `trainrun_id` names the `s1-trainrun/1` record of the run that produced the model.

    Neither `source_sha256` nor `trainrun_id` changes what the policy routes.

    A `ValueError` names the argument: a `group` that is not a `Group` or holds no records, a hash
    holding a lone surrogate, a number out of its range, two of `band`, `max_false_pass`,
    `noul_routing='threshold'` and `max_escalation` that replace each other, `certify` with
    `use_cp_upper`, `max_false_pass`, `band` or a noul group's F1 band, and `band` or
    `max_false_pass` for a choice or score group. Such a group takes `noul_routing` and
    `max_escalation` and ignores them, as the command does for a file of several primitives.
    A number is written as a float, as the command writes it, so `band=(0, 1)` and `--band 0 1`
    make one `policy_sha256`.
    """
    if not isinstance(group, Group):
        raise ValueError(f"group must be a Group, as select(...) returns it, got {type(group).__name__}")
    if group.n == 0:
        raise ValueError("group holds no records to tune on")
    if fit_sha256 is not None and not isinstance(fit_sha256, str):
        raise ValueError(f"fit_sha256 must be a string, got {type(fit_sha256).__name__}")
    if calibrated is False and fit_sha256 is not None:
        raise ValueError("fit_sha256 names the fit of a calibrated distribution; pass calibrated=True with it")
    if certify is not None and calibrated is True and fit_sha256 is None:
        raise ValueError(
            "certify needs the fit a calibrated group was calibrated through (fit_sha256): "
            "the gate would run a policy that names none with any fit"
        )
    # `save_policies` writes both as they are, and no UTF-8 file holds a lone surrogate.
    for name, value in (("fit_sha256", fit_sha256), ("source_sha256", source_sha256)):
        problem = surrogate_problem(name, value) if isinstance(value, str) else None
        if problem:
            raise ValueError(problem)
    return compile_policy(
        group,
        error_budget=error_budget,
        use_cp_upper=use_cp_upper,
        cp_alpha=cp_alpha,
        cost_s1=cost_s1,
        cost_sys2=cost_sys2,
        max_escalation=max_escalation,
        max_false_pass=max_false_pass,
        noul_routing=noul_routing,
        band=band,
        certify=certify,
        certify_method=certify_method,
        calibrated=calibrated,
        fit_of=lambda: fit_sha256,
        source_sha256=source_sha256,
        trainrun_id=trainrun_id,
    )


def compile_policy(
    group: Group,
    *,
    error_budget: float | None,
    use_cp_upper: bool,
    cp_alpha: float,
    cost_s1: float,
    cost_sys2: float,
    max_escalation: float | None,
    max_false_pass: float | None,
    noul_routing: str,
    band: tuple[float, float] | None,
    certify: float | None,
    certify_method: str | None,
    calibrated: bool,
    fit_of: Callable[[], str | None],
    source_sha256: str,
    trainrun_id: str | None,
) -> PolicyEntry:
    """`tune_policy`, with the fit looked up (`fit_of()`) where `s1 policy tune` has always read
    it: after the threshold, band or cutoff is found and before the policy's metrics are counted.
    A refusal's order is part of what the command prints, so the command passes its own lookup."""
    # The default is no choice of the caller's, so a band given is not recorded as held to it.
    no_budget = band is not None and error_budget is None
    if error_budget is None:
        error_budget = ERROR_BUDGET
    _check_options(
        group,
        error_budget=error_budget,
        use_cp_upper=use_cp_upper,
        cp_alpha=cp_alpha,
        cost_s1=cost_s1,
        cost_sys2=cost_sys2,
        max_escalation=max_escalation,
        max_false_pass=max_false_pass,
        noul_routing=noul_routing,
        band=band,
        certify=certify,
        certify_method=certify_method,
        calibrated=calibrated,
        source_sha256=source_sha256,
        trainrun_id=trainrun_id,
    )
    # As argparse hands them over: `0` and `0.0` are two fingerprints.
    error_budget, cost_s1, cost_sys2 = float(error_budget), float(cost_s1), float(cost_sys2)
    if use_cp_upper:  # unchecked and unused otherwise
        cp_alpha = float(cp_alpha)
    if max_false_pass is not None:
        return _false_pass_policy(
            group,
            max_false_pass=float(max_false_pass),
            use_cp_upper=use_cp_upper,
            cp_alpha=cp_alpha,
            calibrated=calibrated,
            fit_of=fit_of,
            source_sha256=source_sha256,
            trainrun_id=trainrun_id,
        )
    noul = group.primitive == "noul"
    by_threshold = noul_routing == "threshold"
    # A threshold that routes is tuned on what it routes (a choice or score tie at the top is
    # escalated, so left out). Under the noul band it does not route, and keeps `top_label`'s,
    # so a band policy's file stays as it was.
    if noul and not by_threshold:
        conf, correct = top_label(group.P, group.y)
    else:
        conf, correct, _ = routed_confidence(group.primitive, group.P, group.y)
    certified = None
    if certify is not None:
        certified = certify_threshold(conf, correct, error_budget, confidence_level=float(certify), n_classes=len(group.classes), method=certify_method or "shares")
        tau = certified.threshold
    elif no_budget:
        tau = None
    else:
        tau = select_threshold(conf, correct, budget=error_budget, use_cp_upper=use_cp_upper, alpha=cp_alpha)

    band_lo = None
    band_hi = None
    if band is not None:
        # The band given, in place of the F1 sweep.
        band_lo, band_hi = float(band[0]), float(band[1])
    elif noul and not by_threshold:
        dev_recs = [
            DevRecord(
                id=item_id,
                p_jev=float(group.P[i, 1]),
                label=bool(group.y[i] == 1),
                llm=bool(group.y[i] == 1),
                jev_cost_usd=cost_s1,
                llm_cost_usd=cost_sys2,
            )
            for i, (_, item_id) in enumerate(group.items)
        ]
        swept = sweep(dev_recs, band_grid(0.10), Prices(jev_usd=cost_s1, llm_usd=cost_sys2))
        best = choose(swept, metric="f1", max_escalation_rate=MAX_ESCALATION if max_escalation is None else float(max_escalation))
        if best is not None:
            band_lo = best.band.lo
            band_hi = best.band.hi

    policy = PolicyEntry(
        question_id=group.question_id,
        model_served=group.model_served,
        primitive=group.primitive,
        mode="escalation_band" if (band_lo is not None and band_hi is not None) else "error_budget",
        split="eval",
        n=group.n,
        threshold=tau,
        error_budget=None if no_budget else error_budget,
        band_lo=band_lo,
        band_hi=band_hi,
        calibrated=calibrated,
        fit_sha256=fit_of(),
        source_sha256=source_sha256,
        trainrun_id=trainrun_id,
    )
    metrics = routed_metrics(policy, group, use_cp_upper=use_cp_upper, cp_alpha=cp_alpha)
    if certified is not None:
        metrics["certificate"] = {
            "confidence_level": certified.confidence_level,
            "certified": certified.threshold is not None,
            "thresholds_tested": certified.thresholds_tested,
            "min_accepted": certified.min_accepted,
        }
        if certified.method != "shares":  # no name: the rule every certificate up to 0.27.0 is from
            metrics["certificate"]["method"] = certified.method
        if certified.threshold is None:
            metrics["certificate"]["nearest"] = _nearest_shown(certified.nearest, group.n)
    return replace(policy, metrics_on_split=metrics)


_PRACTICAL_ACCEPTED = 10_000
"""Over this many accepted answers, a failed certificate's plan carries `_IMPRACTICAL`. A judgment of what
people will label, not a statistic."""

_IMPRACTICAL = (
    "This is too many labels to be a practical plan. If few answers were accepted here, the estimate is rough, "
    "and a larger new sample may show that far fewer are enough. If many were, raise the budget or improve the model."
)


def _nearest_shown(nearest: NearestThreshold | None, n: int) -> dict | None:
    """The plan for a new sample, in records like the group's `n`: ties at the top, which no threshold
    accepts, included. Rounded up to two digits, since it is an estimate. `note` is there only for a plan
    too large to be practical, by its accepted answers: a small accepted share raises `records_needed` too."""
    if nearest is None:
        return None
    # In whole numbers, so the last digit does not hang on a float.
    records = -(-nearest.accepted_needed * n // nearest.accepted)
    step = 10 ** max(0, len(str(records)) - 2)
    shown = {
        "threshold": nearest.threshold,
        "accepted": nearest.accepted,
        "errors": nearest.errors,
        "records_needed": -(-records // step) * step,
    }
    if nearest.accepted_needed > _PRACTICAL_ACCEPTED:
        shown["note"] = _IMPRACTICAL
    return shown


def _false_pass_policy(
    group: Group,
    *,
    max_false_pass: float,
    use_cp_upper: bool,
    cp_alpha: float,
    calibrated: bool,
    fit_of: Callable[[], str | None],
    source_sha256: str,
    trainrun_id: str | None,
) -> PolicyEntry:
    """A noul policy that passes (does not block) `p >= cutoff`, the smallest cutoff at which the
    share of the group's label-false items that pass, as a double, is at most `max_false_pass`
    (with `use_cp_upper`, that share's Clopper-Pearson upper bound; `select_false_pass_cutoff`).
    Written as a band with `band_lo == band_hi`, so it never escalates and the gate routes it unchanged."""
    p, label = group.P[:, 1], group.y == 1
    cut = select_false_pass_cutoff(p, label, max_false_pass, use_cp_upper=use_cp_upper, alpha=cp_alpha)
    if cut is None:
        raise NoCutoffError(max_false_pass, use_cp_upper, cp_alpha, int((~label).sum()))
    return PolicyEntry(
        question_id=group.question_id,
        model_served=group.model_served,
        primitive=group.primitive,
        mode="escalation_band",
        split="eval",
        n=group.n,
        threshold=None,
        error_budget=None,
        band_lo=cut.cutoff,
        band_hi=cut.cutoff,
        calibrated=calibrated,
        fit_sha256=fit_of(),
        source_sha256=source_sha256,
        metrics_on_split={
            "selection": "max_false_pass",
            "max_false_pass": max_false_pass,
            "use_cp_upper": use_cp_upper,
            "cp_alpha": cp_alpha if use_cp_upper else None,  # unchecked and unused otherwise
            "n_true": cut.n_true,
            "n_false": cut.n_false,
            "true_pass": cut.true_pass,
            "false_pass": cut.false_pass,
            "true_pass_rate": cut.true_pass_rate,
            "false_pass_rate": cut.false_pass_rate,
        },
        trainrun_id=trainrun_id,
    )
