"""Policy and receipt contracts (`s1-policy/1` and `s1-receipt/1`)."""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from s1ops.contracts._validation import pydantic_errors, read_json_file

POLICY_SCHEMA = "s1-policy/1"
RECEIPT_SCHEMA = "s1-receipt/1"


@dataclass(frozen=True)
class PolicyEntry:
    """One group's routing policy: a row of `policy.json`, which `DecisionGate` routes with.

    Make one with `s1ops.tune_policy`, from the labeled records of the group, rather than by hand:
    it chooses the threshold or band and fills in every field. `question_id`, `model_served` and
    `primitive` name the group; `mode`, `threshold`, `band_lo` / `band_hi`, `calibrated` and
    `fit_sha256` decide the routing. `policy_sha256` is over those, the group and `error_budget`.
    `split` (always `'eval'`), `n`, `source_sha256`, `created_at`, `metrics_on_split` and
    `trainrun_id` say where the policy came from and are no part of it.
    """

    question_id: str
    model_served: str
    primitive: str
    mode: str
    """`'error_budget'` (single threshold `>=` on max probability) or `'escalation_band'` (`[lo, hi)` on noul `p`)."""
    split: str
    n: int
    threshold: float | None = None
    """For `'error_budget'`: `None` means accept nothing (delegate all)."""
    error_budget: float | None = None
    band_lo: float | None = None
    band_hi: float | None = None
    calibrated: bool = False
    fit_sha256: str | None = None
    source_sha256: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    metrics_on_split: dict = field(default_factory=dict)
    trainrun_id: str | None = None
    """The `s1-trainrun/1` record of the run that produced `model_served`, when `s1 policy tune` was
    given one (`--training-run`). Where the policy came from, like `source_sha256`: no part of
    `policy_sha256`, and nothing routes on it. Written only when set, since a reader from before
    the field refuses a row that has it."""

    @property
    def policy_sha256(self) -> str:
        core = {
            "question_id": self.question_id,
            "model_served": self.model_served,
            "primitive": self.primitive,
            "mode": self.mode,
            "threshold": self.threshold,
            "error_budget": self.error_budget,
            "band_lo": self.band_lo,
            "band_hi": self.band_hi,
            "calibrated": self.calibrated,
            "fit_sha256": self.fit_sha256,
        }
        canonical = json.dumps(core, separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["trainrun_id"] is None:
            del d["trainrun_id"]  # a file tuned without a record is what it was before the field
        d["policy_sha256"] = self.policy_sha256
        return d


def policies_text(entries: Iterable[PolicyEntry]) -> str:
    entries = list(entries)
    check_policies_usable(entries)
    try:
        doc = {"schema": POLICY_SCHEMA, "policies": [e.to_dict() for e in entries]}
        text = json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("policy.json cannot hold these policies: a string holds a lone surrogate, which is not UTF-8") from None
    except (TypeError, ValueError, RecursionError) as e:
        raise ValueError(f"policy.json cannot hold these policies: {e}") from None
    return text


def save_policies(entries: list[PolicyEntry], path: str | Path) -> None:
    """Write `entries` as `policy.json`.

    The text is made before the file is opened, so a refusal (`ValueError`) leaves an existing
    file as it was: an entry whose routing fields are refused (`check_policy`), two for one group,
    a value JSON cannot hold (a `NaN`, a set), or text that is not UTF-8. Fields that route nothing
    (`n`, `split`, `trainrun_id`, `metrics_on_split`) are written as given: `load_policies` is what
    checks a file.
    """
    text = policies_text(entries)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class _PolicyRow(BaseModel):
    """On-disk shape of one `PolicyEntry`; strict so a JSON string or bool never passes as a number."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    question_id: str
    model_served: str
    primitive: Literal["noul", "choice", "score"]
    mode: Literal["error_budget", "escalation_band"]
    split: str
    n: int = Field(ge=1)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    error_budget: float | None = Field(default=None, ge=0.0, le=1.0)
    band_lo: float | None = None
    band_hi: float | None = None
    calibrated: bool = False
    fit_sha256: str | None = None
    source_sha256: str = ""
    created_at: str | None = None
    metrics_on_split: dict = Field(default_factory=dict)
    trainrun_id: str | None = Field(default=None, pattern=r"^tr-[0-9a-f]{16}$")
    policy_sha256: str | None = None
    """Written by `save_policies`. When present, `load_policies` recomputes it from the routing
    fields and refuses a mismatch; absent or `null`, it is only recomputed."""


class _PolicyDocument(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

    policies: list[_PolicyRow] = Field(default_factory=list)


class PolicyFingerprintError(ValueError):
    """A `policy.json` row whose stored `policy_sha256` disagrees with its routing fields: the file
    was edited after `s1 policy tune` wrote it. A `ValueError`, so the CLI and the web report it
    like any malformed policy file."""


def load_policies(path: str | Path) -> list[PolicyEntry]:
    doc = read_json_file(path)
    if not isinstance(doc, dict) or doc.get("schema") != POLICY_SCHEMA:
        raise ValueError(f"{path}: not a {POLICY_SCHEMA} file")
    try:
        _PolicyDocument.model_validate(doc)
    except ValidationError as e:
        raise ValueError(f"{path}: " + "; ".join(pydantic_errors(e))) from None
    rows = doc.get("policies", [])
    for i, row in enumerate(rows):
        problem = _band_problem(row)
        if problem:
            raise ValueError(f"{path}: policies.{i}: {problem}")
    keys = [(row["question_id"], row["model_served"], row["primitive"]) for row in rows]
    repeated = sorted(k for k, n in Counter(keys).items() if n > 1)
    if repeated:
        raise ValueError(f"{path}: more than one policy for {repeated}")
    # Build from the file's own values: the validated model turns 1 into 1.0, which changes policy_sha256.
    entries = [PolicyEntry(**{k: v for k, v in row.items() if k != "policy_sha256"}) for row in rows]
    for i, (row, entry) in enumerate(zip(rows, entries)):
        stored = row.get("policy_sha256")
        if stored is not None and stored != entry.policy_sha256:
            raise PolicyFingerprintError(
                f"{path}: policies.{i}: policy_sha256 {stored} does not match its routing fields "
                f"({entry.policy_sha256}); the policy was edited after `s1 policy tune` wrote it. "
                "Re-run `s1 policy tune`, or remove policy_sha256 to accept the edit"
            )
    return entries


def policy_problem(entry: object) -> str | None:
    """Why `entry` cannot be routed with, or `None`.

    Only the fields routing, `policy_sha256` and the reports' budget comparison read: `primitive`,
    `mode`, `threshold`, `error_budget`, the band, `calibrated` and `fit_sha256`, by the rule `load_policies` holds a file's row to for them (`_band_problem`).
    It is not the reader: `n`, `split`, `trainrun_id` and `metrics_on_split` are not looked at, and
    an entry that passes may still make a file `load_policies` refuses. A `question_id` or
    `model_served` that is no plain string, and a subclass that replaces `policy_sha256`, are the
    caller's own, as is a subclass of `float` or `str` that compares in its own way. A number is an
    `int` or a `float` (a `numpy.float64` is one), never a `bool`; a `Decimal` or a `numpy.float32`
    is refused, since `policy_sha256` cannot hash one.
    """
    if not isinstance(entry, PolicyEntry):
        return f"not a PolicyEntry, got {type(entry).__name__}"
    # A string first: an array or a `UserString` equal to a name would pass for it and fail later.
    if not isinstance(entry.primitive, str):
        return f"primitive: must be 'noul', 'choice' or 'score', got {type(entry.primitive).__name__}"
    if entry.primitive not in ("noul", "choice", "score"):
        return f"primitive: must be 'noul', 'choice' or 'score', got {entry.primitive!r}"
    if not isinstance(entry.mode, str):
        return f"mode: must be 'error_budget' or 'escalation_band', got {type(entry.mode).__name__}"
    if entry.mode not in ("error_budget", "escalation_band"):
        return f"mode: must be 'error_budget' or 'escalation_band', got {entry.mode!r}"
    for name in ("threshold", "error_budget", "band_lo", "band_hi"):
        value = getattr(entry, name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            return f"{name}: must be a number (an int or a float), got {type(value).__name__}"
    for name in ("threshold", "error_budget"):
        value = getattr(entry, name)
        # False for a NaN. The value is not quoted: an integer may be past the digits Python prints.
        if value is not None and not 0.0 <= value <= 1.0:
            return f"{name}: must be in [0, 1]"
    if not isinstance(entry.calibrated, bool):
        return f"calibrated: must be True or False, got {type(entry.calibrated).__name__}"
    if entry.fit_sha256 is not None and not isinstance(entry.fit_sha256, str):
        return f"fit_sha256: must be a string or None, got {type(entry.fit_sha256).__name__}"
    return _band_problem(
        {"primitive": entry.primitive, "mode": entry.mode, "band_lo": entry.band_lo, "band_hi": entry.band_hi,
         "calibrated": entry.calibrated, "fit_sha256": entry.fit_sha256}
    )


def check_policy(entry: PolicyEntry) -> None:
    """Refuse (`ValueError`) a policy whose routing fields no tuned policy has (`policy_problem`).

    A `PolicyEntry` checks nothing when it is made, and routing reads a band only when its mode and
    both bounds say so: `band_lo=0.8, band_hi=0.2` would allow `p = 0.3`. Whatever takes a policy
    made in memory calls this once, before it routes or writes. `routing.route` itself does not
    call it: it runs per answer, on a policy its caller has checked.
    """
    problem = policy_problem(entry)
    if problem is not None:
        if not isinstance(entry, PolicyEntry):
            raise ValueError(problem)
        raise ValueError(f"policy for {entry.question_id} ({entry.model_served}): {problem}")


def check_policies_usable(entries: Iterable[PolicyEntry]) -> None:
    """`check_policy` for each, and one policy per `(question_id, model_served, primitive)`, as the reader requires."""
    entries = list(entries)
    for entry in entries:
        check_policy(entry)
    keys = [(e.question_id, e.model_served, e.primitive) for e in entries]
    repeated = sorted(k for k, n in Counter(keys).items() if n > 1)
    if repeated:
        raise ValueError(f"more than one policy for {repeated}")


def _band_problem(row: dict) -> str | None:
    """Routing reads the band only when both bounds are set (`routing._route_noul`), so a band
    missing a bound would silently route by threshold; one outside [0, 1] or reversed routes
    probabilities in ways no tuned band produces (`[2, 3)` blocks `p = 1`)."""
    if not row.get("calibrated", False) and row.get("fit_sha256") is not None:
        return "an uncalibrated policy has no fit; fit_sha256 must be null when calibrated is false"
    lo, hi = row.get("band_lo"), row.get("band_hi")
    if row["mode"] == "escalation_band" and row["primitive"] != "noul":
        return f"an escalation_band policy is noul-only; {row['primitive']} policies use error_budget"
    if row["mode"] == "error_budget":
        if lo is not None or hi is not None:
            return "an error_budget policy has no band; band_lo and band_hi must be null"
        return None
    if lo is None or hi is None:
        return "an escalation_band policy needs both band_lo and band_hi"
    # Each bound against the interval first: an integer past the float range beside a NumPy float
    # would overflow in `lo <= hi`.
    if not (0.0 <= lo <= 1.0 and 0.0 <= hi <= 1.0 and lo <= hi):
        return f"band_lo and band_hi must satisfy 0 <= band_lo <= band_hi <= 1, got [{lo!r}, {hi!r})"
    return None
