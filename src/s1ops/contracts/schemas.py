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


def save_policies(entries: list[PolicyEntry], path: str | Path) -> None:
    """Write `entries` as a `policy.json` that `load_policies` reads back.

    Everything is checked before the file is opened, so a refusal (`ValueError`) leaves an
    existing file as it was: an entry the reader refuses (`check_policy`), two for one group, and a
    `metrics_on_split` that JSON cannot hold or would not give back as it is (a `NaN`, a set, a key
    that is not a string, a tuple), or text that is not UTF-8.
    """
    entries = list(entries)
    check_policies_usable(entries)
    try:
        doc = {"schema": POLICY_SCHEMA, "policies": [e.to_dict() for e in entries]}
        text = json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        text.encode("utf-8")
        reads_back = json.loads(text) == doc and _same_shapes(json.loads(text), doc)
    except UnicodeEncodeError:
        raise ValueError("policy.json cannot hold these policies: a string holds a lone surrogate, which is not UTF-8") from None
    except (TypeError, ValueError, RecursionError) as e:
        raise ValueError(f"policy.json cannot hold these policies: {e}") from None
    if not reads_back:
        raise ValueError("policy.json cannot hold these policies: metrics_on_split would not read back as it is (a key that is not a string, or a tuple)")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _same_shapes(read: object, written: object) -> bool:
    """Whether `read` is `written` container for container: `==` takes a tuple's list for a list's."""
    if isinstance(written, dict):
        return type(read) is dict and all(_same_shapes(read[k], v) for k, v in written.items())
    if isinstance(written, (list, tuple)):
        return type(written) is list and len(read) == len(written) and all(map(_same_shapes, read, written))
    return True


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
    """Why `load_policies` would refuse the row `entry` writes, or `None`.

    The reader's own rule (`_PolicyRow`, then `_band_problem`) over the entry's fields as they are:
    the entry is not changed, `1` stays an integer, and nothing inside `metrics_on_split` is read.
    A number must be a plain `int` or `float`, as a file gives it: a NumPy scalar or a `Decimal`
    would pass for one here and fail where the policy is hashed.
    """
    if not isinstance(entry, PolicyEntry):
        return f"not a PolicyEntry, got {type(entry).__name__}"
    row = {name: getattr(entry, name) for name in entry.__dataclass_fields__}
    for name in ("n", "threshold", "error_budget", "band_lo", "band_hi"):
        if row[name] is not None and type(row[name]) not in (int, float):
            return f"{name}: must be a plain number, got {type(row[name]).__name__}"
    try:
        _PolicyRow.model_validate(row)
    except ValidationError as e:
        return "; ".join(pydantic_errors(e))
    return _band_problem(row)


def check_policy(entry: PolicyEntry) -> None:
    """Refuse (`ValueError`) a policy `load_policies` would refuse.

    A `PolicyEntry` checks nothing when it is made, and routing reads a band only when its mode and
    both bounds say so: `band_lo=0.8, band_hi=0.2` would allow `p = 0.3`. Whatever takes a policy
    made in memory calls this once, before it routes or writes.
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
    if not 0.0 <= lo <= hi <= 1.0:
        return f"band_lo and band_hi must satisfy 0 <= band_lo <= band_hi <= 1, got [{lo!r}, {hi!r})"
    return None
