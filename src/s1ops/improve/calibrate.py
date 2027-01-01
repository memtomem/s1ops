"""Fit, save, load and apply recalibration maps keyed to `(question_id, model_served, primitive)`."""

import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from s1ops.contracts._validation import PicklableError, TypedDict, advised, pydantic_errors, read_json_file
from s1ops.contracts.records import Group, GroupKey, ItemKey, Record, as_records, read_row, reparse, score_levels, without_state
from s1ops.eval.metrics import EPS, log_loss

FIT_SCHEMAS = ("jev-calib-fit/2", "s1-calib-fit/1")
DEFAULT_FIT_SCHEMA = "jev-calib-fit/2"
METHODS = {"temperature": ("noul", "choice", "score"), "platt": ("noul",), "isotonic": ("noul",)}
LOG_T_BOUNDS = (math.log(0.01), math.log(100.0))


class FitError(ValueError):
    pass


class FitApplyError(PicklableError, FitError):
    """`apply_fits` refused a record. Carries its item, its 1-based line, its file (`Record.path`, `None` for a
    record built by `parse_record`) and why: `kind` is `"in_sample"`, `"model_mismatch"` (a fit exists
    for this question and primitive, under another model) or `"other"`. The message starts with the
    file when there is one, as `RecordError` does."""

    def __init__(self, record: Record, kind: str, message: str) -> None:
        self.item, self.line, self.path, self.kind = record.item, record.line, record.path, kind
        where = f"line {record.line}" if record.path is None else f"{record.path}: line {record.line}"
        super().__init__(f"{where}: {message}")


@dataclass(frozen=True)
class Fit:
    question_id: str
    model_served: str
    primitive: str
    method: str
    split: str
    n: int
    classes: list
    params: dict
    nll_before: float
    nll_after: float
    fitted_at: str
    source_sha256: str
    warnings: list[str]
    items: list[list]

    @property
    def key(self) -> GroupKey:
        return (self.question_id, self.model_served, self.primitive)

    @property
    def fit_sha256(self) -> str:
        """First 16 hex of SHA-256 over the fields that decide what `transform` returns, so a refit
        or another method for the same group gets another value; `fitted_at`, `items`, `n` and
        the NLLs do not change the map and are left out. `s1 apply` writes it into each record's
        `calib`, and `s1 policy tune --use-calib` into the policy it compiles."""
        core = {
            "question_id": self.question_id,
            "model_served": self.model_served,
            "primitive": self.primitive,
            "method": self.method,
            "classes": self.classes,
            "params": self.params,
        }
        canonical = json.dumps(core, separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _z(p: np.ndarray) -> np.ndarray:
    from scipy.special import logit

    return logit(np.clip(p, EPS, 1 - EPS))


def _binary_nll(s: np.ndarray, y: np.ndarray) -> float:
    from scipy.special import log_expit

    return float(-np.mean(np.where(y == 1, log_expit(s), log_expit(-s))))


def transform(method: str, primitive: str, params: dict, P: np.ndarray) -> np.ndarray:
    from scipy.special import expit, softmax

    if primitive == "noul":
        p = P[:, 1]
        if method == "temperature":
            q = expit(_z(p) / params["temperature"])
        elif method == "platt":
            q = expit(params["a"] * _z(p) + params["b"])
        elif method == "isotonic":
            q = np.interp(p, params["x"], params["y"])
        else:
            raise FitError(f"unknown method {method!r}")
        return _checked(np.column_stack([1 - q, q]))
    if method != "temperature":
        raise FitError(f"{method} is only defined for noul")
    return _checked(softmax(np.log(np.clip(P, EPS, 1.0)) / params["temperature"], axis=1))


def _checked(Q: np.ndarray) -> np.ndarray:
    if not (np.isfinite(Q).all() and (Q >= 0).all() and (Q <= 1).all() and np.allclose(Q.sum(axis=1), 1.0)):
        raise FitError("the fitted map produced values that are not probabilities")
    return Q


def _isotonic(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The increasing step map nearest to labels `y` at `p`, as the points `np.interp` reads.

    Bit for bit what scikit-learn's `IsotonicRegression` gave, so a refit keeps its `fit_sha256`:
    values less than 1e-15 above the first of their group count as that first one."""
    from scipy.optimize import isotonic_regression

    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if not (np.isfinite(p).all() and np.isfinite(y).all()):
        raise FitError("isotonic needs finite probabilities and labels")
    order = np.lexsort((y, p))
    p, y = p[order], y[order]
    starts = [0]
    for i in range(1, len(p)):
        if p[i] - p[starts[-1]] >= 1e-15:
            starts.append(i)
    count = np.diff([*starts, len(p)]).astype(float)
    fitted = isotonic_regression(np.add.reduceat(y, starts) / count, weights=count).x.clip(0.0, 1.0)
    keep = np.ones(len(fitted), dtype=bool)  # the ends, and every point that is not inside a flat run
    keep[1:-1] = (fitted[1:-1] != fitted[:-2]) | (fitted[1:-1] != fitted[2:])
    return p[starts][keep], fitted[keep]


def _fit_params(method: str, primitive: str, P: np.ndarray, y: np.ndarray) -> tuple[dict, list[str]]:
    # Fitting only: importing these at the top would load them on `DecisionGate`'s path.
    from scipy.optimize import minimize, minimize_scalar
    from scipy.special import log_softmax

    warnings: list[str] = []
    if method == "isotonic":
        x, fitted = _isotonic(P[:, 1], y)
        return {"x": x.tolist(), "y": fitted.tolist()}, warnings
    if method == "platt":
        z = _z(P[:, 1])
        res = minimize(lambda ab: _binary_nll(ab[0] * z + ab[1], y), x0=[1.0, 0.0], method="L-BFGS-B")
        if not res.success:
            raise FitError(f"platt fit did not converge: {res.message}")
        return {"a": float(res.x[0]), "b": float(res.x[1])}, warnings
    if primitive == "noul":
        z = _z(P[:, 1])

        def objective(t: float) -> float:
            return _binary_nll(z / math.exp(t), y)
    else:
        L = np.log(np.clip(P, EPS, 1.0))
        rows = np.arange(len(y))

        def objective(t: float) -> float:
            return float(-np.mean(log_softmax(L / math.exp(t), axis=1)[rows, y]))

    res = minimize_scalar(objective, bounds=LOG_T_BOUNDS, method="bounded", options={"xatol": 1e-6})
    if not res.success:
        raise FitError(f"temperature fit did not converge: {res.message}")
    if min(abs(res.x - b) for b in LOG_T_BOUNDS) < 1e-3:
        warnings.append(
            f"temperature hit the search bound ({math.exp(res.x):.3g}); the answers may carry no usable signal"
        )
    return {"temperature": float(math.exp(res.x))}, warnings


def fit_group(group: Group, method: str, split: str, *, source_sha256: str = "", min_n: int = 0) -> Fit:
    if method not in METHODS:
        raise FitError(f"method must be one of {sorted(METHODS)}, got {method!r}")
    if group.primitive not in METHODS[method]:
        fact = (
            f"{method} is not defined for {group.primitive} (question {group.question_id}); "
            f"use one of {[m for m, p in METHODS.items() if group.primitive in p]}"
        )
        advice = ", or pass a group of a question this method fits"
        raise advised(FitError(fact + advice), "method", advice)
    if len(np.unique(group.y)) < 2:
        raise FitError(f"{group.question_id} ({group.model_served}): every label is the same class; nothing to fit")
    params, warnings = _fit_params(method, group.primitive, group.P, group.y)
    problem = _params_problem(method, params) or _classes_problem(group.primitive, list(group.classes))
    if problem:
        raise FitError(f"{group.question_id} ({group.model_served}): {problem}")
    if group.n < min_n:
        warnings.insert(0, f"n={group.n} is small for a recalibration fit (warning threshold {min_n})")
    after = transform(method, group.primitive, params, group.P)
    return Fit(
        question_id=group.question_id,
        model_served=group.model_served,
        primitive=group.primitive,
        method=method,
        split=split,
        n=group.n,
        classes=list(group.classes),
        params=params,
        nll_before=log_loss(group.P, group.y),
        nll_after=log_loss(after, group.y),
        fitted_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        source_sha256=source_sha256,
        warnings=warnings,
        items=[list(i) for i in sorted(group.items, key=_item_order)],
    )


def _item_order(item: ItemKey) -> tuple:
    dataset, item_id = item
    return (dataset is not None, dataset or "", item_id)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def save_fits(fits: list[Fit], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"schema": DEFAULT_FIT_SCHEMA, "fits": [asdict(x) for x in fits]}, f, indent=2, ensure_ascii=False)
        f.write("\n")


class _FitRow(BaseModel):
    """On-disk shape of one `Fit`; method/primitive/items consistency is checked after parsing."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    question_id: str
    model_served: str
    primitive: str
    method: str
    split: str
    n: int
    classes: list
    params: dict
    nll_before: float
    nll_after: float
    fitted_at: str
    source_sha256: str
    warnings: list[str]
    items: list[list]


class _FitDocument(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

    fits: list[_FitRow] = Field(default_factory=list)


def load_fits(path: str | Path) -> list[Fit]:
    doc = read_json_file(path, FitError)
    if isinstance(doc, dict) and doc.get("schema") == "jev-calib-fit/1":
        raise FitError(f"{path}: jev-calib-fit/1 stores item ids without their dataset; refit to get {DEFAULT_FIT_SCHEMA}")
    if not isinstance(doc, dict) or doc.get("schema") not in FIT_SCHEMAS:
        raise FitError(f"{path}: not a {DEFAULT_FIT_SCHEMA} file")
    try:
        parsed = _FitDocument.model_validate(doc)
    except ValidationError as e:
        raise FitError(f"{path}: " + "; ".join(pydantic_errors(e))) from None
    fits = []
    for row in parsed.fits:
        fit = Fit(**row.model_dump())
        if fit.method not in METHODS or fit.primitive not in METHODS[fit.method]:
            raise FitError(f"{path}: {fit.method} is not a method for {fit.primitive}")
        if not (isinstance(fit.items, list) and len(fit.items) == fit.n and all(_is_item(i) for i in fit.items)):
            raise FitError(
                f"{path}: fit for {fit.question_id} needs items, a list of its n={fit.n} [dataset, item_id] pairs"
            )
        problem = _classes_problem(fit.primitive, fit.classes) or _params_problem(fit.method, fit.params)
        if problem:
            raise FitError(f"{path}: fit for {fit.question_id} ({fit.method}, {fit.primitive}): {problem}")
        fits.append(fit)
    keys = [x.key for x in fits]
    duplicates = {k for k in keys if keys.count(k) > 1}
    if duplicates:
        raise FitError(f"{path}: more than one fit for {sorted(duplicates)}; keep one method per file")
    return fits


def _finite(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _params_problem(method: str, params: object) -> str | None:
    expected = {"temperature": {"temperature"}, "platt": {"a", "b"}, "isotonic": {"x", "y"}}[method]
    if not isinstance(params, dict) or set(params) != expected:
        return f"params must have exactly the keys {sorted(expected)}, got {params!r}"
    if method == "temperature":
        t = params["temperature"]
        return None if _finite(t) and t > 0 else f"params temperature must be a finite number > 0, got {t!r}"
    if method == "platt":
        bad = [k for k in ("a", "b") if not _finite(params[k])]
        return f"params {bad} must be finite numbers, got {params!r}" if bad else None
    x, y = params["x"], params["y"]
    if not (isinstance(x, list) and isinstance(y, list) and x and len(x) == len(y)):
        return "params x and y must be non-empty lists of the same length"
    if not all(_finite(v) for v in (*x, *y)):
        return "params x and y must hold finite numbers"
    if any(b <= a for a, b in zip(x, x[1:])):
        return "params x must be strictly increasing"
    if any(not 0.0 <= v <= 1.0 for v in y) or any(b < a for a, b in zip(y, y[1:])):
        return "params y must be non-decreasing and within [0, 1]"
    return None


def _classes_problem(primitive: str, classes: object) -> str | None:
    if not isinstance(classes, list) or len(classes) < 2 or len(classes) != len(set(map(repr, classes))):
        return f"classes must be a list of at least two distinct values, got {classes!r}"
    if primitive == "noul":
        ok = len(classes) == 2 and all(isinstance(c, bool) for c in classes) and classes == [False, True]
        return None if ok else f"noul classes must be [false, true], got {classes!r}"
    if primitive == "choice":
        return None if all(isinstance(c, str) and c for c in classes) else f"choice classes must be option names, got {classes!r}"
    ok = all(isinstance(c, int) and not isinstance(c, bool) for c in classes) and classes == sorted(classes)
    return None if ok else f"score classes must be integer levels in ascending order, got {classes!r}"


def _is_item(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and (value[0] is None or isinstance(value[0], str))
        and isinstance(value[1], str)
    )


def refusal(fits: list[Fit], key: GroupKey, classes: tuple) -> str | None:
    qid, served, primitive = key
    for x in fits:
        if x.key == key:
            if set(x.classes) != set(classes):
                return f"answer classes {sorted(map(str, classes))} differ from the fit's {sorted(map(str, x.classes))}"
            return None
    same_question = [x for x in fits if x.question_id == qid]
    if not same_question:
        return f"no fit for question_id {qid}"
    models = sorted({x.model_served for x in same_question if x.primitive == primitive})
    if models:
        return f"fit is for model_served {', '.join(models)}; this answer was served by {served}"
    return f"fit for {qid} is for primitive {same_question[0].primitive}, not {primitive}"


def fit_for(fits: list[Fit], key: GroupKey) -> Fit | None:
    return next((x for x in fits if x.key == key), None)


def fitted_items(fits: list[Fit]) -> dict[GroupKey, frozenset[ItemKey]]:
    return {x.key: frozenset((d, i) for d, i in x.items) for x in fits}


def apply_to_record(fit: Fit, record: Record, *, in_fit_sample: bool = False) -> dict:
    """A new row: `record.raw` with `calib` added or replaced and the item `state` left out
    (`safe-v1`); `record` is not modified. It must be an answered record parsed on its raw distribution
    (`use_calib=False`), its `raw` unchanged since, with the fit's classes: `apply_fits` parses each
    record again and checks the classes, and this function does neither."""
    order = {c: i for i, c in enumerate(record.classes)}
    P = np.array([[record.probs[order[c]] for c in fit.classes]])
    Q = transform(fit.method, fit.primitive, fit.params, P)[0]
    calib: dict = {
        "method": fit.method,
        "fit_split": fit.split,
        "fit_n": fit.n,
        "fitted_at": fit.fitted_at,
        "fit_sha256": fit.fit_sha256,
    }
    if in_fit_sample:
        calib["in_fit_sample"] = True
    if fit.primitive == "noul":
        calib["p"] = float(Q[1])
    elif fit.primitive == "choice":
        calib["probabilities"] = {c: float(q) for c, q in zip(fit.classes, Q)}
    else:
        # Under the record's own keys ("01" is level 1): the parser refuses a `calib` with other keys.
        key_of = score_levels(record.raw["probabilities"])
        calib["probabilities"] = {key_of[c]: float(q) for c, q in zip(fit.classes, Q)}
        calib["score"] = float((np.asarray(fit.classes, dtype=float) * Q).sum())
    return {**without_state(record.raw), "calib": calib}


class UnfittedGroup(TypedDict):
    """A group `apply_fits` passed through without a fit, and why it has none."""

    question_id: str
    model_served: str
    primitive: str
    n: int
    reason: str


class AppliedFitsSummary(TypedDict):
    """What `AppliedFits.summary` returns: how many records were calibrated, and the groups that were not."""

    calibrated: int
    passed_through: list[UnfittedGroup]


@dataclass(frozen=True)
class AppliedFits:
    """What `apply_fits` produced: the output of `s1 apply`, before it is written anywhere."""

    lines: list[str]
    """One per input record, as `s1 apply` writes them (keys sorted, no newline). A Choice record's
    classes follow key order, and under a policy a tied answer's `predicted` follows its classes."""
    calibrated: int
    passed_through: list[UnfittedGroup]
    """One per group left without a fit, in the order first seen."""
    sources: list[Record] = field(repr=False)

    @property
    def records(self) -> list[Record]:
        """`lines` read back as a records file is read, keeping each input record's line and path, so
        a report over them equals one over the written file."""
        return [read_row(text, src.line, src.path) for text, src in zip(self.lines, self.sources)]

    def summary(self) -> AppliedFitsSummary:
        return {"calibrated": self.calibrated, "passed_through": self.passed_through}


def apply_fits(
    records: Iterable[Record | dict],
    fits: list[Fit],
    *,
    allow_in_sample: bool = False,
    pass_through_unfitted: bool = False,
) -> AppliedFits:
    """Calibrate each record with its group's fit, adding or replacing `calib` and leaving out `state`.

    The one apply path: `s1 apply` writes the result, and `s1 drift --fit` and `s1 export --fit` read
    it in memory. Each record is first re-parsed from its `raw` on the raw distribution, with the
    default `sum_tol`, so the result does not depend on how the caller parsed it. A record without an
    answer is kept as it is. Raises `FitApplyError` for an in-sample item (unless `allow_in_sample`),
    for a record of a fitted group whose classes differ from the fit's, and for a record with no fit
    (unless `pass_through_unfitted`, which keeps it, and any `calib` it carries, unchanged). Raises
    `FitError` for a repeated group key in `fits`, as `load_fits` does.
    """
    keys = [x.key for x in fits]
    repeated = sorted({k for k in keys if keys.count(k) > 1})
    if repeated:
        raise FitError(f"more than one fit for {repeated}")
    in_sample_items = fitted_items(fits)
    sources: list[Record] = []
    rows: list[dict] = []
    calibrated = 0
    passed: dict[GroupKey, UnfittedGroup] = {}
    for record in as_records(records):
        rec = reparse(record)
        sources.append(rec)
        if rec.model_served is None:
            rows.append(without_state(rec.raw))
            continue
        fit = fit_for(fits, rec.key)
        if fit is None:
            reason = refusal(fits, rec.key, rec.classes)
            assert reason is not None  # only a group that has a fit has no reason
            if pass_through_unfitted:
                qid, served, primitive = rec.key
                group = passed.setdefault(rec.key, {"question_id": qid, "model_served": served, "primitive": primitive, "n": 0, "reason": reason})
                group["n"] += 1
                rows.append(without_state(rec.raw))
                continue
            kind = "model_mismatch" if _fitted_under_another_model(fits, rec.key) else "other"
            raise FitApplyError(rec, kind, f"refusing to apply fit: {reason}")
        problem = refusal(fits, rec.key, rec.classes)
        if problem is not None:
            raise FitApplyError(rec, "other", f"refusing to apply fit: {problem}")
        in_sample = rec.item in in_sample_items[fit.key]
        if in_sample and not allow_in_sample:
            advice = "; use held-out records (only a direct `apply_fits` call takes `allow_in_sample=True`)"
            raise advised(FitApplyError(rec, "in_sample", f"refusing in-sample calibration apply on {rec.item}{advice}"), "in_sample", advice)
        rows.append(apply_to_record(fit, rec, in_fit_sample=in_sample))
        calibrated += 1
    return AppliedFits([json.dumps(row, sort_keys=True) for row in rows], calibrated, list(passed.values()), sources)


def _fitted_under_another_model(fits: list[Fit], key: GroupKey) -> bool:
    qid, _, primitive = key
    return any(x.question_id == qid and x.primitive == primitive for x in fits)
