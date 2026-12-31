"""`s1 drift`'s `accuracy_drop`: whether a model's accuracy seems to have fallen, learned from the reference
side's labels. It is reported beside everything else and changes none of it.

`_as_tested` is the rule of the final test in `docs/REFERENCE.md`, kept in its own words: the package must give
its numbers (but for a noul `p` of exactly 0.5, false there and true in the package, and for reference answers no
label names, which the test left out of the reference estimate: `both_sides=True` scores them as the package does). Rows come from seeded generators, and no estimate is pinned, since NumPy's streams may change."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.stats import ks_2samp, norm

from s1ops.cli import main as cli_main
from s1ops.contracts.records import parse_record
from s1ops.demo import generate_workspace
from s1ops.monitor import accuracy_drop, drift
from s1ops.monitor.drift import audit_drift
from s1ops.web.app import create_app

KEYS = [
    "model_served", "verdict", "reason", "estimated_accuracy_ref", "estimated_accuracy_cur", "estimated_drop", "z",
    "ks_p_value", "n_ref_labeled", "n_ref_right", "n_ref_left_out", "n_cur",
]  # fmt: skip
ESTIMATES = KEYS[3:8]


# --- the rule as it was tested -------------------------------------------------------------------------------


def _as_tested(Pr: np.ndarray, y: np.ndarray, Pc: np.ndarray, noul: bool, both_sides: bool = False) -> dict:
    def lg(p):
        return np.log(p / (1 - p))

    def features(P):
        s = np.sort(P, 1)
        return np.column_stack([
            np.log(s[:, -1] + 1e-3) - np.log(1 - s[:, -1] + 1e-3),
            np.log(s[:, -1] + 1e-3) - np.log(s[:, -2] + 1e-3),
            -(P * np.log(P + 1e-9)).sum(1),
        ])

    def correct(F, a, c, C, seen):
        N, T, p, k = np.bincount(a, minlength=C), np.bincount(a, c, minlength=C), np.clip(c.mean(), 0.02, 0.98), 10.0
        by_option = lg(np.clip((T + k * p) / (N + k), 0.02, 0.98))
        X = np.column_stack([F, lg(np.clip((T[a] - c + k * p) / (N[a] - 1 + k), 0.02, 0.98))])
        mu, sd, lo, hi = X.mean(0), X.std(0) + 1e-6, X.min(0), X.max(0)
        X = np.column_stack([(X - mu) / sd, np.ones(len(a))])
        w = np.zeros(5)
        w[-1] = lg(p)
        R = 3.0 * np.eye(5)
        R[-1, -1] = 1e-6
        for _ in range(25):
            q = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
            d = np.linalg.solve((X * (q * (1 - q) + 1e-9)[:, None]).T @ X + R, X.T @ (c - q) - R @ w)
            w += d
            if abs(d).max() < 1e-6:
                break

        def score(F, a):
            Z = np.clip(np.column_stack([F, by_option[a]]), lo, hi)
            Z[~seen[a], 3] = mu[3]
            return 1 / (1 + np.exp(-np.clip(((Z - mu) / sd) @ w[:-1] + w[-1], -30, 30)))

        return score

    C, a, b = Pr.shape[1], Pr.argmax(1), Pc.argmax(1)
    seen = np.bincount(y, minlength=C) > 0
    ok = seen[a]
    F_out, a_out, out = features(Pr)[~ok], a[~ok], []
    F, a, c = features(Pr)[ok], a[ok], (a[ok] == y[ok]) * 1.0
    fold, ref, now = np.random.default_rng(0).permutation(len(c)) % 5, np.empty(len(c)), []
    for k in range(5):
        t = fold != k
        m = correct(F[t], a[t], c[t], C, seen)
        ref[~t] = m(F[~t], a[~t])
        now.append(m(features(Pc), b))
        out.append(m(F_out, a_out))
    if both_sides:
        ref = np.concatenate([ref, np.mean(out, 0)])
    q = np.mean(now, 0)
    d, se = ref.mean() - q.mean(), np.sqrt(ref.var(ddof=1) / len(ref) + q.var(ddof=1) / len(q))
    p = ks_2samp(*((P[:, 1] if noul else P.max(1)) for P in (Pr, Pc))).pvalue
    return {
        "alert": bool(d >= 0.015 and (d / se >= norm.isf(0.025) or p <= 0.025)),
        "estimated_accuracy_ref": ref.mean(), "estimated_accuracy_cur": q.mean(), "estimated_drop": d, "z": d / se, "ks_p_value": p,
        "left_out": int((~ok).sum()),
    }  # fmt: skip


# --- rows ----------------------------------------------------------------------------------------------------

NAMES = {"noul": (False, True), "choice": ("b", "a", "d", "c"), "score": (0, 1, 2, 3)}


def _side(primitive: str, n: int, seed: int, *, unsure: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """`(probabilities, labels as column numbers)`: honest probabilities, a share `unsure` of them flat."""
    rng = np.random.default_rng(seed)
    k = len(NAMES[primitive])
    sharp = np.where(rng.random(n) < unsure, 0.6, 5.0)
    P = np.exp(rng.normal(size=(n, k)) * sharp[:, None])
    P = P / P.sum(1, keepdims=True)
    return P, (rng.random(n)[:, None] > P.cumsum(1)).sum(1).clip(max=k - 1)


def _rows(primitive: str, P: np.ndarray, y: np.ndarray | None, *, model: str | None = "m", first: int = 0, calib: np.ndarray | None = None) -> list[dict]:
    names, out = NAMES[primitive], []

    def answer(p: np.ndarray) -> dict:
        if primitive == "noul":
            return {"p": float(p[1])}
        return {"probabilities": {str(n): float(v) for n, v in zip(names, p)}}

    for i, p in enumerate(P):
        row = {
            "schema": "s1-record/1", "item_id": f"i{first + i}", "question_id": "q", "primitive": primitive,
            "model_requested": model or "m", "model_served": model,
        }  # fmt: skip
        if model is not None:
            row |= answer(p)
            if primitive != "noul":
                row |= {primitive: names[int(p.argmax())], "confidence": float(p.max())}
        if calib is not None:
            row["calib"] = answer(calib[i])
        if y is not None:
            row["label"] = names[int(y[i])]
        out.append(row)
    return out


def _matrix(rows: list[dict], primitive: str) -> np.ndarray:
    return np.array([parse_record(r, i + 1).probs for i, r in enumerate(rows)])


def _question(ref: list[dict], cur: list[dict], **kw) -> dict:
    (q,) = audit_drift(ref, cur, **kw)["questions"]
    return q


def _entry(ref: list[dict], cur: list[dict], **kw) -> dict:
    (entry,) = _question(ref, cur, **kw)["accuracy_drop"]
    assert list(entry) == KEYS
    assert (entry["reason"] is None) == (entry["verdict"] != "not_run")
    if entry["verdict"] == "not_run":
        assert [entry[k] for k in ESTIMATES] == [None] * 5
    json.dumps(entry, allow_nan=False)
    return entry


def _pair(primitive: str = "choice", *, n: int = 400, unsure: float = 0.3, seed: int = 1) -> tuple[list[dict], list[dict]]:
    return _rows(primitive, *_side(primitive, n, seed)), _rows(primitive, _side(primitive, n, seed + 100, unsure=unsure)[0], None, first=n)


# --- the numbers ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("primitive", ["noul", "choice", "score"])
@pytest.mark.parametrize("unsure", [0.3, 0.45, 0.9])
def test_it_gives_the_numbers_of_the_rule_that_was_tested(primitive: str, unsure: float) -> None:
    P, y = _side(primitive, 420, 3)
    if primitive == "choice":
        y = np.where(y == 2, 0, y)  # no label names the third option, so its answers are left out
    ref, cur = _rows(primitive, P, y), _rows(primitive, _side(primitive, 350, 4, unsure=unsure)[0], None, first=1000)
    want, got = _as_tested(_matrix(ref, primitive), y, _matrix(cur, primitive), primitive == "noul", both_sides=True), _entry(ref, cur)
    for key in ESTIMATES:
        assert got[key] == pytest.approx(want[key], rel=0, abs=1e-9), key
    assert (got["verdict"] == "drop_suspected") == want["alert"]
    assert (got["n_ref_left_out"], got["n_ref_labeled"], got["n_cur"]) == (want["left_out"], 420, 350)
    assert (got["n_ref_left_out"] > 0) == (primitive == "choice")
    assert got["n_ref_right"] == int((P.argmax(1) == y).sum())


def test_the_limits_are_the_tested_ones_and_are_reported() -> None:
    assert accuracy_drop.Z_LIMIT == pytest.approx(norm.isf(0.025), abs=1e-12)
    assert audit_drift([], [])["accuracy_drop"] == {
        "min_drop": 0.015, "z": accuracy_drop.Z_LIMIT, "ks_alpha": 0.025, "min_ref_labeled": 300, "min_ref_labeled_per_option": 3.75,
        "min_ref_learned": 240, "min_cur": 100,
    }  # fmt: skip


@pytest.mark.parametrize("primitive", ["noul", "choice", "score"])
def test_many_more_unsure_answers_are_a_suspected_drop_and_fewer_are_not(primitive: str) -> None:
    worse, better = _entry(*_pair(primitive, unsure=0.9)), _entry(*_pair(primitive, unsure=0.0))
    assert worse["verdict"] == "drop_suspected" and worse["estimated_drop"] > 0.05
    assert worse["estimated_drop"] == worse["estimated_accuracy_ref"] - worse["estimated_accuracy_cur"]
    # The scores moved as surely, in the direction that is no loss.
    assert better["verdict"] == "no_drop_seen" and better["estimated_drop"] < 0 and better["ks_p_value"] < 0.025


@pytest.mark.parametrize(
    ("drop", "z", "ks_p", "suspected"),
    [(0.0151, 1.9601, 1.0, True), (0.0149, 50.0, 0.0, False), (0.02, 1.95, 0.0251, False), (0.02, 1.95, 0.025, True), (-0.2, -9.0, 0.0, False)],
)
def test_a_drop_needs_the_floor_and_one_of_the_two_tests(monkeypatch, drop: float, z: float, ks_p: float, suspected: bool) -> None:
    # Scores of mean 0.5 and 0.5 - drop whose spread gives z; the model itself is replaced.
    n, base = 400, 0.5
    spread = abs(drop) / abs(z) / math.sqrt(2 / (n - 1))

    class Scores:
        def __init__(self, *a) -> None: ...

        def __call__(self, features, answers):
            if len(features) == n:  # the current side
                return base - drop + spread * np.where(np.arange(n) % 2, 1, -1)
            return base + spread * np.where(np.arange(len(features)) % 2, 1, -1)

    monkeypatch.setattr(accuracy_drop, "_RightModel", Scores)
    P, y = _side("choice", n, 1)
    found = accuracy_drop.estimate_drop(P, y, P, ks_p)
    assert (found.drop, found.z) == (pytest.approx(drop, abs=1e-12), pytest.approx(z, rel=1e-6))
    assert found.drop_suspected is suspected


def test_no_change_is_rarely_suspected() -> None:
    hits = sum(_entry(*_pair("choice", n=300, seed=1000 + s))["verdict"] == "drop_suspected" for s in range(60))
    assert hits <= 9  # at a true rate of 5 %, more than 9 of 60 has a chance under 0.1 %


def test_answers_no_label_names_are_no_drop_when_nothing_changed() -> None:
    """They were once left out of the reference estimate alone, so a file was suspected against itself."""
    cells = [((0.95, 0.04, 0.01, 0), 0, 620), ((0.95, 0.04, 0.01, 0), 1, 30), ((0.45, 0.55, 0, 0), 0, 180), ((0.45, 0.55, 0, 0), 1, 20), ((0.45, 0, 0.55, 0), 0, 150)]
    P, y = np.array([p for p, _, n in cells for _ in range(n)]), np.array([label for _, label, n in cells for _ in range(n)])
    order = np.random.default_rng(0).permutation(len(P))
    entry = _entry(_rows("choice", P[order], y[order]), _rows("choice", P[order], None, first=5000))
    assert entry["n_ref_left_out"] == 150 and entry["verdict"] == "no_drop_seen" and abs(entry["estimated_drop"]) < 0.01


def test_the_fit_converges_where_full_newton_steps_do_not() -> None:
    p, y = np.array([0.6] * 6 + [0.99] * 294), np.array([0] * 6 + [1] * 294)
    P = np.column_stack([1 - p, p])
    # Every estimate is near the share that is right (98 %); full steps ended at 66 %.
    entry = _entry(_rows("noul", P, y), _rows("noul", P, None, first=300))
    assert entry["n_ref_right"] == 294
    assert entry["estimated_accuracy_ref"] == pytest.approx(0.98, abs=0.01) and entry["estimated_accuracy_cur"] == pytest.approx(0.98, abs=0.01)


# --- when it does not run ------------------------------------------------------------------------------------


def test_too_few_labels_or_current_answers_say_so() -> None:
    ref, cur = _pair()
    assert _entry(ref[:300], cur[:100])["verdict"] != "not_run"
    few = _entry(ref[:299], cur)
    assert few["reason"] == "needs 300 labeled reference answers of this model, has 299" and few["n_ref_right"] is None
    assert _entry(ref, cur[:99])["reason"] == "needs 100 current answers of this model, has 99"
    unlabeled = _entry([{k: v for k, v in r.items() if k != "label"} for r in ref], cur)
    assert unlabeled["reason"] == "needs 300 labeled reference answers of this model, has 0"


def test_a_reference_that_is_all_right_or_all_wrong_teaches_nothing() -> None:
    P, _ = _side("choice", 400, 1)
    cur, top = _pair()[1], P.argmax(1)
    assert "all right" in _entry(_rows("choice", P, top), cur)["reason"]
    # Every option is some label, and no answer is right.
    wrong = _entry(_rows("choice", P, (top + 1) % 4), cur)
    assert "all wrong" in wrong["reason"] and (wrong["n_ref_right"], wrong["n_ref_left_out"]) == (0, 0)
    one = top.copy()
    one[7] = (one[7] + 1) % 4
    nearly = _entry(_rows("choice", P, one), cur)
    assert nearly["verdict"] == "no_drop_seen" and nearly["n_ref_right"] == 399


def test_answers_no_label_names_are_left_out_until_too_few_are_left() -> None:
    P, _ = _side("choice", 400, 1)
    y = np.zeros(400, dtype=int)
    entry = _entry(_rows("choice", P, y), _pair()[1])
    left = int((P.argmax(1) != 0).sum())
    assert entry["n_ref_left_out"] == left and f"has {400 - left}" in entry["reason"] and entry["reason"].startswith("needs 240 ")


def test_records_with_other_options_are_not_compared() -> None:
    ref, cur = _pair()
    cur[5]["probabilities"]["e"] = 0.0
    assert _entry(ref, cur)["reason"] == "needs the same two or more options in every record"


def test_no_matrix_is_built_for_records_with_other_options(monkeypatch) -> None:
    monkeypatch.setattr(accuracy_drop, "option_matrix", lambda *a: pytest.fail("built"))
    ref, cur = _pair()
    ref[0]["probabilities"] = {f"o{j}": 1 / 1000 for j in range(1000)}
    ref[0] |= {"choice": "o0", "confidence": 1 / 1000, "label": "o0"}
    assert _entry(ref, cur)["reason"] == "needs the same two or more options in every record"


def test_a_tie_goes_by_the_option_order_of_the_first_labeled_record() -> None:
    P = np.full((400, 4), 0.25)
    ref, cur = _rows("choice", P, np.repeat(range(4), [160, 120, 80, 40])), _rows("choice", P, None, first=400)
    for r in ref[1::2]:
        r["probabilities"] = dict(reversed(r["probabilities"].items()))
    for rows, first in ((ref, "b"), (ref[1:], "c")):
        assert _entry(rows, cur)["n_ref_right"] == sum(r["label"] == first for r in rows)


def test_a_caller_that_makes_warnings_errors_still_gets_the_report() -> None:
    half = lambda p: np.column_stack([1 - np.array(p), p])  # noqa: E731
    ref = _rows("noul", half([0.6] * 300), np.arange(300) % 2) + _rows("noul", half([0.7]), None, first=300)
    cur = _rows("noul", half([0.6] * 299 + [0.7]), None, first=400)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = _entry(ref, cur)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _entry(ref, cur) == want


def test_the_order_of_the_options_in_a_record_does_not_matter() -> None:
    ref, cur = _pair(unsure=0.5)
    want = _entry(ref, cur)
    for r in ref[1::2] + cur[::3]:
        r["probabilities"] = dict(reversed(r["probabilities"].items()))
    got = _entry(ref, cur)
    assert got["verdict"] == want["verdict"]
    assert [got[k] for k in ESTIMATES] == pytest.approx([want[k] for k in ESTIMATES], abs=1e-9)


def test_a_question_with_many_options_needs_more_labels() -> None:
    def rows(n: int, k: int, seed: int) -> list[dict]:
        rng = np.random.default_rng(seed)
        P = np.exp(rng.normal(size=(n, k)) * 5)
        P /= P.sum(1, keepdims=True)
        y = (rng.random(n)[:, None] > P.cumsum(1)).sum(1).clip(max=k - 1)
        return [
            {
                "schema": "s1-record/1", "item_id": f"{seed}-{i}", "question_id": "q", "primitive": "choice", "model_requested": "m",
                "model_served": "m", "probabilities": {f"o{j}": float(v) for j, v in enumerate(p)}, "choice": f"o{p.argmax()}",
                "confidence": float(p.max()), "label": f"o{y[i]}",
            }
            for i, p in enumerate(P)
        ]  # fmt: skip

    assert _entry(rows(300, 80, 1), rows(100, 80, 2))["verdict"] != "not_run"
    few = _entry(rows(300, 81, 1), rows(100, 81, 2))
    assert few["reason"] == "needs 304 labeled reference answers of this model for 81 options, has 300" and few["n_ref_right"] is None
    assert _entry(rows(304, 81, 1), rows(100, 81, 2))["verdict"] != "not_run"


# --- data that is odd ----------------------------------------------------------------------------------------


@pytest.mark.filterwarnings("error")
def test_constant_scores_are_no_drop() -> None:
    P = np.tile([0.3, 0.7], (400, 1))
    y = (np.arange(400) % 4 > 0) * 1
    entry = _entry(_rows("noul", P, y), _rows("noul", P, None, first=400))
    assert entry["verdict"] == "no_drop_seen" and abs(entry["estimated_drop"]) < 0.015 and entry["ks_p_value"] == 1.0


def test_a_noul_p_of_exactly_half_is_true_as_everywhere_else() -> None:
    P, y = _side("noul", 400, 1)
    P[:60], y[:60] = 0.5, 1
    ref = _rows("noul", P, y)
    entry = _entry(ref, _rows("noul", _side("noul", 400, 2)[0], None, first=400))
    assert entry["n_ref_right"] == int(((P[:, 1] >= 0.5) == y).sum()) == int((P.argmax(1) == y).sum()) + 60
    # The estimate follows: these rows are the same as ones just over the half, on both sides.
    over = _rows("noul", np.where(P == 0.5, [0.5 - 1e-12, 0.5 + 1e-12], P), y)
    assert [_entry(ref, ref)[k] for k in ESTIMATES] == pytest.approx([_entry(over, over)[k] for k in ESTIMATES], abs=1e-6)


@pytest.mark.filterwarnings("error")
def test_estimates_without_a_spread_have_no_z(monkeypatch) -> None:
    class Flat:
        def __init__(self, *a) -> None: ...

        def __call__(self, features, answers):
            return np.full(len(features), 0.5 if len(features) == 400 else 0.75)

    monkeypatch.setattr(accuracy_drop, "_RightModel", Flat)
    entry = _entry(*_pair())
    assert (entry["z"], entry["estimated_drop"], entry["verdict"]) == (None, 0.25, "drop_suspected")


def test_the_same_items_on_both_sides_are_no_drop() -> None:
    ref = _pair()[0]
    entry = _entry(ref, [{k: v for k, v in r.items() if k != "label"} for r in ref])
    assert entry["verdict"] == "no_drop_seen" and entry["ks_p_value"] == 1.0


def test_failed_calls_and_unlabeled_reference_records_are_not_read() -> None:
    ref, cur = _pair(unsure=0.6)
    want = _entry(ref, cur)
    P, y = _side("choice", 50, 77)
    more = ref + _rows("choice", P, None, first=9000) + _rows("choice", P, y, model=None, first=9100)
    assert _entry(more, cur + _rows("choice", P[:5], None, model=None, first=9200)) == want


def test_the_labels_of_the_current_side_are_not_read() -> None:
    ref, cur = _pair(unsure=0.6)
    P = _side("choice", 400, 101, unsure=0.6)[0]
    assert _entry(ref, _rows("choice", P, P.argmin(1), first=400)) == _entry(ref, cur)


def test_the_order_of_the_current_records_does_not_matter() -> None:
    ref, cur = _pair(unsure=0.6)
    a, b = _entry(ref, cur), _entry(ref, cur[::-1])
    assert a["verdict"] == b["verdict"] and [a[k] for k in ESTIMATES] == pytest.approx([b[k] for k in ESTIMATES], abs=1e-9)


# --- models and distributions --------------------------------------------------------------------------------


def test_each_model_is_compared_with_itself() -> None:
    ref_a, cur_a = _pair(unsure=0.9)
    P, y = _side("choice", 350, 9)
    ref_b, cur_b = _rows("choice", P, y, model="b"), _rows("choice", _side("choice", 350, 10)[0], None, model="b", first=5000)
    mixed = _question(ref_a + ref_b, cur_b + cur_a)["accuracy_drop"]
    assert mixed == [_entry(ref_b, cur_b), _entry(ref_a, cur_a)]
    assert [(e["model_served"], e["verdict"]) for e in mixed] == [("b", "no_drop_seen"), ("m", "drop_suspected")]


def test_a_model_on_one_side_only_is_not_compared() -> None:
    ref, cur = _pair()
    renamed = [{**r, "model_served": "new", "model_requested": "new"} for r in cur]
    old, new = sorted(_question(ref, renamed)["accuracy_drop"], key=lambda e: e["model_served"])
    assert (old["model_served"], old["reason"]) == ("m", "needs 100 current answers of this model, has 0")
    assert (new["model_served"], new["reason"]) == ("new", "needs 300 labeled reference answers of this model, has 0")


def test_a_question_nobody_answered_has_no_entry() -> None:
    P = _side("choice", 3, 1)[0]
    failed = _rows("choice", P, None, model=None)
    assert _question(failed, failed)["accuracy_drop"] == []


def test_it_reads_the_distribution_compared() -> None:
    (P, y), (Q, _) = _side("choice", 400, 1), _side("choice", 400, 2, unsure=0.9)
    flat = lambda M: M**0.5 / (M**0.5).sum(1, keepdims=True)  # noqa: E731
    ref, cur = _rows("choice", P, y, calib=flat(P)), _rows("choice", Q, None, first=400, calib=flat(Q))
    raw, calibrated = _entry(ref, cur), _entry(ref, cur, use_calib=True)
    as_raw = _entry(_rows("choice", flat(P), y), _rows("choice", flat(Q), None, first=400))
    assert [calibrated[k] for k in ESTIMATES] == pytest.approx([as_raw[k] for k in ESTIMATES], abs=1e-9)
    assert calibrated["z"] != raw["z"]


# --- nothing else moves --------------------------------------------------------------------------------------


def _without(report: dict) -> dict:
    out = {k: v for k, v in report.items() if k != "accuracy_drop"}
    out["questions"] = [{k: v for k, v in q.items() if k != "accuracy_drop"} for q in report["questions"]]
    return out


def _worst(model, refs, curs) -> dict:
    return {**dict.fromkeys(KEYS), "model_served": model, "verdict": "drop_suspected", "estimated_drop": 0.9}


@pytest.fixture(scope="module")
def demo(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("demo") / "ws"
    generate_workspace(path)
    return path


@pytest.mark.parametrize("psi_resamples", [0, 1000])
def test_a_suspected_drop_changes_nothing_else_in_the_report(demo: Path, monkeypatch, psi_resamples: int) -> None:
    records, canary = demo / "records.jsonl", demo / "records_canary.jsonl"
    pairs = [(records, canary), (records, records), _pair(), _pair(unsure=0.9), _pair("noul", unsure=0.0)]
    before = [audit_drift(*p, psi_resamples=psi_resamples) for p in pairs]
    monkeypatch.setattr(drift, "_accuracy_drop", _worst)
    after = [audit_drift(*p, psi_resamples=psi_resamples) for p in pairs]
    assert [_without(r) for r in after] == [_without(r) for r in before]
    assert all(e["verdict"] == "drop_suspected" for r in after for q in r["questions"] for e in q["accuracy_drop"])
    # Nor do the labels it reads.
    ref, cur = pairs[3]
    assert _without(audit_drift([{k: v for k, v in r.items() if k != "label"} for r in ref], cur, psi_resamples=psi_resamples)) == _without(before[3])


@pytest.mark.parametrize("current", ["records.jsonl", "records_canary.jsonl"])
def test_a_suspected_drop_changes_no_exit_code(demo: Path, monkeypatch, capsys, current: str) -> None:
    argv = ["drift", str(demo / "records.jsonl"), str(demo / current), "--fail-on-critical"]
    code = cli_main(argv)
    before = json.loads(capsys.readouterr().out)
    monkeypatch.setattr(drift, "_accuracy_drop", _worst)
    assert cli_main(argv) == code
    assert _without(json.loads(capsys.readouterr().out)) == _without(before)


def test_the_web_routes_serve_it(tmp_path: Path) -> None:
    ref, cur = _pair(unsure=0.9)
    for name, rows in (("records.jsonl", ref), ("records_canary.jsonl", cur)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    client = TestClient(create_app(tmp_path))
    served = client.get("/api/drift").json()
    assert served["questions"][0]["accuracy_drop"] == [_entry(ref, cur)]
    assert client.get("/api/drift/histograms").json()["report"] == served
