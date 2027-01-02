"""Merging several models' answers: the arithmetic of the file, what is learned from which items, and the promise."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

from s1ops import (
    CombinedModel,
    CombinedModelError,
    CombineError,
    DecisionGate,
    ModelServedMismatchError,
    PolicyEntry,
    RecordError,
    SourceAnswerError,
    TrainedItemError,
    apply_combined,
    build_manifest,
    combine_records,
    load_combined,
    parse_record,
    save_policies,
    select,
    tune_policy,
)
from s1ops.improve import combiner
from s1ops.runtime.combined import MAX_CLASSES, content_sha256
from s1ops.runtime.routing import route_record

QID = "q-0000000000000001"
CLASSES = {"noul": [False, True], "choice": ["app", "other", "결제"], "score": [0, 1, 2]}
SKILLS = {"m-a": 1.6, "m-b": 1.2, "m-c": 0.9}


def row(kind: str, model: str, item: str, probs, label=None, **over) -> dict:
    probs = [round(float(p), 6) for p in probs]
    out = {"schema": "s1-record/1", "dataset": "d", "item_id": item, "question_id": QID, "primitive": kind, "model_requested": model, "model_served": model}
    if kind == "noul":
        out["p"] = probs[1]
    else:
        top = max(probs)
        value = CLASSES[kind][probs.index(top)] if kind == "choice" else sum(i * p for i, p in enumerate(probs))
        out |= {kind: value, "confidence": top, "probabilities": {str(c): p for c, p in zip(CLASSES[kind], probs)}}
    if label is not None:
        out["label"] = label
    return out | over


def drawn(n: int, kind: str, seed: int, skills=SKILLS) -> tuple[np.ndarray, np.ndarray]:
    """`n` items: each source's distribution (items x sources x classes) and the index of each label. Some items are
    harder than others for every source, so the sources err together."""
    rng = np.random.default_rng(seed)
    k = len(CLASSES[kind])
    y = rng.integers(0, k, n)
    z = rng.normal(0, 1, (n, len(skills), k))
    z[np.arange(n), :, y] += np.array(list(skills.values())) * np.maximum(rng.normal(1.3, 1, n), 0)[:, None]
    e = np.exp(1.5 * z)
    return np.round(e / e.sum(axis=2, keepdims=True), 4), y


def labeled(n: int = 400, kind: str = "choice", seed: int = 0, start: int = 0) -> list[dict]:
    P, y = drawn(n, kind, seed)
    return [row(kind, m, f"i{start + i}", P[i, j], CLASSES[kind][y[i]]) for i in range(n) for j, m in enumerate(SKILLS)]


@pytest.fixture(scope="module", params=sorted(CLASSES))
def made(request):
    return combine_records(labeled(kind=request.param), error_budget=0.1, seed=3)


def by_hand(kind: str = "choice", weights=(0.5, 1.0), offsets=(0.1, 0.0, -0.1), **over) -> dict:
    doc = {
        "schema": "s1-combined/1", "rule": "log-linear/1", "question_id": QID, "primitive": kind, "classes": CLASSES[kind],
        "sources": [{"model_served": f"m{i}", "weight": w} for i, w in enumerate(weights)], "floor": 0.001,
        "offsets": list(offsets)[: len(CLASSES[kind])],
        "trained": {"seed": 0, "fit_share": 0.5, "labeled": 4, "certify_items": 2}, "fit_items": [["d", "i1"], [None, "i2"]],
    } | over  # fmt: skip
    return doc | {"combined_sha256": content_sha256(doc)}


def answers(kind: str, *probs) -> dict[str, dict]:
    keep = ("p", "choice", "score", "confidence", "probabilities")
    return {f"m{i}": {k: v for k, v in row(kind, "m", "i", p).items() if k in keep} for i, p in enumerate(probs)}


# --- the arithmetic ---------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["choice", "score"])
def test_the_merged_answer_is_the_rule(kind: str) -> None:
    a, b = [0.7, 0.3, 0.0], [0.2, 0.5, 0.3]
    z = [0.5 * math.log(max(p, 0.001)) + math.log(q) + o for p, q, o in zip(a, b, (0.1, 0.0, -0.1))]
    expected = [math.exp(x) / sum(map(math.exp, z)) for x in z]
    got = CombinedModel(by_hand(kind)).answer(answers(kind, a, b))
    assert list(got["probabilities"].values()) == [round(p, 6) for p in expected] and got["confidence"] == max(got["probabilities"].values())
    if kind == "score":
        assert got["score"] == pytest.approx(expected[1] + 2 * expected[2], abs=2e-6)
    else:
        assert got["choice"] == CLASSES[kind][expected.index(max(expected))]


def test_a_noul_is_merged_over_no_and_yes() -> None:
    got = CombinedModel(by_hand("noul", weights=(1.0, 1.0), offsets=(0.0, 0.0))).answer(answers("noul", [0.2, 0.8], [0.4, 0.6]))
    assert got == {"p": round(0.48 / 0.56, 6)}


def test_the_order_a_source_names_its_options_in_changes_nothing() -> None:
    model = CombinedModel(by_hand())
    given = answers("choice", [0.7, 0.2, 0.1], [0.2, 0.5, 0.3])
    turned = copy.deepcopy(given)
    turned["m0"]["probabilities"] = dict(reversed(turned["m0"]["probabilities"].items()))
    assert model.answer(turned) == model.answer(dict(reversed(given.items()))) == model.answer(given)


def test_a_missing_or_unreadable_source_gives_no_answer() -> None:
    model = CombinedModel(by_hand())
    given = answers("choice", [0.7, 0.2, 0.1], [0.2, 0.5, 0.3])
    policy = _open_policy(model)
    assert not model.decide(given, policy).escalated
    other = copy.deepcopy(given["m1"]) | {"choice": "x", "probabilities": {"x": 0.6, "y": 0.4}}
    for bad, code in ((None, "source_missing"), ({"p": 0.5}, "source_invalid"), (other, "source_invalid"), ("app", "source_invalid"),
                      (given["m1"] | {"confidence": float("nan")}, "source_invalid")):  # fmt: skip
        with pytest.raises(SourceAnswerError, match="^m1: ") as e:
            model.answer(given | {"m1": bad})
        d = model.decide(given | {"m1": bad}, policy)
        assert e.value.code == code == d.reason and d.escalated and d.action == "ESCALATE" and d.answer is None is d.predicted
    renamed = {"m0": given["m0"], "m1-new": given["m1"]}
    assert model.decide(renamed, policy).reason == "source_missing"


def test_a_source_of_weight_0_is_not_needed() -> None:
    model = CombinedModel(by_hand(weights=(1.0, 0.0)))
    given = answers("choice", [0.7, 0.2, 0.1], [0.2, 0.5, 0.3])
    assert model.needs == ("m0",) and model.answer({"m0": given["m0"]}) == model.answer(given) == model.answer({"m0": given["m0"], "m1": None})


def _open_policy(model: CombinedModel, threshold: float | None = 0.0):
    return PolicyEntry(question_id=model.question_id, model_served=model.name, primitive=model.primitive, mode="error_budget", split="eval", n=1, threshold=threshold)


def test_an_exact_tie_escalates() -> None:
    model = CombinedModel(by_hand(weights=(1.0, 1.0), offsets=(0.0, 0.0, 0.0)))
    d = model.decide(answers("choice", [0.45, 0.45, 0.1], [0.45, 0.45, 0.1]), _open_policy(model))
    assert d.escalated and d.reason == "unsure" and d.answer is not None


def test_a_policy_of_another_model_is_refused(made) -> None:
    with pytest.raises(ValueError, match="the policy is for"):
        made.model.decide({}, replace(made.policy, model_served="combined-000000000000"))
    with pytest.raises(ValueError, match="calibrated"):
        made.model.decide({}, replace(made.policy, calibrated=True))


# --- the file ---------------------------------------------------------------------------------------


def test_the_file_comes_back_as_it_was(made, tmp_path: Path) -> None:
    made.save(tmp_path / "c.json")
    again = load_combined(tmp_path / "c.json")
    assert again.doc == made.model.doc and again.name == made.model.name == "combined-" + again.combined_sha256[:12]


@pytest.mark.parametrize(
    "over, message",
    [
        ({"schema": "s1-combined/2"}, "not a s1-combined/1 file"),
        ({"rule": "other/1"}, "rule"),
        ({"extra": 1}, "extra keys"),
        ({"offsets": [0.0, 0.0, "1"]}, "offsets"),
        ({"floor": 0.0}, "floor"),
        ({"offsets": [0.0]}, "offsets must hold 3 numbers"),
        ({"offsets": [0.0, 0.0, 1e9]}, "offsets"),
        ({"offsets": [0.0, 0.0, float("inf")]}, "offsets"),
        ({"offsets": [0.0, 0.0, 10**400]}, "offsets"),
        ({"classes": ["a", "a", "b"]}, "distinct"),
        ({"classes": ["a", "", "b"]}, "distinct"),
        ({"classes": [0, 1, 2]}, "distinct"),
        ({"primitive": "score", "classes": [0, 2, 1]}, "ascending"),
        ({"primitive": "score", "classes": [False, True, 2]}, "ascending"),
        ({"primitive": "noul", "classes": [0, 1], "offsets": [0.0, 0.0]}, r"\[false, true\]"),
        ({"sources": [{"model_served": "m0", "weight": 1.0}]}, "sources"),
        ({"sources": [{"model_served": "m0", "weight": 1.0}] * 2}, "twice"),
        ({"sources": [{"model_served": "m0", "weight": 0.0}, {"model_served": "m1", "weight": 0.0}]}, "weight 0"),
        ({"sources": [{"model_served": "a b", "weight": 1.0}, {"model_served": "m1", "weight": 1.0}]}, "model_served"),
        ({"fit_items": []}, "fit_items"),
        ({"fit_items": [["d", "i"], ["d"]]}, "fit_items.1 must"),
        ({"fit_items": [["d", 3]]}, "fit_items.0 must"),
        ({"fit_items": [["d", "\ud800"]]}, "surrogate"),
        ({"trained": {}}, "trained"),
    ],
)
def test_a_file_no_command_writes_is_refused(over: dict, message: str) -> None:
    doc = by_hand() | over
    try:
        doc["combined_sha256"] = content_sha256(doc)
    except ValueError:  # an infinity has no hash, and is refused before one is compared
        pass
    with pytest.raises(CombinedModelError, match=message) as e:
        CombinedModel(doc, path="c.json")
    assert str(e.value).startswith("c.json: ")


def test_a_crafted_file_gets_a_short_answer_without_an_error_for_each_key(monkeypatch) -> None:
    long = by_hand()
    long["k" * 1_000_000] = long.pop("floor")
    with pytest.raises(CombinedModelError) as e:
        CombinedModel(long, path="c.json")
    assert len(str(e.value)) < 1000
    monkeypatch.setattr("s1ops.runtime.combined._File.model_validate", lambda doc: pytest.fail("validated"))
    many = {f"k{i}": 1 for i in range(1000)}
    source = {"model_served": "m0", "weight": 1.0}
    for doc in (by_hand() | many, by_hand(trained=many), by_hand(sources=[source, source | many])):
        with pytest.raises(CombinedModelError, match="^c.json: it holds extra keys$"):
            CombinedModel(doc, path="c.json")


def test_option_names_of_several_types_are_an_unreadable_answer() -> None:
    model = CombinedModel(by_hand())
    given = answers("choice", [0.5, 0.3, 0.2], [0.5, 0.3, 0.2])
    given["m0"] = given["m0"] | {"choice": "none", "probabilities": {1: 0.5, "app": 0.5}}
    d = model.decide(given, _open_policy(model))
    assert (d.escalated, d.reason) == (True, "source_invalid")


@pytest.mark.parametrize("key, value", [("floor", 0.002), ("offsets", [0.2, 0.0, -0.1]), ("fit_items", [["d", "i9"]]), ("question_id", "q-2")])
def test_an_edited_file_is_refused(tmp_path: Path, key: str, value) -> None:
    (tmp_path / "c.json").write_text(json.dumps(by_hand() | {key: value}), encoding="utf-8")
    with pytest.raises(CombinedModelError, match="c.json: combined_sha256 does not match"):
        load_combined(tmp_path / "c.json")


_LIGHT = """
import json, sys
from s1ops import load_combined, load_policies
model = load_combined(sys.argv[1])
d = model.decide({"m0": {"p": 0.9}, "m1": {"p": 0.8}}, load_policies(sys.argv[2])[0])
heavy = ("scipy", "sklearn", "fastapi", "s1ops.cli", "s1ops.monitor", "s1ops.improve.combiner", "s1ops.improve.tune")
print(json.dumps({"action": d.action, "loaded": sorted(m for m in heavy if m in sys.modules)}))
"""


def test_running_a_model_loads_no_training_code(tmp_path: Path) -> None:
    model = CombinedModel(by_hand("noul", weights=(1.0, 1.0)))
    (tmp_path / "c.json").write_text(json.dumps(model.doc), encoding="utf-8")
    save_policies([_open_policy(model, 0.6)], tmp_path / "p.json")
    out = subprocess.run([sys.executable, "-I", "-c", _LIGHT, "c.json", "p.json"], capture_output=True, text=True, check=True, cwd=tmp_path)
    assert json.loads(out.stdout) == {"action": "ALLOW", "loaded": []}


# --- what is learned from which items ----------------------------------------------------------------


def test_the_two_parts_are_all_the_labeled_items_and_share_none(made) -> None:
    held = {(r["dataset"], r["item_id"]) for r in made.records}
    assert len(held) == 320 and len(made.model.fit_items) == 80 and not held & made.model.fit_items
    assert held | made.model.fit_items == {("d", f"i{i}") for i in range(400)}


def test_nothing_of_the_certify_items_reaches_the_model() -> None:
    """Other labels, other answers, missing answers and copies of FIT items there: the file is the same byte for byte."""
    records = labeled()
    plain = combine_records(records, error_budget=0.1, seed=5)
    fit = plain.model.fit_items
    rng = np.random.default_rng(1)
    like = [r for r in records if (r["dataset"], r["item_id"]) in fit]
    changed = []
    for r in records:
        if (r["dataset"], r["item_id"]) in fit:
            changed.append(r)
        elif r["model_served"] == "m-c" and rng.random() < 0.3:
            changed.append({k: r[k] for k in r if k not in ("choice", "confidence", "probabilities")} | {"model_served": None, "error_code": "timeout"})
        else:
            other = like[int(rng.integers(len(like)))]
            changed.append(r | {k: other[k] for k in ("choice", "confidence", "probabilities")})
    wrong = {r["item_id"]: CLASSES["choice"][int(rng.integers(3))] for r in records}
    changed = [r if (r["dataset"], r["item_id"]) in fit else r | {"label": wrong[r["item_id"]]} for r in changed]
    again = combine_records(changed, error_budget=0.1, seed=5)
    assert again.model.doc == plain.model.doc and again.records != plain.records
    assert not again.summary["certified"] and plain.summary["certified"]


def test_the_fitting_rule_is_given_the_fit_items_alone(monkeypatch) -> None:
    seen = {}

    def spy(L, y):
        seen["L"], seen["y"] = L, y
        return combiner.Rule((1.0, 0.0, 0.5), (0.0, 0.0, 0.0))

    monkeypatch.setattr(combiner, "fit_rule", spy)
    P, y = drawn(400, "choice", 0)
    made = combine_records(labeled(), error_budget=0.1, seed=5)
    at = sorted((i for i in range(400) if ("d", f"i{i}") in made.model.fit_items), key=lambda i: f"i{i}")
    assert np.allclose(seen["L"], np.log(np.maximum(P[at], combiner.FLOOR)), atol=1e-3) and (seen["y"] == y[at]).all()
    assert made.model.weights == {"m-a": 1.0, "m-b": 0.0, "m-c": 0.5} and made.model.needs == ("m-a", "m-c")


@pytest.mark.parametrize("skills", [SKILLS, {"m-a": 0.1, "m-b": 2.5, "m-c": 0.0}], ids=["even", "one far better"])
@pytest.mark.parametrize("kind", sorted(CLASSES))
def test_the_fitting_rule_finds_the_least_loss_from_the_best_start(kind: str, skills: dict) -> None:
    P, y = drawn(120, kind, 4, skills)
    L = np.log(np.maximum(P, combiner.FLOOR))
    rule = combiner.fit_rule(L, y)

    def loss(v: np.ndarray, L: np.ndarray, start: np.ndarray, ridges: tuple[float, float]) -> float:
        w, b = v[: L.shape[1]], v[L.shape[1] :]
        z = np.einsum("nmk,m->nk", L, w) + (b if len(b) else 0.0)
        return float(np.logaddexp.reduce(z, axis=1).sum() - z[np.arange(len(y)), y].sum() + ridges[0] / 2 * ((w - start) ** 2).sum() + ridges[1] / 2 * (b**2).sum())

    mixes = [np.full(3, 1 / 3), *np.eye(3)]
    tried = [minimize(loss, [1.0], args=(np.einsum("nmk,m->nk", L, m)[:, None, :], np.ones(1), (1.0, 0.0)), tol=1e-12) for m in mixes]
    first = int(np.argmin([t.fun for t in tried]))
    assert (first == 0) == (skills == SKILLS)
    k = len(CLASSES[kind])
    best = minimize(loss, np.zeros(3 + k), args=(L, tried[first].x[0] * mixes[first], (10.0, 3.0)), tol=1e-12).x
    assert np.allclose(rule.weights, best[:3], atol=1e-3) and np.allclose(rule.offsets, best[3:] - best[3:].mean(), atol=1e-3)


def test_sources_that_are_always_right_give_finite_even_weights() -> None:
    _, y = drawn(20, "choice", 1)
    perfect = np.repeat(np.eye(3)[y][:, None, :], 3, axis=1)
    sure = combiner.fit_rule(np.log(np.maximum(perfect, combiner.FLOOR)), y)
    assert np.isfinite([*sure.weights, *sure.offsets]).all() and max(sure.weights) - min(sure.weights) < 1e-9


def test_the_same_seed_repeats_the_file_in_any_order_and_none_draws_another() -> None:
    records = labeled()
    a = combine_records(records, seed=7)
    b = combine_records([parse_record(r) for r in reversed(records)], seed=7)
    assert a.model.doc == b.model.doc and a.records == b.records and a.policy.policy_sha256 == b.policy.policy_sha256
    c, d = combine_records(records), combine_records(records)
    assert c.summary["seed"] != d.summary["seed"] and c.model.fit_items != d.model.fit_items
    assert combine_records(records, seed=c.summary["seed"]).model.doc == c.model.doc


def test_merging_beats_each_source() -> None:
    made = combine_records(labeled(3000), error_budget=0.05, seed=0)
    assert made.summary["certified"]
    held = {r["item_id"] for r in made.records}
    for m in SKILLS:
        (group,) = select([r for r in labeled(3000) if r["model_served"] == m and r["item_id"] in held]).groups
        alone = tune_policy(group, error_budget=0.05, certify=0.95, certify_method="count")
        assert made.summary["accepted"] > alone.metrics_on_split["accepted"]


# --- the policy and the records ----------------------------------------------------------------------


def test_the_policy_is_what_tuning_the_merged_records_gives(made) -> None:
    (group,) = select(made.records).groups
    again = tune_policy(group, error_budget=0.1, certify=0.95, certify_method="count", noul_routing="threshold")
    assert group.model_served == made.model.name == made.policy.model_served
    assert made.policy.policy_sha256 == again.policy_sha256 and made.policy.metrics_on_split == again.metrics_on_split
    assert made.summary["accepted"] == again.metrics_on_split["accepted"]


def test_records_decide_and_gate_agree(made) -> None:
    kind = made.model.primitive
    fresh = labeled(150, kind, seed=9, start=1000)
    done = apply_combined(fresh, made.model)
    gate = DecisionGate([made.policy])
    assert len(done.records) == 150 and done.unanswered == {} and done.other_questions == 0
    for r in done.records:
        given = {x["model_served"]: x for x in fresh if x["item_id"] == r["item_id"]}
        d = made.model.decide(given, made.policy)
        routed = route_record(made.policy, parse_record(r))
        key = dict(question_id=QID, model_served=made.model.name)
        g = gate.evaluate_noul(p_raw=r["p"], **key) if kind == "noul" else getattr(gate, f"evaluate_{kind}")(probs_raw=r["probabilities"], **key)
        assert (d.action, d.escalated, d.predicted) == (routed.action, routed.escalated, routed.predicted) == (g.action, g.escalated, g.predicted)
        assert r["label"] == given["m-a"]["label"]


def test_an_item_a_source_did_not_answer() -> None:
    records = labeled()
    lost = {f"i{i}" for i in range(0, 400, 10)}
    records = [r for r in records if not (r["model_served"] == "m-b" and r["item_id"] in lost)]
    made = combine_records(records, error_budget=0.1, seed=2)
    s = made.summary
    failed = [r for r in made.records if r["model_served"] is None]
    assert s["fit_incomplete"] + s["unanswered"] == 40 and s["unanswered"] == len(failed) > 0 and s["certified_on"] == 320
    assert {r["error_code"] for r in failed} == {"source_missing"} and all(r["label"] and "probabilities" not in r for r in failed)
    assert s["accepted_share"] == s["accepted"] / 320 and made.policy.n == 320 - len(failed)


def test_a_failed_call_beside_an_answer_is_a_retry() -> None:
    records = labeled()
    failed = {k: v for k, v in records[0].items() if k not in ("choice", "confidence", "probabilities")} | {"model_served": None, "error_code": "timeout"}
    assert combine_records([failed, *records], seed=1).model.doc == combine_records(records, seed=1).model.doc


def test_no_state_and_no_other_field_is_copied() -> None:
    records = [r | {"state": "secret text", "note": "secret text", "calib": {"probabilities": r["probabilities"]}, "state_sha256": f"{int(r['item_id'][1:]):064x}"} for r in labeled()]
    made = combine_records(records, seed=1)
    assert "secret" not in made.records_jsonl + json.dumps(made.model.doc) + json.dumps(made.summary)
    assert all(r["state_sha256"] == f"{int(r['item_id'][1:]):064x}" and "calib" not in r for r in made.records)


def test_a_stored_calib_is_not_read() -> None:
    records = labeled()
    calibrated = [parse_record(r | {"calib": {"probabilities": {c: 1.0 if c == "app" else 0.0 for c in r["probabilities"]}}}, use_calib=True) for r in records]
    assert combine_records(calibrated, seed=1).model.doc == combine_records(records, seed=1).model.doc


def test_a_split_all_records_of_an_item_share_is_kept() -> None:
    records = [r | {"split": "test" if r["model_served"] == "m-a" or r["item_id"] != "i7" else "dev"} for r in labeled()]
    splits = {r["item_id"]: r.get("split") for r in apply_combined(records, CombinedModel(_three())).records}
    assert splits.pop("i7") is None and set(splits.values()) == {"test"}


def _three() -> dict:
    return by_hand(sources=[{"model_served": m, "weight": 1.0} for m in SKILLS], fit_items=[["d", "fitted"]])


def test_when_nothing_can_be_certified_everything_escalates() -> None:
    made = combine_records(labeled(120), error_budget=0.02, seed=1)
    s = made.summary
    assert not s["certified"] and made.policy.threshold is None and s["accepted"] == 0 and s["accepted_error"] is None
    assert s["labels_needed"] is None and "more labels alone" in s["note"] or s["labels_needed"] > 120
    given = {r["model_served"]: r for r in labeled(1)}
    assert made.model.decide(given, made.policy).reason == "unsure"


def test_the_labels_to_plan_for_hold_both_parts_and_the_unanswered() -> None:
    from s1ops.improve.tune import _IMPRACTICAL

    near = {"nearest": {"records_needed": 300}, "min_accepted": 59}
    assert combiner._labels_needed(near, 0.75, 0.4) == {"labels_needed": 1000}
    impractical = {"nearest": {"records_needed": 79000, "note": _IMPRACTICAL}, "min_accepted": 59}
    assert combiner._labels_needed(impractical, 1.0, 0.8) == {"labels_needed": 98750, "note": _IMPRACTICAL}
    no_plan_shares = combiner._labels_needed(near | {"nearest": None, "thresholds_tested": 68}, 1.0, 0.5)
    assert no_plan_shares["labels_needed"] is None and "59 accepted answers, all of them right" in no_plan_shares["note"]
    no_plan_untested = combiner._labels_needed({"method": "count", "thresholds_tested": 0, "min_accepted": 89, "nearest": None}, 1.0, 0.8)
    assert no_plan_untested["labels_needed"] is None and "No threshold accepted 89 answers" in no_plan_untested["note"]
    assert "all of them right" not in no_plan_untested["note"]


def test_failed_certificate_carries_impractical_note_and_explains_count_early_stop() -> None:
    from s1ops.improve.tune import _IMPRACTICAL

    # 1. End-to-end impractical plan: `summary["note"]` carries the certificate's own warning note.
    impractical_rows = [
        row("noul", m, f"i{i:04d}", [0.05, 0.95], i % 13 != 0)
        for i in range(500)
        for m in ("m-a", "m-b")
    ]
    made_big = combine_records(impractical_rows, error_budget=0.0785, seed=0)
    cert_big = made_big.policy.metrics_on_split["certificate"]
    assert not made_big.summary["certified"] and cert_big["nearest"] is not None and cert_big["nearest"]["note"] == _IMPRACTICAL
    assert made_big.summary["labels_needed"] > 10_000 and made_big.summary["note"] == _IMPRACTICAL

    # 2. `count` stops at the first tested threshold (89 surest answers, 6 wrong) while 0.90+ has 30/1000 wrong (< 0.05).
    # Build a group directly as in #460 and also run `combine_records` end to end.
    cert_rows = [
        *(row("noul", "m", f"h{i}", [0.01, 0.99], i >= 6) for i in range(89)),
        *(row("noul", "m", f"l{i}", [0.09, 0.91], i >= 24) for i in range(911)),
    ]
    (grp,) = select(cert_rows).groups
    count_cert = tune_policy(grp, error_budget=0.05, certify=0.95, certify_method="count", noul_routing="threshold").metrics_on_split["certificate"]
    shares_cert = tune_policy(grp, error_budget=0.05, certify=0.95, certify_method="shares", noul_routing="threshold").metrics_on_split["certificate"]
    assert count_cert["nearest"] is None and count_cert["thresholds_tested"] == 1
    assert shares_cert["certified"] or shares_cert["nearest"] is not None
    said = combiner._labels_needed(count_cert, 1.0, 0.8)
    assert said["labels_needed"] is None
    assert "without checking any lower thresholds" in said["note"]
    assert "No threshold came near" not in said["note"]

    # End-to-end through `combine_records`: pick a seed's FIT items, give FIT clean answers so weights are positive
    # and even, and place the 89 high-confidence (6 wrong) + 911 medium-confidence (24 wrong) items on CERTIFY.
    probe = combine_records([row("noul", m, f"x{i:04d}", [0.05, 0.95], i % 2 == 0) for i in range(1250) for m in ("m-a", "m-b")], seed=4)
    fit_ids = {item_id for _, item_id in probe.model.fit_items}
    cert_ids = sorted({f"x{i:04d}" for i in range(1250)} - fit_ids)
    assert len(cert_ids) == 1000
    e2e_rows = []
    for idx, item_id in enumerate(sorted(fit_ids)):
        ans = idx % 2 == 0
        lbl = (not ans) if idx % 10 == 0 else ans
        probs = [0.1, 0.9] if ans else [0.9, 0.1]
        for m in ("m-a", "m-b"):
            e2e_rows.append(row("noul", m, item_id, probs, lbl))
    for idx, item_id in enumerate(cert_ids):
        p_true = 0.995 if idx < 89 else 0.85
        wrong = (idx < 6) if idx < 89 else (idx - 89 < 24)
        for m in ("m-a", "m-b"):
            e2e_rows.append(row("noul", m, item_id, [1.0 - p_true, p_true], not wrong))
    made_count = combine_records(e2e_rows, error_budget=0.05, certify_method="count", seed=4)
    made_shares = combine_records(e2e_rows, error_budget=0.05, certify_method="shares", seed=4)
    assert not made_count.summary["certified"] and made_count.summary["labels_needed"] is None
    assert "without checking any lower thresholds" in made_count.summary["note"]
    assert made_shares.summary["certified"] or (made_shares.summary["labels_needed"] is not None and made_shares.summary["labels_needed"] < 5000)


# --- refusals ----------------------------------------------------------------------------------------


def _changed(index: int, **over) -> list[dict]:
    records = labeled()
    records[index] = records[index] | over
    return records


@pytest.mark.parametrize(
    "records, error, message",
    [
        ([], CombineError, "no records"),
        ([r for r in labeled() if r["model_served"] == "m-a"], CombineError, "at least two models.*got 1: m-a"),
        ([{k: v for k, v in r.items() if k != "label"} for r in labeled()], CombineError, "at least two models.*got 0"),
        (_changed(4, question_id="q-2"), CombineError, "2 questions.*choose one"),
        (_changed(4, item_id="i0"), RecordError, "line 5: item .* appears twice"),
        (_changed(4, label="other" if labeled()[4]["label"] != "other" else "app"), RecordError, "line 5: item .* is labeled .* on line 4"),
        ([r | {"state_sha256": ("a" if i == 4 else "b") * 64} for i, r in enumerate(labeled())], RecordError, "line 5: .*another state_sha256"),
        (_changed(4, probabilities={"x": 0.5, "y": 0.5}, choice="x", label="x"), RecordError, "answer classes"),
        ([*labeled(), row("noul", "m-a", "z", [0.5, 0.5], True)], RecordError, "is a noul here and a choice"),
        ([r | ({"model_served": "a model"} if r["model_served"] == "m-a" else {}) for r in labeled()], CombineError, "not a model name"),
        (labeled(30), CombineError, "at least 20 labeled items that every model answered"),
        ([r | {"label": "app"} for r in labeled()], CombineError, "only one label"),
        ([{"schema": "s1-record/1"}], RecordError, "line 1: missing"),
    ],
)
def test_records_that_cannot_be_combined_are_refused(records, error, message) -> None:
    with pytest.raises(error, match=message):
        combine_records(records, seed=0)


@pytest.mark.parametrize("kind", ["choice", "score"])
def test_a_question_of_too_many_answers_is_refused_before_the_fit(monkeypatch, kind: str) -> None:
    assert MAX_CLASSES == 4096  # part of the s1-combined/1 format and of docs/COMBINE.md

    class Fitted(Exception):
        pass

    def fit_rule(L, y):
        raise Fitted(L.shape[2])

    monkeypatch.setattr(combiner, "fit_rule", fit_rule)

    def records(classes: int) -> list[dict]:
        probabilities = {str(c): float(c == 0) for c in range(classes)}
        answer = {kind: "0" if kind == "choice" else 0.0, "probabilities": probabilities}
        label = str if kind == "choice" else int
        return [row(kind, m, f"i{i}", [1.0, 0.0, 0.0], label(i % 2), **answer) for i in range(40) for m in ("m-a", "m-b")]

    with pytest.raises(CombineError, match=f"^a question of at most {MAX_CLASSES} answers can be combined, got {MAX_CLASSES + 1}$"):
        combine_records(records(MAX_CLASSES + 1), fit_share=0.6, seed=0)
    with pytest.raises(Fitted, match=f"^{MAX_CLASSES}$"):  # as many as the file takes reach the fit
        combine_records(records(MAX_CLASSES), fit_share=0.6, seed=0)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"error_budget": 0}, "^error_budget must"), ({"certify": 0.4}, "^certify must"), ({"certify": True}, "^certify must"),
        ({"fit_share": 1.0}, "^fit_share must"), ({"seed": -1}, "^seed must"), ({"seed": 1.0}, "^seed must"),
        ({"certify_method": "best"}, "^certify_method must"), ({"question_id": "q-9"}, "no record is of question"),
    ],
)  # fmt: skip
def test_options_out_of_range_are_refused(options, message) -> None:
    with pytest.raises(CombineError, match=message):
        combine_records(labeled(), **options)


def test_one_question_of_several_is_chosen() -> None:
    more = [r | {"question_id": "q-2"} for r in labeled(seed=4)]
    made = combine_records([*more, *labeled()], question_id=QID, seed=1)
    assert made.model.doc == combine_records(labeled(), seed=1).model.doc and made.summary["other_questions"] == 1200
    fresh = labeled(5, start=900)
    done = apply_combined([*fresh, *(r | {"question_id": "q-2"} for r in fresh)], made.model)
    assert len(done.records) == 5 and done.other_questions == 15
    with pytest.raises(CombineError, match="no record is of question"):
        apply_combined([r | {"question_id": "q-2"} for r in fresh], made.model)


def test_an_item_a_source_was_trained_on_is_refused() -> None:
    from s1ops.improve.trainset import ManifestError

    records = labeled()
    trained = [r | {"split": "train"} for r in records if r["model_served"] == "m-b" and r["item_id"] == "i3"]
    manifest = build_manifest(trained, split="train", checkpoint="m-b", source_sha256="0" * 64).manifest
    with pytest.raises(TrainedItemError, match=r"1 item\(s\) of group .*m-b.*i3"):
        combine_records(records, training_manifests=[manifest])
    assert combine_records([r for r in records if r["item_id"] != "i3"], training_manifests=[manifest]).summary["labeled"] == 399

    # A manifest is bound to every model that answered in the input, before question and label filtering.
    other_q = [row("choice", "m-other-q", f"i{i}", [0.7, 0.2, 0.1], "app", question_id="q-2") for i in range(50)]
    unlabeled_row = row("choice", "m-unlabeled", "u0", [0.7, 0.2, 0.1])
    failed_only = {"schema": "s1-record/1", "dataset": "d", "item_id": "f0", "question_id": QID, "primitive": "choice", "model_requested": "m-failed", "model_served": None, "error_code": "timeout"}
    man_other = build_manifest([other_q[0] | {"split": "train"}], split="train", checkpoint="m-other-q", source_sha256="0" * 64).manifest
    man_unlabeled = build_manifest(
        [unlabeled_row | {"label": "app", "split": "train"}], split="train", checkpoint="m-unlabeled", source_sha256="0" * 64
    ).manifest
    mixed = [*records, *other_q, unlabeled_row, failed_only]
    made = combine_records(mixed, question_id=QID, training_manifests=[man_other, man_unlabeled], seed=1)
    assert made.summary["other_questions"] == 50 and made.summary["unlabeled"] == 2

    man_missing = build_manifest(
        [row("choice", "m-failed", "x0", [0.7, 0.2, 0.1], "app", split="train")], split="train", checkpoint="m-failed", source_sha256="0" * 64
    ).manifest
    with pytest.raises(ManifestError, match=r"checkpoint 'm-failed' answered no record .* \['m-a', 'm-b', 'm-c', 'm-other-q', 'm-unlabeled'\]"):
        combine_records(mixed, question_id=QID, training_manifests=[man_missing], seed=1)


def test_applying_refuses_what_the_file_was_not_made_for() -> None:
    made = combine_records(labeled(), seed=1)
    fitted = min(i for _, i in made.model.fit_items)
    with pytest.raises(TrainedItemError, match=f"line 1: item .*{fitted}.* was fitted on"):
        apply_combined([r for r in labeled() if r["item_id"] == fitted], made.model)
    fresh = labeled(3, start=900)
    with pytest.raises(ModelServedMismatchError, match="line 2: m-b2 is not one of the models"):
        apply_combined([r | {"model_served": "m-b2"} if r["model_served"] == "m-b" else r for r in fresh], made.model)
    with pytest.raises(RecordError, match="appears twice"):
        apply_combined([*fresh, fresh[0]], made.model)
    with pytest.raises(RecordError, match="line 1: .*answer classes"):
        apply_combined([row("choice", "m-a", "n", [1.0, 0.0, 0.0], probabilities={"app": 1.0, "x": 0.0})], made.model)
    with pytest.raises(RecordError, match="line 1: the record is a noul"):
        apply_combined([row("noul", "m-a", "n", [0.5, 0.5])], made.model)
    failed = {k: v for k, v in fresh[0].items() if k not in ("choice", "confidence", "probabilities")} | {"model_served": None, "error_code": "timeout"}
    with pytest.raises(RecordError, match="line 1: choice label"):
        apply_combined([failed | {"label": "nope"}], made.model)


def test_merging_live_records_without_labels() -> None:
    model = CombinedModel(_three())
    fresh = [{k: v for k, v in r.items() if k != "label"} for r in labeled(4)]
    done = apply_combined(fresh[:-1], model)
    assert [r["item_id"] for r in done.records] == ["i0", "i1", "i2", "i3"] and done.unanswered == {"source_missing": 1}
    assert all("label" not in r for r in done.records) and done.records[3]["model_served"] is None


# --- the promise -------------------------------------------------------------------------------------


def _true_error(made, P: np.ndarray, y: np.ndarray) -> float:
    """The share wrong among what the policy accepts of a large draw from the same source."""
    model, tau = made.model, made.policy.threshold
    w = np.array(list(model.weights.values()))
    z = np.einsum("nmk,m->nk", np.log(np.maximum(P, model.doc["floor"])), w) + np.array(model.doc["offsets"])
    e = np.exp(z - z.max(axis=1, keepdims=True))
    q = np.round(e / e.sum(axis=1, keepdims=True), 6)
    accepted = q.max(axis=1) >= tau
    return float((q.argmax(axis=1) != y)[accepted].mean()) if accepted.any() else 0.0


@pytest.mark.parametrize("method", ["shares", "count"])
def test_the_certified_error_holds_as_often_as_promised(method: str) -> None:
    """At the level 0.8 at most 1 run in 5 may certify a policy whose true error is over the budget."""
    runs, budget, level = 120, 0.1, 0.8
    P, y = drawn(40_000, "choice", 10_000)
    over = certified = 0
    for seed in range(runs):
        made = combine_records(labeled(240, "choice", seed), error_budget=budget, certify=level, certify_method=method, seed=seed)
        if made.policy.threshold is not None:
            certified += 1
            over += _true_error(made, P, y) > budget
    assert certified > runs / 2
    assert over / runs <= (1 - level) + 3 * math.sqrt(level * (1 - level) / runs)
