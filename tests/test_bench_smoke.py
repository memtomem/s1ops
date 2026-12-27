"""The benchmark's harness (`bench/`, outside the package) on records made here, with no rival
installed: its s1ops side must keep running when an API it calls changes, and its loader must keep
refusing a file that would score the wrong rows."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from bench import common as bench_common
from bench import run as bench_run
from bench.common import BenchInputError, Source, data_file, load_case, load_sources
from bench.parts import accuracy, drift, labels, thresholds
from s1ops.demo import generate_workspace

ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = str(ROOT / "src" / "s1ops" / "__init__.py")
RIVALS = ("cleanlab", "cleanlab.rank", "mapie", "mapie.risk_control", "evidently", "nannyml", "nannyml.exceptions")
CLASSES = ("a", "b", "c", "d")


@pytest.fixture
def no_rivals(monkeypatch):
    """Importing a rival fails, installed or not."""
    for name in RIVALS:
        monkeypatch.setitem(sys.modules, name, None)


def _row(i: int, split: str, label: str, probs: dict[str, float], *, dataset: str = "d", qid: str = "q-0000000000000001", model: str = "m-1") -> dict:
    return {
        "schema": "s1-record/1",
        "dataset": dataset,
        "split": split,
        "item_id": f"{split}-{i:03d}",
        "question_id": qid,
        "primitive": "choice",
        "model_requested": model,
        "model_served": model,
        "probabilities": probs,
        "choice": max(probs, key=probs.get),
        "confidence": max(probs.values()),
        "label": label,
    }


def _sure_rows(split: str, n: int, classes: tuple[str, ...] = CLASSES) -> list[dict]:
    """A model that puts 0.97 on every label: a replaced label is the only disagreement."""
    rows = []
    for i in range(n):
        label = classes[i % len(classes)]
        rows.append(_row(i, split, label, {c: 0.97 if c == label else 0.01 for c in classes}))
    return rows


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _source(path: Path, **splits: str) -> Source:
    return Source("case", path, **splits)


def _data_file(tmp_path: Path, records: Path, **splits: str) -> Path:
    data = tmp_path / "data.json"
    data.write_text(json.dumps({"sources": [{"name": "demo choice", "path": records.name, **splits}]}))
    return data


@pytest.fixture
def demo_data(tmp_path) -> Path:
    """The demo's two choice folds as one records file, raw probabilities only, and its data file."""
    ws = generate_workspace(tmp_path / "ws")
    rows = []
    for name in ("records_categorical_train", "records_categorical"):
        for line in Path(ws[name]).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["primitive"] == "choice":
                row.pop("calib", None)
                rows.append(row)
    assert {r["split"] for r in rows} == {"cal", "eval"} and len(rows) == 300
    return _data_file(tmp_path, _write(tmp_path / "choice.jsonl", rows), fit_split="cal", score_split="eval")


@pytest.fixture
def command_env(monkeypatch):
    """The command sets the rivals' opt-out variables in the process; give each a value first, so
    the test's end takes them back out."""
    for name in bench_run.NO_USAGE_REPORTS:
        monkeypatch.setenv(name, "unset by the test")


# --- the label part ---------------------------------------------------------------------------


def test_the_label_part_runs_its_s1ops_columns_on_the_demo_without_a_rival(demo_data, no_rivals):
    (source,) = load_sources(demo_data)
    case = load_case(source)
    assert (case.fit.n, case.score.n, len(case.rows)) == (150, 150, 150)
    for kind in labels.FLIPS:
        rows = labels.measure(case, kind, repeats=3, rivals=False)
        assert [(r["rate"], r["column"]) for r in rows] == [(rate, c) for rate in labels.RATES for c in labels.S1OPS]
        for r in rows:
            assert r["case"] == "demo choice" and r["flips"] == kind
            assert r["k"] == round(r["rate"] * 150) and len(r["hits"]) == 3
            assert all(isinstance(h, int) and 0 <= h <= r["k"] for h in r["hits"])
            assert r["precision"] == 100 * float(np.mean([h / r["k"] for h in r["hits"]]))
        # Not every replaced label is found on these records, and some are: a part that counted
        # nothing, or everything, would pass the range checks above.
        assert 0 < sum(sum(r["hits"]) for r in rows) < sum(3 * r["k"] for r in rows)


def test_measuring_a_rival_imports_it(demo_data, no_rivals):
    case = load_case(load_sources(demo_data)[0])
    with pytest.raises(ImportError):
        labels.measure(case, repeats=1)


def test_a_sure_model_finds_every_replaced_label(tmp_path, no_rivals):
    """A known answer: every replaced label disagrees with a 0.97 answer and nothing else does, so
    the order by score alone holds exactly the replaced ones in its top k."""
    case = load_case(_source(_write(tmp_path / "r.jsonl", _sure_rows("val", 40) + _sure_rows("test", 80))))
    for kind in labels.FLIPS:
        rows = labels.measure(case, kind, repeats=4, rivals=False)
        by_column = {(r["rate"], r["column"]): r for r in rows}
        for rate in labels.RATES:
            for column in ("s1ops nobal", "s1ops T nobal"):
                r = by_column[rate, column]
                assert r["hits"] == [r["k"]] * 4 and r["precision"] == 100.0, (kind, rate, column)


def test_taking_the_labels_in_turn_is_another_top_k_than_the_order_by_score(tmp_path, no_rivals):
    """Four labels replaced by `a`: by score they are the first four. In turn, label `a` gives one
    of them, then `b`, `c` and `d` each give a record that agrees with its label."""
    case = load_case(_source(_write(tmp_path / "r.jsonl", _sure_rows("val", 40) + _sure_rows("test", 80))))
    group = case.score
    chosen = [1, 2, 3, 5]  # labeled b, c, d, b
    assert [group.classes[group.y[i]] for i in chosen] == ["b", "c", "d", "b"]
    y = group.y.copy()
    y[chosen] = group.classes.index("a")
    relabeled, wrong = labels.relabel(case, y), {group.items[i] for i in chosen}
    assert labels.s1ops_hits(relabeled, wrong, 4, None, balance=False) == 4
    assert labels.s1ops_hits(relabeled, wrong, 4, None, balance=True) == 1
    assert [f.label for f in labels.rank(relabeled, None, balance=True)[:5]] == ["a", "b", "c", "d", "a"]
    # Thirteen ranks hold four turns of `a`, so all four.
    assert labels.s1ops_hits(relabeled, wrong, 13, None, balance=True) == 4


def test_each_s1ops_column_ranks_with_its_own_temperature_and_order(tmp_path, no_rivals, monkeypatch):
    case = load_case(_source(_write(tmp_path / "r.jsonl", _sure_rows("val", 40) + _sure_rows("test", 80))))
    rank, calls = labels.rank, []

    def recorded(records, temperature=None, **order):
        calls.append((temperature, order))
        return rank(records, temperature, **order)

    monkeypatch.setattr(labels, "rank", recorded)
    rows = labels.measure(case, rates=(0.1,), repeats=1, rivals=False)
    fitted = labels.temperature_of(case)
    assert fitted != 1.0
    assert dict(zip((r["column"] for r in rows), calls)) == {
        "s1ops": (None, {}),  # its own default: an s1ops up to 0.26.0 would read None as False
        "s1ops nobal": (None, {"balance": False}),
        "s1ops T": (fitted, {}),
        "s1ops T nobal": (fitted, {"balance": False}),
    }


def test_the_rival_columns_score_the_labels_as_replaced_on_the_right_probabilities(tmp_path, no_rivals, monkeypatch):
    """cleanlab stood in for by its own rule for `self_confidence` (the probability of the given
    label) and a constant for the other method: which method and which probabilities each column
    passes, and that the lowest scores are the column's answer."""
    case = load_case(_source(_write(tmp_path / "r.jsonl", _sure_rows("val", 40) + _sure_rows("test", 80))))
    seen = []

    def quality(y, P, method):
        seen.append((method, P))
        if method == "self_confidence":
            return P[np.arange(len(y)), y]
        return np.zeros(len(y))  # every record equal: the first k rows in file order

    monkeypatch.setattr(labels, "_cleanlab_scores", lambda: quality)
    rows = labels.measure(case, rates=(0.1,), repeats=2)
    assert [r["column"] for r in rows] == list(labels.COLUMNS)
    by_column = {r["column"]: r for r in rows}
    # A sure model gives a replaced label 0.01, raw or scaled: the eight lowest are the eight replaced.
    assert by_column["cl self"]["hits"] == [8, 8] and by_column["cl T self"]["hits"] == [8, 8]
    assert by_column["s1ops nobal"]["hits"] == [8, 8]
    for column in ("cl margin", "cl T margin"):
        expected = [len(set(labels.flip(np.random.default_rng([repeat, 8]), case.score.y, 8, 4)[0].tolist()) & set(range(8))) for repeat in range(2)]
        assert by_column[column]["hits"] == expected
    # Two repeats, four columns each, in the columns' order.
    assert [method for method, _ in seen] == [method for _, method in labels.CLEANLAB.values()] * 2
    scaled = labels.tempered(case.score.P, labels.temperature_of(case))
    assert not np.allclose(scaled, case.score.P)
    for (method, P), (calibrated, _) in zip(seen, list(labels.CLEANLAB.values()) * 2):
        assert np.array_equal(P, scaled if calibrated else case.score.P), method


def test_a_rate_that_replaces_no_label_is_refused(tmp_path, no_rivals):
    case = load_case(_source(_write(tmp_path / "r.jsonl", _sure_rows("val", 40) + _sure_rows("test", 8))))
    with pytest.raises(BenchInputError, match="a rate of 0.05 replaces no label of 8 scored records"):
        labels.measure(case, repeats=1, rivals=False)
    assert [r["k"] for r in labels.measure(case, rates=(0.25,), repeats=1, rivals=False)] == [2] * len(labels.S1OPS)


def _uneven_case(tmp_path: Path, *, with_d: bool):
    """Records whose mean probabilities per label are known: label a (0.7, 0.2, 0.1, 0), label b
    (0.1, 0.6, 0.3, 0), label c (0.25, 0.05, 0.7, 0). The rows of one label differ (0.04 moves
    between its first two classes, one way then the other), so the mean is of all of them and no
    single row has it. No record is labeled d unless `with_d`."""
    by_label = {"a": (0.7, 0.2, 0.1, 0.0), "b": (0.1, 0.6, 0.3, 0.0), "c": (0.25, 0.05, 0.7, 0.0)}
    if with_d:
        by_label["d"] = (0.04, 0.04, 0.02, 0.9)
    test = []
    for i, label in enumerate(list(by_label) * 6):
        probs = list(by_label[label])
        shift = 0.04 if (i // len(by_label)) % 2 else -0.04
        probs[0], probs[1] = round(probs[0] + shift, 2), round(probs[1] - shift, 2)
        test.append(_row(i, "test", label, dict(zip(CLASSES, probs))))
    return load_case(_source(_write(tmp_path / "uneven.jsonl", _sure_rows("val", 40) + test)))


def test_a_confusable_label_is_drawn_by_the_model_s_mean_probability_on_that_label(tmp_path):
    F = labels.confusable(_uneven_case(tmp_path, with_d=False))
    expected = np.zeros((4, 4))
    expected[0] = np.array([0, 0.2 + 1e-6, 0.1 + 1e-6, 1e-6]) / (0.3 + 3e-6)
    expected[1] = np.array([0.1 + 1e-6, 0, 0.3 + 1e-6, 1e-6]) / (0.4 + 3e-6)
    expected[2] = np.array([0.25 + 1e-6, 0.05 + 1e-6, 0, 1e-6]) / (0.3 + 3e-6)
    assert np.allclose(F, expected, rtol=0, atol=1e-12)
    case = _uneven_case(tmp_path, with_d=False)
    first_of_a = case.score.P[case.score.y == 0][0]
    assert not np.allclose(first_of_a, [0.7, 0.2, 0.1, 0.0])  # the mean is no single row's
    # Not uniform: after label a, b is twice as likely as c.
    assert F[0, 1] > 1.9 * F[0, 2]
    # A class no scored record is labeled with gets no row, and no warning or NaN on the way.
    assert not F[3].any() and np.isfinite(F).all()


def test_a_class_without_a_scored_label_does_not_stop_either_kind(tmp_path, no_rivals):
    # The scored fold names four classes in its probabilities and labels three of them.
    case = _uneven_case(tmp_path, with_d=False)
    assert set(case.score.classes) == set(CLASSES) and set(np.unique(case.score.y)) == {0, 1, 2}
    for kind in labels.FLIPS:
        rows = labels.measure(case, kind, rates=(0.25,), repeats=3, rivals=False)
        assert [r["column"] for r in rows] == list(labels.S1OPS)
        assert all(np.isfinite(r["precision"]) and len(r["hits"]) == 3 for r in rows)


@pytest.mark.parametrize("kind", labels.FLIPS)
def test_a_flip_replaces_exactly_k_labels_by_another_class(tmp_path, kind):
    case = _uneven_case(tmp_path, with_d=True)
    y = case.score.y
    F = labels.confusable(case) if kind == "confusable" else None
    if F is not None:
        assert np.allclose(F.sum(1), 1) and not F.diagonal().any()
    # Several generators: one could give the same labels in another order of draws by chance.
    for seed in range(6):
        chosen, flipped = labels.flip(np.random.default_rng([seed, 12]), y, 12, 4, F)
        assert len(set(chosen.tolist())) == 12
        assert sorted(np.flatnonzero(flipped != y).tolist()) == sorted(chosen.tolist())
        # The order of the draws is what makes a run repeat the first one: the rows are the
        # generator's first draw, the new labels come after it, one draw for all of them (random)
        # or one for each, in the rows' order (confusable).
        rng = np.random.default_rng([seed, 12])
        assert chosen.tolist() == rng.choice(len(y), 12, replace=False).tolist()
        if kind == "random":
            expected = (y[chosen] + rng.integers(1, 4, 12)) % 4
        else:
            expected = np.array([rng.choice(4, p=F[t]) for t in y[chosen]])
        assert flipped[chosen].tolist() == expected.tolist()


def test_a_hit_is_a_replaced_item_not_another_dataset_s_item_of_that_id(tmp_path, no_rivals):
    """Dataset `e` reuses dataset `d`'s ids and is mislabeled from the start, with a larger margin
    than a replaced label gets: its rows fill the top. Replace the label of `d`'s first row only:
    no top row is a hit, though the first of them carries the replaced row's id."""
    test = _sure_rows("test", 40)
    mislabeled = [
        {**r, "dataset": "e", "probabilities": {c: 0.997 if c == CLASSES[(i + 1) % 4] else 0.001 for c in CLASSES},
         "choice": CLASSES[(i + 1) % 4], "confidence": 0.997}
        for i, r in enumerate(test)
    ]
    case = load_case(_source(_write(tmp_path / "r.jsonl", _sure_rows("val", 40) + test + mislabeled)))
    group = case.score
    assert group.items[0] == ("d", "test-000") and group.items[40] == ("e", "test-000")
    y = group.y.copy()
    y[0] = (y[0] + 2) % 4
    relabeled = labels.relabel(case, y)
    assert relabeled[0]["label"] == CLASSES[2] and [r["label"] for r in relabeled[1:]] == [group.classes[j] for j in group.y[1:]]
    top = labels.rank(relabeled, None, balance=False)[:4]
    assert [(f.dataset, f.item_id) for f in top] == [("e", f"test-{i:03d}") for i in range(4)]
    assert labels.s1ops_hits(relabeled, {group.items[0]}, 4, None, False) == 0
    # The replaced row itself is found once the top is long enough to reach it: 40 rows of `e`, then it.
    assert labels.s1ops_hits(relabeled, {group.items[0]}, 41, None, False) == 1
    # The rival's count goes by the same pairs.
    scores = lambda labels_, P, method: np.arange(len(labels_))[::-1].astype(float)  # the last rows score lowest
    assert labels.cleanlab_hits(scores, group.items, {group.items[79]}, 1, y, group.P, "self_confidence") == 1
    assert labels.cleanlab_hits(scores, group.items, {group.items[39]}, 1, y, group.P, "self_confidence") == 0


# --- the threshold part -----------------------------------------------------------------------


def test_the_threshold_part_runs_its_s1ops_columns_on_the_demo_without_a_rival(demo_data, no_rivals):
    case = load_case(load_sources(demo_data)[0])
    rows = thresholds.measure(case, budgets=(0.1, 0.3), sizes=(60, 150), repeats=5, rivals=False)
    assert [(r["budget"], r["n"], r["column"]) for r in rows] == [(b, n, c) for b in (0.1, 0.3) for n in (60, 150) for c in thresholds.S1OPS]
    top, right = thresholds.answers(case)
    for r in rows:
        assert r["case"] == "demo choice" and len(r["thresholds"]) == 5
        each = [thresholds.outcome(top, right, t, r["budget"]) for t in r["thresholds"]]
        assert r["over_budget"] == 100 * float(np.mean([over for over, _ in each]))
        assert r["coverage"] == 100 * float(np.mean([coverage for _, coverage in each]))
        assert r["wrote"] == 100 * float(np.mean([t is not None for t in r["thresholds"]]))
    assert any(r["wrote"] for r in rows)
    # Budgets and sizes draw from generators of their own, so they can run in parallel.
    assert thresholds.measure(case, budgets=(0.3,), sizes=(150,), repeats=5, rivals=False) == rows[-len(thresholds.S1OPS):]


def test_measuring_the_threshold_rival_imports_it(demo_data, no_rivals):
    with pytest.raises(ImportError):
        thresholds.measure(load_case(load_sources(demo_data)[0]), repeats=1)


def test_a_threshold_is_judged_on_the_whole_population_by_counts():
    top = np.array([0.9, 0.9, 0.8, 0.8, 0.7, 0.7, 0.6, 0.6, 0.5, 0.5])
    right = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], bool)
    assert thresholds.outcome(top, right, None, 0.1) == (False, 0.0)
    assert thresholds.outcome(top, right, 0.95, 0.1) == (False, 0.0)  # accepts nothing, so nothing wrong
    assert thresholds.outcome(top, right, 0.6, 0.1) == (False, 0.8)  # an equal confidence is accepted
    assert thresholds.outcome(top, right, 0.5, 0.2) == (False, 1.0)  # 2 of 10 is the budget, not over it
    assert thresholds.outcome(top, right, 0.5, 0.19) == (True, 1.0)
    # 3 of 10 against 0.3: as doubles, 1 - 0.7 is over it.
    assert thresholds.outcome(np.ones(10), np.arange(10) >= 3, 0.5, 0.3) == (False, 1.0)


def test_the_count_column_is_left_out_for_a_release_without_the_method(tmp_path, monkeypatch):
    case = _two_level_case(tmp_path)
    assert "s1ops certify count" in {r["column"] for r in thresholds.measure(case, budgets=(0.1,), sizes=(30,), repeats=1, rivals=False)}
    monkeypatch.setattr(thresholds.s1, "certify_threshold", lambda x, y, budget, *, confidence_level, n_classes: SimpleNamespace(threshold=None))
    assert [r["column"] for r in thresholds.measure(case, budgets=(0.1,), sizes=(30,), repeats=1, rivals=False)] == list(thresholds.S1OPS[:-1])


def test_each_rule_is_given_the_same_samples_and_its_own_settings(tmp_path, monkeypatch):
    case = _two_level_case(tmp_path)
    top, right = case.score.P.max(1), case.score.P.argmax(1) == case.score.y
    seen = []
    monkeypatch.setattr(thresholds.s1, "select_threshold", lambda x, y, budget, **kw: seen.append((x, y, budget, kw)) or 0.9)
    monkeypatch.setattr(thresholds.s1, "certify_threshold", lambda x, y, budget, method=None, **kw: seen.append((x, y, budget, kw | {"method": method})) or SimpleNamespace(threshold=None if method is None else 0.5))
    monkeypatch.setattr(thresholds, "_mapie", lambda: {"rival": lambda x, y, budget, k: seen.append((x, y, budget, k)) or 0.5})
    rows = thresholds.measure(case, budgets=(0.1,), sizes=(30,), repeats=2)
    assert [(r["column"], r["thresholds"]) for r in rows] == [
        ("s1ops", [0.9] * 2), ("s1ops cp-upper", [0.9] * 2), ("s1ops certify", [None] * 2), ("s1ops certify count", [0.5] * 2), ("rival", [0.5] * 2)
    ]
    assert [settings for *_, settings in seen] == [{}, {"use_cp_upper": True}, {"confidence_level": 0.95, "n_classes": 4, "method": None}, {"confidence_level": 0.95, "n_classes": 4, "method": "count"}, 4] * 2
    rng = np.random.default_rng([30, 10])
    draws = [rng.integers(0, 100, 30) for _ in range(2)]
    for i, (x, y, budget, _) in enumerate(seen):
        drawn = draws[i // 5]
        assert x.tolist() == top[drawn].tolist() and y.tolist() == right[drawn].tolist() and budget == 0.1
    # Every fifth answer is wrong at both levels, so 0.9 accepts half and is over a budget of 0.1.
    assert [(r["over_budget"], r["wrote"], r["coverage"]) for r in rows] == [(100, 100, 50), (100, 100, 50), (0, 0, 0), (100, 100, 100), (100, 100, 100)]


def test_mapie_controls_the_precision_of_the_answers_at_or_over_a_threshold(monkeypatch):
    made, best = [], [0.42]

    class Controller:
        def __init__(self, predict, risk, target_level, **options):
            made.append((predict("X"), risk, target_level, options))

        def calibrate(self, X, y):
            made.append((X.tolist(), y.tolist()))
            return SimpleNamespace(best_predict_param=best[0])

    _module(monkeypatch, "mapie")
    _module(monkeypatch, "mapie.risk_control", BinaryClassificationController=Controller)
    rules = thresholds._mapie()
    assert tuple(rules) == thresholds.MAPIE
    x, y = np.array([0.25, 0.75]), np.array([False, True])
    for column, method, first, last in (("mapie", "bonferroni_holm", 0.0, 0.99), ("mapie fixed", "fixed_sequence", 0.99, 0.0)):
        made.clear()
        best[0] = np.float64(0.42)
        picked = rules[column](x, y, 0.1, 7)
        assert picked == 0.42 and type(picked) is float
        (predicted, risk, target, options), calibrated = made
        grid = options.pop("list_predict_params")
        assert (predicted, risk, target) == ("X", "precision", 0.9)
        assert options == {"confidence_level": 0.95, "fwer_method": method}
        assert np.allclose(grid, np.linspace(first, last, 100), rtol=0, atol=1e-12)
        assert calibrated == ([[0.75, 0.25], [0.25, 0.75]], [0, 1])  # the top probability is the "correct" column
        best[0] = 0.0  # a threshold that accepts everything, not a missing one
        assert rules[column](x, y, 0.1, 7) == 0.0
        best[0] = None
        assert rules[column](x, y, 0.1, 7) is None


@pytest.mark.parametrize("primitive", ["noul", "choice"])
def test_a_tied_answer_is_the_one_s1ops_gives(primitive):
    P, y = np.array([[0.5, 0.5], [0.5, 0.5], [0.9, 0.1], [0.2, 0.8]]), np.array([1, 0, 0, 1])
    top, right = thresholds.answers(SimpleNamespace(score=SimpleNamespace(P=P, y=y, primitive=primitive)))
    assert top.tolist() == [0.5, 0.5, 0.9, 0.8]
    assert right.tolist() == ([True, False, True, True] if primitive == "noul" else [False, True, True, True])


def test_a_threshold_run_that_cannot_be_measured_is_refused(tmp_path, monkeypatch):
    case = _two_level_case(tmp_path)
    for budget in (0.051, 0.005, 0.0, 1.0, float("nan")):  # 0.051 would draw the samples of 0.05
        with pytest.raises(BenchInputError, match="a whole percent"):
            thresholds.measure(case, budgets=(0.1, budget), repeats=1, rivals=False)
    assert all(round(k / 100 * 100) / 100 == k / 100 for k in range(1, 100))
    monkeypatch.setattr(thresholds, "s1", SimpleNamespace(__version__="0.24.0", __file__="/old/s1ops/__init__.py"))
    with pytest.raises(BenchInputError, match="has no certify_threshold"):
        thresholds.measure(case, repeats=1, rivals=False)


# --- the drift part ---------------------------------------------------------------------------


def _two_level_case(tmp_path: Path, *, wrong_every: int = 5):
    """100 scored records: the first half answered with 0.55, the second with 0.95, every fifth
    answer wrong."""
    test = []
    for i in range(100):
        top = 0.55 if i < 50 else 0.95
        answer, label = "a", "b" if i % wrong_every == 0 else "a"
        test.append(_row(i, "test", label, {c: top if c == answer else round((1 - top) / 3, 6) for c in CLASSES}))
    return load_case(_source(_write(tmp_path / "two-level.jsonl", _sure_rows("val", 40) + test)))


def test_the_drift_part_runs_its_s1ops_column_on_the_demo_without_a_rival(demo_data, no_rivals):
    case = load_case(load_sources(demo_data)[0])
    rows = drift.measure(case, sizes=(50, 300), repeats=4, rival=None)
    assert [(r["n"], r["shift"], r["column"]) for r in rows] == [(n, s, "s1ops") for n in (50, 300) for s in drift.SHIFTS]
    for r in rows:
        assert r["case"] == "demo choice" and len(r["alerts"]) == 4 and set(r["alerts"]) <= {0, 1}
        assert r["rate"] == 100 * float(np.mean(r["alerts"]))
    # Another size's draws do not depend on the sizes before it, so sizes can run in parallel.
    assert drift.measure(case, sizes=(300,), repeats=4, rival=None) == rows[3:]


@pytest.mark.parametrize("rival", drift.RIVALS)
def test_measuring_a_drift_rival_imports_it(demo_data, no_rivals, rival):
    with pytest.raises(ImportError):
        drift.measure(load_case(load_sources(demo_data)[0]), repeats=1, rival=rival)


def test_each_shift_makes_its_own_records_likelier(tmp_path):
    case = _two_level_case(tmp_path)
    chances = drift.weights(case)
    assert tuple(chances) == drift.SHIFTS and all(abs(w.sum() - 1) < 1e-12 for w in chances.values())
    assert set(chances["none"]) == {0.01}
    low = chances["low-conf"]
    assert np.allclose(low[:50], 3 / 200) and np.allclose(low[50:], 1 / 200)
    wrong = np.arange(100) % 5 == 0
    assert np.allclose(chances["errors"][wrong], 2 / 120) and np.allclose(chances["errors"][~wrong], 1 / 120)


def test_a_case_without_a_shift_to_make_is_refused(tmp_path):
    never_wrong = _two_level_case(tmp_path, wrong_every=1000)  # only the first answer is wrong
    drift.weights(never_wrong)
    sure = load_case(_source(_write(tmp_path / "sure.jsonl", _sure_rows("val", 40) + _sure_rows("test", 80))))
    with pytest.raises(BenchInputError, match="case: the low-conf shift .* is no shift"):
        drift.measure(sure, repeats=1, rival=None)  # one top probability everywhere
    rows = [_row(i, "test", "a", {"a": 0.5 + i / 100, "b": 0.5 - i / 100}) for i in range(1, 40)]
    val = [{**r, "split": "val", "item_id": f"v{i}"} for i, r in enumerate(rows)]
    right = load_case(_source(_write(tmp_path / "right.jsonl", val + rows)))
    with pytest.raises(BenchInputError, match="the errors shift .* is no shift"):
        drift.measure(right, repeats=1, rival=None)


def test_a_repeat_draws_the_reference_evenly_and_then_the_current_side():
    chances = np.array([0.0, 0.25, 0.75])
    for seed in range(5):
        reference, current = drift.draw(np.random.default_rng([seed, 1]), 200, chances)
        rng = np.random.default_rng([seed, 1])
        assert reference.tolist() == rng.integers(0, 3, 200).tolist()
        assert current.tolist() == rng.choice(3, 200, p=chances).tolist()
        assert 0 in reference and 0 not in current


def test_every_tool_judges_the_same_draws_reference_first(tmp_path, no_rivals, monkeypatch):
    """The rivals stood in for by functions that keep what they are given; s1ops by its records."""
    case = _two_level_case(tmp_path)
    top = case.score.P.max(1)
    given, audited = [], []
    monkeypatch.setattr(drift, "rival_alerts", lambda rival: {
        "one": lambda x, y: given.append((x, y)) or True,
        "two": lambda x, y: False,
    })
    monkeypatch.setattr(drift, "s1ops_alert", lambda x, y: audited.append((x, y)) or len(audited) % 2 == 0)
    rows = drift.measure(case, sizes=(30,), repeats=2, rival="evidently")
    assert [(r["shift"], r["column"], r["alerts"], r["rate"]) for r in rows] == [
        (shift, column, alerts, rate) for shift in drift.SHIFTS
        for column, alerts, rate in (("s1ops", [0, 1], 50.0), ("one", [1, 1], 100.0), ("two", [0, 0], 0.0))
    ]
    draws = []
    for number, shift in enumerate(drift.SHIFTS):
        rng = np.random.default_rng([30, number])
        draws += [drift.draw(rng, 30, drift.weights(case)[shift]) for _ in range(2)]
    assert len(given) == len(audited) == len(draws) == 6
    for (reference, current), (x, y), (ref_records, cur_records) in zip(draws, given, audited):
        assert x.tolist() == top[reference].tolist() and y.tolist() == top[current].tolist()
        assert [r.item_id for r in ref_records] == [case.rows[i]["item_id"] for i in reference]
        assert [r.item_id for r in cur_records] == [case.rows[i]["item_id"] for i in current]


class _Frame(dict):
    """A stand-in for `pandas.DataFrame`, which the suite does not install."""


def _module(monkeypatch, name: str, **members) -> None:
    module = ModuleType(name)
    vars(module).update(members)
    monkeypatch.setitem(sys.modules, name, module)


def test_evidently_is_asked_for_its_own_test_of_the_current_side(monkeypatch):
    asked, status = [], ["FAIL"]

    class Report:
        def __init__(self, metrics, include_tests=False):
            assert metrics == ["drift of score"] and include_tests

        def run(self, current, reference):  # Evidently's order
            asked.append((current["score"], reference["score"]))
            return SimpleNamespace(dict=lambda: {"tests": [{"status": SimpleNamespace(value=status[0])}]})

    _module(monkeypatch, "pandas", DataFrame=_Frame)
    _module(monkeypatch, "evidently", Report=Report)
    _module(monkeypatch, "evidently.metrics", ValueDrift=lambda column: f"drift of {column}")
    (column, alert), = drift.rival_alerts("evidently").items()
    assert column == "evidently" and alert("reference", "current") is True and asked == [("current", "reference")]
    status[0] = "SUCCESS"
    assert alert("reference", "current") is False
    status[0] = "ERROR"
    with pytest.raises(BenchInputError, match="no verdict: ERROR"):
        alert("reference", "current")


def test_nannyml_is_fitted_on_the_reference_and_only_its_analysis_chunks_count(monkeypatch):
    made, chunks = [], {"reference": [True], "analysis": [False, False]}

    class CalculatorException(Exception):
        pass

    class Calculator:
        def __init__(self, **options):
            made.append(options)

        def fit(self, frame):
            if frame["score"] == "too narrow":
                raise CalculatorException("too many bins")
            made.append(("fit", frame["score"]))
            return self

        def calculate(self, frame):
            made.append(("calculate", frame["score"]))
            return self

        def filter(self, period):
            return SimpleNamespace(to_df=lambda: {("score", "jensen_shannon", "alert"): chunks[period]})

    _module(monkeypatch, "pandas", DataFrame=_Frame, isna=lambda value: value != value)
    _module(monkeypatch, "nannyml.exceptions", CalculatorException=CalculatorException)
    _module(monkeypatch, "nannyml", UnivariateDriftCalculator=Calculator, thresholds=SimpleNamespace(ConstantThreshold=lambda upper: f"over {upper}"))
    alerts = drift.rival_alerts("nannyml")
    assert list(alerts) == ["nannyml", "nannyml JS>0.1"]
    column = {"column_names": ["score"], "continuous_methods": ["jensen_shannon"]}
    for name, options in (("nannyml", {}), ("nannyml JS>0.1", {"chunk_number": 1, "thresholds": {"jensen_shannon": "over 0.1"}})):
        made.clear()
        chunks["analysis"] = [False, False]
        assert alerts[name]("reference", "current") is False
        assert made == [{**column, **options}, ("fit", "reference"), ("calculate", "current")]
        chunks["analysis"] = [False, True]
        assert alerts[name]("reference", "current") is True
        for no_verdict in ([], [False, float("nan")], [True, float("nan")]):
            chunks["analysis"] = no_verdict
            with pytest.raises(BenchInputError, match="no verdict for a chunk"):
                alerts[name]("reference", "current")
        with pytest.raises(BenchInputError, match="no verdict: too many bins"):
            alerts[name]("too narrow", "current")


def test_a_size_nannyml_cannot_cut_into_ten_chunks_is_refused(tmp_path, no_rivals):
    case = _two_level_case(tmp_path)
    with pytest.raises(BenchInputError, match="nannyml needs at least 10 records per side, got a size of 9"):
        drift.measure(case, sizes=(100, 9), repeats=1, rival="nannyml")
    assert len(drift.measure(case, sizes=(9,), repeats=1, rival=None)) == 3


@pytest.mark.parametrize("status, alert", [("OK", False), ("WARN", True), ("CRITICAL", True)])
def test_a_warning_is_an_alert_as_a_critical_status_is(monkeypatch, status, alert):
    monkeypatch.setattr(drift, "audit_drift", lambda reference, current: {"questions": [{"status": status}]})
    assert drift.s1ops_alert([], []) is alert


def test_an_s1ops_alert_is_the_public_report_s_status(tmp_path):
    case = _two_level_case(tmp_path)
    records = [drift.parse_record(row) for row in case.rows]
    assert drift.s1ops_alert(records, records) is False
    assert drift.s1ops_alert(records, records[:50] * 2) is True  # every current record from the unsure half


@pytest.mark.parametrize("primitive", ["noul", "choice", "score"])
def test_the_rivals_are_given_the_number_s1ops_compares(tmp_path, primitive):
    from s1ops.monitor.drift import score_histograms

    ws = generate_workspace(tmp_path / "ws")
    names = ("records_train", "records") if primitive == "noul" else ("records_categorical_train", "records_categorical")
    rows = [json.loads(line) for name in names for line in Path(ws[name]).read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["primitive"] == primitive]
    key = next((r["question_id"], r["model_served"]) for r in rows if r["model_served"] is not None)
    rows = [r for r in rows if (r["question_id"], r["model_served"]) == key]
    splits = list(dict.fromkeys(r["split"] for r in rows))
    assert len(splits) == 2
    case = load_case(_source(_write(tmp_path / "one.jsonl", rows), fit_split=splits[0], score_split=splits[1]))
    records = [drift.parse_record(row) for row in case.rows]
    (question,) = score_histograms(records, records, bins=1000)["questions"]
    assert question["ref"]["counts"] == np.histogram(drift.scores_of(case), bins=np.linspace(0, 1, 1001))[0].tolist()


# --- the loader -------------------------------------------------------------------------------


def test_an_s1ops_too_old_for_the_harness_is_refused(tmp_path, monkeypatch):
    path = _write(tmp_path / "r.jsonl", _sure_rows("val", 40) + _sure_rows("test", 80))
    real = bench_common._one_group

    def without_lines(*args):
        group = real(*args)
        return SimpleNamespace(**{k: getattr(group, k) for k in ("key", "classes", "items", "y", "P")})

    monkeypatch.setattr(bench_common, "_one_group", without_lines)
    with pytest.raises(BenchInputError, match="needs 0.25.0 or later"):
        load_case(_source(path))


def test_the_scored_rows_keep_their_own_class_order(tmp_path):
    """The two splits may list one question's classes in different orders; the scored fold's
    columns and labels stay as its own rows give them."""
    val = _sure_rows("val", 40, ("d", "c", "b", "a"))
    case = load_case(_source(_write(tmp_path / "r.jsonl", val + _sure_rows("test", 80))))
    assert case.fit.classes == ("d", "c", "b", "a") and case.score.classes == CLASSES
    assert [row["label"] for row in case.rows] == [case.score.classes[y] for y in case.score.y]


def test_the_scored_rows_are_the_selected_lines_not_a_later_row_of_that_item(tmp_path):
    """A row the selection leaves out can carry a selected item's dataset and id: one of another split,
    one without a label, or one without an answer. The rows a part relabels are still the ones the
    group's probabilities came from."""
    good = _sure_rows("val", 40) + _sure_rows("test", 80)
    first = good[40]
    unsure = {"probabilities": {c: 0.25 for c in CLASSES}, "confidence": 0.25}
    other_split = {**first, **unsure, "split": "other"}
    unlabeled = {**good[42], **unsure, "label": None}
    unanswered = {k: v for k, v in good[41].items() if k not in ("probabilities", "choice", "confidence")}
    unanswered.update(model_served=None, error_code="timeout")
    case = load_case(_source(_write(tmp_path / "r.jsonl", good + [other_split, unlabeled, unanswered])))
    assert case.score.n == 80 and len(case.rows) == 80
    assert list(case.rows) == good[40:]
    for row, probs in zip(case.rows, case.score.P):
        assert [row["probabilities"][c] for c in case.score.classes] == probs.tolist()


def test_a_file_served_under_another_name_measures_as_one_requested_by_that_name(tmp_path, no_rivals):
    """A server may report one name whatever was asked for. Every part gives what it gives on the
    same rows requested by the served name; the drift report's own warning is no alert here."""
    rows = _sure_rows("val", 40) + _sure_rows("test", 80)
    for i in range(40, 60):  # wrong and less sure answers, so that part D has a shift to make
        wrong = next(c for c in CLASSES if c != rows[i]["label"])
        probs = {c: 0.7 if c == wrong else 0.1 for c in CLASSES}
        rows[i].update(probabilities=probs, choice=wrong, confidence=0.7)
    renamed = [{**r, "model_requested": "m-asked"} for r in rows]
    some = [{**r, "model_requested": "m-asked"} if i % 2 else r for i, r in enumerate(rows)]
    plain, *others = (load_case(_source(_write(tmp_path / f"{i}.jsonl", r))) for i, r in enumerate((rows, renamed, some)))

    def measured(case):
        return (
            thresholds.measure(case, budgets=(0.3,), sizes=(60,), repeats=3, rivals=False),
            labels.measure(case, repeats=3, rivals=False),
            drift.measure(case, sizes=(60,), repeats=10, rival=None),
        )

    expected = measured(plain)
    alerts = {r["shift"]: r["alerts"] for r in expected[2]}
    # Else a warning in every repeat, or a report that never warns, would not show.
    assert 0 in alerts[drift.SHIFTS[0]] and 1 in alerts["low-conf"]
    for case in others:
        assert (case.fit.n, case.score.n) == (40, 80)
        assert measured(case) == expected


def test_a_records_file_that_would_score_the_wrong_rows_is_refused(tmp_path):
    good = _sure_rows("val", 40) + _sure_rows("test", 80)

    # Some rows answered by another model than the one requested: two models, never one of them alone.
    fallback = good[:-8] + [{**r, "model_served": "m-2"} for r in good[-8:]]
    with pytest.raises(BenchInputError, match="holds 2 groups"):
        load_case(_source(_write(tmp_path / "fallback.jsonl", fallback)))

    # One item answered twice by one model under two requested names: which answer to score is not known.
    twice = {**good[40], "model_requested": "m-0"}
    with pytest.raises(BenchInputError, match="test-000"):
        load_case(_source(_write(tmp_path / "twice.jsonl", good + [twice])))

    second_model = [{**r, "item_id": "x" + r["item_id"], "model_requested": "m-2", "model_served": "m-2"} for r in _sure_rows("test", 8)]
    with pytest.raises(BenchInputError, match="holds 2 groups"):
        load_case(_source(_write(tmp_path / "two.jsonl", good + second_model)))

    with pytest.raises(BenchInputError, match="holds 0 groups"):
        load_case(_source(_write(tmp_path / "none.jsonl", _sure_rows("test", 80))))

    other_question = [{**r, "question_id": "q-0000000000000002"} for r in _sure_rows("val", 40)]
    with pytest.raises(BenchInputError, match="different groups"):
        load_case(_source(_write(tmp_path / "question.jsonl", other_question + _sure_rows("test", 80))))

    other_classes = _sure_rows("val", 40, ("a", "b", "c", "e"))
    with pytest.raises(BenchInputError, match="different groups"):
        load_case(_source(_write(tmp_path / "classes.jsonl", other_classes + _sure_rows("test", 80))))

    shared = [{**r, "item_id": "test-000"} for r in _sure_rows("val", 1)]
    with pytest.raises(BenchInputError, match="in both splits"):
        load_case(_source(_write(tmp_path / "shared.jsonl", _sure_rows("val", 40) + shared + _sure_rows("test", 80))))

    with pytest.raises(BenchInputError, match="in both splits"):
        load_case(_source(_write(tmp_path / "same.jsonl", good), fit_split="test", score_split="test"))


def test_a_file_the_reader_refuses_is_one_message_naming_it_once(tmp_path):
    bad = _write(tmp_path / "bad.jsonl", _sure_rows("val", 40) + _sure_rows("test", 80))
    bad.write_text(bad.read_text() + '{"schema": "s1-record/1"}\n')
    with pytest.raises(BenchInputError) as refused:
        load_case(_source(bad))
    message = str(refused.value)
    assert message.startswith(f"{bad}: line 121: ") and message.count(str(bad)) == 1
    # A worker hands the refusal to the command through pickle.
    import pickle

    assert str(pickle.loads(pickle.dumps(refused.value))) == message
    with pytest.raises(BenchInputError, match="missing.jsonl"):
        load_case(_source(tmp_path / "missing.jsonl"))


def test_a_data_file_is_read_strictly(tmp_path, monkeypatch):
    monkeypatch.delenv("S1_BENCH_DATA", raising=False)
    with pytest.raises(BenchInputError, match="no data"):
        data_file(None)
    monkeypatch.setenv("S1_BENCH_DATA", "from-env.json")
    assert data_file(None) == Path("from-env.json") and data_file("given.json") == Path("given.json")
    with pytest.raises(BenchInputError, match="no data"):
        data_file("")  # an unset shell variable, not a request for the other source

    data = tmp_path / "data.json"
    for doc, problem in (
        ("not json", "data.json"),
        ('{"sources": []}', "expected"),
        ('{"sources": [{"name": "a"}]}', "source 1 needs a name and a path"),
        ('{"sources": [{"name": "a", "path": "x", "split": "val"}]}', "unknown keys"),
        ('{"sources": [{"name": "a", "path": "x"}, {"name": "a", "path": "y"}]}', "share a name"),
    ):
        data.write_text(doc)
        with pytest.raises(BenchInputError, match=problem):
            load_sources(data)
    data.write_text(json.dumps({"sources": [{"name": "a", "path": "sub/x.jsonl"}, {"name": "b", "path": str(tmp_path / "abs.jsonl")}]}))
    assert load_sources(data) == [Source("a", tmp_path / "sub/x.jsonl", "val", "test"), Source("b", tmp_path / "abs.jsonl", "val", "test")]


@pytest.mark.parametrize("name, shown", [
    ("bad\ud800", r"'bad\ud800'"),  # printing it raised, after the run was measured and written
    ("a\nmean 1 2", r"'a\nmean 1 2'"),  # its second line read as a row of the table
    ("a\u2028b", r"'a\u2028b'"),
    ("a\x1b[2Kb", r"'a\x1b[2Kb'"),
])
def test_a_source_name_that_would_break_a_table_is_refused_before_anything_is_read(tmp_path, command_env, capsys, name, shown):
    data, out = tmp_path / "data.json", tmp_path / "out.json"
    data.write_text(json.dumps({"sources": [{"name": "fine", "path": "never-read.jsonl"}, {"name": name, "path": "never-read.jsonl"}]}))
    assert bench_run.main(["drift", "--data", str(data), "--source", "checkout", "--no-rivals", "--out", str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.err == f"bench: {data}: source 2 has a name with a line break or another control character, or a lone surrogate: {shown}\n" and not captured.out
    assert not out.exists()


@pytest.mark.parametrize("name", ["클루 ynat – é", "model\u00a07B", "\U0001f469\u200d\U0001f4bb", "\U0001fae9"])
def test_a_source_name_may_be_any_other_text(tmp_path, name):
    """The last is an emoji Python 3.11 to 3.13 do not know."""
    data = tmp_path / "data.json"
    data.write_text(json.dumps({"sources": [{"name": name, "path": "x.jsonl"}]}))
    assert load_sources(data)[0].name == name


# --- the command ------------------------------------------------------------------------------


def test_the_run_names_the_s1ops_it_must_have_imported():
    assert bench_run.imported_s1ops()["s1ops_file"] == CHECKOUT
    elsewhere = "/somewhere/site-packages/s1ops/__init__.py"
    assert bench_run.source_problem("checkout", CHECKOUT) is None
    problem = bench_run.source_problem("checkout", elsewhere)
    assert problem and CHECKOUT in problem and elsewhere in problem
    # `other` is any copy but this checkout's package, a copy inside the checkout's folder included
    # (an environment made there).
    assert bench_run.source_problem("other", elsewhere) is None
    assert bench_run.source_problem("other", str(ROOT / ".venv-bench/lib/python3.12/site-packages/s1ops/__init__.py")) is None
    problem = bench_run.source_problem("other", CHECKOUT)
    assert problem and "--source other" in problem and CHECKOUT in problem


def test_a_worker_that_measured_another_s1ops_or_could_report_usage_is_refused():
    good = {"s1ops_file": CHECKOUT, "s1ops_version": "1.2.3", "no_usage_reports": True, "rows": [{"n": 1}]}
    rows, workers = bench_run.worker_rows([good, {**good, "rows": [{"n": 2}]}], "checkout", CHECKOUT)
    assert rows == [{"n": 1}, {"n": 2}] and workers == [{"s1ops_file": CHECKOUT, "s1ops_version": "1.2.3"}]
    elsewhere = "/somewhere/site-packages/s1ops/__init__.py"
    with pytest.raises(BenchInputError, match="a worker: --source checkout"):
        bench_run.worker_rows([good, {**good, "s1ops_file": elsewhere}], "checkout", CHECKOUT)
    with pytest.raises(BenchInputError, match="usage reporting"):
        bench_run.worker_rows([good, {**good, "no_usage_reports": False}], "checkout", CHECKOUT)
    # `other` takes any copy but the checkout's, and still one copy for the command and its workers.
    other = {**good, "s1ops_file": elsewhere}
    assert bench_run.worker_rows([other], "other", elsewhere)[1] == [{"s1ops_file": elsewhere, "s1ops_version": "1.2.3"}]
    with pytest.raises(BenchInputError, match="a worker imported s1ops from /another/s1ops/__init__.py, the command from /somewhere"):
        bench_run.worker_rows([other, {**good, "s1ops_file": "/another/s1ops/__init__.py"}], "other", elsewhere)


def test_a_worker_reads_nothing_before_its_own_checks(tmp_path, monkeypatch):
    """The job refuses, without reading a record, when its process imported another s1ops than the
    run names or could report usage; its refusal is one the command can be handed."""
    job = (_source(tmp_path / "never-read.jsonl"), "random", 1, False)
    for name, value in bench_run.NO_USAGE_REPORTS.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(BenchInputError, match="a worker: --source other") as refused:
        bench_run._labels_job((*job, "other"))
    assert "never-read" not in str(refused.value)
    with pytest.raises(BenchInputError, match="never-read.jsonl"):
        bench_run._labels_job((*job, "checkout"))  # past the checks, the file is what fails
    monkeypatch.delenv("DO_NOT_TRACK")
    with pytest.raises(BenchInputError, match="usage reporting") as refused:
        bench_run._labels_job((*job, "checkout"))
    assert "never-read" not in str(refused.value)


def test_the_command_measures_the_checkout_and_writes_what_it_measured(demo_data, tmp_path, command_env, capsys):
    out = tmp_path / "labels.json"
    args = ["labels", "--data", str(demo_data), "--source", "checkout", "--no-rivals", "--repeats", "2", "--out", str(out)]
    assert bench_run.main(args) == 0
    assert all(os.environ[k] == v for k, v in bench_run.NO_USAGE_REPORTS.items())
    printed = capsys.readouterr().out
    assert out.stat().st_mode & 0o777 == 0o600  # it names the records' paths
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["part"] == "labels"
    about = doc["measured"]
    assert (about["source"], about["s1ops_file"]) == ("checkout", CHECKOUT)
    assert about["workers"] == [{"s1ops_file": CHECKOUT, "s1ops_version": about["s1ops_version"]}]
    assert {"harness_commit", "harness_dirty"} <= set(about) and "commit" not in about
    assert "harness commit" in printed
    assert set(about["versions"]) == set(bench_run.VERSIONS_OF) and about["versions"]["numpy"]
    rows = doc["rows"]
    assert len(rows) == len(labels.FLIPS) * len(labels.RATES) * len(labels.S1OPS)
    case = load_case(load_sources(demo_data)[0])
    assert rows == [r for kind in labels.FLIPS for r in labels.measure(case, kind, repeats=2, rivals=False)]
    for kind in labels.FLIPS:
        assert f"{kind} flips: precision % among the top k = labels flipped, mean of 2" in printed
    first = rows[0]
    assert f"demo choice {first['rate']:5} {first['precision']:13.1f}" in printed

    assert bench_run.main([*args[:4], "other", *args[5:8], "--out", str(tmp_path / "other.json")]) == 1
    assert "--source other, but this checkout's s1ops was imported" in capsys.readouterr().err
    assert not (tmp_path / "other.json").exists()


def test_the_command_writes_its_result_as_a_new_file_or_not_at_all(demo_data, tmp_path, command_env, capsys, monkeypatch):
    """Whatever exists at `--out` stays as it is, under any name it is reached by: an input, a link
    to one, an earlier result, a link to nothing. It is said before anything is measured."""
    records = tmp_path / "choice.jsonl"
    earlier = tmp_path / "earlier.json"
    earlier.write_text("an earlier result")
    link = tmp_path / "link.json"
    link.symlink_to(records)
    dangling = tmp_path / "dangling.json"
    dangling.symlink_to(tmp_path / "not-there.jsonl")
    kept = {p: p.read_bytes() for p in (demo_data, records, earlier)}
    base = ["labels", "--data", str(demo_data), "--source", "checkout", "--no-rivals", "--repeats", "1", "--out"]
    for out in (demo_data, records, earlier, link, dangling):
        assert bench_run.main([*base, str(out)]) == 1
        captured = capsys.readouterr()
        assert "already exists" in captured.err and "nothing was measured" in captured.err and not captured.out
    assert {p: p.read_bytes() for p in kept} == kept and not (tmp_path / "not-there.jsonl").exists()

    # A path that appears while the run measures is refused by the write itself: here a link to an
    # input, made after the check at the start.
    late = tmp_path / "late.json"
    measure = bench_run.run_labels

    def measure_then_link(*args, **kwargs):
        result = measure(*args, **kwargs)
        late.symlink_to(records)
        return result

    monkeypatch.setattr(bench_run, "run_labels", measure_then_link)
    assert bench_run.main([*base, str(late)]) == 1
    captured = capsys.readouterr()
    assert "already exists" in captured.err and not captured.out
    assert {p: p.read_bytes() for p in kept} == kept


def test_a_result_that_cannot_be_written_leaves_no_file_behind(tmp_path):
    out = tmp_path / "out.json"
    with pytest.raises(UnicodeEncodeError):
        bench_run.write_new(str(out), "half a result " + chr(0xD800))
    assert not out.exists()  # or the next run would be refused for it
    bench_run.write_new(str(out), "a result")
    assert out.read_text() == "a result"
    with pytest.raises(BenchInputError, match="already exists"):
        bench_run.write_new(str(out), "another")
    assert out.read_text() == "a result"


def test_the_command_refuses_a_kind_named_twice_and_an_empty_path(demo_data, command_env, capsys):
    base = ["labels", "--data", str(demo_data), "--source", "checkout", "--no-rivals", "--repeats", "1"]
    for extra, said in (
        (["--flips", "random", "random"], "--flips names a kind twice"),
        (["--out", ""], "--out needs a path"),
    ):
        assert bench_run.main([*base, *extra]) == 1
        captured = capsys.readouterr()
        assert said in captured.err and not captured.out
    assert bench_run.main(["labels", "--data", "", "--source", "checkout", "--no-rivals"]) == 1
    assert "no data" in capsys.readouterr().err


def test_a_worker_s_refusal_is_the_command_s_one_line(tmp_path, command_env, capsys):
    """A records file the reader refuses, read in a spawned worker: the command prints the file and
    the line and exits 1, with no traceback and no broken pool."""
    bad = _write(tmp_path / "choice.jsonl", _sure_rows("val", 40) + _sure_rows("test", 80))
    bad.write_text(bad.read_text() + '{"schema": "s1-record/1"}\n')
    data = _data_file(tmp_path, bad)
    assert bench_run.main(["labels", "--data", str(data), "--source", "checkout", "--no-rivals", "--repeats", "1"]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith(f"bench: {bad}: line 121: ") and captured.err.count("\n") == 1 and not captured.out

    small = _data_file(tmp_path, _write(tmp_path / "choice.jsonl", _sure_rows("val", 40) + _sure_rows("test", 8)))
    assert bench_run.main(["labels", "--data", str(small), "--source", "checkout", "--no-rivals", "--repeats", "1"]) == 1
    assert "replaces no label of 8 scored records" in capsys.readouterr().err

    unwritable = tmp_path / "no-such-folder" / "out.json"
    good = _data_file(tmp_path, _write(tmp_path / "choice.jsonl", _sure_rows("val", 40) + _sure_rows("test", 80)))
    assert bench_run.main(["labels", "--data", str(good), "--source", "checkout", "--no-rivals", "--repeats", "1", "--out", str(unwritable)]) == 1
    assert "no-such-folder" in capsys.readouterr().err


def test_the_threshold_command_measures_the_checkout(demo_data, tmp_path, command_env, capsys):
    out = tmp_path / "thresholds.json"
    args = ["thresholds", "--data", str(demo_data), "--source", "checkout", "--no-rivals", "--repeats", "2"]
    assert bench_run.main([*args, "--budgets", "0.1", "0.3", "--sizes", "60", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["part"] == "thresholds" and doc["measured"]["workers"] == [{"s1ops_file": CHECKOUT, "s1ops_version": doc["measured"]["s1ops_version"]}]
    assert doc["rows"] == thresholds.measure(load_case(load_sources(demo_data)[0]), budgets=(0.1, 0.3), sizes=(60,), repeats=2, rivals=False)
    for title in ("truly over the budget", "a threshold was written", "mean coverage"):
        assert f"{title}, % of 2 repeats" in printed
    assert "worst over %" in printed
    for extra, said in ((["--budgets", "0.1", "0.1"], "--budgets names a budget twice"), (["--budgets", "1"], "a whole percent"), (["--budgets", "nan"], "a whole percent"), (["--sizes", "0"], "--sizes needs")):
        assert bench_run.main([*args, *extra]) == 1
        captured = capsys.readouterr()
        assert said in captured.err and not captured.out


def test_a_threshold_worker_reads_nothing_before_its_own_checks(tmp_path, command_env):
    job = (_source(tmp_path / "never-read.jsonl"), 0.1, 100, 1, False)
    with pytest.raises(BenchInputError, match="a worker: --source other") as refused:
        bench_run._thresholds_job((*job, "other"))
    assert "never-read" not in str(refused.value)
    with pytest.raises(BenchInputError, match="usage reporting"):
        bench_run._thresholds_job((*job, "checkout"))


def _threshold_row(case: str, column: str, over: float, wrote: float, coverage: float, n: int = 200) -> dict:
    return {"case": case, "budget": 0.05, "n": n, "column": column, "thresholds": [None] * 1000, "over_budget": over, "wrote": wrote, "coverage": coverage}


def test_the_threshold_tables_hold_each_setting_and_then_each_rule():
    rows = [
        _threshold_row("a", "s1ops", 68.2, 90.0, 40.0), _threshold_row("a", "s1ops certify", 5.0, 20.0, 10.0), _threshold_row("a", "mapie", 5.1, 20.0, 10.0),
        _threshold_row("long name", "s1ops", 1.0, 100.0, 50.0, 1600), _threshold_row("long name", "s1ops certify", 100 * 0.05, 30.0, 15.5, 1600),
        _threshold_row("long name", "mapie", 0.0, 0.0, 0.0, 1600),
    ]
    lines = bench_run.thresholds_table(rows, "coverage").splitlines()
    assert lines[0] == "mean coverage, % of 1000 repeats"
    assert [line.split() for line in lines[1:]] == [
        ["budget", "n", "s1ops", "s1ops", "certify", "mapie"],
        ["a", "0.05", "200", "40.0", "10.0", "10.0"],
        ["long", "name", "0.05", "1600", "50.0", "15.5", "0.0"],
    ]
    assert len({len(line) for line in lines[1:]}) == 1
    # Five percent of the repeats is the promise kept; one repeat more is not.
    assert [line.split() for line in bench_run.thresholds_summary(rows).splitlines()] == [
        ["worst", "over", "%", "over", "5%", "in", "wrote", "%", "coverage", "%", "promise"],
        ["s1ops", "68.2", "1", "of", "2", "95.0", "45.00", "none"],
        ["s1ops", "certify", "5.0", "0", "of", "2", "25.0", "12.75", "kept"],
        ["mapie", "5.1", "1", "of", "2", "10.0", "5.00", "broken"],
    ]


def test_the_drift_command_measures_the_checkout_at_each_size(demo_data, tmp_path, command_env, capsys):
    out = tmp_path / "drift.json"
    args = ["drift", "--data", str(demo_data), "--source", "checkout", "--no-rivals", "--repeats", "2", "--sizes", "40", "60"]
    assert bench_run.main([*args, "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["part"] == "drift" and doc["measured"]["workers"] == [{"s1ops_file": CHECKOUT, "s1ops_version": doc["measured"]["s1ops_version"]}]
    assert doc["rows"] == drift.measure(load_case(load_sources(demo_data)[0]), sizes=(40, 60), repeats=2, rival=None)
    for title in ("no shift: false alarms", "low-conf shift: detected", "errors shift: detected"):
        assert f"{title}, % of 2 repeats" in printed
    for sizes in (["40", "40"], ["0"]):
        assert bench_run.main([*args[:8], "--sizes", *sizes]) == 1
        assert "--sizes needs different numbers" in capsys.readouterr().err


def test_a_drift_worker_reads_nothing_before_its_own_checks(tmp_path, command_env):
    job = (_source(tmp_path / "never-read.jsonl"), 100, 1, None)
    with pytest.raises(BenchInputError, match="a worker: --source other") as refused:
        bench_run._drift_job((*job, "other"))
    assert "never-read" not in str(refused.value)
    with pytest.raises(BenchInputError, match="usage reporting"):  # `command_env` set other values
        bench_run._drift_job((*job, "checkout"))


def test_a_stored_calib_the_report_refuses_is_the_drift_command_s_one_line(tmp_path, command_env, capsys):
    """`audit_drift` reads it even for raw probabilities; its own error would break the pool."""
    rows = [_row(i, split, "a" if i % 3 else "b", {"a": 0.5 + i / 100, "b": 0.5 - i / 100}) for split in ("val", "test") for i in range(1, 41)]
    rows[45]["calib"] = {"probabilities": "bad"}
    data = _data_file(tmp_path, _write(tmp_path / "choice.jsonl", rows))
    args = ["drift", "--data", str(data), "--source", "checkout", "--no-rivals", "--repeats", "1", "--sizes", "20"]
    assert bench_run.main(args) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("bench: demo choice: line 46: ") and captured.err.count("\n") == 1 and not captured.out


def test_a_rival_and_no_rivals_are_refused_together(capsys):
    with pytest.raises(SystemExit):
        bench_run.build_parser().parse_args(["drift", "--source", "checkout", "--no-rivals", "--rival", "nannyml"])
    assert "not allowed with argument" in capsys.readouterr().err


def test_the_drift_table_is_one_line_per_case_then_the_mean_of_each_size():
    rows = [
        {"case": c, "n": n, "shift": shift, "column": column, "alerts": [0, 1], "rate": value}
        for c, n, shift, column, value in (
            ("a", 100, "none", "s1ops", 10.0), ("a", 100, "none", "evidently", 20.0),
            ("a", 100, "errors", "s1ops", 99.0), ("a", 100, "errors", "evidently", 99.0),
            ("long name", 100, "none", "s1ops", 30.0), ("long name", 100, "none", "evidently", 45.0),
            ("a", 300, "none", "s1ops", 1.0), ("a", 300, "none", "evidently", 2.0),
        )
    ]
    lines = bench_run.drift_table(rows, "none").splitlines()
    assert lines[0] == "no shift: false alarms, % of 2 repeats"
    assert [line.split() for line in lines[1:]] == [
        ["n", "s1ops", "evidently"],
        ["a", "100", "10.0", "20.0"],
        ["long", "name", "100", "30.0", "45.0"],
        ["mean", "100", "20.0", "32.5"],
        ["a", "300", "1.0", "2.0"],
        ["mean", "300", "1.0", "2.0"],
    ]
    assert len({len(line) for line in lines[1:]}) == 1
    assert bench_run.drift_table(rows, "errors").splitlines()[0] == "errors shift: detected, % of 2 repeats"


def test_the_table_is_one_line_per_case_and_rate_then_their_mean():
    rows = [
        {"case": c, "flips": "random", "rate": rate, "k": 5, "column": column, "hits": [1, 2], "precision": value}
        for c, rate, column, value in (
            ("a", 0.05, "s1ops", 10.0), ("a", 0.05, "s1ops nobal", 20.0),
            ("long name", 0.1, "s1ops", 30.0), ("long name", 0.1, "s1ops nobal", 45.25),
        )
    ]
    lines = bench_run.labels_table(rows, "random").splitlines()
    assert lines[0] == "random flips: precision % among the top k = labels flipped, mean of 2"
    # The values and their order, whatever the padding; the columns line up.
    assert [line.split() for line in lines[1:]] == [
        ["rate", "s1ops", "s1ops", "nobal"],
        ["a", "0.05", "10.0", "20.0"],
        ["long", "name", "0.1", "30.0", "45.2"],
        ["mean", "20.0", "32.6"],
    ]
    assert len({len(line) for line in lines[1:]}) == 1


# --- the accuracy part ------------------------------------------------------------------------

OWN_COLUMNS = ("s1ops", "fit accuracy", "100 reviews", "200 reviews")


def _noul_row(i: int, split: str, p: float, label: bool) -> dict:
    row = _row(i, split, "x", {"x": 1.0})
    for key in ("probabilities", "choice", "confidence"):
        del row[key]
    return {**row, "primitive": "noul", "p": p, "label": label}


def _noul_case(tmp_path: Path):
    """Over-sure answers, right two times in three, and one scored record at exactly 0.5, labeled true."""
    rows = [_noul_row(i, split, (0.9, 0.08, 0.7, 0.2)[i % 4], (i % 4 in (0, 2)) == (i % 3 != 0)) for split in ("val", "test") for i in range(48)]
    return load_case(_source(_write(tmp_path / "noul.jsonl", [*rows, _noul_row(48, "test", 0.5, True)])))


def _categorical_case(tmp_path: Path, primitive: str = "choice", classes: tuple[str, ...] = ("0", "1", "2")):
    """The fit fold's first row starts with its second class, and one fit record is tied at the top."""
    rows = []
    for split in ("val", "test"):
        for i in range(40):
            sure = 0.5 + (i % 9) / 20
            top, label = classes[i % len(classes)], classes[(i + (i % 4 == 0)) % len(classes)]
            probs = {c: sure if c == top else (1 - sure) / (len(classes) - 1) for c in classes}
            if split == "val" and i == 5:
                probs = {c: 0.5 if c in classes[:2] else 0.0 for c in classes}
                label = classes[0]
            if split == "val":
                probs = {c: probs[c] for c in (*classes[1:], *classes[:1])}
            row = _row(i, split, label, probs)
            if primitive == "score":
                row.update(primitive="score", score=int(row.pop("choice")), label=int(label))
            rows.append(row)
    return load_case(_source(_write(tmp_path / f"{primitive}.jsonl", rows)))


def _drawn(case, shift: str, repeats: int) -> tuple[np.ndarray, np.random.Generator]:
    rng = np.random.default_rng([7, drift.SHIFTS.index(shift)])
    return rng.choice(case.score.n, (repeats, 500), p=drift.weights(case)[shift]), rng


def test_the_accuracy_part_runs_its_own_columns_on_the_demo_without_a_rival(demo_data, no_rivals):
    case = load_case(load_sources(demo_data)[0])
    rows = accuracy.measure(case, repeats=3, rivals=False)
    assert [(r["shift"], r["column"]) for r in rows] == [(s, c) for s in drift.SHIFTS for c in OWN_COLUMNS]
    for r in rows:
        assert r["case"] == "demo choice" and len(r["errors"]) == 3
        assert r["mae"] == pytest.approx(np.mean(np.abs(r["errors"]))) and r["bias"] == pytest.approx(np.mean(r["errors"]))
    # A shift measured alone, as a worker does, draws what it draws among the three.
    assert accuracy.measure(case, shifts=("errors",), repeats=3, rivals=False) == rows[8:]
    with pytest.raises(ImportError):
        accuracy.measure(case, repeats=1)


@pytest.mark.parametrize("kind", ["noul", "choice"])
def test_each_column_is_its_estimate_minus_the_accuracy_of_the_chunk(tmp_path, no_rivals, kind):
    case = _noul_case(tmp_path) if kind == "noul" else _categorical_case(tmp_path)
    fit = accuracy.s1.fit_group(case.fit, method="temperature", split="fit")
    column = [fit.classes.index(c) for c in case.score.classes]
    top = accuracy.s1.transform("temperature", kind, fit.params, case.score.P[:, np.argsort(column)]).max(1)
    raw = case.score.P.max(1)
    right = np.array([next(c for c, q in zip(case.score.classes, P) if q == max(P)) == case.score.classes[y] for P, y in zip(case.score.P, case.score.y)])
    aligned = case.fit.P[:, column]
    constant = np.mean([case.score.classes[int(np.argmax(P))] == case.fit.classes[y] for P, y in zip(aligned, case.fit.y)])
    rows = {(r["shift"], r["column"]): r["errors"] for r in accuracy.measure(case, repeats=4, rivals=False)}
    for shift in drift.SHIFTS:
        drawn, rng = _drawn(case, shift, 4)
        truth = right[drawn].mean(1)
        assert rows[shift, "s1ops"] == pytest.approx(100 * (top[drawn].mean(1) - truth), abs=6e-5)
        assert np.abs(raw[drawn].mean(1) - top[drawn].mean(1)).min() > 0.001  # raw probabilities would show
        assert rows[shift, "fit accuracy"] == pytest.approx(100 * (constant - truth))
        for m in (100, 200):
            sample = [right[chunk[rng.permutation(500)[:m]]].mean() for chunk in drawn]
            assert rows[shift, f"{m} reviews"] == pytest.approx(100 * (np.array(sample) - truth))
    if kind == "noul":
        assert case.score.P[-1].tolist() == [0.5, 0.5] and not right[-1]  # wrong here, and drawn as wrong
        assert drift.weights(case)["errors"][-1] == drift.weights(case)["errors"].max()
    else:
        assert constant != (case.fit.P.argmax(1) == case.fit.y).mean()  # the tie, in the fold's own order


def test_the_s1ops_column_is_the_public_report_s_field(tmp_path, no_rivals, monkeypatch):
    case, asked = _noul_case(tmp_path), []

    def audit(reference, current, **options):
        assert all(r.label is None and "label" not in r.raw for r in (*reference, *current))
        asked.append(([r.line for r in current], options))
        return {"questions": [{"expected_accuracy_cur": len(asked) / 10, "expected_accuracy_ref": 9.0, "quantiles_cur": {"mean": 9.0}}]}

    apply_fits = accuracy.s1.apply_fits

    def applied(records, fits):
        assert all(isinstance(r, accuracy.Record) for r in records)  # 0.25.0 takes nothing else
        return apply_fits(records, fits)

    monkeypatch.setattr(accuracy.s1, "apply_fits", applied)
    monkeypatch.setattr(accuracy.s1, "audit_drift", audit)
    rows = accuracy.measure(case, shifts=("low-conf",), repeats=3, rivals=False)
    drawn, _ = _drawn(case, "low-conf", 3)
    truth = (case.score.P.argmax(1) == case.score.y)[drawn].mean(1)
    assert rows[0]["errors"] == pytest.approx(100 * (np.array([0.1, 0.2, 0.3]) - truth))
    assert [lines for lines, _ in asked] == [[case.score.lines[i] for i in chunk] for chunk in drawn]
    assert all(o["use_calib"] is True for _, o in asked)
    monkeypatch.setattr(accuracy.s1, "audit_drift", lambda *a, **k: {"questions": [{"quantiles_cur": {"mean": 0.9}}]})
    with pytest.raises(BenchInputError, match="reports no expected_accuracy_cur: part E needs one that does"):
        accuracy.measure(case, repeats=1, rivals=False)
    for bad in (None, float("nan"), 1.5, -0.1, True, "0.9"):
        monkeypatch.setattr(accuracy.s1, "audit_drift", lambda *a, **k: {"questions": [{"expected_accuracy_cur": bad}]})
        with pytest.raises(BenchInputError, match="as expected_accuracy_cur, which is no accuracy"):
            accuracy.measure(case, repeats=1, rivals=False)


@pytest.mark.parametrize("primitive, classes", [("noul", ()), ("choice", ("0", "1")), ("score", ("0", "1")), ("choice", ("0", "1", "2")), ("score", ("0", "1", "2")), ("choice", ("x", "x\0", "y"))])
def test_cbpe_is_given_its_defaults_the_fit_fold_and_no_label_of_a_chunk(tmp_path, monkeypatch, primitive, classes):
    case = _noul_case(tmp_path) if primitive == "noul" else _categorical_case(tmp_path, primitive, classes)
    made, answer = [], [0.1, 0.5, 0.9]

    class CBPE:
        def __init__(self, **options):
            made.append(options)

        def fit(self, frame):
            made.append(frame)
            return self

        def estimate(self, frame):
            made.append(frame)
            if answer == ["raise"]:
                raise RuntimeError("inside")
            return self

        def filter(self, period):
            assert period == "analysis"
            return SimpleNamespace(to_df=lambda: {("accuracy", "value"): answer})

    _module(monkeypatch, "pandas", DataFrame=_Frame)
    _module(monkeypatch, "nannyml", CBPE=CBPE)
    rows = accuracy.measure(case, shifts=("errors",), repeats=3)
    options, reference, chunks = made
    drawn, _ = _drawn(case, "errors", 3)
    truth = (case.score.P.argmax(1) == case.score.y)[drawn].mean(1)
    assert rows[-1]["column"] == "cbpe" and rows[-1]["errors"] == pytest.approx(100 * (np.array(answer) - truth))  # in order

    two = len(case.score.classes) == 2
    proba = "p" if two else {f"c{k}": f"p_c{k}" for k in range(3)}
    assert options == {"metrics": ["accuracy"], "y_pred": "answer", "y_true": "label", "chunk_size": 500, "y_pred_proba": proba,
                       "problem_type": "classification_binary" if two else "classification_multiclass"}
    columns = {"p": case.score.classes[1]} if two else {f"p_c{k}": c for k, c in enumerate(case.score.classes)}
    assert set(reference) == {*columns, "answer", "label"} and set(chunks) == {*columns, "answer"}
    if primitive == "choice":
        assert case.fit.classes != case.score.classes
    for name, c in columns.items():
        assert list(reference[name]) == case.fit.P[:, case.fit.classes.index(c)].tolist()
        assert list(chunks[name]) == case.score.P[drawn.ravel(), case.score.classes.index(c)].tolist()
    code = (lambda c: case.score.classes.index(c)) if two else (lambda c: f"c{case.score.classes.index(c)}")
    fitted = [dict(zip(case.fit.classes, P)) for P in case.fit.P]
    assert list(reference["answer"]) == [code(max(case.score.classes, key=q.get)) for q in fitted]  # the first of a tie
    assert list(reference["answer"]) != list(reference["label"])
    assert list(reference["label"]) == [code(case.fit.classes[y]) for y in case.fit.y]
    assert list(chunks["answer"]) == [code(case.score.classes[k]) for k in case.score.P[drawn.ravel()].argmax(1)]

    for bad, said in (([0.1, 0.5], "2 estimates for 3 chunks"), ([0.1, float("nan"), 0.9], "2 estimates for 3 chunks"), (["raise"], "RuntimeError: inside")):
        answer[:] = bad
        with pytest.raises(BenchInputError, match=f"^case: CBPE gave .*{said}"):
            accuracy.measure(case, shifts=("errors",), repeats=3)


def test_the_accuracy_command_measures_the_checkout(demo_data, tmp_path, command_env, capsys):
    out = tmp_path / "accuracy.json"
    assert bench_run.main(["accuracy", "--data", str(demo_data), "--source", "checkout", "--no-rivals", "--repeats", "2", "--out", str(out)]) == 0
    printed, doc = capsys.readouterr().out, json.loads(out.read_text(encoding="utf-8"))
    assert doc["part"] == "accuracy" and doc["measured"]["workers"][0]["s1ops_file"] == CHECKOUT
    assert doc["rows"] == accuracy.measure(load_case(load_sources(demo_data)[0]), repeats=2, rivals=False)
    for title in ("no shift", "low-conf shift", "errors shift"):
        assert f"{title}: mean absolute error of the estimated accuracy, points, 2 chunks of 500" in printed


def test_an_accuracy_worker_reads_nothing_before_its_own_checks(tmp_path, command_env):
    job = (_source(tmp_path / "never-read.jsonl"), "none", 1, False)
    with pytest.raises(BenchInputError, match="a worker: --source other") as refused:
        bench_run._accuracy_job((*job, "other"))
    assert "never-read" not in str(refused.value)
    with pytest.raises(BenchInputError, match="usage reporting"):
        bench_run._accuracy_job((*job, "checkout"))


def test_a_fit_fold_with_one_label_is_the_accuracy_command_s_one_line(tmp_path, command_env, capsys):
    rows = [_row(i, split, "a" if split == "val" or i % 3 else "b", {"a": 0.5 + i / 100, "b": 0.5 - i / 100}) for split in ("val", "test") for i in range(1, 41)]
    data = _data_file(tmp_path, _write(tmp_path / "choice.jsonl", rows))
    assert bench_run.main(["accuracy", "--data", str(data), "--source", "checkout", "--no-rivals", "--repeats", "1"]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("bench: demo choice: ") and "every label is the same class" in captured.err and captured.err.count("\n") == 1


def test_the_accuracy_table_is_one_line_per_case_then_the_two_means():
    rows = [
        {"case": c, "shift": shift, "column": column, "errors": [0, 1], "mae": mae, "bias": bias}
        for c, shift, column, mae, bias in (
            ("a", "none", "s1ops", 1.0, -1.0), ("a", "none", "cbpe", 4.0, 4.0), ("a", "errors", "s1ops", 99.0, 99.0),
            ("long name", "none", "s1ops", 3.0, 2.0), ("long name", "none", "cbpe", 6.0, -2.0),
        )
    ]
    lines = bench_run.accuracy_table(rows, "none").splitlines()
    assert lines[0] == "no shift: mean absolute error of the estimated accuracy, points, 2 chunks of 500"
    assert [line.split() for line in lines[1:]] == [
        ["s1ops", "cbpe"], ["a", "1.0", "4.0"], ["long", "name", "3.0", "6.0"], ["mean", "2.0", "5.0"], ["mean", "signed", "0.5", "1.0"],
    ]
    assert len({len(line) for line in lines[1:]}) == 1
