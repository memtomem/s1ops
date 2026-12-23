"""The benchmark's harness (`bench/`, outside the package) on records made here, with no rival
installed: its s1ops side must keep running when an API it calls changes, and its loader must keep
refusing a file that would score the wrong rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from bench import run as bench_run
from bench.common import BenchInputError, Source, data_file, load_case, load_sources
from bench.parts import labels
from s1ops.demo import generate_workspace

ROOT = Path(__file__).resolve().parents[1]
RIVALS = ("cleanlab", "cleanlab.rank", "mapie", "evidently", "nannyml")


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


def _sure_rows(split: str, n: int, classes: tuple[str, ...] = ("a", "b", "c", "d")) -> list[dict]:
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
    records = _write(tmp_path / "choice.jsonl", rows)
    data = tmp_path / "data.json"
    data.write_text(json.dumps({"sources": [{"name": "demo choice", "path": records.name, "fit_split": "cal", "score_split": "eval"}]}))
    return data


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


@pytest.mark.parametrize("kind", labels.FLIPS)
def test_a_flip_replaces_exactly_k_labels_by_another_class(tmp_path, kind):
    case = load_case(_source(_write(tmp_path / "r.jsonl", _sure_rows("val", 40) + _sure_rows("test", 80))))
    y, F = case.score.y, labels.confusable(case)
    assert np.allclose(F.sum(1), 1) and not F.diagonal().any()
    chosen, flipped = labels.flip(np.random.default_rng([0, 8]), y, 8, kind, F)
    assert len(set(chosen.tolist())) == 8
    assert sorted(np.flatnonzero(flipped != y).tolist()) == sorted(chosen.tolist())
    # The order of the draws is what makes a run repeat the first one: the rows are the generator's
    # first draw, the new labels come after it, one draw for all (random) or one for each (confusable).
    rng = np.random.default_rng([0, 8])
    assert chosen.tolist() == rng.choice(len(y), 8, replace=False).tolist()
    if kind == "random":
        expected = (y[chosen] + rng.integers(1, 4, 8)) % 4
    else:
        expected = np.array([rng.choice(4, p=F[t]) for t in y[chosen]])
    assert flipped[chosen].tolist() == expected.tolist()


def test_an_item_is_its_dataset_and_id_when_hits_are_counted(tmp_path, no_rivals):
    """Two datasets that reuse their item ids: a replaced label of one must not be credited to the
    unreplaced item of the other."""
    test = _sure_rows("test", 40)
    twins = [{**r, "dataset": "e"} for r in test]
    case = load_case(_source(_write(tmp_path / "r.jsonl", _sure_rows("val", 40) + test + twins)))
    assert case.score.n == 80 and len({item_id for _, item_id in case.score.items}) == 40
    for r in labels.measure(case, repeats=4, rivals=False):
        if "nobal" in r["column"]:
            assert r["hits"] == [r["k"]] * 4


def test_a_hit_is_a_replaced_item_not_another_dataset_s_item_of_that_id(tmp_path, no_rivals):
    """Dataset `e` reuses dataset `d`'s ids and is mislabeled from the start, with a larger margin
    than a replaced label gets: its rows fill the top, and one of them is a hit only when its own
    label was replaced, not when its namesake's in `d` was."""
    classes = ("a", "b", "c", "d")
    test = _sure_rows("test", 40)
    mislabeled = [
        {**r, "dataset": "e", "probabilities": {c: 0.997 if c == classes[(i + 1) % 4] else 0.001 for c in classes},
         "choice": classes[(i + 1) % 4], "confidence": 0.997}
        for i, r in enumerate(test)
    ]
    case = load_case(_source(_write(tmp_path / "r.jsonl", _sure_rows("val", 40) + test + mislabeled)))
    group, F = case.score, labels.confusable(case)
    rows = {(r["rate"], r["column"]): r for r in labels.measure(case, repeats=6, rivals=False)}
    by_id_alone_differs = False
    for rate in labels.RATES:
        k = round(rate * group.n)
        for repeat in range(6):
            chosen, y = labels.flip(np.random.default_rng([repeat, k]), group.y, k, "random", F)
            wrong = {group.items[i] for i in chosen}
            relabeled = [{**row, "label": group.classes[j]} for row, j in zip(case.rows, y)]
            top = labels.rank(relabeled, None, balance=False)[:k]
            assert {f.dataset for f in top} == {"e"}
            hits = sum((f.dataset, f.item_id) in wrong for f in top)
            assert rows[rate, "s1ops nobal"]["hits"][repeat] == hits
            by_id_alone_differs |= hits != sum(f.item_id in {item_id for _, item_id in wrong} for f in top)
    assert by_id_alone_differs, "the fixture no longer tells the two ways of counting apart"


def test_the_scored_rows_keep_their_own_class_order(tmp_path):
    """The two splits may list one question's classes in different orders; the scored fold's
    columns and labels stay as its own rows give them."""
    val = _sure_rows("val", 40, ("d", "c", "b", "a"))
    case = load_case(_source(_write(tmp_path / "r.jsonl", val + _sure_rows("test", 80))))
    assert case.fit.classes == ("d", "c", "b", "a") and case.score.classes == ("a", "b", "c", "d")
    assert [row["label"] for row in case.rows] == [case.score.classes[y] for y in case.score.y]


def test_a_records_file_that_would_score_the_wrong_rows_is_refused(tmp_path):
    good = _sure_rows("val", 40) + _sure_rows("test", 80)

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


def test_a_data_file_is_read_strictly(tmp_path, monkeypatch):
    monkeypatch.delenv("S1_BENCH_DATA", raising=False)
    with pytest.raises(BenchInputError, match="no data"):
        data_file(None)
    monkeypatch.setenv("S1_BENCH_DATA", "from-env.json")
    assert data_file(None) == Path("from-env.json") and data_file("given.json") == Path("given.json")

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
    data.write_text('{"sources": [{"name": "a", "path": "sub/x.jsonl"}]}')
    assert load_sources(data) == [Source("a", tmp_path / "sub/x.jsonl", "val", "test")]


def test_the_run_names_the_s1ops_it_must_have_imported():
    checkout = str(ROOT / "src" / "s1ops" / "__init__.py")
    assert bench_run.imported_s1ops() == checkout
    assert bench_run.source_problem("checkout", checkout) is None
    elsewhere = "/somewhere/site-packages/s1ops/__init__.py"
    problem = bench_run.source_problem("checkout", elsewhere)
    assert problem and checkout in problem and elsewhere in problem
    # Never the checkout: an installed release is a copy in its environment, and an editable
    # install has no copy there at all.
    assert bench_run.source_problem("installed", checkout) is not None


def test_a_worker_that_measured_another_s1ops_or_could_report_usage_is_refused():
    checkout = str(ROOT / "src" / "s1ops" / "__init__.py")
    good = {"s1ops_file": checkout, "no_usage_reports": True, "rows": [{"n": 1}]}
    assert bench_run.worker_rows([good, {**good, "rows": [{"n": 2}]}], "checkout") == [{"n": 1}, {"n": 2}]
    with pytest.raises(BenchInputError, match="a worker: --source checkout"):
        bench_run.worker_rows([good, {**good, "s1ops_file": "/somewhere/site-packages/s1ops/__init__.py"}], "checkout")
    with pytest.raises(BenchInputError, match="usage reporting"):
        bench_run.worker_rows([good, {**good, "no_usage_reports": False}], "checkout")


def test_the_command_measures_the_checkout_and_writes_what_it_measured(demo_data, tmp_path, monkeypatch, capsys):
    for name in bench_run.NO_USAGE_REPORTS:
        monkeypatch.delenv(name, raising=False)  # restored after the test: the command sets them
    out = tmp_path / "labels.json"
    args = ["labels", "--data", str(demo_data), "--source", "checkout", "--no-rivals", "--repeats", "2", "--out", str(out)]
    assert bench_run.main(args) == 0
    printed = capsys.readouterr().out
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["part"] == "labels"
    assert doc["measured"]["source"] == "checkout"
    assert doc["measured"]["s1ops_file"] == str(ROOT / "src" / "s1ops" / "__init__.py")
    assert set(doc["measured"]["versions"]) == set(bench_run.VERSIONS_OF) and doc["measured"]["versions"]["numpy"]
    rows = doc["rows"]
    assert len(rows) == len(labels.FLIPS) * len(labels.RATES) * len(labels.S1OPS)
    case = load_case(load_sources(demo_data)[0])
    assert rows == [r for kind in labels.FLIPS for r in labels.measure(case, kind, repeats=2, rivals=False)]
    for kind in labels.FLIPS:
        assert f"{kind} flips: precision % among the top k = labels flipped, mean of 2" in printed
    first = rows[0]
    assert f"demo choice {first['rate']:5} {first['precision']:13.1f}" in printed

    assert bench_run.main([*args[:4], "installed", *args[5:]]) == 1
    assert "--source installed" in capsys.readouterr().err


def test_the_table_is_one_line_per_case_and_rate_then_their_mean():
    rows = [
        {"case": c, "flips": "random", "rate": rate, "k": 5, "column": column, "hits": [1, 2], "precision": value}
        for c, rate, column, value in (
            ("a", 0.05, "s1ops", 10.0), ("a", 0.05, "s1ops nobal", 20.0),
            ("long name", 0.1, "s1ops", 30.0), ("long name", 0.1, "s1ops nobal", 45.25),
        )
    ]
    assert bench_run.labels_table(rows, "random").splitlines() == [
        "random flips: precision % among the top k = labels flipped, mean of 2",
        "           rate         s1ops   s1ops nobal",
        "a          0.05          10.0          20.0",
        "long name   0.1          30.0          45.2",
        "mean                     20.0          32.6",
    ]
