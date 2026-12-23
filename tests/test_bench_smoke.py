"""The benchmark's harness (`bench/`, outside the package) on records made here, with no rival
installed: its s1ops side must keep running when an API it calls changes, and its loader must keep
refusing a file that would score the wrong rows."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from bench import run as bench_run
from bench.common import BenchInputError, Source, data_file, load_case, load_sources
from bench.parts import labels
from s1ops.demo import generate_workspace

ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = str(ROOT / "src" / "s1ops" / "__init__.py")
RIVALS = ("cleanlab", "cleanlab.rank", "mapie", "evidently", "nannyml")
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


# --- the loader -------------------------------------------------------------------------------


def test_the_scored_rows_keep_their_own_class_order(tmp_path):
    """The two splits may list one question's classes in different orders; the scored fold's
    columns and labels stay as its own rows give them."""
    val = _sure_rows("val", 40, ("d", "c", "b", "a"))
    case = load_case(_source(_write(tmp_path / "r.jsonl", val + _sure_rows("test", 80))))
    assert case.fit.classes == ("d", "c", "b", "a") and case.score.classes == CLASSES
    assert [row["label"] for row in case.rows] == [case.score.classes[y] for y in case.score.y]


def test_the_scored_rows_are_the_selected_lines_not_a_later_row_of_that_item(tmp_path):
    """A row the selection leaves out can carry a selected item's dataset, id and label: one
    answered by another model than the one requested, or one without an answer. The rows a part
    relabels are still the ones the group's probabilities came from."""
    good = _sure_rows("val", 40) + _sure_rows("test", 80)
    first = good[40]
    other_model = {**first, "model_requested": "m-0", "probabilities": {c: 0.25 for c in CLASSES}, "confidence": 0.25}
    unanswered = {k: v for k, v in good[41].items() if k not in ("probabilities", "choice", "confidence")}
    unanswered.update(model_served=None, error_code="timeout")
    case = load_case(_source(_write(tmp_path / "r.jsonl", good + [other_model, unanswered])))
    assert case.score.n == 80 and len(case.rows) == 80
    assert case.rows[0] == first and case.rows[1] == good[41]
    for row, probs in zip(case.rows, case.score.P):
        assert [row["probabilities"][c] for c in case.score.classes] == probs.tolist()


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
    rows, workers = bench_run.worker_rows([good, {**good, "rows": [{"n": 2}]}], "checkout")
    assert rows == [{"n": 1}, {"n": 2}] and workers == [{"s1ops_file": CHECKOUT, "s1ops_version": "1.2.3"}]
    with pytest.raises(BenchInputError, match="a worker: --source checkout"):
        bench_run.worker_rows([good, {**good, "s1ops_file": "/somewhere/site-packages/s1ops/__init__.py"}], "checkout")
    with pytest.raises(BenchInputError, match="usage reporting"):
        bench_run.worker_rows([good, {**good, "no_usage_reports": False}], "checkout")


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
