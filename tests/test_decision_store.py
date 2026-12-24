"""Bounded and transactional ingestion across SDK and file inputs."""
import csv
import io
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

import s1ops as s1


def record(item, **kwargs):
    data = dict(item_id=item, question_id="q", primitive="noul", model_requested="m", model_served="m",
                answer={"p": .75}, latency_ms=0)
    return s1.build_record(**(data | kwargs))


def test_reopen_and_update(tmp_path):
    store = s1.DecisionStore(tmp_path)
    failed = record("f", model_served=None, error_code="timeout", answer=None, latency_ms=None)
    batch = [record("a"), failed, record("b", label=False, latency_ms=None)]
    assert store.sync(batch) == s1.SyncResult(3, 0, 0, 3)
    assert store.report()["groups"][0]["accuracy"] == 0
    reopened = s1.DecisionStore(tmp_path)
    assert reopened.sync([dict(batch[0], label=True), *batch]) == s1.SyncResult(0, 1, 3, 3)
    assert store.sync(batch).unchanged == 3
    assert store.report(since=2) is None
    summary = store.report()
    assert (summary["attempted"], summary["failed"], summary["labeled"]) == (3, 1, 2)
    assert summary["groups"][0] == dict(question_id="q", model_served="m", primitive="noul",
                                        labeled=2, answered=2, correct=1, accuracy=.5, measured=1, p95_ms=0)
    with pytest.raises(s1.RecordError, match="line 2"):
        store.sync([record("c"), dict(batch[0], label=False)])
    assert store.report() == summary


def test_large_generator_and_percentile(tmp_path):
    store = s1.DecisionStore(tmp_path)
    store.sync(record(str(i), latency_ms=i) for i in range(10000))
    assert store.report()["groups"][0]["p95_ms"] == 9499
    assert store.report()["groups"][0]["accuracy"] is None
    assert store.report(offset=1)["groups"] == []
    with pytest.raises(ValueError):
        store.report(limit=1000)


def test_strict_csv_and_jsonl(tmp_path):
    store = s1.DecisionStore(tmp_path)
    source = tmp_path / "predictions.csv"
    source.write_text("item_id,question_id,model_served,model_requested,p,label,latency_ms,error_code\n"
                      '"a,1",q,m,m,0.75,0,0,\nb,q,,m,,,,timeout\n', encoding="utf-8-sig")
    assert store.import_file(source).inserted == 2
    snapshot = tmp_path / "records.jsonl"
    with snapshot.open("w") as output:
        store.export_records(output)
    assert store.import_file(snapshot).unchanged == 2
    answered, failed = s1.read_records(snapshot)
    assert answered.item_id == "a,1" and answered.label is False
    assert failed.model_served is None
    out = io.StringIO()
    store.export_report(out)
    assert json.loads(out.getvalue()) == store.report()


def test_distribution_formats(tmp_path):
    store = s1.DecisionStore(tmp_path)
    data = io.StringIO()
    writer = csv.writer(data)
    writer.writerow(["item_id", "model_served", "question_id", "primitive", "probabilities",
                     "confidence", "choice", "score", "label"])
    writer.writerow(["a", "m", "q", "choice", '{"yes":0.9,"no":0.1}', .9, "yes", "", "yes"])
    writer.writerow(["b", "m", "q", "score", '{"0":0.1,"1":0.9}', .9, "", 1, 0])
    store.import_stream(io.BytesIO(data.getvalue().encode()), "csv")
    assert [g["accuracy"] for g in store.report()["groups"]] == [1, 0]


def score_csv(score, label=""):
    data = io.StringIO()
    writer = csv.writer(data)
    writer.writerow(["item_id", "model_served", "question_id", "primitive", "probabilities",
                     "confidence", "score", "label"])
    writer.writerow(["a", "m", "q", "score", '{"0":0.1,"1":0.2,"2":0.7}', .7, score, label])
    return io.BytesIO(data.getvalue().encode())


def score_record(score):
    answer = {"score": score, "probabilities": {"0": .1, "1": .2, "2": .7}, "confidence": .7}
    return record("a", primitive="score", answer=answer, latency_ms=None)


@pytest.mark.parametrize("text,stored", [("1.6", 1.6), ("2", 2), (str(2**53 + 1), 2**53 + 1)])
def test_csv_score_is_stored_as_written(tmp_path, text, stored):
    store = s1.DecisionStore(tmp_path)
    assert store.import_stream(score_csv(text, "2"), "csv").inserted == 1
    out = io.StringIO()
    store.export_records(out)
    row = json.loads(out.getvalue())
    assert (row["score"], type(row["score"]), row["label"]) == (stored, type(stored), 2)


@pytest.mark.parametrize("stored,text", [(2, "2"), (2, "2.0"), (2.0, "2"), (1.6, "1.6"),
                                         (2**53 + 1, str(2**53 + 1))])
def test_csv_score_matches_the_same_decision_stored_before(tmp_path, stored, text):
    store = s1.DecisionStore(tmp_path)
    store.sync([score_record(stored)])
    assert store.import_stream(score_csv(text), "csv").unchanged == 1


def test_csv_score_tells_adjacent_large_integers_apart(tmp_path):
    store = s1.DecisionStore(tmp_path)
    store.sync([score_record(2**53)])
    with pytest.raises(ValueError, match="conflicting decision"):
        store.import_stream(score_csv(str(2**53 + 1)), "csv")


@pytest.mark.parametrize("score,label", [("nan", ""), ("inf", ""), ("1e400", ""), ("high", ""), ("2", "1.6")])
def test_csv_score_refuses_what_is_not_a_finite_number_or_a_whole_label(tmp_path, score, label):
    store = s1.DecisionStore(tmp_path)
    with pytest.raises(s1.RecordError, match="^line 2: Check UTF-8, column names, field count and data types$"):
        store.import_stream(score_csv(score, label), "csv")
    assert store.report()["revision"] == 0


@pytest.mark.parametrize("fmt,content", [
    ("csv", b"item_id,model_served,question_id,p\na,m,q,.8\nb,m,q,hidden\n"),
    ("csv", b"item_id,model_served,question_id,p,p\nb,m,q,.3,.1\n"),
    ("csv", b"item_id,model_served,question_id,p,prompt\nb,m,q,.1,hidden\n"),
    ("csv", b"item_id,model_served,question_id,p\nb,m,q,nan\n"),
    ("jsonl", b'{"secret": "hidden"}'),
    ("jsonl", b'{"p":1,"p":0}'),
    ("jsonl", b"\xff"),
    ("jsonl", b" " * (1024*1024+1)),
    ("jsonl", b""),
])
def test_bad_file_rolls_back_without_echoing_input(tmp_path, fmt, content):
    store = s1.DecisionStore(tmp_path)
    with pytest.raises(ValueError) as error:
        store.import_stream(io.BytesIO(content), fmt)
    assert "hidden" not in str(error.value)
    assert store.report()["revision"] == 0


def test_reports_escape_formulas_and_omit_raw_records(tmp_path):
    store = s1.DecisionStore(tmp_path)
    store.sync([record("never-export", question_id="=SUM(1,2)")])
    output = io.StringIO()
    store.export_report(output, "csv")
    assert "never-export" not in output.getvalue()
    header, values = list(csv.reader(io.StringIO(output.getvalue())))
    assert len(set(header)) == len(header)
    assert dict(zip(header, values))["question_id"] == "'=SUM(1,2)"


def test_parallel_writers(tmp_path):
    store = s1.DecisionStore(tmp_path)
    with ThreadPoolExecutor(max_workers=4) as workers:
        assert sum(x.inserted for x in workers.map(lambda i: store.sync([record(str(i % 7))]), range(35))) == 7
    assert store.report()["attempted"] == 7


def test_unrelated_database_and_link(tmp_path):
    path = tmp_path / "decisions.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE unrelated(x)")
    db.close()
    path.chmod(0o600)
    with pytest.raises(ValueError, match="Unrecognized"):
        s1.DecisionStore(tmp_path)
    dest = tmp_path / "original"
    path.rename(dest)
    path.symlink_to(dest)
    with pytest.raises(ValueError, match="links"):
        s1.DecisionStore(tmp_path)
