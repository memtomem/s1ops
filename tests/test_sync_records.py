"""Local SDK collection requires no Workbench installation or remote service."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import stat

import pytest

import s1ops as s1


pytestmark = pytest.mark.skipif(os.name != "posix", reason="local directory locks")


def row(item="a", label=None, **changes):
    fields = dict(item_id=item, dataset="store", question_id="q", primitive="noul",
                  model_requested="m", model_served="m", label=label, answer={"p": .2})
    return s1.build_record(**(fields | changes))


def test_replay_and_late_labels(tmp_path):
    path = tmp_path / "project" / "records.jsonl"
    failed = row(model_served=None, answer=None, error_code="timeout")
    batch = [row(), failed, row(dataset="other"), row(model_served="v2"), row(question_id="other")]
    assert s1.sync_records(path, batch) == s1.SyncResult(5, 0, 0, 5)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert s1.sync_records(path, [row(label=False), *batch]) == s1.SyncResult(0, 1, 5, 5)
    inode = path.stat().st_ino
    assert s1.sync_records(path, batch).unchanged == 5
    assert path.stat().st_ino == inode
    records = s1.read_records(path)
    assert records[0].label is False and records[1].model_served is None
    assert len(s1.select(records).groups) == 1


@pytest.mark.parametrize("bad", [
    row(label=True), row(answer={"p": .9}), dict(row(), p=float("nan")),
    dict(row(), state="sensitive"), dict(row(), prompt="sensitive"),
])
def test_failed_batch_is_atomic(tmp_path, bad):
    path = tmp_path / "records.jsonl"
    s1.sync_records(path, [row(label=False)])
    before = path.read_bytes()
    with pytest.raises(ValueError) as exc:
        s1.sync_records(path, [row("b"), bad])
    assert path.read_bytes() == before and "sensitive" not in str(exc.value)


def test_bad_source_and_links(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_bytes(b'{"schema":')
    with pytest.raises(s1.RecordError):
        s1.sync_records(path, [row()])
    assert path.read_bytes() == b'{"schema":'
    alias = tmp_path / "alias"
    alias.symlink_to(path)
    with pytest.raises(ValueError, match="links"):
        s1.sync_records(alias, [row()])
    alias.unlink()
    alias.hardlink_to(path)
    with pytest.raises(ValueError, match="links"):
        s1.sync_records(path, [row()])


def test_concurrent_writers_and_failed_replace(tmp_path, monkeypatch):
    path = tmp_path / "records.jsonl"
    def write(i):
        return s1.sync_records(path, [row(str(i % 7))])
    with ThreadPoolExecutor(4) as pool:
        assert sum(res.inserted for res in pool.map(write, range(21))) == 7
    assert len(s1.read_records(path)) == 7
    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        s1.sync_records(path, [row("z")])
    assert list(tmp_path.iterdir()) == [path] and len(s1.read_records(path)) == 7


def test_sync_refuses_ambiguous_json(tmp_path):
    path = tmp_path / "records.jsonl"
    source = json.dumps(row()).replace('"p": 0.2', '"p": 0.9, "p": 0.2')
    path.write_text(source)
    with pytest.raises(s1.RecordError):
        s1.sync_records(path, [row("b")])
    assert path.read_text() == source


def test_choice_class_set_and_tie_order(tmp_path):
    path = tmp_path / "records.jsonl"
    def choice(item, keys):
        return row(item, primitive="choice", answer=dict(
            choice="A", probabilities=dict.fromkeys(keys, .5), confidence=.5))
    s1.sync_records(path, [choice("a", "AB")])
    with pytest.raises(ValueError, match="Conflicting"):
        s1.sync_records(path, [choice("a", "BA")])
    with pytest.raises(ValueError, match="classes"):
        s1.sync_records(path, [choice("b", "AC")])
    assert s1.read_records(path)[0].classes == ("A", "B")
