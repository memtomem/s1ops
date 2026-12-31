"""Safety boundaries for local monitor backups, migrations and restores."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3

import pytest

from s1ops import DecisionStore, build_record
from s1ops.cli import main


def example(n):
    return build_record(item_id=str(n), dataset=f"sales-{n}", question_id="q", primitive="noul",
                        model_requested="m", model_served="m", answer={"p": .7}, label=True)


def test_cli_round_trip(tmp_path, capsys):
    source = tmp_path / "data ?#"
    store = DecisionStore(source)
    assert store.upgrade_backup is None
    store.sync([example(1), example(2)])
    before = store.report()
    assert main(["store", "backup", str(source), str(tmp_path)]) == 0
    snapshot = Path(capsys.readouterr().out.strip())
    assert snapshot.stat().st_mode & 0o777 == 0o600
    assert DecisionStore.backup(source, tmp_path) == snapshot
    store.sync([example(3)])
    assert main(["store", "verify", str(snapshot)]) == 0
    details = json.loads(capsys.readouterr().out)
    assert details == dict(version=2, attempted=2, revision=1, sha256=snapshot.stem.split("-")[-1])
    restored = tmp_path / "new"
    assert main(["store", "restore", str(snapshot), str(restored)]) == 0
    assert DecisionStore(restored).report() == before
    assert (restored / "decisions.sqlite3").stat().st_mode & 0o777 == 0o600
    assert main(["store", "restore", str(snapshot), str(source)]) != 0
    assert store.report()["attempted"] == 3
    assert not list(source.glob("s1ops-monitor-*"))


def test_committed_snapshot_only(tmp_path):
    store = DecisionStore(tmp_path)
    store.sync([example(1)])
    with closing(sqlite3.connect(store.path)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("UPDATE totals SET revision=10")
        writer.commit()
        writer.execute("UPDATE totals SET revision=11")
        snapshot = DecisionStore.backup(tmp_path, tmp_path)
        assert DecisionStore.verify_backup(snapshot)["revision"] == 10
        writer.commit()
    assert store.report()["revision"] == 11


def test_corruption_and_collisions(tmp_path):
    store = DecisionStore(tmp_path)
    snapshot = DecisionStore.backup(tmp_path, tmp_path)
    snapshot.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        DecisionStore.restore(snapshot, tmp_path / "missing")
    assert not (tmp_path / "missing").exists()
    with pytest.raises(ValueError, match="SHA-256"):
        DecisionStore.backup(tmp_path, tmp_path)
    assert snapshot.read_bytes() == b"corrupt"
    assert store.report()["attempted"] == 0
    assert not list(tmp_path.glob("*.partial"))


def test_reject_links_and_open_permissions(tmp_path):
    store = DecisionStore(tmp_path)
    snapshot = DecisionStore.backup(tmp_path, tmp_path)
    link = tmp_path / "link"
    link.symlink_to(snapshot)
    with pytest.raises(ValueError, match="links"):
        DecisionStore.verify_backup(link)
    os.link(snapshot, tmp_path / "alias")
    with pytest.raises(ValueError, match="links"):
        DecisionStore.verify_backup(snapshot)
    store.path.chmod(0o644)
    with pytest.raises(ValueError, match="owner-only"):
        DecisionStore.backup(tmp_path, tmp_path)


@pytest.mark.parametrize("sql", [
    "PRAGMA application_id=1", "PRAGMA user_version=3", "UPDATE totals SET attempted=2",
    "UPDATE datasets SET attempted=2",
])
def test_reject_invalid_source(tmp_path, sql):
    store = DecisionStore(tmp_path)
    store.sync([example(1)])
    with closing(sqlite3.connect(store.path)) as db:
        db.execute(sql)
        db.commit()
    with pytest.raises(ValueError):
        DecisionStore.backup(tmp_path, tmp_path)
    assert sorted(tmp_path.iterdir()) == [store.path, tmp_path / "decisions.sqlite3-writer"]


def test_no_upgrade_without_backup(tmp_path, monkeypatch):
    store = DecisionStore(tmp_path)
    with closing(sqlite3.connect(store.path)) as db:
        db.execute("PRAGMA user_version=1")
    before = store.path.read_bytes()
    link = os.link
    def fail(source, target):  # the backup's own link, not the note of which side writes
        if target.name.startswith("s1ops-monitor-"):
            raise OSError("disk full")
        link(source, target)
    monkeypatch.setattr(os, "link", fail)
    with pytest.raises(OSError, match="disk full"):
        DecisionStore(tmp_path)
    assert store.path.read_bytes() == before
    assert sorted(tmp_path.iterdir()) == [store.path, tmp_path / "decisions.sqlite3-writer"]


def test_missing_source_and_failed_restore(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        DecisionStore.backup(tmp_path, tmp_path / "backup")
    assert not list(tmp_path.iterdir())
    DecisionStore(tmp_path)
    snapshot = DecisionStore.backup(tmp_path, tmp_path)
    folder = tmp_path / "new"
    monkeypatch.setattr("shutil.copyfileobj", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="SHA-256"):
        DecisionStore.restore(snapshot, folder)
    assert not folder.exists()
