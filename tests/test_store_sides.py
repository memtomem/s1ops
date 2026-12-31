"""One side of a Docker Desktop mount writes a monitor store. File locks do not reach the other side, so
the other one is played here by its name (`this_side`) and by a journal whose writer holds no lock."""

from __future__ import annotations

import os
import shutil
import sqlite3
import threading
import time
from contextlib import contextmanager

import pytest

from s1ops import DecisionStore, StoreError
from s1ops.cli import main as cli_main
from s1ops.contracts import snapshots
from s1ops.contracts import store as store_module
from s1ops.contracts.records import build_record

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the store is POSIX only")


def _row(i: int) -> dict:
    return build_record(item_id=f"i{i}", question_id="q", primitive="noul", model_requested="m", model_served="m",
                        dataset="d", answer={"p": 0.8})


@pytest.fixture
def side(monkeypatch):
    def become(name: str) -> None:
        monkeypatch.setattr(snapshots, "this_side", lambda: name)
        monkeypatch.setattr(store_module, "this_side", lambda: name)
    become("macOS")
    return become


def _cut_write(store: DecisionStore) -> bytes:
    """Leave the store as the other side sees it in the middle of a write: changed pages, and the journal
    that would undo them, with no lock on either."""
    directory = store.path.parent
    live = directory / "live"
    live.mkdir()
    shutil.copy(store.path, live / "db")
    db = sqlite3.connect(live / "db", isolation_level=None)
    db.execute("PRAGMA cache_size=1")
    db.execute("BEGIN IMMEDIATE")
    db.execute("CREATE TABLE filler(x)")
    db.executemany("INSERT INTO filler VALUES(?)", [("x" * 3000,)] * 200)
    pages, journal = (live / "db").read_bytes(), (live / "db-journal").read_bytes()
    db.execute("ROLLBACK")
    db.close()
    store.path.write_bytes(pages)
    (directory / "decisions.sqlite3-journal").write_bytes(journal)
    return pages


def test_opening_and_reading_claim_nothing_and_the_first_write_does(tmp_path, side) -> None:
    store = DecisionStore(tmp_path)
    store.report()
    assert [p.name for p in tmp_path.iterdir()] == ["decisions.sqlite3"]
    side("Docker Desktop")
    DecisionStore(tmp_path).sync([_row(1)])
    assert snapshots.writer_of(tmp_path) == "Docker Desktop"


def test_the_other_side_reads_but_cannot_write(tmp_path, side) -> None:
    DecisionStore(tmp_path).sync([_row(1)])
    side("Docker Desktop")
    other = DecisionStore(tmp_path)
    before = other.path.read_bytes()
    with pytest.raises(StoreError, match="written from macOS, and this process runs on Docker Desktop") as caught:
        other.sync([_row(2)])
    assert caught.value.kind == "other_writer"
    assert other.report()["attempted"] == 1 and other.path.read_bytes() == before


def test_take_over_moves_the_writer(tmp_path, side) -> None:
    first = DecisionStore(tmp_path)
    first.sync([_row(1)])
    side("Docker Desktop")
    DecisionStore.take_over(tmp_path)
    assert DecisionStore(tmp_path).sync([_row(2)]).total == 2
    side("macOS")
    with pytest.raises(StoreError, match="written from Docker Desktop"):
        first.sync([_row(3)])


def test_two_sides_that_claim_at_once_leave_one_writer(tmp_path, side, monkeypatch) -> None:
    store = DecisionStore(tmp_path)
    real = snapshots.writer_of
    seen = []

    def late(directory):
        if not seen:  # the other side claims between this look and the link
            seen.append(1)
            (directory / "decisions.sqlite3-writer").write_text("Docker Desktop\n")
            return None
        return real(directory)
    monkeypatch.setattr(snapshots, "writer_of", late)
    with pytest.raises(StoreError, match="written from Docker Desktop"):
        store.sync([_row(1)])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["decisions.sqlite3", "decisions.sqlite3-writer"]


@pytest.mark.parametrize("claimed", [True, False])
def test_a_reader_never_undoes_a_write_in_progress(tmp_path, side, monkeypatch, claimed) -> None:
    store = DecisionStore(tmp_path)
    if claimed:
        store.sync([_row(1)])
    pages = _cut_write(store)
    side("Docker Desktop")
    monkeypatch.setattr(snapshots, "WAIT", 0.1)
    for read in (store.report, store.datasets, lambda: DecisionStore(tmp_path)):
        with pytest.raises(StoreError) as caught:
            read()
        assert caught.value.kind == "busy"
    assert store.path.read_bytes() == pages and (tmp_path / "decisions.sqlite3-journal").exists()


def test_an_unclaimed_store_cut_short_says_how_to_repair_it_and_that_repairs_it(tmp_path, side, monkeypatch) -> None:
    store = DecisionStore(tmp_path)  # as 0.28.0 left it: no note of a writer
    _cut_write(store)
    monkeypatch.setattr(snapshots, "WAIT", 0.1)
    with pytest.raises(StoreError, match="take_over"):
        DecisionStore(tmp_path)
    DecisionStore.take_over(tmp_path)
    assert DecisionStore(tmp_path).sync([_row(1)]).total == 1


def test_only_the_writing_side_backs_up(tmp_path, side) -> None:
    store = DecisionStore(tmp_path / "s")
    side("Docker Desktop")
    assert DecisionStore.backup(tmp_path / "s", tmp_path / "unclaimed")
    side("macOS")
    store.sync([_row(1)])
    side("Docker Desktop")
    with pytest.raises(StoreError, match="Back it up from macOS") as caught:
        DecisionStore.backup(tmp_path / "s", tmp_path / "other")
    assert caught.value.kind == "other_writer" and not (tmp_path / "other").exists()


def test_a_first_write_of_the_other_side_during_a_backup_refuses_the_copy(tmp_path, side, monkeypatch) -> None:
    DecisionStore(tmp_path / "s")
    real = snapshots._scratch

    @contextmanager
    def claimed_meanwhile(folder):
        with real(folder) as temp:
            (tmp_path / "s" / "decisions.sqlite3-writer").write_text("Docker Desktop\n")
            yield temp
    monkeypatch.setattr(snapshots, "_scratch", claimed_meanwhile)
    with pytest.raises(StoreError, match="could mix two revisions"):
        DecisionStore.backup(tmp_path / "s", tmp_path / "torn")
    assert not list((tmp_path / "torn").iterdir())


def test_a_creation_that_was_killed_says_which_name_to_delete_and_deletes_none(tmp_path, side) -> None:
    store = DecisionStore(tmp_path)
    left = tmp_path / "tmp123.partial"
    os.link(store.path, left)
    with pytest.raises(ValueError, match="ends in .partial: delete that name"):
        DecisionStore(tmp_path)
    left.unlink()
    assert DecisionStore(tmp_path).sync([_row(1)]).total == 1


def test_a_writer_note_that_is_no_file_is_refused(tmp_path, side) -> None:
    store = DecisionStore(tmp_path)
    note = tmp_path / "decisions.sqlite3-writer"
    (tmp_path / "elsewhere").write_text("macOS\n")
    note.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(StoreError) as caught:
        store.sync([_row(1)])
    assert caught.value.kind == "unusable"
    note.unlink()
    os.mkfifo(note)
    with pytest.raises(StoreError, match="not a regular file"):
        store.sync([_row(1)])
    note.unlink()
    note.mkdir()
    with pytest.raises(StoreError, match="not a regular file"):
        store.report()
    with pytest.raises(StoreError) as caught:  # and it cannot be replaced
        DecisionStore.take_over(tmp_path)
    assert caught.value.kind == "unusable"


def test_a_directory_that_takes_no_note_is_a_store_error(tmp_path, side, monkeypatch) -> None:
    store = DecisionStore(tmp_path)

    def full(*args):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(snapshots.os, "link", full)
    with pytest.raises(StoreError, match="No space left") as caught:
        store.sync([_row(1)])
    assert caught.value.kind == "unusable" and isinstance(caught.value.__cause__, OSError)


def test_a_reader_waits_for_the_write_to_end(tmp_path, side) -> None:
    store = DecisionStore(tmp_path)
    store.sync([_row(1)])
    whole = store.path.read_bytes()
    _cut_write(store)
    side("Docker Desktop")

    def finish() -> None:
        time.sleep(0.3)
        with store.path.open("r+b") as f:  # in place, as SQLite writes: the file is never empty
            f.write(whole)
            f.truncate()
        (tmp_path / "decisions.sqlite3-journal").unlink()
    writer = threading.Thread(target=finish)
    writer.start()
    assert store.report()["attempted"] == 1
    writer.join()


def test_the_writing_side_repairs_its_own_cut_write(tmp_path, side) -> None:
    store = DecisionStore(tmp_path)
    store.sync([_row(1)])
    _cut_write(store)
    assert store.report()["attempted"] == 1
    assert not (tmp_path / "decisions.sqlite3-journal").exists()


def test_a_read_that_a_write_landed_in_is_asked_again(tmp_path, side) -> None:
    store = DecisionStore(tmp_path)
    store.sync([_row(1)])
    side("Docker Desktop")
    taken = []

    @store_module._reread
    def read(self):
        with self._transaction() as db:
            n = db.execute("SELECT attempted FROM totals").fetchone()[0]
            if not taken:
                taken.append(n)
                copy = tmp_path / "copy"
                shutil.copy(self.path, copy)
                with sqlite3.connect(copy) as other:
                    other.execute("UPDATE totals SET attempted=7")
                other.close()
                self.path.write_bytes(copy.read_bytes())  # no lock is taken, as from the other side
            return n
    assert read(store) == 7 and taken == [1]


@pytest.mark.parametrize("system,release,name", [
    ("Darwin", "27.2.0", "macOS"), ("Linux", "6.12.5-linuxkit", "Docker Desktop"), ("Linux", "6.8.0-generic", "Linux")])
def test_the_side_does_not_change_with_an_update(monkeypatch, system, release, name) -> None:
    class Uname:
        sysname = system
    Uname.release = release
    monkeypatch.setattr(snapshots.os, "uname", lambda: Uname)
    assert snapshots.this_side() == name


def test_the_backup_command_says_which_side_to_use(tmp_path, side, capsys) -> None:
    DecisionStore(tmp_path / "s")
    (tmp_path / "s" / "decisions.sqlite3-writer").write_text("Docker Desktop\n")
    assert cli_main(["store", "backup", str(tmp_path / "s"), str(tmp_path / "b")]) == 1
    assert "Back it up from Docker Desktop" in capsys.readouterr().err
