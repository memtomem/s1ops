"""One side of a Docker Desktop mount writes a monitor store. File locks do not reach the other side, so
the other one is played here by its name (`this_side`) and by a journal whose writer holds no lock."""

from __future__ import annotations

import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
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


def _groups_of(n: int, item: int) -> list[dict]:
    return [build_record(item_id=f"i{item}", question_id=f"q{g:03}", primitive="noul", model_requested="m",
                         model_served="m", dataset="d", answer={"p": 0.8}, latency_ms=5) for g in range(n)]


@pytest.fixture
def written_midway(tmp_path, side, monkeypatch):
    """A store of 200 groups, read from the other side, and two revisions of it to swap in place, with no
    lock taken: the later one lands after the reader's first group."""
    store = DecisionStore(tmp_path / "s")
    store.sync(_groups_of(200, 0))
    earlier = store.path.read_bytes()
    for item in range(1, 31):  # past 20 answers a group, the p95 rank of the new count is not in the old index
        store.sync(_groups_of(200, item))
    later = store.path.read_bytes()
    with store.path.open("r+b") as f:
        f.write(earlier)
        f.truncate()
    side("Docker Desktop")
    writes = []
    real = store_module._groups

    def groups(*args):
        for i, group in enumerate(real(*args)):
            if i == 0 and not writes:
                writes.append(1)
                with store.path.open("r+b") as f:
                    f.write(later)
            yield group
    monkeypatch.setattr(store_module, "_groups", groups)
    return store, writes


def test_a_report_of_many_groups_is_of_one_revision(written_midway) -> None:
    store, writes = written_midway
    report = store.report(limit=200)
    assert writes and report["attempted"] == 200 * 31 and {g["answered"] for g in report["groups"]} == {31}


@pytest.mark.parametrize("format", ["json", "csv"])
def test_an_export_beside_a_writer_gives_the_caller_one_revision_once(written_midway, format) -> None:
    store, writes = written_midway
    out = io.StringIO()
    store.export_report(out, format)
    assert writes
    if format == "json":
        report = json.loads(out.getvalue())
        assert report["attempted"] == 200 * 31 and {g["answered"] for g in report["groups"]} == {31}
    else:
        rows = out.getvalue().split("\r\n")[1:-1]
        assert len(rows) == 200 and all(row.startswith('"31","6200",') for row in rows)


def test_an_export_that_never_finds_a_quiet_moment_leaves_the_stream_empty(written_midway, monkeypatch) -> None:
    store, _ = written_midway
    monkeypatch.setattr(snapshots, "WAIT", 0)
    monkeypatch.setattr(store_module, "written_since", lambda seen, where: True)
    for export in (store.export_report, store.export_records):
        out = io.StringIO()
        with pytest.raises(StoreError, match="written while it was read") as caught:
            export(out)
        assert caught.value.kind == "busy" and out.getvalue() == ""


def test_an_error_of_a_read_that_was_spoiled_is_busy_and_any_other_is_itself(tmp_path, side) -> None:
    store = DecisionStore(tmp_path)
    store.sync([_row(1)])
    side("Docker Desktop")
    with pytest.raises(TypeError, match="mine"):
        with store._transaction():
            raise TypeError("mine")
    with pytest.raises(StoreError) as caught:
        with store._transaction():
            with store.path.open("r+b") as f:
                f.seek(24)
                f.write(b"\x7f\0\0\0")
            raise TypeError("of two revisions")
    assert caught.value.kind == "busy" and isinstance(caught.value.__cause__, TypeError)


def test_a_torn_page_after_a_long_wait_is_still_asked_again(tmp_path, side, monkeypatch) -> None:
    store = DecisionStore(tmp_path)
    side("Docker Desktop")
    clock = [0.0]
    monkeypatch.setattr(store_module.time, "monotonic", lambda: clock[0])
    calls = []

    @store_module._reread
    def read(self):
        calls.append(1)
        if len(calls) == 1:
            clock[0] = 5.0  # it waited this long for a write, then met the page
        if len(calls) < 3 or damaged:
            clock[0] += 1.4
            error = StoreError("unusable", "malformed")
            error.sqlite_errorname = "SQLITE_CORRUPT"
            raise error
        return "read"
    damaged = False
    assert read(store) == "read"
    damaged, calls[:] = True, []
    with pytest.raises(StoreError, match="malformed"):
        read(store)
    assert len(calls) == 4  # 0, 1.4, 2.8 and 4.2 seconds after the first


def test_the_caller_s_stream_error_reaches_the_other_side_s_caller(tmp_path, side) -> None:
    store = DecisionStore(tmp_path)
    store.sync([_row(1)])
    side("Docker Desktop")

    class Broken:
        def write(self, text):
            raise sqlite3.OperationalError("mine")
    with pytest.raises(sqlite3.OperationalError, match="^mine$") as caught:
        store.export_records(Broken())
    assert not isinstance(caught.value, StoreError)


def _locked_out(path) -> bool:
    """Whether another process of this side is kept from writing: a lock never stops its own process."""
    code = ("import sqlite3, sys\ndb = sqlite3.connect(sys.argv[1], timeout=0, isolation_level=None)\n"
            "try: db.execute('BEGIN EXCLUSIVE')\nexcept sqlite3.OperationalError as e:\n"
            "    if e.sqlite_errorname != 'SQLITE_BUSY': raise\n    print('locked')")
    return subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, check=True).stdout == "locked\n"


@pytest.mark.parametrize("claimed", [True, False])
def test_a_read_of_this_side_keeps_the_locks_of_the_others_in_its_process(tmp_path, side, claimed) -> None:
    """Closing the file would drop them all: they belong to the process, not to the descriptor."""
    store = DecisionStore(tmp_path)
    if claimed:
        store.sync([_row(1)])
    with store._transaction():
        store.report()
        store.export_records(io.StringIO())
        DecisionStore(tmp_path)
        assert _locked_out(store.path)
    assert not _locked_out(store.path)


@pytest.mark.parametrize("call, refusal", [
    ("verify", "^Backup filename or SHA-256 mismatch$"), ("restore", "^Backup filename or SHA-256 mismatch$"),
    ("import", "^Choose csv or jsonl$"),
])
def test_a_store_s_own_database_given_as_a_backup_or_an_import_keeps_its_locks(tmp_path, side, call, refusal) -> None:
    """Each call would open and close the file, were its name not checked first."""
    store, other = DecisionStore(tmp_path / "s"), DecisionStore(tmp_path / "o")
    store.sync([_row(1)])
    with store._transaction(write=True):
        with pytest.raises(ValueError, match=refusal):
            if call == "verify":
                DecisionStore.verify_backup(store.path)
            elif call == "restore":
                DecisionStore.restore(store.path, tmp_path / "back")
            else:
                other.import_file(store.path)
        assert _locked_out(store.path)
    assert not _locked_out(store.path) and not (tmp_path / "back").exists()


def test_an_import_still_follows_a_link_to_a_file_of_another_name(tmp_path, side) -> None:
    """A dataset cache keeps its files under hashes, behind links that carry the names."""
    store = DecisionStore(tmp_path / "s")
    blob = tmp_path / "0f3a"
    blob.write_text(json.dumps(_row(1)) + "\n", encoding="utf-8")
    (tmp_path / "rows.JSONL").symlink_to(blob)
    assert store.import_file(tmp_path / "rows.JSONL").inserted == 1


def test_a_backup_keeps_its_lock_through_a_read_in_its_process(tmp_path, side, monkeypatch) -> None:
    store = DecisionStore(tmp_path / "s")
    real, held = snapshots.connection, []

    @contextmanager
    def reading_meanwhile(target, **options):
        with real(target, **options) as db:
            if str(target).endswith(".partial"):  # the copy is about to start, under the reader's lock
                store.report()
                held.append(_locked_out(store.path))
            yield db
    monkeypatch.setattr(snapshots, "connection", reading_meanwhile)
    DecisionStore.backup(tmp_path / "s", tmp_path / "b")
    assert held == [True]


def test_a_first_write_of_the_other_side_during_a_read_is_noticed(tmp_path, side) -> None:
    store = DecisionStore(tmp_path)
    with pytest.raises(StoreError, match="written while it was read") as caught:
        with store._transaction():
            (tmp_path / "decisions.sqlite3-writer").write_text("Docker Desktop\n")
    assert caught.value.kind == "busy"


def test_a_first_write_of_this_side_during_a_read_spoils_nothing(tmp_path, side) -> None:
    store = DecisionStore(tmp_path)
    with store._transaction() as db:
        snapshots.claim(tmp_path)  # its write waits for this read's lock
        assert db.execute("SELECT attempted FROM totals").fetchone()[0] == 0


def test_a_lock_after_a_take_over_waits_for_an_opening_that_began_before(tmp_path, side) -> None:
    store = DecisionStore(tmp_path / "s")
    store.sync([_row(1)])
    side("Docker Desktop")
    DecisionStore.take_over(tmp_path / "s")
    for call in (lambda: store.sync([_row(2)]), store.report, lambda: store.backup(tmp_path / "s", tmp_path / "b")):
        with snapshots._opening:
            done = threading.Thread(target=call)
            done.start()
            done.join(0.3)
            assert done.is_alive()
        done.join()
    assert store.report()["attempted"] == 2


def test_a_journal_of_a_write_that_touched_no_page_keeps_nobody_out(tmp_path, side) -> None:
    """A writer killed before it synced its journal: the header is still zeros, and SQLite ignores it too."""
    store = DecisionStore(tmp_path)
    store.sync([_row(1)])
    journal = tmp_path / "decisions.sqlite3-journal"
    journal.write_bytes(bytes(4616))
    side("Docker Desktop")
    assert DecisionStore(tmp_path).report()["attempted"] == 1 and journal.exists()
    side("macOS")
    assert store.sync([_row(2)]).total == 2 and not journal.exists()


def test_a_file_that_cannot_be_read_any_more_is_a_store_error(tmp_path, side) -> None:
    store = DecisionStore(tmp_path)
    store.sync([_row(1)])
    side("Docker Desktop")
    with pytest.raises(StoreError) as caught:
        with store._transaction():
            store.path.rename(tmp_path / "moved")
    assert caught.value.kind == "unusable" and isinstance(caught.value.__cause__, FileNotFoundError)


def test_a_wrong_format_is_said_even_while_the_other_side_writes(tmp_path, side) -> None:
    store = DecisionStore(tmp_path)
    _cut_write(store)
    side("Docker Desktop")
    with pytest.raises(ValueError, match="Choose csv or json"):
        store.export_report(io.StringIO(), "xml")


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
