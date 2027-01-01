"""`DecisionStore` raises one error for a database it cannot use, and leaves the caller's own errors alone."""

from __future__ import annotations

import io
import json
import os
import sqlite3

import pytest

import s1
import s1ops
from s1ops import DecisionStore, StoreError
from s1ops.contracts import snapshots
from s1ops.contracts import store as store_module
from s1ops.contracts.records import build_record

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the store is POSIX only")


def _row(i: int, question: str = "q-0000000000000001") -> dict:
    return build_record(item_id=f"i{i}", question_id=question, primitive="noul", model_requested="m", model_served="m", dataset="d", answer={"p": 0.7})


@pytest.fixture
def store(tmp_path) -> DecisionStore:
    made = DecisionStore(tmp_path / "monitor")
    made.sync([_row(0), _row(1), _row(2, "q-0000000000000002")])
    return made


@pytest.fixture
def quick(store, monkeypatch):
    """A locked database is given up on at once rather than after ten seconds."""
    connect = sqlite3.connect
    db = connect(store.path)
    assert db.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)  # in WAL a reader blocks nobody
    db.close()
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, **{**k, "timeout": 0.05}))
    return connect


def _records(store: DecisionStore) -> list[str]:
    """Every record in the file, not a total kept beside them: a half-written import would show."""
    out = io.StringIO()
    store.export_records(out)
    return [json.loads(line)["item_id"] for line in out.getvalue().splitlines()]


UNTOUCHED = ["i0", "i1", "i2"]


def _is(error: StoreError, kind: str, *named: object) -> None:
    assert type(error) is StoreError and error.kind == kind
    assert all(str(name) in str(error) for name in named), str(error)
    cause = error.__cause__
    assert isinstance(cause, sqlite3.Error) and not isinstance(cause, StoreError)
    assert (error.sqlite_errorcode, error.sqlite_errorname) == (cause.sqlite_errorcode, cause.sqlite_errorname)


def test_it_is_exported_and_an_error_of_sqlite_s() -> None:
    assert s1.StoreError is s1ops.StoreError is snapshots.StoreError and "StoreError" in s1ops.__all__
    assert issubclass(StoreError, sqlite3.OperationalError) and not issubclass(StoreError, ValueError)


def test_a_damaged_database_is_unusable(store, tmp_path) -> None:
    store.path.write_bytes(b"not a database, " * 64)
    for call in (store.report, store.datasets, lambda: store.sync([_row(9)]), lambda: DecisionStore(tmp_path / "monitor"),
                 lambda: store.export_records(io.StringIO()), lambda: DecisionStore.backup(tmp_path / "monitor", tmp_path / "b")):
        with pytest.raises(StoreError, match="^monitor database cannot be used: ") as caught:
            call()
        _is(caught.value, "unusable", store.path)
    assert list((tmp_path / "b").iterdir()) == []


def test_a_database_held_by_another_process_is_busy(store, tmp_path, quick) -> None:
    other = quick(store.path, isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    for call in (store.report, lambda: store.sync([_row(9)]), lambda: DecisionStore.backup(tmp_path / "monitor", tmp_path / "b")):
        with pytest.raises(StoreError, match="^monitor database is busy: .*database is locked.*try again") as caught:
            call()
        _is(caught.value, "busy", store.path)
    other.close()
    assert _records(store) == UNTOUCHED


def test_a_reader_that_blocks_the_commit_makes_it_busy_and_nothing_is_written(store, quick) -> None:
    """The write begins and runs; only its commit needs the file to itself."""
    reader = quick(store.path, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM decisions").fetchone()
    taken = []
    with pytest.raises(StoreError) as caught:
        store.sync(taken.append(i) or _row(i) for i in (7, 8))
    _is(caught.value, "busy", store.path)
    assert taken == [7, 8]
    reader.close()
    assert _records(store) == UNTOUCHED


@pytest.mark.parametrize("name, kind", [
    ("SQLITE_BUSY", "busy"), ("SQLITE_BUSY_SNAPSHOT", "busy"), ("SQLITE_LOCKED_SHAREDCACHE", "busy"), ("SQLITE_FULL", "unusable"), (None, "unusable"),
])
def test_the_kind_goes_by_sqlite_s_code(name, kind) -> None:
    error = sqlite3.OperationalError("why")
    if name:
        error.sqlite_errorname, error.sqlite_errorcode = name, 5
    with pytest.raises(StoreError) as caught, snapshots.store_errors("a file"):
        raise error
    assert (caught.value.kind, caught.value.__cause__) == (kind, error) and "a file" in str(caught.value)
    assert getattr(caught.value, "sqlite_errorname", None) == name
    assert [hasattr(caught.value, a) for a in ("sqlite_errorcode", "sqlite_errorname")] == [name is not None] * 2


def test_a_damaged_snapshot_with_its_right_name_is_unusable_and_not_restored(tmp_path) -> None:
    raw = tmp_path / "raw"
    raw.write_bytes(b"not a database, " * 64)
    snapshot = raw.rename(tmp_path / snapshots._name(2, snapshots._digest(raw)))
    snapshot.chmod(0o600)
    for call in (lambda: DecisionStore.verify_backup(snapshot), lambda: DecisionStore.restore(snapshot, tmp_path / "back")):
        with pytest.raises(StoreError) as caught:
            call()
        _is(caught.value, "unusable", snapshot)
    assert not (tmp_path / "back").exists()


class _Failing(sqlite3.Connection):
    """A connection whose named steps fail; `steps` is set by each test."""

    steps: tuple[str, ...] = ()

    def execute(self, sql, *args):
        if any(sql.startswith(step) for step in self.steps):
            raise sqlite3.OperationalError(f"disk I/O error in {sql.split()[0]}")
        return super().execute(sql, *args)

    def backup(self, *args, **kwargs):
        if "backup" in self.steps:
            raise sqlite3.OperationalError("disk I/O error")
        super().backup(*args, **kwargs)

    def close(self):
        super().close()
        if "close" in self.steps:
            raise sqlite3.OperationalError("cannot close")


@pytest.fixture
def failing(monkeypatch):
    connect = sqlite3.connect

    def fail(*steps: str) -> None:
        kind = type("Failing", (_Failing,), {"steps": steps})
        monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, **{**k, "factory": kind}))

    return fail


def test_a_failed_copy_names_both_files_and_a_failed_look_at_the_copy_names_that(store, tmp_path, failing) -> None:
    failing("backup")
    with pytest.raises(StoreError, match="or its copy in") as caught:
        DecisionStore.backup(tmp_path / "monitor", tmp_path / "b")
    assert str(store.path) in str(caught.value) and str(tmp_path / "b") in str(caught.value)
    failing("PRAGMA integrity_check")  # of the copy
    with pytest.raises(StoreError, match="cannot be used: the copy of .* in "):
        DecisionStore.backup(tmp_path / "monitor", tmp_path / "b")
    assert list((tmp_path / "b").iterdir()) == []


def test_a_copy_that_cannot_be_opened_is_not_blamed_on_the_store(store, tmp_path, monkeypatch) -> None:
    connect = sqlite3.connect

    def no_copy(target, *args, **kwargs):
        if str(target).endswith(".partial"):
            raise sqlite3.OperationalError("unable to open database file")
        return connect(target, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", no_copy)
    with pytest.raises(StoreError, match="cannot be used: the copy of .*unable to open"):
        DecisionStore.backup(tmp_path / "monitor", tmp_path / "b")


def test_an_upgrade_whose_backup_fails_leaves_the_old_store(tmp_path, failing) -> None:
    path = tmp_path / "decisions.sqlite3"
    db = sqlite3.connect(path)
    path.chmod(0o600)
    db.executescript("""PRAGMA application_id=1395737668; PRAGMA user_version=1;
        CREATE TABLE totals(id,revision,attempted,failed,labeled,groups_count,updated_at); INSERT INTO totals VALUES(1,0,0,0,0,0,NULL);
        CREATE TABLE decisions(id INTEGER PRIMARY KEY,payload,latency); CREATE TABLE groups_data(id);""")
    db.close()
    before = path.read_bytes()
    failing("backup")
    with pytest.raises(StoreError, match="or its copy in") as caught:
        DecisionStore(tmp_path)
    assert type(caught.value.__cause__) is sqlite3.OperationalError
    assert path.read_bytes() == before and sorted(tmp_path.iterdir()) == [path, tmp_path / "decisions.sqlite3-writer"]


def test_an_error_that_already_names_a_file_is_not_wrapped_again() -> None:
    """An upgrade makes its backup inside the store's own transaction."""
    with pytest.raises(StoreError) as caught, snapshots.store_errors("outer"), snapshots.store_errors("inner"):
        raise sqlite3.OperationalError("why")
    assert "inner" in str(caught.value) and "outer" not in str(caught.value) and type(caught.value.__cause__) is sqlite3.OperationalError


def test_the_first_failure_is_the_one_reported(store, failing) -> None:
    failing("SELECT", "close")
    with pytest.raises(StoreError, match="disk I/O error in SELECT") as caught:
        store.report()
    assert any("cannot close" in note for note in caught.value.__cause__.__notes__)
    failing("close")
    with pytest.raises(StoreError, match="cannot close"):
        store.report()
    mine = sqlite3.OperationalError("mine")

    def rows():
        yield _row(7)
        raise mine

    with pytest.raises(sqlite3.OperationalError) as own:
        store.sync(rows())
    assert own.value is mine and any("cannot close" in note for note in mine.__notes__)


def test_an_interrupt_is_not_replaced_by_a_failing_close(store, monkeypatch) -> None:
    connect = sqlite3.connect

    class Broken(sqlite3.Connection):
        def close(self):
            super().close()
            raise OSError("cannot close")

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, **{**k, "factory": Broken}))

    def rows():
        yield _row(7)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        store.sync(rows())


def test_an_error_of_the_caller_s_rows_or_stream_is_the_caller_s(store) -> None:
    mine = sqlite3.DatabaseError("the caller's database")

    def rows():
        yield _row(7)
        raise mine

    class Stream(io.BytesIO):
        def readline(self, *args):
            line = super().readline(*args)
            if line:
                return line
            raise mine

    new = (json.dumps(_row(8)) + "\n").encode()
    for call in (lambda: store.sync(rows()), lambda: store.import_stream(Stream(new), "jsonl")):
        with pytest.raises(sqlite3.DatabaseError) as caught:
            call()
        assert caught.value is mine
        assert _records(store) == UNTOUCHED


class _Full:
    """An output that takes `room` writes and then fails with the caller's own error."""

    def __init__(self, room: int) -> None:
        self.room, self.text, self.error = room, [], sqlite3.OperationalError("the caller's database")

    def write(self, text: str) -> int:
        if len(self.text) == self.room:
            raise self.error
        self.text.append(text)
        return len(text)


@pytest.mark.parametrize("export", [
    lambda s, out: s.export_records(out), lambda s, out: s.export_report(out, "json"), lambda s, out: s.export_report(out, "csv"),
])
def test_an_error_of_the_caller_s_output_is_the_caller_s(store, export) -> None:
    whole, out = io.StringIO(), _Full(2)
    export(store, whole)
    with pytest.raises(sqlite3.OperationalError) as caught:
        export(store, out)
    assert caught.value is out.error and len(out.text) == 2 and whole.getvalue().startswith("".join(out.text))


def test_the_store_s_own_failure_between_two_rows_is_not_the_caller_s(store, monkeypatch) -> None:
    put, calls = store_module._put, []

    def second_fails(*args):
        calls.append(1)
        if len(calls) == 2:
            raise sqlite3.OperationalError("disk I/O error")
        return put(*args)

    monkeypatch.setattr(store_module, "_put", second_fails)
    with pytest.raises(StoreError, match="disk I/O error"):
        store.sync([_row(7), _row(8), _row(9)])
    assert _records(store) == UNTOUCHED


@pytest.mark.parametrize("format", ["json", "csv"])
def test_the_store_s_own_failure_between_two_groups_is_not_the_caller_s(store, monkeypatch, format) -> None:
    groups = store_module._groups

    def second_fails(*args):
        yield next(groups(*args))
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(store_module, "_groups", second_fails)
    with pytest.raises(StoreError, match="disk I/O error"):
        store.export_report(io.StringIO(), format)


def test_what_was_not_sqlite_s_stays_what_it_was(store) -> None:
    db = sqlite3.connect(store.path)
    db.execute("PRAGMA application_id=5")
    db.close()
    with pytest.raises(ValueError, match="Unrecognized decision store"):
        store.report()
    store.path.unlink()
    with pytest.raises(FileNotFoundError):
        store.report()


def test_the_command_and_the_monitor_say_what_they_said(store, tmp_path, capsys, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from s1ops.cli import main
    from s1ops.web import monitor

    app = monitor.create_monitor(tmp_path / "monitor")
    app.dependency_overrides[monitor._require_bridge] = lambda: None
    store.path.write_bytes(b"not a database, " * 64)
    answer = TestClient(app).get("/api/monitor/datasets")
    assert (answer.status_code, answer.json()) == (503, {"detail": "Store unavailable. Check disk space and retry."})
    assert main(["store", "backup", str(tmp_path / "monitor"), str(tmp_path / "b")]) == 1
    assert capsys.readouterr().err == "s1: Cannot read or copy the monitor database. Check integrity, locks and disk space.\n"


def test_the_monitor_does_not_start_on_a_damaged_store(store, tmp_path, capsys, monkeypatch) -> None:
    from s1ops.cli import main
    from s1ops.web import bridge

    monkeypatch.setattr(bridge, "DATA", (tmp_path / "monitor").resolve())  # where a container mounts its workspace
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("the server was started"))
    store.path.write_bytes(b"not a database" * 400)
    key = tmp_path / "bridge.key"
    key.write_text("ab" * 32)
    key.chmod(0o600)
    argv = ["web", "--monitor", "--workspace", str(tmp_path / "monitor"), "--bridge-key-file", str(key), "--host", "0.0.0.0"]
    assert main(argv) == 1
    assert capsys.readouterr().err == "s1: Cannot open the local decision store\n"
