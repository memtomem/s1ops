"""Incremental local storage and streaming import for Community decision records."""

import csv
import json
import os
import shutil
import sqlite3
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any, BinaryIO, NotRequired, TextIO, TypeVar, cast, overload

from ._validation import TypedDict, require_posix
from . import snapshots
from .snapshots import (StoreError, _scratch, backup, begin_beside_writer, check_file, claim, connection, let_openings_end,
                        restore, store_errors, take_over, this_side, verify_backup, writer_of, written_since)
from .collection import SyncResult, _check, _fills_label, _unique_fields
from .records import ANSWER_KEYS, Record, RecordError, build_record, parse_record

_Method = TypeVar("_Method", bound=Callable[..., Any])


_COLUMNS = {"schema", "trace_id", "item_id", "dataset", "question_id", "primitive", "model_requested",
            "model_served", "label", "error_code", "latency_ms", "split", "state_sha256",
            "p", "score", "choice", "probabilities", "confidence"}
_MAX_ROW = 1024 * 1024
_SCHEMA = (
    """CREATE TABLE totals (id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER, attempted INTEGER,
       failed INTEGER, labeled INTEGER, groups_count INTEGER, updated_at TEXT)""",
    "INSERT INTO totals VALUES (1,0,0,0,0,0,NULL)",
    """CREATE TABLE datasets (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,
       revision INTEGER DEFAULT 0, attempted INTEGER DEFAULT 0, failed INTEGER DEFAULT 0,
       labeled INTEGER DEFAULT 0, groups_count INTEGER DEFAULT 0, updated_at TEXT)""",
    """CREATE TABLE groups_data (id INTEGER PRIMARY KEY, dataset_id INTEGER NOT NULL,
       question_id TEXT, model_served TEXT, primitive TEXT, options TEXT,
       answered INTEGER DEFAULT 0, labeled INTEGER DEFAULT 0,
       correct INTEGER DEFAULT 0, measured INTEGER DEFAULT 0,
       UNIQUE(dataset_id,question_id,model_served,primitive))""",
    """CREATE TABLE decisions (id INTEGER PRIMARY KEY, identity TEXT NOT NULL UNIQUE,
       dataset_id INTEGER NOT NULL, group_id INTEGER, latency REAL, payload TEXT NOT NULL,
       trace_id TEXT, error_code TEXT, item_id TEXT NOT NULL, model TEXT NOT NULL)""",
    "CREATE INDEX durations ON decisions(group_id,latency) WHERE latency IS NOT NULL",
    "CREATE INDEX pages ON decisions(dataset_id,id)",
    "CREATE INDEX slow ON decisions(dataset_id,latency,id) WHERE latency IS NOT NULL",
    "CREATE INDEX errors ON decisions(dataset_id,error_code,id) WHERE error_code IS NOT NULL",
    "CREATE INDEX traces ON decisions(dataset_id,trace_id,id) WHERE trace_id IS NOT NULL",
    "CREATE INDEX dataset_groups ON groups_data(dataset_id,id)",
    "PRAGMA application_id=1395737668",
    "PRAGMA user_version=2",
)


class StoreSummary(TypedDict):
    """The counts over a store, or over one dataset, which `dataset` then names. `updated_at` is `None` before the
    first write."""

    revision: int
    attempted: int
    failed: int
    labeled: int
    groups_count: int
    updated_at: str | None
    dataset: NotRequired[str | None]


class StoreGroup(TypedDict):
    """One question answered by one model. `dataset` is there when the report covers a store of several datasets.

    `accuracy` is `None` without a labeled answer, `p95_ms` without a measured one."""

    question_id: str
    model_served: str
    primitive: str
    answered: int
    labeled: int
    correct: int
    measured: int
    dataset: NotRequired[str | None]
    accuracy: float | None
    p95_ms: float | None


class StoreReport(StoreSummary):
    """What `DecisionStore.report` returns: the counts, and one page of `groups`."""

    groups: list[StoreGroup]


class StoredDataset(TypedDict):
    """`id` is the number the other reads take as `dataset_id`."""

    id: int
    name: str | None


class StoreDatasets(TypedDict):
    """What `DecisionStore.datasets` returns: at most 100 `items`, and whether there are `more` after them."""

    items: list[StoredDataset]
    more: bool


class AnalysisBin(TypedDict):
    """The calls of one tenth of the confidence scale: `bucket` 0 to 9, or -1 for the failed calls."""

    bucket: int
    calls: int
    labeled: int
    correct: int
    accepted: int
    mistakes: int
    reviewed: int


class AnalysisPeriod(TypedDict):
    """The calls of one window, and the same counts by confidence in `bins`. A call's answer here is its most probable
    option and its confidence that probability, whatever the record's `choice` and `confidence` say. `accepted` calls
    have a confidence of at least the threshold; of those, `reviewed` have a label and `mistakes` one that differs
    from the answer.
    `start` (included) and `end` (not included) are Unix seconds, `None` when no window was asked for."""

    calls: int
    labeled: int
    correct: int
    accepted: int
    mistakes: int
    reviewed: int
    start: int | None
    end: int | None
    bins: list[AnalysisBin]


class StoreAnalysis(TypedDict):
    """What `DecisionStore.analysis` returns. `previous` is `None` when no window was asked for; `unknown` counts the
    matching calls stored without a time of arrival, which no window holds."""

    through: int
    revision: int
    unknown: int
    current: AnalysisPeriod
    previous: AnalysisPeriod | None


class LoggedCall(TypedDict):
    """One call of `StoreLogs`. `model` is the one that answered, or for a failed call the one asked."""

    id: int
    item_id: str
    model: str
    error_code: str | None
    latency: float | None
    trace_id: str | None


class StoreLogs(TypedDict):
    """What `DecisionStore.logs` returns: a page of at most 25 `rows` of the `total` that match. Give `through` back
    with the next `offset`, so calls that arrive meanwhile do not move the pages."""

    rows: list[LoggedCall]
    total: int
    through: int


class TraceStep(TypedDict):
    """One call of `StoreTrace`: its `id`, and those of its record's fields listed here that the record has.
    A number is as the record holds it, so one declared `float` may be an `int`."""

    id: int
    item_id: str
    question_id: str
    primitive: str
    model_requested: str
    model_served: str | None
    error_code: NotRequired[str]
    latency_ms: NotRequired[float]
    choice: NotRequired[str]
    score: NotRequired[float]
    p: NotRequired[float]
    confidence: NotRequired[float]
    label: NotRequired[bool | int | str | None]


class StoreTrace(TypedDict):
    """What `DecisionStore.trace` returns: a page of at most 25 `steps` of the `total`. `trace_id` is `None` for a
    call that has none and stands alone."""

    trace_id: str | None
    total: int
    failed: int
    steps: list[TraceStep]


def _dataset(db: sqlite3.Connection, ident: int) -> sqlite3.Row:
    result = db.execute("SELECT * FROM datasets WHERE id=?", (ident,)).fetchone()
    if result is None:
        raise LookupError("Unknown dataset")
    return result


def _upgrade(db: sqlite3.Connection) -> None:
    """Rebuild from the prior canonical stream in the same exclusive write transaction."""
    before = _summary(db)
    db.execute("ALTER TABLE decisions RENAME TO original")
    db.execute("DROP INDEX durations")
    db.execute("DROP TABLE groups_data")
    db.execute("DROP TABLE totals")
    for sql in _SCHEMA:
        db.execute(sql)
    _prepare_analysis(db)
    for row in db.execute("SELECT payload FROM original ORDER BY id"):
        _put(db, _check(parse_record(json.loads(row[0]))), before["revision"])
    counts = db.execute("""SELECT coalesce(sum(attempted),0), coalesce(sum(failed),0),
                           coalesce(sum(labeled),0), coalesce(sum(groups_count),0) FROM datasets""").fetchone()
    if tuple(counts[:3]) != (before["attempted"], before["failed"], before["labeled"]):
        raise ValueError("Decision counts differ during upgrade")
    db.execute("UPDATE totals SET revision=?,attempted=?,failed=?,labeled=?,groups_count=?,updated_at=?",
               (before["revision"], *counts, before["updated_at"]))
    db.execute("UPDATE datasets SET updated_at=?", (before["updated_at"],))
    db.execute("DROP TABLE original")


def _csv_row(header: list[str], values: list[str]) -> dict:
    if len(header) != len(values):
        raise ValueError
    data: dict[str, Any] = {key: value for key, value in zip(header, values) if value != ""}
    if data.pop("schema", "s1-record/1") != "s1-record/1":
        raise ValueError
    primitive = data.setdefault("primitive", "noul")
    served = data.setdefault("model_served", None)
    data.setdefault("model_requested", served)
    for key in ("p", "confidence", "latency_ms"):
        if key in data:
            data[key] = float(data[key])
    if "score" in data:
        try:
            data["score"] = int(data["score"])  # exact, where a float past 2**53 is not
        except ValueError:
            data["score"] = float(data["score"])
    if "probabilities" in data:
        data["probabilities"] = json.loads(data["probabilities"], object_pairs_hook=_unique_fields)
    if "label" in data:
        if primitive == "noul":
            data["label"] = {"true": True, "1": True, "false": False, "0": False}[data["label"].lower()]
        elif primitive == "score":
            data["label"] = int(data["label"])
    if served is not None:
        data["answer"] = {key: data.pop(key) for key in ANSWER_KEYS[primitive]}
    return build_record(**data)


def _given(rows: Iterable, theirs: list[BaseException]) -> Iterator:
    """The caller's rows. Taking the next one runs the caller's code, which may read a SQLite database
    of its own: an error of that one is noted in `theirs`, so it is not taken for the store's."""
    rows = iter(rows)
    while True:
        try:
            row = next(rows)
        except StopIteration:
            return
        except sqlite3.Error as error:
            theirs.append(error)
            raise
        yield row


class _Output:
    """The caller's stream, for `write` alone, with its errors noted as in `_given`."""

    def __init__(self, stream: TextIO, theirs: list[BaseException]) -> None:
        self._write, self._theirs = stream.write, theirs

    def write(self, text: str) -> int:
        try:
            return self._write(text)
        except sqlite3.Error as error:
            self._theirs.append(error)
            raise


_FORMATS = ("csv", "jsonl")


def _rows(source: BinaryIO, format: str) -> Iterator[tuple[int, dict]]:
    if format not in _FORMATS:
        raise ValueError("Choose csv or jsonl")
    header = None
    number = 0
    while raw := source.readline(_MAX_ROW + 1):
        number += 1
        if len(raw) > _MAX_ROW:
            raise RecordError(number, "Record exceeds 1 MiB")
        try:
            text = raw.decode("utf-8-sig" if number == 1 else "utf-8")
            if not text.strip():
                continue
            if format == "jsonl":
                row = json.loads(text, object_pairs_hook=_unique_fields)
            else:
                fields = next(csv.reader([text], strict=True))
                if header is None:
                    if (len(set(fields)) != len(fields) or not set(fields) <= _COLUMNS
                            or not {"item_id", "question_id", "model_served"} <= set(fields)):
                        raise ValueError
                    header = fields
                    continue
                row = _csv_row(header, fields)
        except (csv.Error, KeyError, ValueError, TypeError, OverflowError, RecursionError):
            raise RecordError(number, "Check UTF-8, column names, field count and data types") from None
        yield number, row


def _csv_safe(value: Any) -> Any:
    if isinstance(value, str) and (value.lstrip().startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠"))
                                   or value.startswith(("\r", "\n", "\t"))):
        return "'" + value
    return value


def _key(r: Record) -> str:
    return json.dumps([r.item, r.question_id, r.primitive, r.model_served,
                       r.model_requested if r.model_served is None else None])


def _scores(record: Record):
    if not record.probs:
        return None, None
    best = max(range(len(record.probs)), key=record.probs.__getitem__)
    return record.probs[best], None if record.label is None else int(record.classes[best] == record.label)


def _prepare_analysis(db):
    # Additive v2 extension. Old rows have no trustworthy per-call ingestion clock.
    if "received" not in {r[1] for r in db.execute("PRAGMA table_info(decisions)")}:
        for col in ("received INTEGER", "confidence REAL", "hit INTEGER"):
            db.execute("ALTER TABLE decisions ADD COLUMN " + col)
        db.execute("CREATE INDEX intervals ON decisions(dataset_id,received,confidence,hit,latency,error_code)")
        db.execute("CREATE INDEX unscored ON decisions(id) WHERE group_id IS NOT NULL AND confidence IS NULL")
        # A pre-0.22 SDK may fill a label without knowing about these columns.
        db.execute("""CREATE TRIGGER invalidate_score AFTER UPDATE OF payload ON decisions
                      WHEN NEW.hit IS OLD.hit AND NEW.payload != OLD.payload
                      BEGIN UPDATE decisions SET confidence=NULL WHERE id=NEW.id; END""")
    while True:
        rows = db.execute("""SELECT id,payload FROM decisions WHERE group_id IS NOT NULL
                             AND confidence IS NULL LIMIT 64""").fetchall()
        if not rows:
            return
        for row in rows:
            conf, hit = _scores(_check(parse_record(json.loads(row["payload"]))))
            if conf is None:
                raise ValueError("Invalid stored prediction")
            db.execute("UPDATE decisions SET confidence=?,hit=? WHERE id=?", (conf, hit, row["id"]))


def _create(path: Path) -> None:
    """A new store appears whole. Two sides may open one directory at once, and neither waits for the
    other's lock, so the tables are never made in the file both of them see."""
    with _scratch(path.parent) as temp:
        with store_errors(path), connection(temp, isolation_level=None) as db:
            db.execute("BEGIN IMMEDIATE")
            for statement in _SCHEMA:
                db.execute(statement)
            db.execute("COMMIT")
            db.row_factory = sqlite3.Row
            _prepare_analysis(db)
        try:
            os.link(temp, path)
        except FileExistsError:
            pass


def _identity(db: sqlite3.Connection) -> tuple[int, int]:
    return db.execute("PRAGMA application_id").fetchone()[0], db.execute("PRAGMA user_version").fetchone()[0]


def _prepared(db: sqlite3.Connection) -> bool:
    """Whether opening this store has nothing to write."""
    if _identity(db) != (1395737668, 2):
        return False
    if "received" not in {r[1] for r in db.execute("PRAGMA table_info(decisions)")}:
        return False
    return not db.execute("SELECT 1 FROM decisions WHERE group_id IS NOT NULL AND confidence IS NULL LIMIT 1").fetchone()


_BUCKET = "CASE WHEN confidence IS NULL THEN -1 ELSE min(9,cast(confidence*10 AS INTEGER)) END"


def _filters(dataset_id, through, search, failed, min_ms, start=None, end=None, bucket=None):
    clauses = ["dataset_id=?", "id<=?"]
    params = [dataset_id, through]
    if failed:
        clauses.append("error_code IS NOT NULL")
    if min_ms is not None:
        clauses.append("latency>=?")
        params.append(min_ms)
    if search:
        columns = ("item_id", "model", "error_code", "trace_id")
        clauses.append("(" + " OR ".join(f"instr(lower({c}),lower(?))" for c in columns) + ")")
        params.extend([search] * len(columns))
    if start is not None:
        clauses.append("received>=? AND received<?")
        params.extend([start, end])
    if bucket is not None:
        clauses.append(_BUCKET + "=?")
        params.append(bucket)
    return " AND ".join(clauses), params


def _period(db: sqlite3.Connection, filters: tuple[int, int, str, bool, float | None], threshold: float,
            start: int | None = None, end: int | None = None) -> AnalysisPeriod:
    where, args = _filters(*filters, start, end)
    rows = db.execute(f"""SELECT {_BUCKET} AS bucket, count(*) AS calls, count(hit) AS labeled,
                         coalesce(sum(hit),0) AS correct, count(CASE WHEN confidence>=? THEN 1 END) AS accepted,
                         count(CASE WHEN confidence>=? AND hit=0 THEN 1 END) AS mistakes,
                         count(CASE WHEN confidence>=? THEN hit END) AS reviewed
                         FROM decisions WHERE {where} GROUP BY 1""", (threshold, threshold, threshold, *args))
    bins = [dict(row) for row in rows]
    totals = {key: sum(row[key] for row in bins)
              for key in ("calls", "labeled", "correct", "accepted", "mistakes", "reviewed")}
    return cast(AnalysisPeriod, dict(totals, start=start, end=end, bins=bins))


def _put(db: sqlite3.Connection, record: Record, revision: int, dataset_id: int | None = None,
         received: int | None = None) -> tuple[int, int, int, int, int]:
    """Return increments for attempted, failed, labeled, groups and filled labels."""
    row = record.raw
    name = json.dumps(record.dataset)
    if dataset_id is not None:
        if _dataset(db, dataset_id)["name"] != name:
            raise ValueError("Wrong dataset")
    dataset = db.execute("SELECT id FROM datasets WHERE name=?", (name,)).fetchone()
    scope = dataset[0] if dataset else db.execute("INSERT INTO datasets(name) VALUES(?)", (name,)).lastrowid
    key = _key(record)
    previous = db.execute("SELECT payload FROM decisions WHERE identity=?", (key,)).fetchone()
    if previous:
        old = json.loads(previous[0])
        if not _fills_label(old, row):
            return 0, 0, 0, 0, 0
    new = int(previous is None)
    labeled = int(record.label is not None)
    group_id = None
    added = 0
    latency = row.get("latency_ms")
    confidence, hit = _scores(record)
    if record.model_served is not None:
        group = db.execute("""SELECT id,options FROM groups_data
                              WHERE dataset_id=? AND question_id=? AND model_served=? AND primitive=?""",
                           (scope, *record.key)).fetchone()
        options = json.dumps(sorted(record.classes))
        if group is None:
            group_id = db.execute("""INSERT INTO groups_data(dataset_id,question_id,model_served,primitive,options)
                                     VALUES (?,?,?,?,?)""", (scope, *record.key, options)).lastrowid
            added = 1
        else:
            group_id = group[0]
            if group[1] != options:
                raise ValueError("Inconsistent answer classes")
        db.execute("""UPDATE groups_data SET answered=answered+?,labeled=labeled+?,
                      correct=correct+?,measured=measured+? WHERE id=?""",
                   (new, labeled, hit or 0, int(new and latency is not None), group_id))
    payload = json.dumps(row, allow_nan=False, separators=(",", ":"))
    if new:
        db.execute("""INSERT INTO decisions(identity,dataset_id,group_id,latency,payload,
                      trace_id,error_code,item_id,model,received,confidence,hit) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                   (key, scope, group_id, float(latency) if latency is not None else None, payload,
                    row.get("trace_id"), row.get("error_code"), record.item_id,
                    record.model_served or record.model_requested, received, confidence, hit))
    else:
        db.execute("UPDATE decisions SET payload=?,confidence=?,hit=? WHERE identity=?", (payload, confidence, hit, key))
    failure = int(new and group_id is None)
    db.execute("""UPDATE datasets SET revision=?,attempted=attempted+?,failed=failed+?,
                  labeled=labeled+?,groups_count=groups_count+?,
                  updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?""",
               (revision, new, failure, labeled, added, scope))
    return new, failure, labeled, added, 1 - new


def _summary(db: sqlite3.Connection, dataset_id: int | None = None) -> StoreSummary:
    if dataset_id is not None:
        result = dict(_dataset(db, dataset_id))
        result["dataset"] = json.loads(result.pop("name"))
    else:
        result = dict(db.execute("SELECT * FROM totals WHERE id=1").fetchone())
    del result["id"]
    return cast(StoreSummary, result)


def _groups(db: sqlite3.Connection, offset: int, limit: int, dataset_id: int | None = None) -> Iterator[StoreGroup]:
    multi = dataset_id is None and db.execute("SELECT 1 FROM datasets LIMIT 1 OFFSET 1").fetchone()
    where = " WHERE g.dataset_id=?" if dataset_id is not None else ""
    params = () if dataset_id is None else (dataset_id,)
    for row in db.execute("""SELECT g.id,d.name,g.question_id,g.model_served,g.primitive,
                           g.answered,g.labeled,g.correct,g.measured FROM groups_data AS g
                           JOIN datasets AS d ON d.id=g.dataset_id""" + where + " ORDER BY g.id LIMIT ? OFFSET ?",
                          (*params, limit, offset)):
        group = dict(row)
        name = group.pop("name")
        if multi:
            group["dataset"] = json.loads(name)
        ident = group.pop("id")
        n = group["measured"]
        group["accuracy"] = group["correct"] / group["labeled"] if group["labeled"] else None
        group["p95_ms"] = None
        if n:
            # Nearest rank from the high end of the covering index. No in-memory sort.
            group["p95_ms"] = db.execute("""SELECT latency FROM decisions
                WHERE group_id=? AND latency IS NOT NULL ORDER BY latency DESC LIMIT 1 OFFSET ?""",
                                         (ident, n // 20)).fetchone()[0]
        yield cast(StoreGroup, group)


_TORN = 3  # after one second, 3 of 2,438 reads in a container still met the old size


def _reread(method: _Method) -> _Method:
    """Ask again when a write of the other side cut a read short, as a lock would have made it wait. A torn
    page, or a size the container has not seen grow, reads as a damaged file: asked again for `_TORN` seconds, then said."""
    @wraps(method)
    def run(self, *args: Any, **options: Any) -> Any:
        start = time.monotonic()
        torn_since: float | None = None
        while True:
            ours = self._ours()
            try:
                return method(self, *args, **options)
            except StoreError as error:
                torn = (getattr(error, "sqlite_errorname", None) or "").startswith("SQLITE_CORRUPT")
                now = time.monotonic()
                if torn and torn_since is None:
                    torn_since = now  # its own clock: the read may have waited for a write before
                over = now - torn_since > _TORN if torn and torn_since is not None else error.kind != "busy" or now - start > snapshots.WAIT
                if over or ours:
                    raise
            time.sleep(.02)
    return cast(_Method, run)


def _staged(method: _Method) -> _Method:
    """An export beside a writer reaches the caller's stream only once it is known to be of one revision."""
    @_reread
    def fill(self, stream, args, options):
        stream.seek(0)
        stream.truncate()
        method(self, stream, *args, **options)

    @wraps(method)
    def run(self, output: TextIO, *args: Any, **options: Any) -> Any:
        if self._ours():
            return method(self, output, *args, **options)
        with TemporaryFile("w+", encoding="utf-8", newline="") as stream:
            fill(self, stream, args, options)
            stream.seek(0)
            shutil.copyfileobj(stream, output)
    return cast(_Method, run)


class DecisionStore:
    """One trusted local directory per dataset collection. Open a connection per operation.

    A database that is busy or cannot be used raises `StoreError`."""

    backup = staticmethod(backup)
    verify_backup = staticmethod(verify_backup)
    restore = staticmethod(restore)
    take_over = staticmethod(take_over)

    def __init__(self, directory: str | Path):
        require_posix("DecisionStore")
        root = Path(directory).absolute()
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.upgrade_backup: Path | None = None
        self.path = root / "decisions.sqlite3"
        if not os.path.lexists(self.path):
            _create(self.path)
        for _ in range(100):  # another process that is creating it still holds its scratch name
            if self.path.lstat().st_nlink == 1:
                break
            time.sleep(.01)
        else:
            raise ValueError(f"{self.path} has a second name (a hard link). A process killed while it created the store "
                             "leaves one beside it that ends in .partial: delete that name and open the store again")
        if not self._ready():
            with self._transaction(write=True, initialize=True):
                pass

    def _ours(self) -> bool:
        return writer_of(self.path.parent) == this_side()

    @_reread
    def _ready(self) -> bool:
        with self._transaction(check=False) as db:
            return _prepared(db)

    @contextmanager
    def _transaction(self, *, write=False, initialize=False, check=True, theirs: list[BaseException] | None = None):
        """One side writes a store (`snapshots.claim`), and only that side opens it for writing, even to
        read: SQLite repairs a file whose writer it cannot see by undoing the write in progress."""
        check_file(self.path)
        if write:
            claim(self.path.parent)
        ours = write or self._ours()
        if ours:
            let_openings_end()
        with store_errors(self.path, () if theirs is None else theirs), connection(
                self.path.as_uri() + ("?mode=rw" if ours else "?mode=ro"), uri=True, timeout=snapshots.WAIT) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA trusted_schema=OFF")
            if ours:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            else:
                seen = begin_beside_writer(db, self.path)
            db.execute("PRAGMA cache_size=-4096")  # it reads the file, so not before a write beside it has ended
            identity, version = _identity(db)
            if initialize and not identity and not version and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
                for statement in _SCHEMA:
                    db.execute(statement)
            elif initialize and (identity, version) == (1395737668, 1):
                self.upgrade_backup = backup(self.path.parent, self.path.parent)
                _upgrade(db)
            elif check and (identity, version) != (1395737668, 2):
                raise ValueError("Unrecognized decision store")
            if initialize:
                _prepare_analysis(db)
            try:
                yield db
                db.commit()
            except Exception as error:  # two revisions in one read can fail anywhere, not in SQLite alone
                if ours or not written_since(seen, self.path):
                    raise
                raise self._written_meanwhile() from error
            if not ours and written_since(seen, self.path):
                raise self._written_meanwhile()

    def _written_meanwhile(self) -> StoreError:
        return StoreError("busy", f"monitor database is busy: {self.path}: it was written while it was read; try again")

    def sync(self, rows: Iterable[dict]) -> SyncResult:
        """Write a batch in one transaction. Replays and late labels follow sync_records."""
        return self._sync(enumerate(rows, 1))

    def import_file(self, path: str | Path) -> SyncResult:
        """Import a `.csv` or `.jsonl` file. The name is checked before the file is opened: closing a store's
        own database, given by mistake, would drop every lock this process holds on it. A link is followed,
        as a dataset cache needs, so one that has such a name and leads to a store's database is not noticed."""
        source = Path(path)
        format = source.suffix.lower().lstrip(".")
        if format not in _FORMATS:
            raise ValueError("Choose csv or jsonl")
        with source.open("rb") as stream:
            return self.import_stream(stream, format)

    def import_stream(self, source: BinaryIO, format: str, *, dataset_id: int | None = None) -> SyncResult:
        return self._sync(_rows(source, format), dataset_id)

    def _sync(self, rows: Iterable[tuple[int, dict]], dataset_id: int | None = None) -> SyncResult:
        theirs: list[BaseException] = []
        with self._transaction(write=True, theirs=theirs) as db:
            total = _summary(db)
            received = int(time.time())
            inserted = failed = labeled = groups = filled = unchanged = 0
            for line, row in _given(rows, theirs):
                try:
                    changes = _put(db, _check(parse_record(row, line)), total["revision"] + 1, dataset_id, received)
                except (ValueError, TypeError, OverflowError, KeyError, RecursionError):
                    raise RecordError(line, "Invalid or conflicting decision. Check dataset, IDs, probabilities and labels") from None
                new, failure, label, group, update = changes
                inserted += new
                failed += failure
                labeled += label
                groups += group
                filled += update
                unchanged += int(not new and not update)
            if not (inserted or filled or unchanged):
                raise ValueError("No decisions found")
            if inserted or filled:
                db.execute("""UPDATE totals SET revision=revision+1, attempted=attempted+?,
                              failed=failed+?, labeled=labeled+?, groups_count=groups_count+?,
                              updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')""",
                           (inserted, failed, labeled, groups))
            count = total["attempted"] + inserted if dataset_id is None else _dataset(db, dataset_id)["attempted"]
            return SyncResult(inserted, filled, unchanged, count)

    @overload
    def report(self, *, offset: int = 0, limit: int = 50, since: None = None, dataset_id: int | None = None) -> StoreReport: ...

    @overload
    def report(self, *, offset: int = 0, limit: int = 50, since: int | None, dataset_id: int | None = None) -> StoreReport | None: ...

    @_reread
    def report(self, *, offset: int = 0, limit: int = 50, since: int | None = None,
               dataset_id: int | None = None) -> StoreReport | None:
        """One consistent page of group metrics. None means the revision has not changed."""
        if offset < 0 or not 1 <= limit <= 500:
            raise ValueError("Expected a nonnegative offset and a limit of 1 to 500")
        with self._transaction() as db:
            summary = _summary(db, dataset_id)
            if summary["revision"] == since:
                return None
            return {**summary, "groups": list(_groups(db, offset, limit, dataset_id))}

    @_staged
    def export_records(self, output: TextIO, *, dataset_id: int | None = None) -> None:
        """Stream a canonical snapshot for the original Workbench. Contains individual decisions."""
        theirs: list[BaseException] = []
        out = _Output(output, theirs)
        with self._transaction(theirs=theirs) as db:
            if dataset_id is not None:
                _dataset(db, dataset_id)
                rows = db.execute("SELECT payload FROM decisions WHERE dataset_id=? ORDER BY id", (dataset_id,))
            else:
                rows = db.execute("SELECT payload FROM decisions ORDER BY id")
            for row in rows:
                out.write(row[0] + "\n")

    @_staged
    def export_report(self, output: TextIO, format: str = "json", *, dataset_id: int | None = None) -> None:
        """Stream all groups at one revision without including individual decisions."""
        if format not in ("json", "csv"):
            raise ValueError("Choose csv or json")
        theirs: list[BaseException] = []
        out = _Output(output, theirs)
        with self._transaction(theirs=theirs) as db:
            summary = _summary(db, dataset_id)
            groups = _groups(db, 0, -1, dataset_id)
            if format == "json":
                out.write(json.dumps(summary)[:-1] + ',"groups":[')
                for i, group in enumerate(groups):
                    out.write(("," if i else "") + json.dumps(group))
                out.write("]}\n")
            else:
                writer = csv.writer(out, quoting=csv.QUOTE_ALL)
                fields: tuple[str, ...] = ("question_id", "model_served", "primitive", "answered", "labeled",
                          "correct", "measured", "accuracy", "p95_ms")
                if dataset_id is None and db.execute("SELECT 1 FROM datasets LIMIT 1 OFFSET 1").fetchone():
                    fields = ("dataset", *fields)
                writer.writerow([*("total_labeled" if name == "labeled" else name for name in summary), *fields])
                for group in groups:
                    writer.writerow([*map(_csv_safe, summary.values()), *(_csv_safe(cast(dict[str, Any], group)[k]) for k in fields)])
                if not summary["groups_count"]:
                    writer.writerow([*map(_csv_safe, summary.values()), *([""] * len(fields))])

    @_reread
    def datasets(self, offset: int = 0) -> StoreDatasets:
        """Stable IDs, independent of names or filesystem paths."""
        with self._transaction() as db:
            rows = db.execute("SELECT id,name FROM datasets ORDER BY id LIMIT 101 OFFSET ?", (offset,)).fetchall()
            return {"items": [{"id": r[0], "name": json.loads(r[1])} for r in rows[:100]], "more": len(rows) > 100}

    @_reread
    def analysis(self, dataset_id: int, *, seconds: int = 0, threshold: float = .8,
                 search: str = "", failed: bool = False, min_ms: float | None = None) -> StoreAnalysis:
        """Compare adjacent ingestion windows at one read snapshot, with bounded output."""
        if not 0 <= threshold <= 1 or not 0 <= seconds <= 366 * 86400:
            raise ValueError("Invalid analysis settings")
        with self._transaction() as db:
            dataset = _dataset(db, dataset_id)
            through = db.execute("SELECT coalesce(max(id),0) FROM decisions WHERE dataset_id=?",
                                 (dataset_id,)).fetchone()[0]
            filters = dataset_id, through, search, failed, min_ms
            end = int(time.time()) + 1 if seconds else None
            start = end - seconds if end is not None else None
            where, args = _filters(*filters)
            unknown = db.execute("SELECT count(*) FROM decisions WHERE received IS NULL AND " + where,
                                 args).fetchone()[0]
            return {"through": through, "revision": dataset["revision"], "unknown": unknown,
                    "current": _period(db, filters, threshold, start, end),
                    "previous": None if start is None else _period(db, filters, threshold, start - seconds, start)}

    @_reread
    def logs(self, dataset_id: int, *, search: str = "", failed: bool = False,
             min_ms: float | None = None, offset: int = 0, slowest: bool = False,
             through: int | None = None, start: int | None = None, end: int | None = None,
             bucket: int | None = None) -> StoreLogs:
        """Return one stable page of call metadata. Never return the source payload."""
        if offset < 0 or len(search) > 128 or (min_ms is not None and not 0 <= min_ms < float("inf")):
            raise ValueError("Invalid log filters")
        with self._transaction() as db:
            _dataset(db, dataset_id)
            if through is None:
                through = cast(int, db.execute("SELECT coalesce(max(id),0) FROM decisions WHERE dataset_id=?",
                                               (dataset_id,)).fetchone()[0])
            where, params = _filters(dataset_id, through, search, failed, min_ms, start, end, bucket)
            total = db.execute("SELECT count(*) FROM decisions WHERE " + where, params).fetchone()[0]
            order = "latency DESC,id DESC" if slowest else "id DESC"
            rows = db.execute("""SELECT id,item_id,model,error_code,latency,trace_id FROM decisions WHERE """
                              + where + " ORDER BY " + order + " LIMIT 25 OFFSET ?", (*params, offset))
            return {"rows": [cast(LoggedCall, dict(row)) for row in rows], "total": total, "through": through}

    @_reread
    def trace(self, dataset_id: int, call_id: int, *, offset: int = 0) -> StoreTrace:
        """A trace belongs to one dataset. A call without a trace stands alone."""
        with self._transaction() as db:
            call = db.execute("SELECT trace_id FROM decisions WHERE dataset_id=? AND id=?",
                              (dataset_id, call_id)).fetchone()
            if not call:
                raise LookupError("Unknown call")
            condition = "trace_id=?" if call[0] else "id=?"
            params = (dataset_id, call[0] or call_id)
            where = "dataset_id=? AND " + condition
            stats = db.execute("SELECT count(*),count(error_code) FROM decisions WHERE " + where, params).fetchone()
            steps = db.execute("SELECT id,payload FROM decisions WHERE " + where + " ORDER BY id LIMIT 25 OFFSET ?",
                               (*params, offset))
            fields = ("item_id", "question_id", "primitive", "model_requested", "model_served",
                      "latency_ms", "error_code", "choice", "score", "p", "confidence", "label")
            return {"trace_id": call[0], "total": stats[0], "failed": stats[1],
                    "steps": [cast(TraceStep, {"id": ident, **{k: v for k, v in json.loads(raw).items() if k in fields}})
                              for ident, raw in steps]}
