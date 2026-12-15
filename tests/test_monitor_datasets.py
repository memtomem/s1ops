"""Dataset-scoped views, upgrades and isolated concurrent reads."""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import secrets
import sqlite3
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

import s1ops as s1
from s1ops.web.bridge import BridgeAuth
from s1ops.web.monitor import create_monitor


def test_monitor_imports_do_not_load_training_stack():
    code = """
import sys
import s1ops.cli
import s1ops.web.app
import s1ops.web.monitor
assert not ({"scipy", "sklearn"} & sys.modules.keys())
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def make(name, i):
    args = dict(item_id=f"{name}-{i}", dataset=name, primitive="noul", question_id="q",
                model_requested="m", trace_id="shared")
    if i == 30:
        return s1.build_record(**args, model_served=None, error_code="TIMEOUT")
    return s1.build_record(**args, model_served="m", answer={"p": .7}, label=name=="sales", latency_ms=10*i)


def test_dataset_replays_and_scoped_reports(tmp_path):
    store = s1.DecisionStore(tmp_path)
    store.sync([make("sales", 1), make("support", 1)])
    store.sync([make("support", 2)])
    assert store.report(dataset_id=1, since=1) is None
    assert store.report(dataset_id=2)["revision"] == 2
    assert [g["accuracy"] for g in store.report()["groups"]] == [1, 0]
    assert store.report(dataset_id=1)["attempted"] == 1
    assert store.report(dataset_id=2)["groups"][0]["p95_ms"] == 20
    report = io.StringIO()
    store.export_report(report, "csv", dataset_id=1)
    assert "support" not in report.getvalue() and "sales" in report.getvalue()
    assert list(csv.DictReader(io.StringIO(report.getvalue())))[0]["answered"] == "1"
    source = io.BytesIO(b"dataset,item_id,question_id,model_served,p,trace_id\nsales,1,q,m,.4,T\nsupport,2,q,m,.6,T\n")
    with pytest.raises(s1.RecordError, match="line 3"):
        store.import_stream(source, "csv", dataset_id=1)
    assert store.report()["attempted"] == 3
    source = io.BytesIO(b"dataset,item_id,question_id,model_served,p,trace_id\nsales,1,q,m,.4,T\n")
    assert store.import_stream(source, "csv", dataset_id=1).total == 2
    raw = io.StringIO()
    store.export_records(raw, dataset_id=1)
    assert "support" not in raw.getvalue() and len(raw.getvalue().splitlines()) == 2
    with pytest.raises(ValueError):
        store.sync([dict(make("x", 0), trace_id="not a valid id")])
    assert store.report()["attempted"] == 4


def test_log_pages_and_trace_filtering(tmp_path):
    store = s1.DecisionStore(tmp_path)
    store.sync(make(name, i) for name in ("sales","support") for i in range(31))
    data = store.logs(1, min_ms=250, slowest=True)
    assert data["total"] == 5 and data["rows"][0]["latency"] == 290
    assert store.logs(1, min_ms=0)["total"] == 30
    assert store.logs(1, search="%")["total"] == 0
    assert store.logs(1, search="support")["total"] == 0
    failed = store.logs(1, search="timeout", failed=True)
    assert failed["total"] == 1
    ident = failed["rows"][0]["id"]
    assert store.trace(1, ident)["total"] == 31
    assert store.trace(1, ident, offset=25)["steps"][-1]["error_code"] == "TIMEOUT"
    with pytest.raises(LookupError):
        store.trace(2, ident)
    store.sync([dict(make("sales", 31), trace_id="new")])
    assert store.logs(1, through=data["through"], offset=25)["total"] == 31
    assert store.logs(1)["total"] == 32
    assert len(store.logs(1)["rows"]) == 25


def test_concurrent_http_scopes(tmp_path):
    store = s1.DecisionStore(tmp_path)
    store.sync(make(str(n), i) for n in range(12) for i in range(31))
    key = secrets.token_hex(32)
    app = BridgeAuth(create_monitor(tmp_path), key.encode())
    with TestClient(app, base_url="http://127.0.0.1:8780") as api:
        api.auth = ("s1ops",key)
        assert api.get("/api/monitor/logs").status_code == 422
        assert api.get("/api/monitor/logs?dataset_id=999").status_code == 404
        assert api.get("/api/monitor/logs?dataset_id=1&min_ms=-1").status_code == 422
        def visit(n):
            params = {"dataset_id":n+1}
            assert api.get("/api/monitor", params=params).json()["dataset"] == str(n)
            log = api.get("/api/monitor/logs",params={**params, "failed": True}).json()["rows"][0]
            assert log["item_id"] == f"{n}-30"
            path = f'/api/monitor/trace/{log["id"]}'
            trace = api.get(path,params=params).json()
            assert all(r["item_id"].startswith(f"{n}-") for r in trace["steps"])
            assert api.get(path,params={"dataset_id":(n+1)%12+1}).status_code == 404
            assert api.get("/api/monitor/report/json",params=params).json()["dataset"] == str(n)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(visit, list(range(12))*2))


@pytest.mark.parametrize("invalid", [False, True])
def test_upgrade_v1_in_one_transaction(tmp_path, invalid):
    path = tmp_path/"decisions.sqlite3"
    db = sqlite3.connect(path)
    path.chmod(0o600)
    db.executescript("""
        PRAGMA application_id=1395737668;
        PRAGMA user_version=1;
        CREATE TABLE totals(id,revision,attempted,failed,labeled,groups_count,updated_at);
        INSERT INTO totals VALUES(1,7,2,0,2,1,NULL);
        CREATE TABLE decisions(id INTEGER PRIMARY KEY,payload,latency);
        CREATE INDEX durations ON decisions(latency);
        CREATE TABLE groups_data(id);
    """)
    rows = [make("sales", 1), make("support", 2)]
    for i, row in enumerate(rows):
        row.pop("trace_id")
        db.execute("INSERT INTO decisions(payload) VALUES(?)", ("{}" if invalid and i else json.dumps(row),))
    db.commit()
    db.close()
    if invalid:
        with pytest.raises(ValueError):
            s1.DecisionStore(tmp_path)
        db = sqlite3.connect(path)
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM decisions").fetchone()[0] == 2
        db.close()
    else:
        store = s1.DecisionStore(tmp_path)
        assert store.upgrade_backup is not None
        assert store.report()["revision"] == 7
        assert store.report()["groups_count"] == 2
        assert store.sync(rows).unchanged == 2
        assert store.trace(1, 1)["trace_id"] is None
    snapshot, = tmp_path.glob("s1ops-monitor-v1-*.sqlite3")
    assert s1.DecisionStore.verify_backup(snapshot)["revision"] == 7
    restored = s1.DecisionStore.restore(snapshot, tmp_path / "rollback")
    db = sqlite3.connect(restored)
    try:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM decisions").fetchone()[0] == 2
    finally:
        db.close()


def test_paging_catalog_and_isolating_class_sets(tmp_path):
    store = s1.DecisionStore(tmp_path)
    def item(n):
        label = f"option-{n}"
        return s1.build_record(dataset=f"shop-{n}", item_id="part", question_id="shared",
                               primitive="choice", model_requested="m", model_served="m",
                               answer={"choice": label, "confidence": .8, "probabilities": {label: .8, "other": .2}})
    store.sync(item(i) for i in range(102))
    assert len(store.datasets()["items"]) == 100 and store.datasets()["more"]
    assert store.datasets(offset=100)["items"] == [{"id": 101, "name": "shop-100"}, {"id": 102, "name": "shop-101"}]
    assert store.report(dataset_id=102)["groups_count"] == 1
    out = io.StringIO()
    store.export_report(out, "csv")
    rows = list(csv.DictReader(io.StringIO(out.getvalue())))
    assert len(rows) == 102 and rows[101]["dataset"] == "shop-101"
    assert store.report(offset=100)["groups"][0]["dataset"] == "shop-100"


def test_adjacent_windows_and_drilldown(tmp_path, monkeypatch):
    store = s1.DecisionStore(tmp_path)
    monkeypatch.setattr("s1ops.contracts.store.time.time", lambda: 100)
    store.sync([make("sales", 0)])
    monkeypatch.setattr("s1ops.contracts.store.time.time", lambda: 101)
    old = make("sales", 1)
    store.sync([old, make("other", 1)])
    monkeypatch.setattr("s1ops.contracts.store.time.time", lambda: 111)
    new = make("sales", 2)
    store.sync([old, dict(new, label=None), make("sales", 30)])
    monkeypatch.setattr("s1ops.contracts.store.time.time", lambda: 120)
    store.sync([new, dict(make("sales", 3), p=1.0, label=False)])
    result = store.analysis(1, seconds=10, threshold=.7)
    prior, now = result["previous"], result["current"]
    assert prior["end"] == now["start"] == 111
    assert prior["calls"] == prior["correct"] == 1
    assert now["calls"] == 3 and now["correct"] == now["mistakes"] == 1
    assert now["accepted"] == now["reviewed"] == 2
    assert [b["bucket"] for b in now["bins"]] == [-1, 7, 9]
    store.sync([make("sales", 4)])
    for window in (now, prior):
        for bar in window["bins"]:
            page = store.logs(1, start=window["start"], end=window["end"], bucket=bar["bucket"],
                              through=result["through"])
            assert page["total"] == bar["calls"]
    assert store.analysis(1, failed=True, search="timeout")["current"]["calls"] == 1
    assert store.analysis(1, min_ms=30, search="sales")["current"]["calls"] == 2


def test_analysis_api_bounds_and_access(tmp_path):
    s1.DecisionStore(tmp_path).sync([make("sales", i) for i in range(100)])
    key = secrets.token_hex(32)
    client = TestClient(BridgeAuth(create_monitor(tmp_path), key.encode()), base_url="http://127.0.0.1:8765")
    path = "/api/monitor/analysis?dataset_id=1"
    assert client.get(path).status_code == 401
    client.auth = ("s1ops", key)
    for arg in ("threshold=nan", "seconds=-1", "seconds=9999999999", "min_ms=-2", "search="+"x"*129):
        assert client.get(path+"&"+arg).status_code == 422
    for arg in ("start=3", "end=2", "start=2&end=2", "bucket=10"):
        assert client.get("/api/monitor/logs?dataset_id=1&"+arg).status_code == 422
    assert client.get("/api/monitor/analysis?dataset_id=2").status_code == 404
    response = client.get(path)
    assert response.json()["current"]["calls"] == 100
    assert "sales-" not in response.text and len(response.content) < 2048


def test_legacy_analysis_index_rebuild(tmp_path):
    store = s1.DecisionStore(tmp_path)
    record = make("sales", 1)
    store.sync([dict(record, label=None)])
    with sqlite3.connect(store.path) as db:
        db.execute("DROP TRIGGER invalidate_score")
        db.execute("DROP INDEX intervals")
        db.execute("DROP INDEX unscored")
        for col in ("received", "hit", "confidence"):
            db.execute("ALTER TABLE decisions DROP COLUMN " + col)
    upgraded = s1.DecisionStore(tmp_path)
    assert upgraded.analysis(1)["unknown"] == 1
    assert upgraded.analysis(1, seconds=3600)["current"]["calls"] == 0
    upgraded.sync([record])
    assert upgraded.analysis(1)["current"]["correct"] == 1
    assert upgraded.analysis(1)["unknown"] == 1
