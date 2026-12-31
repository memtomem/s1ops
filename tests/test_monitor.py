import json
import secrets

from fastapi.testclient import TestClient

from s1ops.cli import main
from s1ops import __version__
from s1ops.web import monitor
from s1ops.web.bridge import BridgeAuth
from s1ops.web.security import SecurityHeaders

HOST = "http://127.0.0.1:8765"
HEADERS = {"Origin": HOST, "Content-Type": "application/octet-stream"}
POST = "/api/monitor/import/csv"
CSV = b"item_id,model_served,question_id,p,label\nt-1,m,q,.9,true\n"


def test_monitor_requires_explicit_mode_and_bridge(tmp_path):
    assert main(["web", "--monitor", "--workspace", str(tmp_path)]) == 1
    assert main(["web", "--monitor", "--demo"]) == 1
    assert not list(tmp_path.iterdir())
    client = TestClient(monitor.create_monitor(tmp_path), base_url=HOST)
    assert client.get("/").status_code == 403
    assert client.post(POST, headers=HEADERS, content=CSV).status_code == 403


def test_upload_and_snapshot(tmp_path, monkeypatch):
    key = secrets.token_hex(32)
    client = TestClient(SecurityHeaders(BridgeAuth(monitor.create_monitor(tmp_path), key.encode())), base_url=HOST)
    assert client.get("/api/monitor").status_code == 401
    assert client.get("/api/monitor/report/json").status_code == 401
    assert client.post(POST, headers=HEADERS, content=CSV).status_code == 401
    client.auth = ("s1ops", key)
    assert client.post(POST, content=CSV).status_code == 403
    assert client.post(POST, content=CSV, headers={**HEADERS, "Origin": "https://example.org"}).status_code == 403
    assert client.post(POST, content=CSV, headers={"Origin": HOST}).status_code == 415
    monkeypatch.setattr(monitor, "MAX_UPLOAD", len(CSV))
    assert client.post(POST, content=CSV+b"x", headers=HEADERS).status_code == 413
    first = client.get("/api/monitor").json()
    assert (first["revision"], first["version"]) == (0, __version__)
    assert client.post(POST, content=CSV, headers=HEADERS).json()["inserted"] == 1
    assert client.get("/api/monitor?since=1").status_code == 204
    assert client.get("/api/monitor?offset=-1").status_code == 422
    report = client.get("/api/monitor/report/json")
    assert "attachment" in report.headers["content-disposition"]
    assert "no-store" in report.headers["cache-control"]
    assert "t-1" not in report.text
    assert json.loads(report.content)["groups"][0]["accuracy"] == 1
    assert client.get("/api/monitor/report/csv").text.count("\n") == 2
    assert client.get("/docs").status_code == 404


def test_an_import_into_a_store_the_computer_writes_says_where_to_import(tmp_path):
    app = monitor.create_monitor(tmp_path)
    (tmp_path / "decisions.sqlite3-writer").write_text("another side\n")
    key = secrets.token_hex(32)
    client = TestClient(SecurityHeaders(BridgeAuth(app, key.encode())), base_url=HOST)
    client.auth = ("s1ops", key)
    refused = client.post(POST, content=CSV, headers=HEADERS)
    assert refused.status_code == 409 and "DecisionStore.import_file" in refused.json()["detail"]
    assert client.get("/api/monitor").json()["attempted"] == 0
