"""Only the authenticated bridge may approve reports. All requests use a local fake."""
import json
import secrets

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from s1ops.demo import generate_workspace
from s1ops.web import bridge, sharing
from s1ops.web.app import create_app


def setup_reports(tmp_path, monkeypatch):
    data = tmp_path / "data"
    generate_workspace(data)
    monkeypatch.setattr(bridge, "DATA", data.resolve())
    token = tmp_path / "access"
    token.write_text(secrets.token_hex(32))
    config = tmp_path / "config"
    config.write_text(json.dumps(dict(origin="http://127.0.0.1:1", organization="demo",
                                      project="refunds", token_file=str(token), state_dir=str(tmp_path))))
    for p in (token, config):
        p.chmod(0o600)
    calls = []
    now = [1800000000]
    monkeypatch.setattr(sharing, "_now", lambda: now[0])
    state = {}

    def post(self, credential, action, **data):
        assert credential == token.read_text()
        if action == "policy":
            return dict(notice=sharing.NOTICE, days=30, revision=1, note="Synthetic policy")
        if action == "history":
            return dict(events=[dict(at="2026-02-01T11:00:00Z", event="dashboard_withdrawn", details={})], before=0)
        calls.append((action, data))
        if action == "enable":
            state.update(cadence=data["cadence"], expires=now[0]+30*86400, active=True)
            return {"enabled": True, "notice": sharing.NOTICE, "days": data["days"], "revision": 1}
        if action == "check":
            return dict(state, ready=True)
        if action == "withdraw":
            state.update(active=False)
            return state
        assert action == "publish" and state["active"]
        assert set(data) == {"counts", "receipt"}
        state.update(received=now[0], due=now[0]+state["cadence"] if state["cadence"] else None)
        return dict(state, accepted=True)

    monkeypatch.setattr(sharing.Sharing, "_post", post)
    return data, config, calls, now


def test_requires_bridge(tmp_path, monkeypatch):
    data, config, calls, _ = setup_reports(tmp_path, monkeypatch)
    for enabled, code in [(False, 404), (True, 403)]:
        with TestClient(create_app(data, sharing_config=config if enabled else None)) as client:
            assert client.post("/api/sharing", json={"action": "status"}).status_code == code
    assert not calls


@pytest.mark.parametrize("cadence", sharing.INTERVALS)
def test_approval_and_restart(tmp_path, monkeypatch, cadence):
    data, config, calls, now = setup_reports(tmp_path, monkeypatch)
    records = data / "records.jsonl"
    job = sharing.Reports(config, records)
    preview = dict(action="review", cadence=cadence, days=30)
    consent = dict(action="approve", days=30, cadence=cadence, confirmed=True)
    proof = job.control(preview)["approval"]
    with pytest.raises(ValueError):
        job.control(dict(consent, approval=proof, confirmed=1))
    with pytest.raises(HTTPException):
        job.control(dict(consent, approval=proof, cadence=0 if cadence else 3600))
    proof = job.control(preview)["approval"]
    (tmp_path / "access").write_text(secrets.token_hex(32))
    with pytest.raises(HTTPException):
        job.control(dict(consent, approval=proof))
    proof = job.control(preview)["approval"]
    records.write_bytes(records.read_bytes()*2)
    with pytest.raises(HTTPException):
        job.control(dict(consent, approval=proof))
    assert not calls
    reviewed = job.control(preview)
    job.control(dict(consent, approval=reviewed["approval"]))
    assert calls[1][1]["counts"] == reviewed["counts"]
    assert (tmp_path / "access").read_text() not in job.path.read_text()
    job = sharing.Reports(config, records)
    now[0] += (cadence or 3600) - 1
    job.tick()
    assert [c[0] for c in calls] == ["enable", "publish"]
    now[0] += 1
    job.tick()
    job.tick()
    assert [c[0] for c in calls][2:] == (["check", "publish"] if cadence else [])
    with monkeypatch.context() as mp:
        def offline(*args):
            raise OSError
        mp.setattr(job, "_post", offline)
        with pytest.raises(OSError):
            job.control(dict(action="withdraw"))
    job = sharing.Reports(config, records)
    assert job.control(dict(action="status"))["mode"] == "stopping"
    now[0] += 604800
    job.tick()
    assert calls[-1][0] == "publish"
    assert job.control(dict(action="withdraw"))["mode"] == "stopped"
    job.tick()
    assert calls[-1][0] == "withdraw"
    with pytest.raises(HTTPException):
        job.control(dict(consent, approval=reviewed["approval"]))
    with pytest.raises(ValueError):
        sharing.Reports(config, data / "different.jsonl")


def test_expiration_and_remote_stop(tmp_path, monkeypatch):
    data, config, calls, now = setup_reports(tmp_path, monkeypatch)
    job = sharing.Reports(config, data / "records.jsonl")
    proof = job.control(dict(action="review", days=30, cadence=3600))["approval"]
    job.control(dict(action="approve", days=30, cadence=3600, approval=proof, confirmed=True))
    now[0] += 3600
    monkeypatch.setattr(job, "_post", lambda action: {"active": False, "expired": True})
    job.tick()
    assert job.control(dict(action="status"))["mode"] == "expired"
    assert len(calls) == 2
    assert job.control(dict(action="withdraw"))["mode"] == "stopped"


def test_running_workbench_publishes_only_when_due(tmp_path, monkeypatch):
    from threading import Event

    data, config, calls, now = setup_reports(tmp_path, monkeypatch)
    monkeypatch.setattr(sharing, "POLL_SECONDS", 0.03)
    sent = Event()
    post = sharing.Sharing._post

    def observe(self, token, action, **data):
        result = post(self, token, action, **data)
        if action == "publish" and len(calls) > 2:
            sent.set()
        return result

    monkeypatch.setattr(sharing.Sharing, "_post", observe)
    key = secrets.token_hex(32)
    origin = "http://127.0.0.1:8765"
    app = bridge.BridgeAuth(create_app(data, sharing_config=config), key.encode())
    with TestClient(app, base_url=origin, headers={"Origin": origin}) as client:
        def control(action, **fields):
            response = client.post("/api/sharing", auth=("s1ops", key), json=dict(action=action, **fields))
            assert response.status_code == 200
            return response.json()

        proof = control("review", cadence=3600, days=30)["approval"]
        control("approve", days=30, cadence=3600, confirmed=True, approval=proof)
        now[0] += 3599
        assert not sent.wait(0.12)
        now[0] += 1
        assert sent.wait(4)
        control("withdraw")
        now[0] += 3600
        sent.clear()
        assert not sent.wait(0.12)
    assert [action for action, _ in calls] == ["enable", "publish", "check", "publish", "withdraw"]


def test_terms_are_bound_and_an_offline_preview_is_not_approval(tmp_path, monkeypatch):
    data, config, calls, _ = setup_reports(tmp_path, monkeypatch)
    job = sharing.Reports(config, data / "records.jsonl")
    requested = []

    def post(self, token, action, **kw):
        requested.append(action)
        if action == "policy":
            assert kw == {}
            return dict(notice=sharing.NOTICE, days=7, revision=2, note="Revised")
        if action == "history":
            return dict(events=[dict(at="2026-12-01", event="approved", actor="private",
                                     details=dict(days=7, counts="private"))], before=0)
        assert action == "enable"
        assert kw["days"] == 7 and kw["revision"] == 2 and "counts" not in kw
        return dict(enabled=True, notice=sharing.NOTICE, days=30, revision=3)

    monkeypatch.setattr(sharing.Sharing, "_post", post)
    preview = job.control(dict(action="preview", cadence=0))
    assert "approval" not in preview and not requested
    request = dict(action="review", cadence=0, days=30)
    consent = dict(action="approve", cadence=0, confirmed=True)
    first = job.control(request)
    assert first["days"] == 7 and first["policy"]["note"] == "Revised"
    with pytest.raises(HTTPException):
        job.control(dict(consent, days=30, approval=first["approval"]))
    for value in (True, 8, 0, "30"):
        with pytest.raises(ValueError):
            job.control(dict(request, days=value))
    proof = job.control(request)["approval"]
    with pytest.raises(ValueError):
        job.control(dict(consent, days=7, approval=proof))
    assert requested == ["policy", "policy", "enable"]
    assert job.control({"action": "status"})["mode"] == "pending"
    assert "private" not in json.dumps(job.control(dict(action="history", before=0)))
