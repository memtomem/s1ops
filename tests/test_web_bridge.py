import secrets

import pytest
from fastapi.testclient import TestClient

from s1ops import registry
from s1ops.cli import _demo_sheet, main
from s1ops.web import bridge
from s1ops.web.app import create_app
from s1ops.web.projects import create_projects_app
from s1ops.web.security import SecurityHeaders

BASE = "http://127.0.0.1:18453"
ORIGIN = {"Origin": BASE}
PATH = "/api/registry/projects"


@pytest.fixture
def context(tmp_path, monkeypatch):
    key = secrets.token_hex(32)
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(bridge, "DATA", data.resolve())
    workspace = data / "workspace"
    workspace.mkdir()
    db = tmp_path / "registry.db"
    registry.init_registry(db)
    app = SecurityHeaders(bridge.BridgeAuth(create_projects_app(db), key.encode()))
    with TestClient(app, base_url=BASE, client=("172.17.0.1", 54321)) as client:
        yield client, ("s1ops", key), workspace, db


def test_pages_and_writes_require_login_and_local_origin(context):
    client, auth, root, db = context
    for url in ("/", "/p/", PATH, "/p/1/api/overview"):
        for user in (None, ("s1ops", "incorrect")):
            denied = client.get(url, auth=user)
            assert denied.status_code == 401 and "no-store" in denied.headers["cache-control"]
            assert "Basic" in denied.headers["www-authenticate"]
    for headers in ({"Host": "example.org"}, {"Via": "proxy"}, {"X-Forwarded-For": "127.0.0.1"},
                    {"Origin": "null"}, {"Sec-Fetch-Site": "same-site"}, {"Origin": BASE + "0"}):
        assert client.get(PATH, auth=auth, headers=headers).status_code == 403
    for name, value in (("authorization", "Basic bad"), ("host", "127.0.0.1"), ("origin", BASE)):
        res = client.get(PATH, headers=[(name, value)] * 2)
        assert res.status_code in (401, 403)
    record = {"slug": "new", "workspace_path": str(root)}
    for headers in ({}, {"Origin": "https://example.org"}, ORIGIN | {"Sec-Fetch-Site": "cross-site"}):
        assert client.post(PATH, json=record, headers=headers, auth=auth).status_code == 403
    assert not registry.list_projects(db)
    client.auth = auth
    created = client.post(PATH, json=record, headers=ORIGIN)
    assert created.status_code == 201
    assert "no-store" in created.headers["cache-control"]
    assert client.get("/p/1/api/overview").status_code == 200
    assert client.patch(PATH + "/1", headers=ORIGIN, json={"name": "New"}).status_code == 200
    assert client.delete(PATH + "/1", headers=ORIGIN).status_code == 200
    assert not registry.list_projects(db) and root.is_dir()


def test_registry_cannot_open_an_external_project(context):
    client, auth, root, db = context
    outside = db.parent
    alias = root.parent / "alias"
    alias.symlink_to(outside, target_is_directory=True)
    for path in (outside, alias, root / ".." / ".."):
        assert client.post(PATH, json={"slug": "outside", "workspace_path": str(path)},
                           headers=ORIGIN, auth=auth).status_code == 403
    registry.add_project(db, "external", str(outside))
    assert client.get("/p/1/api/overview", auth=auth).status_code == 403


def test_bridge_protects_real_sheet_even_inside_container(context):
    _, auth, root, _ = context
    sheet = _demo_sheet(root)
    app = bridge.BridgeAuth(create_app(root, sheet_path=sheet), auth[1].encode())
    for host in ("127.0.0.1", "172.17.0.1"):
        with TestClient(app, base_url=BASE, client=(host, 4321)) as client:
            for path in ("/", "/api/sheet", "/api/overview"):
                assert client.get(path).status_code == 401
            response = client.get("/api/sheet", auth=auth)
            assert "no-store" in response.headers["cache-control"]
            form = response.json()["sheet"]
            assert len(form["items"]) == 12 and form["memory_only"] and "key" not in form


def test_key_file_and_cli_fail_closed(context, monkeypatch):
    _, auth, root, db = context
    key = db.parent / "password"
    key.write_text(auth[1] + "\n")
    key.chmod(0o644)
    with pytest.raises(ValueError):
        bridge.read_key(str(key))
    key.chmod(0o600)
    assert bridge.read_key(str(key)) == auth[1].encode()
    link = root / "pointer"
    link.symlink_to(key)
    with pytest.raises(ValueError):
        bridge.read_key(str(link))
    key.write_text("short")
    monkeypatch.setattr("uvicorn.run", lambda *a, **kw: pytest.fail("unexpected server start"))
    args = ["web", "--bridge-key-file", str(key)]
    assert main([*args, "--db", str(db)]) == 1
    assert main([*args, "--host", "0.0.0.0", "--db", str(db)]) == 1
    assert main([*args, "--host", "0.0.0.0", "--demo"]) == 1
    assert main([*args, "--host", "0.0.0.0", "--workspace", str(db.parent)]) == 1
