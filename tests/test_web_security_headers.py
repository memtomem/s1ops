"""Every workbench response carries the security headers once, and the page runs only its own script:
its policy names the one inline script by its SHA-256, computed from the page as served."""

from __future__ import annotations

import base64
import hashlib
import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from s1ops.demo import generate_workspace
from s1ops.web.app import STATIC_DIR, create_app
from s1ops.web.projects import create_projects_app
from s1ops.web.security import API_CSP, SECURITY_HEADERS, PageScriptError, SecurityHeaders, page_csp, with_security_headers
from s1ops import registry

LOOPBACK = {"client": ("127.0.0.1", 50000), "base_url": "http://127.0.0.1:8765"}
NAMES = [k.decode() for k, _ in SECURITY_HEADERS]


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    ws = tmp_path_factory.mktemp("ws") / "demo"
    generate_workspace(ws)
    return ws


def _once(r) -> dict[str, str]:
    """Each security header exactly once, by name."""
    got = {}
    for name in NAMES:
        values = [v for k, v in r.headers.multi_items() if k == name]
        assert len(values) == 1, (name, values)
        got[name] = values[0]
    return got


def _script_hash(html: str) -> str:
    script = re.search(r"<script>(.*?)</script>", html, re.DOTALL).group(1)
    return "sha256-" + base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode()


def test_the_page_runs_only_its_own_script(demo) -> None:
    r = TestClient(create_app(workspace_dir=demo), **LOOPBACK).get("/")
    policy = _once(r)["content-security-policy"]
    directives = dict(d.split(" ", 1) for d in policy.split("; "))
    assert directives["default-src"] == "'none'"
    assert directives["script-src"] == f"'{_script_hash(r.text)}'"
    assert directives["connect-src"] == "'self'"
    assert directives["frame-ancestors"] == "'none'"
    assert directives["base-uri"] == "'none'" and directives["form-action"] == "'none'"
    # The PNG download draws a blob: image of the chart's SVG.
    assert directives["img-src"] == "'self' data: blob:"
    assert "unsafe-eval" not in policy and "'unsafe-inline'" not in directives["script-src"]


@pytest.mark.parametrize("path", ["/api/overview", "/api/groups", "/nothing", "/api/audit?n_boot=x", "/api/sheet"])
def test_every_other_answer_runs_nothing(demo, path) -> None:
    r = TestClient(create_app(workspace_dir=demo), **LOOPBACK).get(path)
    assert _once(r) == {k.decode(): v.decode() for k, v in SECURITY_HEADERS}
    assert _once(r)["content-security-policy"] == API_CSP


def test_a_500_carries_them_when_served_as_s1_web_serves_it() -> None:
    app = FastAPI()

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("a bug")

    r = TestClient(SecurityHeaders(app), raise_server_exceptions=False).get("/boom")
    assert r.status_code == 500 and _once(r)["x-content-type-options"] == "nosniff"


def test_the_registry_page_and_a_project_answer_carry_them_once(tmp_path, demo) -> None:
    db = tmp_path / "projects.db"
    registry.init_registry(db)
    registry.add_project(db, "demo", str(demo))
    client = TestClient(create_projects_app(db), **LOOPBACK)
    for path in ("/p/", "/p/1/"):
        assert _script_hash(client.get(path).text) in _once(client.get(path))["content-security-policy"]
    # The project's app adds them and the registry's wrapper adds nothing more.
    assert _once(client.get("/p/1/api/overview"))["content-security-policy"] == API_CSP


def test_the_committed_page_has_one_inline_script_and_no_inline_handler() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert page_csp(html)
    # A handler attribute would be blocked by the hash policy; the page wires events in its script.
    assert not re.search(r"<[^>]+\son[a-z]+\s*=", html.split("<script>")[0])


@pytest.mark.parametrize("html", ["<p>no script</p>", "<script>a()</script><script>b()</script>", '<script src="x.js"></script>'])
def test_a_page_that_is_not_one_inline_script_is_refused(html) -> None:
    with pytest.raises(PageScriptError):
        page_csp(html)


def test_a_header_the_response_set_is_kept() -> None:
    own = [(b"content-security-policy", b"default-src 'self'")]
    out = with_security_headers(own)
    assert [v for k, v in out if k == b"content-security-policy"] == [b"default-src 'self'"]
    assert with_security_headers(out) == out
