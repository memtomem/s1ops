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
from s1ops.web.app import SHEET_REFUSED, STATIC_DIR, create_app
from s1ops.web.projects import create_projects_app
from s1ops.web.security import API_CSP, LOCAL_ONLY, LocalAuthority, SECURITY_HEADERS, PageScriptError, SecurityHeaders, page_csp, with_security_headers
from s1ops import registry

LOOPBACK = {"client": ("127.0.0.1", 50000), "base_url": "http://127.0.0.1:8765"}
# Written out here rather than read from `SECURITY_HEADERS`, so a header dropped or weakened there fails.
EXPECTED = {
    "content-security-policy": "default-src 'none'; frame-ancestors 'none'",
    "x-frame-options": "DENY",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-resource-policy": "same-origin",
}
NAMES = list(EXPECTED)


def test_the_constants_are_the_expected_set() -> None:
    assert {k.decode(): v.decode() for k, v in SECURITY_HEADERS} == EXPECTED
    assert API_CSP == EXPECTED["content-security-policy"]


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


def _directives(policy: str) -> dict[str, str]:
    """A policy's directives by name, each named once (a second one would go unchecked)."""
    pairs = [d.split(" ", 1) for d in policy.split("; ")]
    assert len({name for name, _ in pairs}) == len(pairs), policy
    return dict(pairs)


def _script_hash(html: str) -> str:
    script = re.search(r"<script>(.*?)</script>", html, re.DOTALL).group(1)
    return "sha256-" + base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode()


def test_the_page_runs_only_its_own_script(demo) -> None:
    r = TestClient(create_app(workspace_dir=demo), **LOOPBACK).get("/")
    policy = _once(r)["content-security-policy"]
    directives = _directives(policy)
    assert directives["default-src"] == "'none'"
    assert directives["script-src"] == f"'{_script_hash(r.text)}'"
    assert directives["connect-src"] == "'self'"
    assert directives["frame-ancestors"] == "'none'"
    assert directives["base-uri"] == "'none'" and directives["form-action"] == "'none'"
    # The PNG download draws a blob: image of the chart's SVG.
    assert directives["img-src"] == "'self' data: blob:"
    assert directives["style-src"] == "'unsafe-inline'"
    assert set(directives) == {"default-src", "script-src", "style-src", "img-src", "connect-src", "base-uri", "form-action", "frame-ancestors"}
    assert {k: v for k, v in _once(r).items() if k != "content-security-policy"} == {k: v for k, v in EXPECTED.items() if k != "content-security-policy"}
    assert "unsafe-eval" not in policy and "'unsafe-inline'" not in directives["script-src"]


@pytest.mark.parametrize(("path", "status"), [("/api/overview", 200), ("/api/groups", 200), ("/nothing", 404), ("/api/audit?n_boot=x", 422)])
def test_every_other_answer_runs_nothing(demo, path, status) -> None:
    r = TestClient(create_app(workspace_dir=demo), **LOOPBACK).get(path)
    assert r.status_code == status
    assert _once(r) == EXPECTED


def test_the_sheet_refused_to_another_computer_carries_them(demo) -> None:
    r = TestClient(create_app(workspace_dir=demo), client=("10.0.0.5", 50000), base_url="http://127.0.0.1:8765").get("/api/sheet")
    assert r.status_code == 403
    assert _once(r) == EXPECTED


def test_a_500_carries_them_when_served_as_s1_web_serves_it(demo, monkeypatch) -> None:
    import uvicorn

    from s1ops.cli import main

    served: list = []
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: served.append(app))
    assert main(["web", "--workspace", str(demo), "--host", "127.0.0.1", "--port", "8765"]) == 0
    (app,) = served
    assert isinstance(app, SecurityHeaders)
    assert isinstance(app.app, LocalAuthority)
    inner: FastAPI = app.app.app

    @inner.get("/boom")
    def boom() -> None:
        raise RuntimeError("a bug")

    r = TestClient(app, raise_server_exceptions=False, **LOOPBACK).get("/boom")
    assert r.status_code == 500
    assert _once(r) == EXPECTED


@pytest.mark.parametrize("args", [["--workspace"], ["--host", "0.0.0.0", "--workspace"], ["--demo"]], ids=["loopback", "docker", "demo"])
def test_only_a_request_that_names_this_computer_is_answered(demo, monkeypatch, args) -> None:
    import uvicorn

    from s1ops.cli import main

    served = []

    def run(app, **kw) -> None:  # while the server would run: --demo removes its workspace afterwards
        served.append(app)
        # Docker's bridge gives the request another client address, so only its name can be checked.
        client = TestClient(app, client=("172.17.0.1", 50000), base_url="http://127.0.0.1:8775")
        assert client.get("/api/overview").json()["n_records"] == 160
        for path in ("/", "/api/overview", "/api/labelaudit", "/api/sheet"):
            for headers in ({"Host": "rebound.example"}, {"Host": "192.168.0.7:8775"}, {"Host": "0.0.0.0:8765"}, {"X-Forwarded-For": "10.0.0.1"}, {"Host": "127.0.0.1.evil.example"}):
                r = client.get(path, headers=headers)
                assert r.status_code == 403 and r.json()["detail"] == LOCAL_ONLY, (path, headers)
                assert _once(r) == EXPECTED and r.headers["cache-control"] == "no-store"
            for host in ("127.0.0.1:8775", "localhost:28765", "localhost"):
                # The sheet has a stricter rule of its own: a loopback client.
                expected = 403 if path == "/api/sheet" else 200
                r = client.get(path, headers={"Host": host})
                assert r.status_code == expected and (expected == 200 or r.json()["detail"] == SHEET_REFUSED), (path, host)

    monkeypatch.setattr(uvicorn, "run", run)
    assert main(["web", *args, *([str(demo)] if args[-1] == "--workspace" else [])]) == 0
    assert len(served) == 1


def test_the_registry_page_and_a_project_answer_carry_them_once(tmp_path, demo) -> None:
    db = tmp_path / "projects.db"
    registry.init_registry(db)
    registry.add_project(db, "demo", str(demo))
    client = TestClient(create_projects_app(db), **LOOPBACK)
    for path in ("/p/", "/p/1/"):
        r = client.get(path)
        directives = _directives(_once(r)["content-security-policy"])
        assert directives["script-src"] == f"'{_script_hash(r.text)}'"
    # The project's app adds them and the registry's wrapper adds nothing more.
    assert _once(client.get("/p/1/api/overview"))["content-security-policy"] == API_CSP


def test_the_committed_page_has_one_inline_script_and_no_inline_handler() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert page_csp(html)
    # A handler attribute would be blocked by the hash policy; the page wires events in its script.
    assert not re.search(r"<[^>]+\son[a-z]+\s*=", html.split("<script>")[0], re.IGNORECASE)
    # Nor in the markup the script writes: no quoted `on...="` attribute in any string it builds (an unquoted
    # one is not looked for here; the policy blocks it either way).
    assert not re.search(r"""\son[a-z]+\s*=\s*[\\]?["'`]""", html.split("<script>")[1], re.IGNORECASE)


@pytest.mark.parametrize("html", [
    "<p>no script</p>",
    "<script>a()</script><script>b()</script>",
    '<script src="x.js"></script>',
    '<script>a()</script><SCRIPT src="x.js"></SCRIPT>',
    "<!-- <script>a()</script> -->",
    "<script type=module>a()</script>",
    # Round 5: shapes a browser reads differently from a pattern or from Python's HTML parser.
    "<script>a()</script><svg><style><script>b()</script></style></svg>",
    "<script/>a()</script>",
    "<script>a()",
    '<script>const s="<!--<script></script>-->";a()</script>',
    "<script>a()</script/><script>b()</script>",
    '<script>const m = "<!-- x -->";</script>',
    "<!-- <script>b()</script> --><script>a()</script>",
])
def test_a_page_that_is_not_one_inline_script_is_refused(html) -> None:
    with pytest.raises(PageScriptError):
        page_csp(html)


def test_the_hash_is_of_the_script_as_written() -> None:
    script = 'const re = /a<\\/b/; if (a < b && c > d) f("</ script>");'
    policy = _directives(page_csp(f"<p>x</p><script>{script}</script>"))
    assert policy["script-src"] == "'sha256-" + base64.b64encode(hashlib.sha256(script.encode()).digest()).decode() + "'"


@pytest.mark.parametrize("before", ['<style>.e::before{content:"<!-- -->"}</style>', "<!-- a note -->", "<p>a</p>\n"])
def test_a_closed_comment_or_markup_before_the_script_is_accepted(before) -> None:
    assert _directives(page_csp(f"{before}<script>run()</script>"))["script-src"] == "'sha256-" + base64.b64encode(hashlib.sha256(b"run()").digest()).decode() + "'"


def test_a_header_the_response_set_is_kept() -> None:
    own = [(b"content-security-policy", b"default-src 'self'")]
    out = with_security_headers(own)
    assert [v for k, v in out if k == b"content-security-policy"] == [b"default-src 'self'"]
    assert with_security_headers(out) == out
