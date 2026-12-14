"""The page's own failures and identity: a failure no view caught is said in one banner (as text, never
markup; an aborted request is not one), the header shows the version `/api/overview` serves, and the
page carries its own icon, so the browser asks for no `/favicon.ico`."""

from __future__ import annotations

import base64
import re
import shutil

import pytest
from fastapi.testclient import TestClient

from s1ops import __version__
from s1ops.demo import generate_workspace
from s1ops.web.app import STATIC_DIR, create_app
from tests.test_web_render import _all_functions, _node

HTML = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
HOSTILE = "\"'><img src=x onerror=alert(1)>"

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the page's functions")


def _js(expr: str, prelude: str = "") -> object:
    return _node(f"{prelude}\n{_all_functions()}\nprocess.stdout.write(JSON.stringify({expr}));")


@needs_node
def test_an_aborted_request_is_not_a_failure() -> None:
    assert _js('pageFailureText(Object.assign(new Error("x"), {name: "AbortError"}))') == ""


@needs_node
@pytest.mark.parametrize(("reason", "said"), [
    ("new Error(\"boom\")", "boom"),
    ("\"a string\"", "a string"),
    ("undefined", "an unknown error"),
    ("{message: \"   \"}", "an unknown error"),
    # String() of a null-prototype object throws; the banner still says something.
    ("Object.create(null)", "an unknown error"),
    ("{get name() { throw new Error('x'); }}", "an unknown error"),
    # The message is read once: a getter that answers differently the second time is not asked again.
    ("{n: 0, get message() { this.n += 1; return this.n === 1 ? 'first' : null; }}", "first"),
])
def test_a_failure_is_named_by_its_message(reason: str, said: str) -> None:
    text = _js(f"pageFailureText({reason})")
    assert text.startswith(f"Something on this page failed: {said}. Reload the page")


@needs_node
def test_a_long_message_is_cut() -> None:
    text = _js('pageFailureText(new Error("\u00e9".repeat(5000)))')
    assert "\u00e9" * 300 + "\u2026. Reload" in text and "\u00e9" * 301 not in text


@needs_node
def test_the_banner_writes_text_and_shows() -> None:
    prelude = """
const text = {textContent: "", innerHTML: ""};
const box = {hidden: true, querySelector: () => text};
const document = {getElementById: () => box};
"""
    got = _js(f"(showPageFailure(new Error({HOSTILE!r})), {{hidden: box.hidden, text: text.textContent, html: text.innerHTML}})", prelude)
    assert got["hidden"] is False and HOSTILE in got["text"] and got["html"] == ""


@needs_node
@pytest.mark.parametrize(("data", "shown"), [({"version": "0.19.0"}, "v0.19.0"), ({"version": ""}, ""), ({"version": 19}, ""), ({}, ""), (None, "")])
def test_the_version_is_the_served_string(data, shown) -> None:
    import json

    assert _js(f"versionText({json.dumps(data)})") == shown


def test_the_overview_serves_the_package_version(tmp_path) -> None:
    generate_workspace(tmp_path / "ws")
    client = TestClient(create_app(workspace_dir=tmp_path / "ws"))
    assert client.get("/api/overview").json()["version"] == __version__


def test_the_banner_is_an_alert_hidden_until_a_failure() -> None:
    assert re.search(r'<div id="page-failure" class="page-failure" role="alert" hidden>', HTML)
    assert 'data-act="page-reload"' in HTML and 'data-act="page-failure-dismiss"' in HTML


def test_the_page_carries_its_own_icon_as_data() -> None:
    m = re.search(r'<link rel="icon" type="image/svg\+xml" href="data:image/svg\+xml;base64,([A-Za-z0-9+/=]+)" />', HTML)
    assert m, "the page names its icon"
    svg = base64.b64decode(m.group(1)).decode("utf-8")
    assert svg.startswith("<svg") and "<script" not in svg
