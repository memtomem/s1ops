"""Browser tests of the web workbench: a real server on 127.0.0.1 over a seeded demo workspace.

Run from the repository root (outside pytest's testpaths, so the offline suite never collects them):

    uv sync --all-extras --group e2e
    uv run playwright install chromium        # or set S1_E2E_CHANNEL=chrome to use an installed Chrome
    (cd e2e && npm ci)                        # axe-core, injected from node_modules, never from a CDN
    uv run pytest e2e -p no:cacheprovider

Screenshots of every view are written to e2e/artifacts/ for a person to look at. test_visual.py compares
each view with its reference in e2e/baseline/, on the E2E workflow's runner only (S1_E2E_VISUAL).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn

from s1ops import registry
from s1ops.demo import generate_workspace
from s1ops.web.app import create_app
from s1ops.web.projects import create_projects_app
from tests.test_promotion import promotion_doc

E2E = Path(__file__).resolve().parent
AXE = E2E / "node_modules" / "axe-core" / "axe.min.js"
ARTIFACTS = E2E / "artifacts"
PROMOTED = "jev-1.14.0-rc1"
"""The demo's candidate model, given an `s1 promote` report in the workspace."""

playwright_api = pytest.importorskip("playwright.sync_api", reason="uv sync --group e2e installs playwright")


def _serve(app) -> Iterator[str]:
    # The socket is bound here and handed to uvicorn, so no other process can take the port between
    # choosing it and serving on it.
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 15
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("the workbench server stopped before it started")
            if time.monotonic() > deadline:
                raise RuntimeError("the workbench did not start within 15 s")
            time.sleep(0.05)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        sock.close()


@pytest.fixture(autouse=True, scope="session")
def _not_in_a_container() -> Iterator[None]:
    """The Workbench serves other commands in a container, whose paths these tests could not run."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("s1ops.web.app._in_container", lambda: False)
        yield


@pytest.fixture(scope="session")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("ws") / "demo"
    generate_workspace(root)
    # An `s1 promote` report that found the candidate not replaceable, so the checkpoint view draws
    # its table and its warning (and axe checks both).
    (root / "promotion").mkdir()
    (root / "promotion" / "promotion.json").write_text(json.dumps(promotion_doc(PROMOTED, replaceable=False)), encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def workbench(workspace: Path) -> Iterator[str]:
    yield from _serve(create_app(workspace_dir=workspace))


@pytest.fixture()
def own_workbench(workspace: Path, tmp_path: Path) -> Iterator[tuple[str, Path]]:
    """A workbench over a copy of the workspace, for a test that writes files into it."""
    root = tmp_path / "demo"
    shutil.copytree(workspace, root)
    for url in _serve(create_app(workspace_dir=root)):
        yield url, root


@pytest.fixture(scope="session")
def registry_server(workspace: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    db = tmp_path_factory.mktemp("db") / "projects.db"
    registry.init_registry(db)
    registry.add_project(db, "demo", str(workspace), "Demo workspace")
    yield from _serve(create_projects_app(db))


@pytest.fixture()
def own_registry(workspace: Path, tmp_path: Path) -> Iterator[tuple[str, Path]]:
    """A registry of its own with no project, for a test that adds one through the page."""
    db = tmp_path / "projects.db"
    registry.init_registry(db)
    for url in _serve(create_projects_app(db)):
        yield url, db


@pytest.fixture(scope="session")
def browser() -> Iterator[object]:
    channel = os.environ.get("S1_E2E_CHANNEL") or None
    with playwright_api.sync_playwright() as p:
        b = p.chromium.launch(channel=channel)
        # Each page starts in the browser's language, and a context's is the computer's unless given: English
        # here, so the tests read the same on every computer. A test of another language names its locale.
        new_context = b.new_context
        b.new_context = lambda **options: new_context(**{"locale": "en-US", **options})
        try:
            yield b
        finally:
            b.close()


@pytest.fixture()
def page(browser) -> Iterator[object]:
    context = browser.new_context(viewport={"width": 1400, "height": 900})
    pg = context.new_page()
    errors: list[str] = []
    failed: list[str] = []
    pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    pg.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    # Every response the page got with an error status (the page carries its own icon, so the browser
    # asks for no /favicon.ico).
    pg.on("response", lambda r: failed.append(f"{r.status} {r.url}") if r.status >= 400 else None)
    pg.js_errors = errors
    pg.failed_responses = failed
    try:
        yield pg
    finally:
        context.close()


@pytest.fixture(scope="session")
def axe_source() -> str:
    if not AXE.is_file():
        # CI sets S1_E2E_REQUIRE_AXE, so a missing install fails there instead of skipping.
        if os.environ.get("S1_E2E_REQUIRE_AXE"):
            pytest.fail(f"{AXE} is missing: run `npm ci` in e2e/")
        pytest.skip("run `npm ci` in e2e/ to install axe-core")
    return AXE.read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def temporary_workbench(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    from s1ops.cli import _demo_sheet
    from s1ops.web.security import SecurityHeaders

    root = tmp_path_factory.mktemp("temporary-workbench")
    sheet = _demo_sheet(root)
    yield from _serve(SecurityHeaders(create_app(root, sheet_path=sheet, temporary_demo=True)))
