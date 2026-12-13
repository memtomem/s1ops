"""Browser tests of the web workbench: a real server on 127.0.0.1 over a seeded demo workspace.

Run from the repository root (outside pytest's testpaths, so the offline suite never collects them):

    uv sync --all-extras --group e2e
    uv run playwright install chromium        # or set S1_E2E_CHANNEL=chrome to use an installed Chrome
    (cd e2e && npm ci)                        # axe-core, injected from node_modules, never from a CDN
    uv run pytest e2e -p no:cacheprovider

Screenshots of every view are written to e2e/artifacts/ for a person to look at; nothing compares them.
"""

from __future__ import annotations

import os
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

E2E = Path(__file__).resolve().parent
AXE = E2E / "node_modules" / "axe-core" / "axe.min.js"
ARTIFACTS = E2E / "artifacts"

playwright_api = pytest.importorskip("playwright.sync_api", reason="uv sync --group e2e installs playwright")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(app) -> Iterator[str]:
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("the workbench did not start")
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture(scope="session")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("ws") / "demo"
    generate_workspace(root)
    return root


@pytest.fixture(scope="session")
def workbench(workspace: Path) -> Iterator[str]:
    yield from _serve(create_app(workspace_dir=workspace))


@pytest.fixture(scope="session")
def registry_server(workspace: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    db = tmp_path_factory.mktemp("db") / "projects.db"
    registry.init_registry(db)
    registry.add_project(db, "demo", str(workspace), "Demo workspace")
    yield from _serve(create_projects_app(db))


@pytest.fixture(scope="session")
def browser() -> Iterator[object]:
    channel = os.environ.get("S1_E2E_CHANNEL") or None
    with playwright_api.sync_playwright() as p:
        b = p.chromium.launch(channel=channel)
        try:
            yield b
        finally:
            b.close()


@pytest.fixture()
def page(browser) -> Iterator[object]:
    context = browser.new_context(viewport={"width": 1400, "height": 900})
    pg = context.new_page()
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    pg.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    pg.js_errors = errors
    try:
        yield pg
    finally:
        context.close()


@pytest.fixture(scope="session")
def axe_source() -> str:
    if not AXE.is_file():
        pytest.skip("run `npm ci` in e2e/ to install axe-core")
    return AXE.read_text(encoding="utf-8")
