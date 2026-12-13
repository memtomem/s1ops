"""The page aborts a read that a newer request made pointless (a view asked again, or a Refresh), and
an aborted read is never shown as a failure. A change to the registry is never aborted."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops.demo import generate_workspace
from s1ops.web.app import create_app
from tests.test_web_render import _all_functions, _declarations, _node

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the page's functions")


@pytest.fixture(scope="module")
def audit(tmp_path_factory) -> dict:
    ws = generate_workspace(tmp_path_factory.mktemp("ws") / "w")
    return TestClient(create_app(Path(ws["records"]).parent)).get("/api/audit", params={"n_boot": 20}).json()


def _run(steps: str, payload: dict) -> dict:
    """`runView("calib")` with a `fetchJson` that answers only when a step settles it and that, as a
    browser's does, rejects with an AbortError when its signal is aborted."""
    group = {k: payload["groups"][0][k] for k in ("question_id", "model_served", "primitive")}
    js = f"""
let STATE = {{view: "calib"}};
let viewSeq = {{}}, loadedSig = {{}}, viewData = {{}}, generation = 0, TSTATE = {{}}, policySeq = 0;
let GROUPS = [{{...{json.dumps(group)}, n: 160}}], groupsState = "ok", groupsError = "";
const els = {{}};
const el = id => (els[id] ??= {{id, innerHTML: "", textContent: "", value: "", attrs: {{}},
  setAttribute(k, v) {{ this.attrs[k] = v; }}, removeAttribute(k) {{ delete this.attrs[k]; }}}});
const document = {{getElementById: el, querySelectorAll: () => []}};
const pending = [];
const fetchJson = (url, signal) => new Promise((resolve, reject) => {{
  const entry = {{url, signal, resolve, reject}};
  pending.push(entry);
  if (signal) signal.addEventListener("abort", () => reject(new DOMException("The operation was aborted.", "AbortError")));
}});
const tick = () => new Promise(r => setTimeout(r, 0));
const payload = {json.dumps(payload)};
const out = {{}};
{_all_functions()}
STATE = {{...defaultState(), view: "calib"}};
(async () => {{
{steps}
process.stdout.write(JSON.stringify(out));
}})();
"""
    return _node(js)


SUPERSEDED = """
  runView("calib");
  const first = pending[0];
  STATE = {...STATE, nboot: 1000};
  runView("calib");
  const second = pending[1];
  await tick(); await tick();
  out.firstAborted = first.signal.aborted;
  out.secondAborted = second.signal.aborted;
  out.errorShown = el("calib-container").innerHTML.includes("ERROR");
  out.status = el("loaded-at").textContent;
  second.resolve(payload);
  await tick(); await tick();
  out.rendered = el("calib-container").innerHTML.includes('<svg class="chart"');
  out.kept = "calib" in viewData;
  out.held = Object.keys(viewAborts());
"""


@needs_node
def test_a_newer_request_of_a_view_aborts_the_older_one_and_nothing_shows_it(audit) -> None:
    out = _run(SUPERSEDED, audit)
    assert (out["firstAborted"], out["secondAborted"]) == (True, False)
    assert out["errorShown"] is False
    assert out["status"] == "Loading Calibration…"
    assert (out["rendered"], out["kept"], out["held"]) == (True, True, [])


REFRESHED = """
  runView("calib");
  const first = pending[0];
  // What refresh() does before it runs the view again.
  Object.keys(viewAborts()).forEach(abortView);
  generation += 1;
  await tick(); await tick();
  out.aborted = first.signal.aborted;
  out.errorShown = el("calib-container").innerHTML.includes("ERROR");
"""


@needs_node
def test_a_refresh_aborts_the_requests_on_their_way(audit) -> None:
    assert _run(REFRESHED, audit) == {"aborted": True, "errorShown": False}


@needs_node
def test_the_refresh_aborts_before_it_outdates() -> None:
    src = dict(_declarations())["refresh"]
    assert src.index("forEach(abortView)") < src.index("generation += 1")


CURRENT_ABORT = """
  // An AbortError for a request still current (none is aborted so, but the rule is that an abort is
  // never an error card).
  const failing = () => Promise.reject(new DOMException("The operation was aborted.", "AbortError"));
  out.outcome = await run(failing, "calib-container", {isCurrent: () => true});
  out.errorShown = el("calib-container").innerHTML !== "";
"""


@needs_node
def test_an_abort_is_never_an_error_card(audit) -> None:
    assert _run(CURRENT_ABORT, audit) == {"outcome": {"aborted": True}, "errorShown": False}


def test_reads_take_a_signal_and_a_change_to_the_registry_does_not() -> None:
    src = dict(_declarations())
    assert "{signal}" in src["fetchJson"]
    assert "signal" not in src["sendJson"]
    assert "signal" not in src["submitProject"]
