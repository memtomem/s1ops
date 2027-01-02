"""Every view of the workbench, in a browser: it loads, throws nothing, and axe finds no serious issue.

The node suites in tests/ run the page's functions over API responses; only a browser shows layout,
the accessibility tree and the page's own script running against the real server.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
PROMOTED = "jev-1.14.0-rc1"  # conftest.PROMOTED: the model the workspace has a promotion report for
VIEWS = ["overview", "calib", "policy", "lint", "slices", "compare", "drift", "checkpoints", "review"]
CONTAINER = {
    "overview": "overview-container", "calib": "calib-container", "policy": "policy-container",
    "lint": "lint-container", "slices": "slices-container", "compare": "compare-container",
    "drift": "drift-container", "checkpoints": "checkpoints-container", "review": "review-container",
    "projects": "projects-container",
}
# The browser's own console line for a response with an error status. Every such response is checked
# by its status and address instead (`page.failed_responses`).
RESOURCE_STATUS = re.compile(r"^console\.error: Failed to load resource: ")
SERIOUS = {"serious", "critical"}


def _settled(page, container: str) -> None:
    """Wait for the view's outcome line (`#loaded-at`, which `runView` writes when the loader
    settles) and require a success. A view waiting for /api/groups draws a card of its own before
    its data arrives, so the container's text alone does not say the view has loaded."""
    page.wait_for_function(
        """id => {
          const c = document.getElementById(id);
          const line = document.getElementById("loaded-at").textContent;
          return c !== null && /^(Loaded |Failed to load )/.test(line) && !c.querySelector(".skeleton");
        }""",
        arg=container,
        timeout=30_000,
    )
    line = page.text_content("#loaded-at")
    assert line.startswith("Loaded "), line
    assert page.failed_responses == [], page.failed_responses


def _js_errors(page) -> list[str]:
    return [e for e in page.js_errors if not RESOURCE_STATUS.match(e)]


def _axe(page, axe_source: str) -> list[dict]:
    # Evaluated by the browser's debugger, not as a <script> of the page: the page's policy runs only
    # its own script (`s1ops.web.security.page_csp`), so an added tag would be blocked, as it should be.
    page.evaluate(axe_source + "\n;undefined")
    result = page.evaluate("async () => await axe.run(document, {resultTypes: ['violations']})")
    return [v for v in result["violations"] if v.get("impact") in SERIOUS]


def _describe(violations: list[dict]) -> str:
    return json.dumps(
        [{"id": v["id"], "impact": v["impact"], "nodes": [n["target"] for n in v["nodes"][:5]]} for v in violations],
        indent=1,
    )


@pytest.mark.parametrize("view", VIEWS)
def test_each_view_loads_without_script_errors(page, workbench: str, view: str) -> None:
    page.goto(f"{workbench}/#{view}")
    _settled(page, CONTAINER[view])
    assert page.get_attribute(f"#nav-{view}", "aria-selected") == "true"
    ARTIFACTS.mkdir(exist_ok=True)
    page.screenshot(path=str(ARTIFACTS / f"workspace-{view}.png"), full_page=True)
    assert _js_errors(page) == []


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("view", VIEWS)
def test_each_view_has_no_serious_axe_violation(page, workbench: str, axe_source: str, view: str, scheme: str) -> None:
    page.emulate_media(color_scheme=scheme)
    page.goto(f"{workbench}/#{view}")
    _settled(page, CONTAINER[view])
    violations = _axe(page, axe_source)
    assert violations == [], _describe(violations)


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("view", ["policy", "drift", "checkpoints"])
def test_a_view_over_an_unread_policy_file_is_drawn_and_says_so(page, own_workbench, axe_source: str, view: str, scheme: str) -> None:
    # A policy file that cannot be read fails no request of these views: each is drawn under a card
    # naming the file, and its status line says it is partial.
    url, root = own_workbench
    (root / "policy.json").write_text("{not json", encoding="utf-8")
    page.emulate_media(color_scheme=scheme)
    page.goto(f"{url}/#{view}")
    page.wait_for_function("() => /^(Partially loaded |Loaded |Failed to load )/.test(document.getElementById('loaded-at').textContent)", timeout=30_000)
    line = page.text_content("#loaded-at")
    assert line.startswith("Partially loaded ") and "policy.json" in line, line
    cards = page.locator(f"#{CONTAINER[view]} > .card")
    first = cards.first.text_content()
    assert "FILE NOT READ" in first and "policy.json: not valid JSON" in first
    assert cards.count() > 1
    assert page.failed_responses == [] and _js_errors(page) == []
    violations = _axe(page, axe_source)
    assert violations == [], _describe(violations)


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("view, card", [
    ("overview", "#overview-next > .card:first-child"),
    ("calib", "#calib-container > .card:first-child"),
    ("slices", "#slices-container > .card:nth-last-child(2)"),  # directly above the label ranking
])
def test_a_view_over_an_unread_fit_file_is_drawn_and_says_so(page, own_workbench, axe_source: str, view: str, card: str, scheme: str) -> None:
    url, root = own_workbench
    (root / "fits.json").write_text("{not json", encoding="utf-8")
    page.emulate_media(color_scheme=scheme)
    page.goto(f"{url}/#{view}")
    page.wait_for_function("() => /^(Partially loaded |Loaded |Failed to load )/.test(document.getElementById('loaded-at').textContent)", timeout=30_000)
    line = page.text_content("#loaded-at")
    assert line.startswith("Partially loaded ") and "fits.json" in line, line
    shown = page.text_content(card)
    assert "FILE NOT READ" in shown and "fits.json: not valid JSON" in shown
    page.wait_for_function("() => document.getElementById('overview-meta').textContent.endsWith('Not read: fits.json')")
    assert page.failed_responses == [] and _js_errors(page) == []
    violations = _axe(page, axe_source)
    assert violations == [], _describe(violations)


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("view, name, card", [
    ("slices", "features.jsonl", "#slices-container > .card:first-child"),
    ("lint", "probe_records.jsonl", "#lint-container > .card:nth-child(2)"),  # below the findings, above the probes
    ("compare", "records_kev.jsonl", "#compare-container > .card:first-child"),
    ("compare", "judge_grades.jsonl", "#compare-container > .card:last-child"),
    ("checkpoints", "training_manifest-x.json", "#checkpoints-container > .card:first-child"),
    ("checkpoints", "trainrun-x.json", "#checkpoints-container > .card:first-child"),
    ("checkpoints", "promotion-x.json", "#checkpoints-container > .card:first-child"),
])
def test_a_view_over_an_unread_input_is_drawn_and_says_so(page, own_workbench, axe_source: str, view: str, name: str, card: str, scheme: str) -> None:
    url, root = own_workbench
    (root / name).write_text("{not json", encoding="utf-8")
    page.emulate_media(color_scheme=scheme)
    page.goto(f"{url}/#{view}")
    page.wait_for_function("() => /^(Partially loaded |Loaded |Failed to load )/.test(document.getElementById('loaded-at').textContent)", timeout=30_000)
    line = page.text_content("#loaded-at")
    assert line.startswith("Partially loaded ") and name in line, line
    shown = page.text_content(card)
    assert "FILE NOT READ" in shown and f"{name}: {'line 1: ' if name.endswith('.jsonl') else ''}not valid JSON" in shown
    assert page.failed_responses == [] and _js_errors(page) == []
    violations = _axe(page, axe_source)
    assert violations == [], _describe(violations)


def test_the_nav_walks_every_tab_by_keyboard(page, workbench: str) -> None:
    page.goto(f"{workbench}/#overview")
    _settled(page, CONTAINER["overview"])
    page.focus("#nav-overview")
    seen = ["overview"]
    for _ in VIEWS[1:]:
        page.keyboard.press("ArrowDown")
        seen.append(page.evaluate("document.activeElement.dataset.view"))
    assert seen == VIEWS


def test_the_registry_list_and_a_project_page_load(page, registry_server: str, axe_source: str) -> None:
    page.goto(f"{registry_server}/p/")
    _settled(page, CONTAINER["projects"])
    assert "demo" in page.text_content("#projects-container")
    violations = _axe(page, axe_source)
    assert violations == [], _describe(violations)
    ARTIFACTS.mkdir(exist_ok=True)
    page.screenshot(path=str(ARTIFACTS / "registry-list.png"), full_page=True)
    project = page.get_attribute("#projects-container [data-id]", "data-id")
    assert project, "the list holds the project"
    page.goto(f"{registry_server}/p/{project}/#calib")
    _settled(page, CONTAINER["calib"])
    assert _js_errors(page) == []


def test_a_project_added_through_the_page_is_written(page, own_registry, workspace: Path) -> None:
    # The browser's own write, under the page's headers (`Referrer-Policy: no-referrer` among them):
    # the registry refuses a write whose `Origin` is not the page's, so a policy that made the browser
    # send `Origin: null` would show here as a refusal.
    from s1ops import registry

    url, db = own_registry
    page.goto(f"{url}/p/")
    _settled(page, CONTAINER["projects"])
    page.fill("#inp-project-slug", "added")
    page.fill("#inp-project-path", str(workspace))
    with page.expect_response(lambda r: r.url.endswith("/api/registry/projects") and r.request.method == "POST") as answer:
        page.click("#form-project-add button[type=submit]")
    assert answer.value.status == 201
    assert [p.slug for p in registry.list_projects(db)] == ["added"]
    page.wait_for_selector("#projects-container [data-id]")
    assert _js_errors(page) == []


def test_a_simulator_request_a_newer_one_replaced_is_aborted(page, workbench: str) -> None:
    # Each request's signal, as the page passed it to fetch: whether the page aborted a request is
    # read from its own signal (the browser's requestfailed event for an intercepted request that
    # the page aborts is not reliably delivered).
    page.add_init_script("""
      window.__reads = [];
      const pageFetch = window.fetch;
      window.fetch = (url, init) => { window.__reads.push({url: String(url), signal: init && init.signal}); return pageFetch(url, init); };
    """)
    page.goto(f"{workbench}/#policy")
    _settled(page, CONTAINER["policy"])
    held = []

    # The request for the first change is held, never answered, so only the page can end it; any
    # other is let through. (Removing the route instead could let the held request go on.)
    def hold(route) -> None:
        if "error_budget=0.2" in route.request.url:
            held.append(route)
        else:
            route.continue_()

    page.route("**/api/simulate-policy*", hold)
    page.fill("#inp-err-budget", "0.2")
    page.wait_for_function("() => window.__reads.some(r => r.url.includes('error_budget=0.2'))")
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(50)
    assert len(held) == 1 and "error_budget=0.2" in held[0].request.url
    page.fill("#inp-err-budget", "0.15")
    page.wait_for_function("() => document.getElementById('loaded-at').textContent === 'Simulator updated'")
    aborted = page.evaluate("() => window.__reads.filter(r => r.url.includes('/api/simulate-policy')).map(r => [r.url.split('error_budget=')[1], Boolean(r.signal && r.signal.aborted)])")
    assert aborted[-2:] == [["0.2", True], ["0.15", False]], aborted
    assert "ERROR" not in page.text_content("#policy-container")
    assert page.failed_responses == [] and _js_errors(page) == []


def test_the_copied_tune_command_writes_the_simulated_band(page, own_workbench) -> None:
    # The command is read back from the clipboard the page wrote, run in a shell as a viewer would,
    # and its policy compared by `policy_sha256` (never `created_at`) with the one `s1 policy tune`
    # writes for the band the sliders were moved to.
    url, root = own_workbench
    page.context.grant_permissions(["clipboard-read", "clipboard-write"], origin=url)
    page.goto(f"{url}/#policy")
    _settled(page, CONTAINER["policy"])
    page.evaluate("""() => {
      for (const [id, v] of [["inp-tau-low", "0.35"], ["inp-tau-high", "0.6"]]) {
        const el = document.getElementById(id);
        el.value = v;
        el.dispatchEvent(new Event("input", {bubbles: true}));
      }
    }""")
    page.wait_for_function("() => document.getElementById('loaded-at').textContent === 'Simulator updated'"
                           " && document.getElementById('policy-command').textContent.includes('--band 0.35 0.6')")
    page.click('[data-act="policy-copy-command"]')
    page.wait_for_function("() => document.getElementById('policy-command-status').textContent !== ''")
    assert page.text_content("#policy-command-status") == "Copied."
    command = page.evaluate("() => navigator.clipboard.readText()")
    assert command == page.text_content("#policy-command")
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    path = os.pathsep.join([str(scripts), os.path.dirname(sys.executable), os.environ.get("PATH", "")])
    env = {**os.environ, "PATH": path}
    subprocess.run(["sh", "-c", command], check=True, env=env, capture_output=True)
    argv = shlex.split(command.split(" && ", 1)[1])
    written = json.loads((root / argv[argv.index("-o") + 1]).read_text(encoding="utf-8"))["policies"]
    question = next(a.split("=", 1)[1] for a in argv if a.startswith("--question="))
    model = next(a.split("=", 1)[1] for a in argv if a.startswith("--model="))
    expected = root / "expected.json"
    subprocess.run([sys.executable, "-P", "-m", "s1ops.cli", "policy", "tune", str(root / "records.jsonl"), "--question", question,
                    "--model", model, "--band", "0.35", "0.6", "--use-calib", "-o", str(expected)], check=True, env=env, capture_output=True)
    (want,) = json.loads(expected.read_text(encoding="utf-8"))["policies"]
    assert [p["policy_sha256"] for p in written] == [want["policy_sha256"]]
    assert (written[0]["band_lo"], written[0]["band_hi"]) == (0.35, 0.6)
    # The Python code beside it writes the same file, once the command's is gone.
    out = root / argv[argv.index("-o") + 1]
    out.unlink()
    page.click('[data-act="policy-copy-python"]')
    page.wait_for_function("() => document.getElementById('policy-python-status').textContent !== ''")
    assert page.text_content("#policy-python-status") == "Copied."
    code = page.evaluate("() => navigator.clipboard.readText()")
    assert code == page.text_content("#policy-python")
    subprocess.run([sys.executable, "-c", code], check=True, env=env, capture_output=True)
    assert [p["policy_sha256"] for p in json.loads(out.read_text(encoding="utf-8"))["policies"]] == [want["policy_sha256"]]
    assert _js_errors(page) == [] and page.failed_responses == []


def test_a_simulator_redraw_keeps_the_focus_on_an_open_in_button(page, workbench: str) -> None:
    page.goto(f"{workbench}/#policy")
    _settled(page, CONTAINER["policy"])
    held = []

    def hold_update(route) -> None:
        if "error_budget=0.15" in route.request.url and not held:
            held.append(route)
        else:
            route.continue_()

    page.route("**/api/simulate-policy*", hold_update)
    page.fill("#inp-err-budget", "0.15")
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(50)
    assert len(held) == 1
    first_btn = page.locator('#policy-container .group-links button[data-act="open-group"]').first
    target_view = first_btn.get_attribute("data-view")
    first_btn.focus()
    assert page.evaluate("() => document.activeElement.dataset.view") == target_view
    held[0].continue_()
    page.wait_for_function("() => document.getElementById('loaded-at').textContent === 'Simulator updated'")
    assert page.evaluate("() => [document.activeElement.dataset.act, document.activeElement.dataset.view]") == [
        "open-group",
        target_view,
    ]
    page.keyboard.press("Enter")
    _settled(page, CONTAINER[target_view])
    assert page.evaluate("() => document.activeElement.id") == f"nav-{target_view}"
    assert _js_errors(page) == [] and page.failed_responses == []


def test_typing_in_a_drift_filter_continues_when_groups_answer_late(page, workbench: str) -> None:
    held = []

    def hold_groups(route) -> None:
        if not held:
            held.append(route)
        else:
            route.continue_()

    page.route("**/api/groups", hold_groups)
    page.goto(f"{workbench}/#/drift")
    _settled(page, CONTAINER["drift"])
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(50)
    assert len(held) == 1
    first_filter = page.locator("#drift-container input.tk-filter").first
    first_filter.focus()
    page.keyboard.type("ab")
    assert first_filter.input_value() == "ab"
    held[0].continue_()
    page.wait_for_function("() => document.querySelectorAll('#flt-group option').length > 1")
    page.keyboard.type("cd")
    assert first_filter.input_value() == "abcd"
    assert page.evaluate("() => document.activeElement.classList.contains('tk-filter')") is True
    assert _js_errors(page) == [] and page.failed_responses == []


def test_a_group_card_opens_its_group_in_another_view(page, workbench: str) -> None:
    page.goto(f"{workbench}/#calib")
    _settled(page, CONTAINER["calib"])
    button = page.locator('#calib-container .group-links button[data-view="policy"]').first
    qid, model, prim = (button.get_attribute(f"data-{k}") for k in ("qid", "model", "prim"))
    button.click()
    _settled(page, CONTAINER["policy"])
    # The Simulator's tab has the focus, its group is the card's, and the address says so.
    assert page.evaluate("() => document.activeElement.id") == "nav-policy"
    picked = page.evaluate("() => { const g = GROUPS[parseInt(document.getElementById('inp-group').value, 10)]; return [g.question_id, g.model_served, g.primitive]; }")
    assert picked == [qid, model, prim]
    assert page.evaluate("() => location.hash").startswith("#/policy?")
    # Back returns to the calibration view.
    page.go_back()
    _settled(page, CONTAINER["calib"])
    assert _js_errors(page) == []


def test_a_drift_question_of_two_models_opens_compare(page, workbench: str) -> None:
    page.goto(f"{workbench}/#drift")
    _settled(page, CONTAINER["drift"])
    button = page.locator('#drift-container [data-act="open-question"]').first
    qid = button.get_attribute("data-qid")
    button.click()
    _settled(page, CONTAINER["compare"])
    assert page.evaluate("() => document.activeElement.id") == "nav-compare"
    assert f"cq={qid}" in page.evaluate("() => decodeURIComponent(location.hash)")
    assert _js_errors(page) == []


def test_an_id_with_a_carriage_return_opens_its_own_question(page, own_workbench) -> None:
    # The HTML parser turns a plain carriage return into a line feed, so each control that names the
    # question in an attribute would open the one named with a line feed, or none.
    url, root = own_workbench
    cr, model = "q\rx", "m\rx"
    for name, shift in (("records.jsonl", 0), ("records_canary.jsonl", 3)):
        rows = [
            {"schema": "s1-record/1", "dataset": "d", "item_id": f"i{i}", "question_id": q, "primitive": "noul",
             "model_requested": model, "model_served": model, "p": round(0.05 + 0.1 * ((i + shift) % 10), 2), "label": i % 2 == 0}
            for q in (cr, "q\nx", "a", "b", "c", "d", "e") for i in range(20)
        ]
        (root / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    page.goto(f"{url}/#drift")
    _settled(page, CONTAINER["drift"])
    drift = page.locator("#drift-container")
    shows = drift.locator('button[data-act="drift-show"]')
    place = shows.evaluate_all("(bs, q) => bs.findIndex(b => b.dataset.qid === q)", cr)
    assert shows.count() == 7 and place >= 0
    shows.nth(place).click()
    assert page.evaluate("STATE.dq") == cr and drift.locator("svg.chart").count() > 0
    # The card's own tables are found by an id that holds the question's.
    bins = drift.locator(".tk", has=page.locator('.tk-title', has_text="Score bins"))
    bins.locator("button.tk-sort").first.click()
    assert bins.locator("th[aria-sort=ascending]").count() == 1
    # The picker, from another question back to this one.
    picker = drift.locator("select")
    picker.select_option("a")
    assert page.evaluate("STATE.dq") == "a"
    # By place: `select_option` also matches a label, with its white space collapsed.
    values = picker.locator("option").evaluate_all("os => os.map(o => o.value)")
    assert values.count(cr) == 1
    picker.select_option(index=values.index(cr))
    assert page.evaluate("STATE.dq") == cr
    # The link to another view names the whole group, its model included.
    drift.locator('button[data-act="open-group"][data-view="calib"]').click()
    _settled(page, CONTAINER["calib"])
    assert page.evaluate("[STATE.view, STATE.qid, STATE.model]") == ["calib", cr, model]
    assert page.locator("#calib-container svg.chart").count() == 1
    assert _js_errors(page) == []


def test_a_promotion_report_is_shown_under_its_checkpoint(page, workbench: str) -> None:
    page.goto(f"{workbench}/#checkpoints")
    _settled(page, CONTAINER["checkpoints"])
    page.select_option("#checkpoints-container select[data-act=checkpoint-pick]", PROMOTED)
    page.wait_for_function("() => document.querySelector('#checkpoints-container table[aria-label^=\"Promotion reports\"]') !== null")
    text = page.text_content("#checkpoints-container")
    assert "NOT REPLACEABLE" in text and "Not replaceable" in text
    assert _js_errors(page) == []


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_a_chart_downloads_as_a_standalone_svg_and_png(page, workbench: str, scheme: str) -> None:
    import struct
    import xml.etree.ElementTree as ET

    page.emulate_media(color_scheme=scheme)
    page.goto(f"{workbench}/#policy")
    _settled(page, CONTAINER["policy"])
    fig = page.locator("#policy-container figure.viz").filter(has=page.locator(".legend")).first
    svg = fig.locator("svg.chart")
    before = svg.evaluate("el => el.outerHTML")
    title = svg.evaluate("el => el.querySelector('title').textContent")
    view_box = [float(v) for v in svg.get_attribute("viewBox").split()]
    button = fig.locator("button[data-act=chart-svg]")
    assert button.get_attribute("aria-label") == f"SVG: {title}"

    with page.expect_download() as info:
        button.click()
    download = info.value
    assert download.suggested_filename.endswith(".svg")
    ARTIFACTS.mkdir(exist_ok=True)
    download.save_as(ARTIFACTS / f"chart-{scheme}.svg")
    text = Path(download.path()).read_text(encoding="utf-8")
    root = ET.fromstring(text.split("\n", 1)[1])  # after the XML declaration
    ns = "{http://www.w3.org/2000/svg}"
    assert root.tag == f"{ns}svg"
    assert root.find(f"{ns}title").text == title
    # The page's classes and tokens stay on the page: the copy carries resolved colors only.
    assert "class=" not in text and "var(--" not in text and "aria-details" not in text
    w, h = float(root.get("width")), float(root.get("height"))
    assert w == view_box[2] and h > view_box[3]  # the legend is drawn above the chart
    assert root.find(f"{ns}rect").get("fill").startswith("rgb")
    assert len(root.findall(f"{ns}text")) >= 1

    with page.expect_download() as info:
        fig.locator("button[data-act=chart-png]").click()
    png = Path(info.value.path()).read_bytes()
    info.value.save_as(ARTIFACTS / f"chart-{scheme}.png")
    assert info.value.suggested_filename.endswith(".png")
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", png[16:24]) == (round(w * 2), round(h * 2))

    assert svg.evaluate("el => el.outerHTML") == before
    assert _js_errors(page) == []


@pytest.mark.parametrize("view", VIEWS)
def test_a_charts_details_table_is_never_paged(page, workbench: str, view: str) -> None:
    """A chart's marks take no focus; the table it names (aria-details) is their keyboard path, so it
    shows every row whatever its length (the policy curve's is 160 rows over the 50-row page)."""
    page.goto(f"{workbench}/#/{view}")
    _settled(page, CONTAINER[view])
    found = page.evaluate("""() => Array.from(document.querySelectorAll("svg[aria-details]")).map(svg => {
      const box = document.getElementById(svg.getAttribute("aria-details"));
      return box ? {id: box.id, pager: box.querySelector(".tk-pager").innerHTML.trim()} : {id: null};
    })""")
    assert all(f["id"] and f["pager"] == "" for f in found), found
    assert _js_errors(page) == []


def test_the_shortcuts_open_their_list_move_between_views_and_find_a_filter(page, workbench: str, axe_source: str) -> None:
    page.goto(f"{workbench}/#/overview")
    _settled(page, CONTAINER["overview"])
    page.locator("body").press("?")
    dialog = page.locator("#dlg-shortcuts")
    assert dialog.evaluate("d => d.open")
    violations = _axe(page, axe_source)
    assert violations == [], _describe(violations)
    # Keys are the dialog's own while it is open: `]` moves nothing.
    page.keyboard.press("]")
    assert page.evaluate("() => location.hash").startswith("#/overview")
    page.keyboard.press("Escape")
    assert not dialog.evaluate("d => d.open")
    page.locator("body").press("]")
    _settled(page, CONTAINER["calib"])
    assert page.evaluate("() => location.hash").startswith("#/calib")
    page.locator("body").press("[")
    _settled(page, CONTAINER["overview"])
    page.locator("body").press("[")
    _settled(page, CONTAINER["review"])  # wraps around
    page.goto(f"{workbench}/#/overview")
    _settled(page, CONTAINER["overview"])
    page.locator("body").press("/")
    assert page.evaluate("() => document.activeElement.classList.contains('tk-filter')")
    # Typed into the filter, the same keys are text.
    page.keyboard.type("]?")
    assert page.evaluate("() => document.activeElement.value") == "]?"
    assert not dialog.evaluate("d => d.open")
    # The header's button opens the same list.
    page.locator("#btn-shortcuts").click()
    assert dialog.evaluate("d => d.open")
    page.locator('#dlg-shortcuts [data-act="project-dialog-cancel"]').click()
    assert not dialog.evaluate("d => d.open")
    assert _js_errors(page) == []


def test_a_failure_in_the_startup_code_is_said_and_can_be_dismissed(page, workbench: str) -> None:
    # The page's first wiring (the simulator's controls, before the shell's startup code) fails; the
    # failure is still said, and the banner's own buttons still work.
    page.add_init_script("""
        const byId = Document.prototype.getElementById;
        Document.prototype.getElementById = function (id) {
            if (id === "inp-tau-low") throw new Error("an early failure");
            return byId.call(this, id);
        };
    """)
    page.goto(f"{workbench}/#overview")
    banner = page.locator("#page-failure")
    banner.wait_for(state="visible")
    page.click("[data-act=page-failure-dismiss]")
    assert banner.is_hidden()


@pytest.mark.parametrize("size", [(400, 700), (320, 320), (561, 330)])
def test_the_banner_leaves_a_registry_result_line_in_view(page, registry_server: str, size) -> None:
    w, h = size
    page.set_viewport_size({"width": w, "height": h})
    page.goto(f"{registry_server}/p/")
    _settled(page, CONTAINER["projects"])
    page.evaluate("() => { setTimeout(() => { throw new Error('\u5bbd'.repeat(5000)); }); }")
    banner = page.locator("#page-failure")
    banner.wait_for(state="visible")
    b = banner.bounding_box()
    # Inside the window, and above the result line where that line sticks (it does not at 320 high).
    assert b["y"] >= 0 and b["y"] + b["height"] <= h, b
    if h > 320:
        assert b["y"] + b["height"] <= page.locator("#projects-result").bounding_box()["y"], b
    # Its message starts in view, not above where the banner scrolls from.
    assert page.locator("#page-failure .page-failure-text").bounding_box()["y"] >= b["y"]
    # A second failure while it is scrolled down is read from its start.
    page.evaluate("document.getElementById('page-failure').scrollTop = 10000")
    page.evaluate("() => { setTimeout(() => { throw new Error('second ' + '\u5bbd'.repeat(5000)); }); }")
    page.wait_for_function("() => document.querySelector('#page-failure .page-failure-text').textContent.includes('second')")
    assert page.evaluate("document.getElementById('page-failure').scrollTop") == 0
    page.click("[data-act=page-failure-dismiss]")
    assert banner.is_hidden()


@pytest.mark.parametrize("width", [862, 1024])
def test_the_version_stays_clear_of_the_project_link(page, own_registry, tmp_path: Path, width: int) -> None:
    # An empty workspace's long list of missing files leaves the header little room.
    from s1ops import registry

    url, db = own_registry
    (tmp_path / "empty").mkdir()
    registry.add_project(db, "empty", str(tmp_path / "empty"))
    page.set_viewport_size({"width": width, "height": 800})
    page.goto(f"{url}/p/1/#overview")
    page.wait_for_selector("#brand-version:not(:empty)")
    v = page.locator("#brand-version").bounding_box()
    link = page.locator(".project-tools a").bounding_box()
    assert v["x"] + v["width"] <= link["x"], (v, link)


def test_a_failure_no_view_caught_is_said_in_one_banner(page, workbench: str) -> None:
    page.goto(f"{workbench}/#overview")
    _settled(page, CONTAINER["overview"])
    banner = page.locator("#page-failure")
    assert banner.is_hidden()
    # The version the server serves, beside the name (from its own /api/overview request).
    page.wait_for_function("() => document.getElementById('brand-version').textContent !== ''")
    assert re.fullmatch(r"v\d+\.\d+\.\d+.*", page.text_content("#brand-version") or "")
    page.evaluate("() => { setTimeout(() => { throw new Error('a <b>bug</b>'); }); }")
    banner.wait_for(state="visible")
    assert page.get_attribute("#page-failure", "role") == "alert"
    # Text, never markup.
    assert "a <b>bug</b>" in banner.inner_text() and page.locator("#page-failure b").count() == 0
    page.click("[data-act=page-failure-dismiss]")
    assert banner.is_hidden()
    # An aborted request is an outdated one, never a failure.
    page.evaluate("() => { Promise.reject(Object.assign(new Error('stale'), {name: 'AbortError'})); }")
    page.wait_for_timeout(200)
    assert banner.is_hidden()
    page.evaluate("() => { Promise.reject(new Error('nobody awaited this')); }")
    banner.wait_for(state="visible")
    assert "nobody awaited this" in banner.inner_text()
    # The thrown errors were this test's own.
    assert all(any(w in e for w in ("bug", "stale", "nobody awaited")) for e in _js_errors(page))
    assert page.failed_responses == []


@pytest.mark.parametrize("width", [320, 1280])
def test_temporary_workbench_guides_and_ephemeral_review(page, temporary_workbench, axe_source, width):
    page.set_viewport_size({"width": width, "height": 800})
    page.goto(temporary_workbench + "/#overview")
    _settled(page, CONTAINER["overview"])
    page.wait_for_function("() => document.querySelector('#overview-meta').textContent.startsWith('Demo')")
    assert "temporary workspace" in page.locator("#overview-next").inner_text()
    assert not _axe(page, axe_source)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    for view in ("calib", "policy", "drift", "review"):
        page.locator(f'#overview-next [data-view="{view}"]').click()
        _settled(page, CONTAINER[view])
        assert page.locator(f"#nav-{view}").get_attribute("aria-selected") == "true"
        if view != "review":
            page.go_back()
            _settled(page, CONTAINER["overview"])
    assert "Practice answers reset" in page.locator("#review-container").inner_text()
    before = page.evaluate("JSON.stringify(localStorage)")
    page.locator('label[for="review-opt-0"]').click()
    assert page.locator("#review-opt-0").is_checked()
    assert page.evaluate("JSON.stringify(localStorage)") == before
    page.go_back()
    _settled(page, CONTAINER["overview"])
    page.locator('#overview-next [data-view="review"]').click()
    _settled(page, CONTAINER["review"])
    assert page.locator("#review-opt-0").is_checked()
    page.reload()
    _settled(page, CONTAINER["review"])
    assert not page.locator("#review-opt-0").is_checked()
    assert _js_errors(page) == []



def test_reload_keeps_cached_workspace_and_registry_pages_usable(page, workbench, registry_server):
    for url, view in [(workbench + "/", "overview"), (registry_server + "/p/", "projects"),
                      (registry_server + "/p/1/", "overview")]:
        page.goto(url)
        _settled(page, CONTAINER[view])
        page.reload()
        _settled(page, CONTAINER[view])
        assert _js_errors(page) == []


@pytest.mark.parametrize("width", [320, 1360])
def test_korean_workbench(page, workbench, axe_source, width):
    page.set_viewport_size({"width": width, "height": 850})
    page.goto(workbench + "/?lang=ko")
    assert page.locator("html").get_attribute("lang") == "ko"
    assert page.get_by_label("언어", exact=True).input_value() == "ko"
    assert "자동 분류 시뮬레이터" in page.locator("#nav-policy").text_content()
    assert "신뢰도 보정" in page.locator("#nav-calib").text_content()
    for view in VIEWS:
        page.evaluate("view => location.hash = '/' + view", view)
        page.wait_for_function(
            """v => document.querySelector('#nav-' + v).getAttribute('aria-selected') === 'true'
                && document.querySelector('#loaded-at').textContent.startsWith('불러옴 ')
                && !document.querySelector('.tab-pane.active .skeleton')""",
            arg=view,
        )
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), view
        if width == 1360:
            assert not _axe(page, axe_source), view
    assert not page.js_errors
    assert not page.failed_responses


def test_language_switch_keeps_practice_answers(page, temporary_workbench):
    page.goto(temporary_workbench + "/?lang=en#/review")
    _settled(page, CONTAINER["review"])
    page.locator('label[for="review-opt-0"]').click()
    before = page.evaluate("location.hash")
    for lang, prompt in (("ko", "연습 답변"), ("en", "Practice answers"), ("ko", "연습 답변")):
        page.locator("#language").select_option(lang)
        assert page.evaluate("location.hash") == before
        assert page.locator("#review-opt-0").is_checked()
        assert prompt in page.locator("#review-container").inner_text()
        assert f"?lang={lang}" in page.url
    page.goto(temporary_workbench + "/")
    assert page.locator("#language").input_value() == "ko"
    page.goto(temporary_workbench + "/?lang=invalid")
    assert page.locator("#language").input_value() == "en"
    assert not page.js_errors
    assert not page.failed_responses


@pytest.mark.parametrize("locale, first", [("ko-KR", "ko"), ("en-US", "en"), ("ja-JP", "en")])
def test_the_first_language_is_the_browser_s_until_a_link_or_a_choice_says_otherwise(browser, workbench, locale, first):
    other = "en" if first == "ko" else "ko"
    with browser.new_context(locale=locale) as context:
        page = context.new_page()

        def shown(address: str) -> tuple[str, str | None]:
            page.goto(workbench + address)
            return page.locator("#language").input_value(), page.locator("html").get_attribute("lang")

        assert shown("/") == (first, first)
        # The browser's language is used, not kept: nothing is stored and the address is as it was opened.
        assert page.evaluate("() => localStorage.getItem('s1ops:v1:language')") is None and "lang=" not in page.url
        # A link decides for the page it opens and is not kept.
        assert shown("/?lang=" + other) == (other, other)
        assert shown("/") == (first, first)
        # A choice is kept, the one that is not the browser's too.
        for chosen in (other, first):
            page.locator("#language").select_option(chosen)
            assert shown("/") == (chosen, chosen)


def test_project_header_switches_language_without_refetching(page, registry_server):
    calls = []

    def missing(route):
        calls.append(route.request.url)
        route.fulfill(json={"projects": []})

    page.route("**/api/registry/projects", missing)
    page.goto(registry_server + "/p/1/?lang=en")
    header = page.locator("#project-name")
    header.filter(has_text="Not found: #1").wait_for()
    page.select_option("#language", "ko")
    assert header.text_content() == "찾을 수 없음 #1"
    page.select_option("#language", "en")
    assert header.text_content() == "Not found: #1"
    assert len(calls) == 1
    assert not page.js_errors


def test_checked_report_switches_language_without_rechecking(page, workbench):
    requests = []
    page.on("request", lambda req: requests.append(req.url) if "/api/lint" in req.url else None)
    page.goto(workbench + "/?lang=en")
    _settled(page, CONTAINER["overview"])
    page.locator("#overview-status-details > summary").click()
    page.locator('[data-act="ov-check"][data-row="lint"]').click()
    report = page.locator("#overview-status")
    report.filter(has_text="unsuppressed findings").wait_for()
    page.select_option("#language", "ko")
    report.filter(has_text="숨김").wait_for()
    page.select_option("#language", "en")
    report.filter(has_text="unsuppressed findings").wait_for()
    assert len(requests) == 1
    assert not page.js_errors
