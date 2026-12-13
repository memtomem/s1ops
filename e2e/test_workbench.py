"""Every view of the workbench, in a browser: it loads, throws nothing, and axe finds no serious issue.

The node suites in tests/ run the page's functions over API responses; only a browser shows layout,
the accessibility tree and the page's own script running against the real server.
"""

from __future__ import annotations

import json
import re

import pytest

from conftest import ARTIFACTS

VIEWS = ["overview", "calib", "policy", "lint", "slices", "compare", "drift", "checkpoints", "review"]
CONTAINER = {
    "overview": "overview-container", "calib": "calib-container", "policy": "policy-container",
    "lint": "lint-container", "slices": "slices-container", "compare": "compare-container",
    "drift": "drift-container", "checkpoints": "checkpoints-container", "review": "review-container",
    "projects": "projects-container",
}
# A view whose request the server answers with an error status logs the browser's own line for it;
# the view shows that error itself (the review sheet is not served without `s1 web --sheet`).
RESOURCE_STATUS = re.compile(r"^console\.error: Failed to load resource: the server responded with a status of 4\d\d")
SERIOUS = {"serious", "critical"}
# Known, not yet fixed: in the light theme the status badges' 11px text is 3.8:1 to 4.5:1 against
# their tinted background (WCAG AA asks 4.5:1). Only that rule on a badge is let through, so any
# other violation, or this one anywhere else, fails. Remove the entry once the badge colors change.
KNOWN = {("color-contrast", 'class="badge')}


def _settled(page, container: str) -> None:
    page.wait_for_function(
        """id => {
          const c = document.getElementById(id);
          if (!c) return false;
          const text = c.textContent.trim();
          return text !== "" && !/^Loading/.test(text) && !c.querySelector(".skeleton");
        }""",
        arg=container,
        timeout=30_000,
    )


def _js_errors(page) -> list[str]:
    return [e for e in page.js_errors if not RESOURCE_STATUS.match(e)]


def _axe(page, axe_source: str) -> list[dict]:
    page.add_script_tag(content=axe_source)
    result = page.evaluate("async () => await axe.run(document, {resultTypes: ['violations']})")
    found = []
    for v in result["violations"]:
        if v.get("impact") not in SERIOUS:
            continue
        nodes = [n for n in v["nodes"] if not any(v["id"] == rule and mark in n["html"] for rule, mark in KNOWN)]
        if nodes:
            found.append({**v, "nodes": nodes})
    return found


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
    assert _axe(page, axe_source) == []
    ARTIFACTS.mkdir(exist_ok=True)
    page.screenshot(path=str(ARTIFACTS / "registry-list.png"), full_page=True)
    project = page.get_attribute("#projects-container [data-id]", "data-id")
    assert project, "the list holds the project"
    page.goto(f"{registry_server}/p/{project}/#calib")
    _settled(page, CONTAINER["calib"])
    assert _js_errors(page) == []
