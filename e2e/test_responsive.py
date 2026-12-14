"""The workbench in narrow windows: a phone (390 px), a tablet (820 px) and the 320 px width that WCAG
1.4.10 (reflow) asks content to fit without scrolling in two directions, which is also a 1280 px window
zoomed to 400%. Every view loads, the page never scrolls sideways (a wide table or chart scrolls inside
its own container), and below 860 px the views' list is a menu under a button that names the chosen
view. Screenshots of each go to e2e/artifacts/ for a person to look at."""

from __future__ import annotations

import pytest

from conftest import ARTIFACTS
from test_workbench import CONTAINER, VIEWS, _axe, _describe, _js_errors, _settled

SIZES = {"reflow-320": (320, 640), "phone-390": (390, 844), "tablet-820": (820, 1180)}

# What the window can be scrolled sideways by, which tab is chosen, and what the menu button says.
LAYOUT = """view => {
  const doc = document.documentElement;
  const toggle = document.getElementById("nav-toggle");
  const tab = document.querySelector("nav.views [aria-selected=true]");
  return {
    overflow: doc.scrollWidth - doc.clientWidth,
    selected: document.getElementById("nav-" + view).getAttribute("aria-selected") === "true",
    toggleShown: toggle.getBoundingClientRect().height > 0,
    toggleText: toggle.textContent,
    tabText: tab.lastChild.textContent,
    tabShown: tab.getBoundingClientRect().height > 0,
  };
}"""


@pytest.mark.parametrize("size", sorted(SIZES))
@pytest.mark.parametrize("view", VIEWS)
def test_each_view_fits_a_narrow_window(page, workbench: str, axe_source: str, view: str, size: str) -> None:
    page.set_viewport_size(dict(zip(("width", "height"), SIZES[size])))
    page.goto(f"{workbench}/#{view}")
    _settled(page, CONTAINER[view])
    # The header's version comes from its own request and widens the header when it lands.
    page.wait_for_selector("#brand-version:not(:empty)")
    # So is the group picker's list, which a view with no group chosen (the Simulator's) does not wait for.
    page.wait_for_selector("#flt-group option[value='0']", state="attached")
    layout = page.evaluate(LAYOUT, view)
    assert layout["selected"], f"the {view} tab is not the chosen one at {size}"
    assert layout["overflow"] == 0, f"{view} at {size} scrolls sideways by {layout['overflow']} px"
    assert layout["toggleShown"] and not layout["tabShown"], f"the views' list is not a menu at {size}"
    assert layout["toggleText"] == "Views" + layout["tabText"]
    # What scrolls inside its own container at this width must be reachable by keyboard, among the rest.
    violations = _axe(page, axe_source)
    assert violations == [], _describe(violations)
    ARTIFACTS.mkdir(exist_ok=True)
    page.screenshot(path=str(ARTIFACTS / f"{size}-{view}.png"), full_page=True)
    assert _js_errors(page) == []


def test_the_registry_list_fits_a_320_px_window(page, registry_server: str) -> None:
    page.set_viewport_size({"width": 320, "height": 640})
    page.goto(f"{registry_server}/p/")
    _settled(page, CONTAINER["projects"])
    overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
    assert overflow == 0, f"the registry list scrolls sideways by {overflow} px"
    ARTIFACTS.mkdir(exist_ok=True)
    page.screenshot(path=str(ARTIFACTS / "reflow-320-registry.png"), full_page=True)
    assert _js_errors(page) == []


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_narrow_menu_opens_picks_a_view_and_closes(page, workbench: str, axe_source: str, theme: str) -> None:
    page.emulate_media(color_scheme=theme)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{workbench}/#overview")
    _settled(page, CONTAINER["overview"])
    toggle = page.locator("#nav-toggle")
    assert toggle.get_attribute("aria-expanded") == "false"
    toggle.click()
    assert toggle.get_attribute("aria-expanded") == "true"
    # Opening it puts the focus on the chosen view's tab; the arrows move along the list as on a wide window.
    assert page.evaluate("() => document.activeElement.id") == "nav-overview"
    violations = _axe(page, axe_source)
    assert violations == [], _describe(violations)
    page.keyboard.press("ArrowDown")
    assert page.evaluate("() => document.activeElement.id") == "nav-calib"
    assert page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth") == 0
    # Escape closes it and gives the focus back to the button, which names the view now shown.
    page.keyboard.press("Escape")
    assert toggle.get_attribute("aria-expanded") == "false"
    assert page.evaluate("() => document.activeElement.id") == "nav-toggle"
    assert toggle.text_content() == "ViewsCalibration & Noise Floor"
    # Picking a view by its tab closes the menu too.
    toggle.click()
    page.locator("#nav-drift").click()
    _settled(page, CONTAINER["drift"])
    assert toggle.get_attribute("aria-expanded") == "false"
    assert page.evaluate("() => document.activeElement.id") == "nav-toggle"
    assert page.evaluate("() => location.hash").startswith("#/drift")
    assert _js_errors(page) == []


def test_a_phones_header_is_one_line_of_tools_over_the_counts(page, workbench: str) -> None:
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{workbench}/#/calib")
    _settled(page, CONTAINER["calib"])
    got = page.evaluate("""() => {
      const box = id => document.getElementById(id).getBoundingClientRect();
      const brand = document.querySelector(".brand").getBoundingClientRect();
      return {
        header: document.querySelector("header").getBoundingClientRect().height,
        sameLine: [box("btn-shortcuts"), box("btn-density"), box("btn-theme")].every(b => Math.abs(b.top + b.height / 2 - (brand.top + brand.height / 2)) < 4),
        filterBar: getComputedStyle(document.getElementById("filter-bar")).position,
      };
    }""")
    assert got["sameLine"], "the toggles are not on the brand's line"
    assert got["header"] < 100, f"the header is {got['header']} px high"
    assert got["filterBar"] == "static"
    # Shown by icon only, each toggle keeps its words as its accessible name.
    assert page.get_by_role("button", name="Shortcuts").is_visible()
    assert page.get_by_role("button", name="Compact rows").is_visible()
    assert page.get_by_role("button", name="Theme: system").is_visible()
    assert _js_errors(page) == []
