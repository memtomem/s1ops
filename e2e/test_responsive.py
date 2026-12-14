"""The workbench in narrow windows: a phone (390 px), a tablet (820 px) and the 320 px width that WCAG
1.4.10 (reflow) asks content to fit without scrolling in two directions, which is also a 1280 px window
zoomed to 400%. Every view loads, the page never scrolls sideways (a wide table or chart scrolls inside
its own container), and the chosen view's tab is in view in the nav strip. Screenshots of each go to
e2e/artifacts/ for a person to look at."""

from __future__ import annotations

import pytest

from conftest import ARTIFACTS
from test_workbench import CONTAINER, VIEWS, _js_errors, _settled

SIZES = {"reflow-320": (320, 640), "phone-390": (390, 844), "tablet-820": (820, 1180)}

# What the window can be scrolled sideways by, and whether the chosen tab lies inside the nav strip,
# which scrolls on its own below 860 px.
LAYOUT = """() => {
  const doc = document.documentElement;
  const nav = document.querySelector("nav.views").getBoundingClientRect();
  const tab = document.querySelector("nav.views [aria-selected=true]").getBoundingClientRect();
  return {
    overflow: doc.scrollWidth - doc.clientWidth,
    tabInNav: tab.left >= nav.left - 1 && tab.right <= nav.right + 1 && tab.width > 0,
  };
}"""


@pytest.mark.parametrize("size", sorted(SIZES))
@pytest.mark.parametrize("view", VIEWS)
def test_each_view_fits_a_narrow_window(page, workbench: str, view: str, size: str) -> None:
    page.set_viewport_size(dict(zip(("width", "height"), SIZES[size])))
    page.goto(f"{workbench}/#{view}")
    _settled(page, CONTAINER[view])
    layout = page.evaluate(LAYOUT)
    assert layout["overflow"] == 0, f"{view} at {size} scrolls sideways by {layout['overflow']} px"
    assert layout["tabInNav"], f"the {view} tab is out of view at {size}"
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
