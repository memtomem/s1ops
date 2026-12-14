"""Exercise the standalone HTML without a server, credentials, or any network access."""
import base64
import hashlib
from pathlib import Path
import re

import pytest

HTML = Path(__file__).resolve().parents[1] / "demo" / "index.html"


def test_demo_is_self_contained():
    html = HTML.read_text(encoding="utf-8")
    script, = re.findall(r"<script>(.*?)</script>", html, re.S)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}';" in html
    for directive in ("default-src", "connect-src", "form-action", "base-uri", "object-src", "frame-src"):
        assert f"{directive} 'none'" in html
    assert not re.search(r"https?://|wss?://|/api/|localhost|127\.0\.0\.1", html, re.I)
    assert not re.search(r"\b(fetch|XMLHttpRequest|WebSocket|sendBeacon|localStorage|sessionStorage|indexedDB|serviceWorker)\b", script)


def open_drawer(page):
    if page.locator("#menu").is_visible():
        page.locator("#menu").click()
        assert page.locator("#menu").get_attribute("aria-expanded") == "true"


@pytest.mark.parametrize("width", [320, 360, 820, 1280])
def test_demo_offline(page, width):
    requests = []
    page.on("request", lambda req: requests.append(req.url))
    page.set_viewport_size({"width": width, "height": 850})
    page.context.set_offline(True)
    page.goto(HTML.as_uri())
    assert page.locator("h1").inner_text() == "Routing simulator"
    original = page.locator("#cards").inner_text()
    assert "731 of 1,200" in original
    assert page.locator("#plot rect").count() == 51
    page.locator("#next").click()
    assert "7–12" in page.locator("#summary").inner_text()
    page.locator("#filter").select_option("error")
    assert "1–6 of 71" in page.locator("#summary").inner_text()
    page.locator('[data-cut="95"]').click()
    assert page.locator("#cards").inner_text() != original
    page.locator("#threshold").press("End")
    assert "No matching tickets" in page.locator("#rows").inner_text()
    assert "1,200 for review" in page.locator("#splitLabel").inner_text()
    page.locator("#threshold").press("Home")
    assert "1,200 auto-routed" in page.locator("#splitLabel").inner_text()
    page.locator("#theme").click()
    assert page.locator("html").get_attribute("class") == "dark"
    for view in ("calibration", "drift"):
        open_drawer(page)
        page.locator(f'[data-view="{view}"]').click()
        assert page.locator("h1").inner_text() == view.capitalize()
        assert page.locator("#plot rect").count() == 20
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#sample").select_option("1")
    open_drawer(page)
    page.locator('[data-view="routing"]').click()
    page.locator('[data-cut="80"]').click()
    assert page.locator("#cards").inner_text() != original
    page.locator("#reset").click()
    assert page.locator("#cards").inner_text() == original
    assert page.locator("#filter").input_value() == "all"
    assert not page.locator("a, form, iframe, input[type=file]").count()
    assert requests == [HTML.as_uri()]
    assert not page.js_errors


def test_demo_accessibility(page, axe_source):
    page.goto(HTML.as_uri())
    # Playwright evaluation allows axe to run without weakening script-src for visitors.
    page.evaluate("() => {" + axe_source + "\n}")
    for mode in ("light", "dark"):
        if mode == "dark":
            page.locator("#theme").click()
        violations = page.evaluate("async () => (await axe.run()).violations")
        assert not [(v["id"], n["target"]) for v in violations if v["impact"] in {"serious", "critical"}
                    for n in v["nodes"]]


@pytest.mark.parametrize("width", [320, 390, 960, 1280])
def test_workbench_controls_and_drilldown(page, width):
    requests = []
    page.on("request", lambda req: requests.append(req.url))
    page.context.set_offline(True)
    page.set_viewport_size({"width": width, "height": 850})
    page.goto(HTML.as_uri())
    menu = page.locator("#menu")
    if width <= 960:
        assert menu.is_visible()
        menu.press("Enter")
        assert page.locator("[data-view=routing]").evaluate("b => b === document.activeElement")
        page.keyboard.press("Escape")
        assert menu.evaluate("b => b === document.activeElement")
        assert not page.locator("#drawer").is_visible()
    open_drawer(page)
    page.locator("[data-view=routing]").press("ArrowDown")
    assert page.locator("[data-view=calibration]").get_attribute("aria-pressed") == "true"
    page.keyboard.press("End")
    assert page.locator("h1").inner_text() == "Drift"
    page.keyboard.press("Home")
    page.keyboard.press("?")
    assert page.locator("dialog").is_visible()
    page.keyboard.press("]")
    assert page.locator("h1").inner_text() == "Routing simulator"
    page.keyboard.press("Escape")
    assert not page.locator("dialog").is_visible()
    page.keyboard.press("]")
    assert page.locator("h1").inner_text() == "Calibration"
    page.keyboard.press("/")
    assert page.locator("#filter").evaluate("el => el === document.activeElement")
    page.keyboard.press("[")
    assert page.locator("h1").inner_text() == "Calibration"
    page.locator("#details summary").click()
    assert page.locator("#bands tbody tr").count() == 10
    page.locator('[data-start="85"]').press("Enter")
    assert "85–89%" in page.locator("#band").inner_text()
    assert page.locator("#band").evaluate("b => b === document.activeElement")
    assert page.locator("#rows meter").count() == 6
    assert page.locator("#rows meter").evaluate_all("items => items.every(m => m.value >= 85 && m.value < 90)")
    page.locator("#band").click()
    page.locator("#size").select_option("50")
    page.locator("#next").click()
    assert "51–100" in page.locator("#summary").inner_text()
    first = page.locator("#rows tr").first
    height = first.bounding_box()["height"]
    page.locator("#density").click()
    assert first.bounding_box()["height"] < height
    assert page.locator("#rows tr").count() == 50
    page.locator("#reset").click()
    assert page.locator("#size").input_value() == "6"
    assert page.locator("#density").get_attribute("aria-pressed") == "false"
    page.locator("#plot rect").nth(40).click()
    assert page.locator("#rows meter").first.get_attribute("value") == "90"
    assert page.locator("#rows meter").evaluate_all("items => items.every(m => m.value === 90)")
    page.locator("#band").click()
    for step in ("tryCut", "tryErrors", "tryDrift"):
        open_drawer(page)
        page.locator("#" + step).click()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if step == "tryCut":
            assert page.locator("#threshold").input_value() == "95"
        elif step == "tryErrors":
            assert page.locator("#filter").input_value() == "error"
            assert page.locator("#rows .wrong").count() > 0
    assert page.locator("h1").inner_text() == "Drift"
    assert page.locator("#sample").input_value() == "1"
    assert page.locator("#progress").text_content() == "3 / 3"
    for series, label in enumerate(("Baseline", "After drift")):
        page.locator(f'#plot rect[data-series="{series}"]').nth(6).click()
        assert page.locator("#ticketSample").inner_text() == label
        assert page.locator("#sample").input_value() == str(series)
        assert "80–84%" in page.locator("#band").inner_text()
        assert page.locator("#rows meter").evaluate_all("rows => rows.every(m => m.value >= 80 && m.value < 85)")
    page.locator("#reset").click()
    assert page.locator("#progress").text_content() == "0 / 3"
    assert requests == [HTML.as_uri()]
    assert not page.js_errors
