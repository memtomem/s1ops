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


@pytest.mark.parametrize("width", [360, 1280])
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
        page.locator(f'[data-view="{view}"]').click()
        assert page.locator("h1").inner_text() == view.capitalize()
        assert page.locator("#plot rect").count() == 20
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#sample").select_option("1")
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
