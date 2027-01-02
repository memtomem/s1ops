"""Exercise the standalone HTML without a server, credentials, or any network access."""
import base64
import hashlib
import json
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
    page.locator("#local-guide summary").click()
    assert "sync_records" in page.locator("#local-guide").inner_text()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#local-guide summary").click()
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
    assert "1,200 escalated" in page.locator("#splitLabel").inner_text()
    page.locator("#threshold").press("Home")
    assert "1,200 accepted" in page.locator("#splitLabel").inner_text()
    assert page.locator("html").get_attribute("data-theme") is None
    page.locator("#theme").click()
    assert page.locator("html").get_attribute("data-theme") == "light"
    page.locator("#theme").click()
    assert page.locator("html").get_attribute("data-theme") == "dark"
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
    assert page.locator("html").get_attribute("data-theme") is None
    assert not page.locator("a, form, iframe, input[type=file]").count()
    assert requests == [HTML.as_uri()]
    assert not page.js_errors


@pytest.mark.parametrize("width", [320, 1280])
def test_korean_demo_and_language_switch(page, width):
    requests = []
    page.on("request", lambda req: requests.append(req.url))
    page.set_viewport_size({"width": width, "height": 850})
    page.context.set_offline(True)
    url = HTML.as_uri() + "?lang=ko"
    page.goto(url)
    assert page.locator("html").get_attribute("lang") == "ko"
    assert page.locator("h1").inner_text() == "자동 분류 시뮬레이터"
    assert "1,200건 중 731건" in page.locator("#cards").inner_text()
    page.get_by_role("button", name="단축키").click()
    assert "키보드 단축키" in page.locator("#keys").inner_text()
    page.locator("#close").click()
    open_drawer(page)
    page.locator("#tryDrift").click()
    assert "현재" in page.locator("#changeHelp").inner_text()
    page.locator("#filter").select_option("review")
    page.locator("#next").click()
    first = page.locator(".ticket-link").first
    ticket = first.inner_text()
    first.click()
    assert "정답" in page.locator("#ticket").inner_text()
    assert "이관" in page.locator("#comparison").inner_text()
    page.locator("#dismissTicket").click()
    for lang, title in (("en", "Drift"), ("ko", "드리프트")):
        page.locator("#language").select_option(lang)
        assert page.locator("h1").inner_text() == title
        assert page.locator("#sample").input_value() == "1"
        assert page.locator("#filter").input_value() == "review"
        assert first.inner_text() == ticket
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#reset").click()
    assert page.locator("#language").input_value() == "ko"
    assert requests == [url]
    assert not page.js_errors


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_demo_accessibility(page, axe_source, lang):
    page.goto(HTML.as_uri() + "?lang=" + lang)
    # Playwright evaluation allows axe to run without weakening script-src for visitors.
    page.evaluate("() => {" + axe_source + "\n}")
    _style = "el => { const s = getComputedStyle(el); return [s.backgroundColor, s.borderColor, s.color, s.boxShadow]; }"
    for mode in ("light", "dark"):
        page.locator("#theme").click()
        assert page.locator("html").get_attribute("data-theme") == mode
        page.locator('[data-view="calibration"]').hover()
        off_nav = page.eval_on_selector('[data-view="calibration"]', _style)
        page.locator('[data-view="routing"]').hover()
        on_nav = page.eval_on_selector('[data-view="routing"]', _style)
        assert on_nav[3] != "none" and all(a != b for a, b in zip(on_nav[:3], off_nav[:3])), (mode, on_nav, off_nav)

        page.locator('[data-cut="95"]').hover()
        off_cut = page.eval_on_selector('[data-cut="95"]', _style)
        page.locator('[data-cut="80"]').hover()
        on_cut = page.eval_on_selector('[data-cut="80"]', _style)
        assert on_cut[3] != "none" and all(a != b for a, b in zip(on_cut[:3], off_cut[:3])), (mode, on_cut, off_cut)

        page.locator("#density").click()
        page.locator("#reset").hover()
        off_btn = page.eval_on_selector("#reset", _style)
        page.locator("#density").hover()
        on_btn = page.eval_on_selector("#density", _style)
        assert all(a != b for a, b in zip(on_btn[:3], off_btn[:3])), (mode, on_btn, off_btn)
        page.locator("#density").click()
        for compare in (False, True):
            if compare:
                page.locator(".ticket-link").first.click()
            violations = page.evaluate("async () => (await axe.run()).violations")
            assert not [(v["id"], n["target"]) for v in violations if v["impact"] in {"serious", "critical"}
                        for n in v["nodes"]]
            if compare:
                page.locator("#dismissTicket").click()
    page.emulate_media(forced_colors="active")
    assert page.eval_on_selector('[data-view="routing"]', "el => getComputedStyle(el).outlineStyle") == "solid"
    assert page.eval_on_selector('[data-view="calibration"]', "el => getComputedStyle(el).outlineStyle") == "none"
    assert page.eval_on_selector('[data-cut="80"]', "el => getComputedStyle(el).outlineStyle") == "solid"
    assert page.eval_on_selector('[data-cut="95"]', "el => getComputedStyle(el).outlineStyle") == "none"
    page.emulate_media(forced_colors="none")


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
    assert page.locator("#keys").is_visible()
    page.keyboard.press("]")
    assert page.locator("h1").inner_text() == "Routing simulator"
    page.keyboard.press("Escape")
    assert not page.locator("#keys").is_visible()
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
    for series, label in enumerate(("Reference", "Current")):
        page.locator(f'#plot rect[data-series="{series}"]').nth(6).click()
        assert page.locator("#ticketSample").inner_text() == label
        assert page.locator("#sample").input_value() == str(series)
        assert "80–84%" in page.locator("#band").inner_text()
        assert page.locator("#rows meter").evaluate_all("rows => rows.every(m => m.value >= 80 && m.value < 85)")
    page.locator("#reset").click()
    assert page.locator("#progress").text_content() == "0 / 3"
    assert requests == [HTML.as_uri()]
    assert not page.js_errors


@pytest.mark.parametrize("width", [320, 390, 1280])
def test_ticket_comparison_is_an_isolated_preview(page, width):
    requests = []
    page.on("request", lambda req: requests.append(req.url))
    page.set_viewport_size({"width": width, "height": 700})
    page.context.set_offline(True)
    page.goto(HTML.as_uri())
    page.locator("#filter").select_option("error")
    page.locator("#next").click()
    first_on_second = page.locator(".ticket-link").first.inner_text()
    page.locator("#prev").click()
    original = page.locator(".ticket-link").last
    last_on_first = original.inner_text()
    rows = page.locator("#rows").inner_text()
    cards = page.locator("#cards").inner_text()
    original.press("Enter")
    ticket = page.locator("#ticket")
    assert ticket.is_visible()
    assert ticket.evaluate("el => el.scrollWidth <= el.clientWidth")
    assert page.locator("#ticketTitle").inner_text() == last_on_first
    assert page.locator("#position").inner_text() == "6 of 71 matching tickets"
    assert page.locator("#comparison .active .wrong").count() == 1
    assert page.locator("#comparison .active .decision").inner_text() == "Accepted"
    page.keyboard.press("ArrowRight")
    assert page.locator("#ticketTitle").inner_text() == first_on_second
    page.locator("#previousTicket").click()
    assert page.locator("#ticketTitle").inner_text() == last_on_first
    page.keyboard.press("]")
    page.keyboard.press("?")
    page.keyboard.press("/")
    assert not page.locator("#keys").is_visible()
    assert page.locator("h1").inner_text() == "Routing simulator"
    assert ticket.evaluate("el => el.contains(document.activeElement)")
    slider = page.locator("#previewCut")
    slider.press("End")
    assert page.locator("#comparison .decision").all_inner_texts() == ["Escalated"] * 2
    slider.press("ArrowLeft")
    assert slider.input_value() == "99"
    assert page.locator("#ticketTitle").inner_text() == last_on_first
    slider.press("Home")
    assert page.locator("#comparison .decision").all_inner_texts() == ["Accepted"] * 2
    page.keyboard.press("Escape")
    assert not ticket.is_visible()
    assert original.evaluate("b => b === document.activeElement")
    assert page.locator("#filter").input_value() == "error"
    assert page.locator("#threshold").input_value() == "80"
    assert page.locator("#cards").inner_text() == cards
    assert page.locator("#rows").inner_text() == rows
    page.locator(".ticket-link").first.click()
    assert slider.input_value() == "80"
    assert page.locator("#previousTicket").is_disabled()
    page.locator("#dismissTicket").click()
    assert requests == [HTML.as_uri()]
    assert not page.js_errors


def test_comparison_matches_chart_band_and_active_cohort(page):
    page.context.set_offline(True)
    page.goto(HTML.as_uri())
    page.locator("#sample").select_option("1")
    page.locator("#details summary").click()
    page.locator('[data-start="80"]').click()
    page.locator("#size").select_option("50")
    ids = page.locator(".ticket-link").all_inner_texts()
    assert 1 < len(ids) < 50
    active_row = page.locator("#rows tr").last
    prediction = active_row.locator("strong").inner_text()
    truth = active_row.locator("td").nth(2).text_content()
    active_row.locator("button").click()
    assert page.locator("#ticketTitle").inner_text() == ids[-1]
    assert page.locator("#actual").inner_text() == truth
    assert page.locator("#nextTicket").is_disabled()
    assert "Current" in page.locator("#comparison .active h3").inner_text()
    assert page.locator("#comparison .active .prediction span").inner_text() == prediction
    assert page.locator("#comparison .active .score").inner_text() == "80%"
    assert page.locator("#comparison .active .decision").inner_text() == "Accepted"
    page.locator("#previewCut").press("ArrowLeft")
    assert "1 pp above" in page.locator("#comparison .active").inner_text()
    page.locator("#previewCut").press("ArrowRight")
    page.locator("#previewCut").press("ArrowRight")
    assert page.locator("#comparison .active .decision").inner_text() == "Escalated"
    assert "1 pp below" in page.locator("#comparison .active").inner_text()
    page.locator("#previousTicket").click()
    assert page.locator("#ticketTitle").inner_text() == ids[-2]
    assert page.locator("#previewCut").input_value() == "81"
    page.locator("#dismissTicket").click()
    assert page.locator("#band").is_visible()
    assert page.locator("#sample").input_value() == "1"
    assert not page.js_errors


@pytest.mark.parametrize("width", [320, 1280])
def test_drift_change_filters_preserve_pairs_and_table_state(page, width):
    requests = []
    page.on("request", lambda request: requests.append(request.url))
    page.context.set_offline(True)
    page.set_viewport_size({"width": width, "height": 760})
    page.goto(HTML.as_uri())
    options = page.locator("#changeOptions")
    assert not options.is_visible()
    open_drawer(page)
    page.locator("#tryDrift").click()
    page.locator("#inspectChanges").click()
    assert page.locator("[data-change=all]").evaluate("b => b === document.activeElement")
    assert options.locator("strong").all_text_contents() == ["1,200", "236", "344", "72"]
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    for change, count in (("error", 236), ("review", 344), ("both", 72)):
        page.locator(f"[data-change={change}]").press("Enter")
        assert page.locator("#summary").inner_text() == f"1–6 of {count} tickets"
        assert options.locator("[aria-pressed=true]").get_attribute("data-change") == change
        page.locator("#next").click()
    assert page.locator("#summary").inner_text() == "7–12 of 72 tickets"
    page.locator(".ticket-link").first.click()
    assert page.locator("#position").inner_text() == "7 of 72 matching tickets"
    assert page.locator("#comparison .correct").count() == 1
    assert page.locator("#comparison .active .wrong").count() == 1
    assert page.locator("#comparison .decision").all_inner_texts() == ["Accepted", "Escalated"]
    page.locator("#previewCut").press("End")
    page.keyboard.press("Escape")
    assert page.locator("#summary").inner_text() == "7–12 of 72 tickets"
    page.locator("#sample").select_option("0")
    assert page.locator("#summary").inner_text() == "1–6 of 72 tickets"
    assert page.locator("#rows .auto").count() == 6
    assert not page.locator("#rows .wrong").count()
    page.locator("#filter").select_option("review")
    assert page.locator("#summary").inner_text() == "0 tickets"
    page.locator("#clearTicketFilters").click()
    assert page.locator("#filter").input_value() == "all"
    assert page.locator("#filter").evaluate("el => el === document.activeElement")
    assert page.locator("[data-change=all]").get_attribute("aria-pressed") == "true"
    assert page.locator("#sample").input_value() == "0"
    assert page.locator("#summary").inner_text() == "1–6 of 1,200 tickets"
    assert requests == [HTML.as_uri()]
    assert not page.js_errors


def test_drift_change_counts_follow_score_band_and_cut(page):
    page.context.set_offline(True)
    page.goto(HTML.as_uri())
    open_drawer(page)
    page.locator("#tryDrift").click()
    counts = page.locator("#changeOptions strong")
    for key in ("Home", "End"):
        page.locator("#threshold").press(key)
        assert counts.all_text_contents() == ["1,200", "236", "0", "0"]
    page.locator('[data-cut="80"]').click()
    page.locator('#plot rect[data-series="1"]').nth(6).click()
    assert "80–84%" in page.locator("#band").inner_text()
    assert counts.all_text_contents()[2:] == ["0", "0"]
    page.locator("[data-change=review]").click()
    assert page.locator("#summary").inner_text() == "0 tickets"
    page.locator("#threshold").press("ArrowRight")
    assert int(counts.nth(2).inner_text()) > 0
    assert page.locator("#rows meter").evaluate_all("ms => ms.length > 0 && ms.every(m => m.value === 80)")
    page.locator("#threshold").press("ArrowLeft")
    page.locator("#clearTicketFilters").click()
    assert not page.locator("#band").is_visible()
    assert counts.all_text_contents() == ["1,200", "236", "344", "72"]
    page.locator("[data-change=both]").click()
    open_drawer(page)
    page.locator("[data-view=routing]").click()
    assert not page.locator("#changes").is_visible()
    assert page.locator("#summary").inner_text() == "1–6 of 1,200 tickets"
    open_drawer(page)
    page.locator("[data-view=drift]").click()
    assert page.locator("[data-change=all]").get_attribute("aria-pressed") == "true"
    assert not page.js_errors


@pytest.mark.parametrize("locale, first", [("ko-KR", "ko"), ("en-US", "en"), ("ja-JP", "en")])
def test_the_demo_starts_in_the_browser_s_language_unless_a_link_names_one(browser, locale, first):
    other = "en" if first == "ko" else "ko"
    with browser.new_context(locale=locale) as context:
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        headings = {"ko": "자동 분류 시뮬레이터", "en": "Routing simulator"}
        for address, want in ((HTML.as_uri(), first), (HTML.as_uri() + "?lang=" + other, other), (HTML.as_uri() + "?lang=" + first, first)):
            page.goto(address)
            assert (page.locator("html").get_attribute("lang"), page.locator("#language").input_value()) == (want, want)
            assert page.locator("h1").inner_text() == headings[want] and page.url == address
        assert not errors


@pytest.mark.parametrize("languages, first", [(["en-US", "ko-KR"], "en"), (["ko-KR", "en-US"], "ko"), (["ja", "ko"], "en")])
def test_the_demo_reads_the_first_of_the_browser_s_languages_only(browser, languages, first):
    with browser.new_context() as context:
        context.add_init_script(f"Object.defineProperty(navigator, 'languages', {{get: () => {json.dumps(languages)}}})")
        page = context.new_page()
        page.goto(HTML.as_uri())
        assert page.evaluate("() => navigator.languages") == languages
        assert page.locator("html").get_attribute("lang") == first
