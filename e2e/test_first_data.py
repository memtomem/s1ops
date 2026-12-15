"""Exercise the SDK to Workbench handoff without any provider or real records."""
from contextlib import closing

import pytest
from e2e.conftest import _serve
from test_workbench import _axe, _describe

import s1ops as s1
from s1ops.web.app import create_app


@pytest.mark.parametrize("width", [360, 1320])
def test_first_data(tmp_path, browser, width, axe_source):
    path = tmp_path / "records.jsonl"
    with closing(_serve(create_app(tmp_path))) as server, browser.new_context(
            viewport={"width": width, "height": 860}) as context:
        origin = next(server)
        page = context.new_page()
        requests = []
        page.on("request", lambda r: requests.append((r.method, r.url)))
        page.goto(origin)
        page.click(".sdk-guide summary")
        commands = page.locator(".sdk-guide code").all_text_contents()
        assert "s1.sync_records(" in commands[1] and "/data:ro" in commands[2]
        assert "--monitor" in commands[3] and "--bridge-key-file" in commands[3] and "127.0.0.1:8776" in commands[3]
        page.evaluate("Object.defineProperty(navigator, 'clipboard', {value: undefined})")
        page.locator(".sdk-guide button").nth(1).click()
        assert page.evaluate("getSelection().toString()") == commands[1]
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        violations = _axe(page, axe_source)
        assert not violations, _describe(violations)

        common = dict(dataset="refunds", model_requested="m", primitive="noul", question_id="q")
        rows = [s1.build_record(item_id=str(i), model_served="m", answer={"p": .8},
                                latency_ms=i, **common) for i in range(40)]
        failed = s1.build_record(item_id="timeout", model_served=None, error_code="timeout", **common)
        s1.sync_records(path, [*rows, failed])
        page.click("#btn-refresh")
        quality = page.locator("#record-health")
        quality.get_by_text("40 answered · 1 failed · 40 awaiting labels").wait_for()
        assert "Needs labels" in quality.inner_text() and "N/A" in quality.inner_text()
        assert "37 ms" in quality.inner_text()
        labels = [dict(row, label=i % 5 != 0) for i, row in enumerate(rows)]
        s1.sync_records(path, labels)
        page.click("#btn-refresh")
        quality.get_by_text("80.0%").wait_for()
        page.locator("#overview-meta").filter(has_text="Labeled answers: 40").wait_for()
        assert "40 answered · 1 failed · 0 awaiting labels" in quality.inner_text()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        violations = _axe(page, axe_source)
        assert not violations, _describe(violations)
        quality.get_by_role("button", name="Calibration").click()
        page.wait_for_selector("#calib-container .group-links")
        assert all(method == "GET" and url.startswith(origin + "/") for method, url in requests)
