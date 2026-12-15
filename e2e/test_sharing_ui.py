"""Sharing must require an affirmative choice for the selected frequency."""
import secrets
from contextlib import closing

import pytest
from e2e.conftest import _serve
from test_workbench import _axe, _describe

from s1ops.web.app import create_app
from s1ops.web.bridge import BridgeAuth
from tests.test_web_sharing import setup_reports


def test_failed_status_survives_language_switch(tmp_path, monkeypatch, browser):
    data, config, calls, _ = setup_reports(tmp_path, monkeypatch)
    key = secrets.token_hex(32)
    with closing(_serve(BridgeAuth(create_app(data, sharing_config=config), key.encode()))) as server:
        origin = next(server)
        with browser.new_context(http_credentials={"username": "s1ops", "password": key, "origin": origin}) as ctx:
            page = ctx.new_page()
            page.set_default_timeout(7000)
            page.clock.install()
            page.goto(origin)
            page.locator("#sharing-badge").filter(has_text="Local only").wait_for()
            page.route("**/api/sharing", lambda route: route.fulfill(status=503, json={}))
            page.clock.fast_forward(31000)
            summary = page.locator("#sharing-summary")
            summary.filter(has_text="Unable to check").wait_for()
            page.select_option("#language", "ko")
            assert "확인하지 못했습니다" in summary.inner_text()
            page.unroute("**/api/sharing")
            page.clock.fast_forward(31000)
            summary.filter(has_text="동의 없이").wait_for()
            assert not calls


@pytest.mark.parametrize("width", [390, 1380])
def test_manage_sharing(tmp_path, monkeypatch, browser, width, axe_source):
    data, config, calls, _ = setup_reports(tmp_path, monkeypatch)
    key = secrets.token_hex(32)
    with closing(_serve(BridgeAuth(create_app(data, sharing_config=config), key.encode()))) as server:
        origin = next(server)
        with browser.new_context(http_credentials={"username": "s1ops", "password": key, "origin": origin},
                                 viewport={"width": width, "height": 865}) as ctx:
            page = ctx.new_page()
            page.set_default_timeout(9000)
            page.goto(origin)
            page.locator("#sharing-badge").filter(has_text="Local only").wait_for()
            page.select_option("#language", "ko")
            assert page.inner_text("#sharing-badge") == "로컬 전용"
            assert "동의 없이" in page.inner_text("#sharing-summary")
            assert page.text_content("#sharing-source").startswith("출처 · ")
            page.select_option("#language", "en")
            assert page.inner_text("#sharing-badge") == "Local only"
            page.click("#sharing-open")
            page.wait_for_selector("#sharing-metrics strong")
            assert not calls and page.is_hidden("#sharing-consent")
            page.click("#sharing-review")
            page.wait_for_selector("#sharing-consent:enabled")
            assert page.locator("#sharing-metrics strong").count() == 6
            assert page.is_disabled("#sharing-approve")
            page.check("#sharing-consent")
            page.select_option("#sharing-days", "7")
            page.click("#sharing-review")
            page.wait_for_selector("#sharing-consent:enabled")
            assert "7 days" in page.inner_text("#sharing-notice")
            assert not page.is_checked("#sharing-consent")
            page.check("#sharing-consent")
            page.select_option("#sharing-frequency", "3600")
            page.click("#sharing-review")
            page.wait_for_selector("#sharing-consent:enabled")
            assert not page.is_checked("#sharing-consent") and not calls
            assert page.eval_on_selector("#sharing-dialog", "p=>p.scrollWidth<=p.clientWidth+1")
            violations = _axe(page, axe_source)
            assert not violations, _describe(violations)
            page.check("#sharing-consent")
            page.click("#sharing-approve")
            page.get_by_text("First report received.").wait_for()
            page.keyboard.press("Escape")
            page.select_option("#language", "ko")
            page.click("#sharing-open")
            assert page.inner_text("#sharing-feedback") == ""
            assert page.inner_text("#sharing-badge") == "매시간"
            assert [c[0] for c in calls] == ["enable", "publish"]
            assert (tmp_path / "access").read_text() not in page.content()
            page.reload()
            assert page.input_value("#language") == "ko"
            page.locator("#sharing-badge").filter(has_text="매시간").wait_for()
            page.select_option("#language", "en")
            page.click("#sharing-open")
            page.click("#sharing-revoke")
            page.get_by_text("Sharing stopped. Remote removal confirmed.").wait_for()
            assert [c[0] for c in calls] == ["enable", "publish", "withdraw"]
            assert calls[0][1]["days"] == 7
            page.click("#sharing-log summary")
            page.click("#sharing-history")
            page.get_by_text("Sharing withdrawn and reports deleted").wait_for()
