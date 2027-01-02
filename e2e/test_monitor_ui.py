"""Exercise the writable monitor through the authenticated bridge."""
from contextlib import closing
import json
import secrets

import pytest
from e2e.conftest import _serve
from test_workbench import _axe, _describe

from s1ops import DecisionStore, build_record
from s1ops.web.bridge import BridgeAuth
from s1ops.web.monitor import create_monitor
from s1ops.web.security import SecurityHeaders


@pytest.mark.parametrize("width,theme", [(360, "dark"), (1320, "light")])
def test_live_import_and_download(browser, tmp_path, width, theme, axe_source):
    key = secrets.token_hex(32)
    app = SecurityHeaders(BridgeAuth(create_monitor(tmp_path), key.encode()))
    with closing(_serve(app)) as server:
        origin = next(server)
        with browser.new_context(http_credentials={"username": "s1ops", "password": key, "origin": origin},
                                 color_scheme=theme, viewport={"width": width, "height": 880}) as ctx:
            page = ctx.new_page()
            page.set_default_timeout(8000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(origin)
            page.wait_for_selector("#sample")
            with page.expect_download() as sample:
                page.click("#sample")
            page.click("#open")
            page.set_input_files("#file", {"name": "demo.csv", "mimeType": "text/csv",
                                           "buffer": sample.value.path().read_bytes()})
            violations = _axe(page, axe_source)
            assert not violations, _describe(violations)
            page.click("#submit")
            page.get_by_text("40 added", exact=False).wait_for()
            page.get_by_text("80.0%", exact=True).wait_for()
            assert page.inner_text("#attempted") == "40"
            assert "67 ms" in page.inner_text("#rows")
            page.click("#pause")
            row = build_record(item_id="opaque-01", question_id="q", model_served="v2",
                               model_requested="v2", primitive="noul", answer={"p": .1})
            page.click("#open")
            page.set_input_files("#file", {"name": "data.jsonl", "mimeType": "application/json",
                                           "buffer": json.dumps(row).encode()})
            page.click("#submit")
            page.get_by_text("1 awaiting labels").wait_for()
            assert page.inner_text("#state") == "Paused"
            page.click("#pause")
            page.locator("#state").filter(has_text="Live").wait_for()
            sdk = DecisionStore(tmp_path)
            sdk.sync([dict(row, label=False)])
            page.get_by_text("0 awaiting labels").wait_for()
            assert "100.0%" in page.inner_text("#rows")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert page.eval_on_selector("#table", "t => t.scrollWidth <= t.clientWidth + 1")
            assert page.eval_on_selector("#refresh", "b => b.offsetTop === document.getElementById('pause').offsetTop")
            violations = _axe(page, axe_source)
            assert not violations, _describe(violations)
            sdk.sync(dict(row, item_id=str(i), question_id=f"extra-{i}") for i in range(24))
            page.get_by_text("1–25 of 26 groups").wait_for()
            page.click("#next")
            page.get_by_text("26–26 of 26 groups").wait_for()
            for fmt in ("json", "csv"):
                with page.expect_download() as download:
                    page.click(f'a[href$="/{fmt}"]')
                text = download.value.path().read_text()
                assert "opaque-01" not in text and "demo-refund" in text and "extra-23" in text
                if fmt == "json":
                    assert len(json.loads(text)["groups"]) == 26
            page.click("#open")
            page.set_input_files("#file", {"name": "bad.jsonl", "mimeType": "application/json",
                                           "buffer": b'{"secret":"do-not-display"}'})
            page.click("#submit")
            page.locator("#message").filter(has_text="line 1").wait_for()
            assert "do-not-display" not in page.content() and not errors

@pytest.mark.parametrize("width,theme", [(320, "dark"), (1360, "light")])
def test_switch_search_trace_and_export(browser, tmp_path, width, theme, axe_source):
    from tests.test_monitor_datasets import make

    store = DecisionStore(tmp_path)
    store.sync(make(f"checkout-{n:02}", i) for n in range(12) for i in range(31))
    key = secrets.token_hex(32)
    app = SecurityHeaders(BridgeAuth(create_monitor(tmp_path), key.encode()))
    with closing(_serve(app)) as server:
        origin = next(server)
        with browser.new_context(http_credentials={"username": "s1ops", "password": key, "origin": origin},
                                 color_scheme=theme, viewport={"width": width, "height": 940}) as ctx:
            page = ctx.new_page()
            page.set_default_timeout(9000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("response", lambda r: errors.append(r.status) if r.status >= 400 else None)
            page.goto(origin)
            page.select_option("#dataset", "1")
            page.click("#inspect")
            for n in [*range(12), 0]:
                if page.input_value("#dataset") != str(n+1):
                    page.select_option("#dataset", str(n+1))
                page.select_option("#outcome", "failed")
                page.fill("#search", "timeout")
                page.click("#apply")
                page.locator("#log-status").filter(has_text="1–1 of 1 calls").wait_for()
                slug = f"checkout-{n:02}"
                assert slug+"-30" in page.inner_text("#log-rows")
                assert page.locator(".call").count() == 1
            page.select_option("#language", "ko")
            assert page.title() == "s1ops · 실시간 모니터"
            assert page.locator("h1").inner_text() == "예측 품질"
            assert page.inner_text("#theme") == "테마 · 시스템"
            page.click("#theme")
            assert (page.inner_text("#theme"), page.locator("html").get_attribute("data-theme")) == ("테마 · 라이트 모드", "light")
            page.click("#theme")
            assert (page.inner_text("#theme"), page.locator("html").get_attribute("data-theme")) == ("테마 · 다크 모드", "dark")
            page.click("#theme")
            assert (page.inner_text("#theme"), page.locator("html").get_attribute("data-theme")) == ("테마 · 시스템", None)
            assert page.input_value("#dataset") == "1"
            assert page.input_value("#search") == "timeout"
            assert page.input_value("#outcome") == "failed"
            assert "checkout-00-30" in page.inner_text("#log-rows")
            assert page.locator("#log-rows button").inner_text() == "트레이스 보기"
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.click("#log-rows button")
            assert page.locator("#trace-title").inner_text() == "트레이스 상세"
            page.wait_for_selector("#steps li")
            assert "checkout-00-0" in page.inner_text("#steps")
            assert "checkout-01" not in page.inner_text("#steps")
            page.click("#trace-next")
            page.locator("#steps .selected").filter(has_text="TIMEOUT").wait_for()
            assert "checkout-00-30" in page.inner_text("#steps")
            violations = _axe(page, axe_source)
            assert not violations, _describe(violations)
            assert page.eval_on_selector("#trace", "t => t.scrollWidth <= t.clientWidth + 1")
            page.keyboard.press("Escape")
            page.select_option("#language", "en")
            assert page.title() == "s1ops · Live monitor"
            page.click("#reset-log")
            page.fill("#min-ms", "250")
            page.select_option("#order", "slow")
            page.click("#apply")
            page.locator("#log-status").filter(has_text="1–5 of 5 calls").wait_for()
            assert "290 ms" in page.locator(".call").first.inner_text()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            violations = _axe(page, axe_source)
            assert not violations, _describe(violations)
            with page.expect_download() as download:
                page.click('a[href*="/report/json"]')
            data = json.loads(download.value.path().read_text())
            assert data["attempted"] == 31 and data["dataset"] == "checkout-00"
            page.select_option("#dataset", "")
            page.locator("#attempted").filter(has_text="372").wait_for()
            assert page.is_hidden("#calls") and not page.inner_text("#log-rows")
            assert not errors, errors


@pytest.mark.parametrize("locale, first", [("ko-KR", "ko"), ("en-US", "en")])
def test_the_monitor_starts_in_the_browser_s_language_until_a_link_or_a_choice_says_otherwise(browser, tmp_path, locale, first):
    other = "en" if first == "ko" else "ko"
    key = secrets.token_hex(32)
    app = SecurityHeaders(BridgeAuth(create_monitor(tmp_path), key.encode()))
    with closing(_serve(app)) as server:
        origin = next(server)
        with browser.new_context(http_credentials={"username": "s1ops", "password": key, "origin": origin}, locale=locale) as ctx:
            page = ctx.new_page()
            page.set_default_timeout(8000)

            def shown(address: str) -> tuple[str, str | None]:
                page.goto(origin + address)
                page.wait_for_selector("#sample")
                return page.input_value("#language"), page.locator("html").get_attribute("lang")

            assert shown("/") == (first, first)
            # The browser's language is used, not kept: nothing is stored and the address is as it was opened.
            assert page.evaluate("() => localStorage.getItem('s1ops:v1:language')") is None and "lang=" not in page.url
            assert shown("/?lang=" + other) == (other, other)
            assert shown("/") == (first, first)
            page.select_option("#language", other)
            assert shown("/") == (other, other)
            # A link still decides over the choice, for its page only: the choice is there on the next one.
            assert shown("/?lang=" + first) == (first, first)
            assert shown("/") == (other, other)


@pytest.mark.parametrize("languages, first", [(["en-US", "ko-KR"], "en"), (["ko-KR", "en-US"], "ko"), (["ja", "ko"], "en")])
def test_the_monitor_reads_the_first_of_the_browser_s_languages_only(browser, tmp_path, languages, first):
    key = secrets.token_hex(32)
    app = SecurityHeaders(BridgeAuth(create_monitor(tmp_path), key.encode()))
    with closing(_serve(app)) as server:
        origin = next(server)
        with browser.new_context(http_credentials={"username": "s1ops", "password": key, "origin": origin}) as ctx:
            ctx.add_init_script(f"Object.defineProperty(navigator, 'languages', {{get: () => {json.dumps(languages)}}})")
            page = ctx.new_page()
            page.set_default_timeout(8000)
            page.goto(origin)
            page.wait_for_selector("#sample")
            assert page.evaluate("() => navigator.languages") == languages
            assert (page.input_value("#language"), page.locator("html").get_attribute("lang")) == (first, first)


@pytest.mark.parametrize("first, second", [("en", "ko"), ("ko", "en")])
@pytest.mark.parametrize("kept_before", [False, True])
def test_filters_of_an_unnamed_dataset_are_found_in_either_language(browser, tmp_path, first, second, kept_before):
    """`kept_before`: a tab that kept them under the word of its language, as the page did before."""
    from tests.test_monitor_datasets import make

    DecisionStore(tmp_path).sync([make(None, 1), make("(unnamed)", 2), make("third", 3)])
    key = secrets.token_hex(32)
    app = SecurityHeaders(BridgeAuth(create_monitor(tmp_path), key.encode()))
    with closing(_serve(app)) as server:
        origin = next(server)
        with browser.new_context(http_credentials={"username": "s1ops", "password": key, "origin": origin}) as ctx:
            page = ctx.new_page()
            page.set_default_timeout(8000)
            page.goto(origin + "/?lang=" + first)
            if kept_before:
                word = {"en": "(unnamed)", "ko": "(이름 없음)"}[first]
                page.evaluate("([k, v]) => sessionStorage.setItem(k, v)",
                              [f"s1ops:analysis:/:1:{word} · #1", json.dumps(["timeout", "", "", "", "", ""])])
            if kept_before:  # first read in the other language, before the panel has written anything
                page.select_option("#language", second)
            page.select_option("#dataset", "1")
            page.click("#inspect")
            if not kept_before:
                page.fill("#search", "timeout")
                page.click("#apply")
                page.select_option("#language", second)
            assert page.input_value("#search") == "timeout"
            page.select_option("#dataset", "3")
            assert page.input_value("#search") == ""
            page.select_option("#dataset", "1")
            assert page.input_value("#search") == "timeout"
            # A dataset literally named as the word keeps its own, and a reset stays one.
            page.select_option("#dataset", "2")
            assert page.input_value("#search") == ""
            page.select_option("#dataset", "1")
            page.click("#reset-log")
            page.goto(origin + "/?lang=" + first)
            page.select_option("#dataset", "1")
            page.click("#inspect")
            assert page.input_value("#search") == ""


def test_unnamed_dataset_switch_preserves_selection_and_literal_names(browser, tmp_path):
    from tests.test_monitor_datasets import make

    records = [make(None, 1), make("(unnamed)", 2), *(make(f"ds-{i}", i) for i in range(3, 102))]
    DecisionStore(tmp_path).sync(records)
    key = secrets.token_hex(32)
    app = SecurityHeaders(BridgeAuth(create_monitor(tmp_path), key.encode()))
    with closing(_serve(app)) as server:
        origin = next(server)
        with browser.new_context(http_credentials={"username": "s1ops", "password": key, "origin": origin}) as ctx:
            page = ctx.new_page()
            page.set_default_timeout(8000)
            page.goto(origin)
            page.select_option("#dataset", "1")
            page.select_option("#language", "ko")
            assert page.locator("#dataset option:checked").text_content() == "(이름 없음) · #1"
            assert page.locator('#dataset option[value="2"]').text_content() == "(unnamed) · #2"
            page.click("#ds-more")
            page.wait_for_selector('#dataset option[value="101"]', state="attached")
            for lang, label in (("en", "(unnamed)"), ("ko", "(이름 없음)")):
                page.select_option("#language", lang)
                assert page.input_value("#dataset") == "1"
                page.click("#open")
                assert f"{label} · #1" in page.inner_text("#target")
                page.click("#close")


def test_delayed_requests_cannot_restore_old_selection(browser, tmp_path):
    from tests.test_monitor_datasets import make

    DecisionStore(tmp_path).sync([make("first", 1), make("second", 2), make("second", 3)])
    key = secrets.token_hex(32)
    app = SecurityHeaders(BridgeAuth(create_monitor(tmp_path), key.encode()))
    with closing(_serve(app)) as server:
        origin = next(server)
        with browser.new_context(http_credentials={"username": "s1ops", "password": key, "origin": origin}) as ctx:
            page = ctx.new_page()
            page.set_default_timeout(9000)
            page.add_init_script("""
                const send=window.fetch.bind(window);
                window.held=[];
                window.fetch=async (url,opts)=>{
                    const response=await send(url,opts);
                    if(new URL(url,location.href).searchParams.get('dataset_id')==='1'){
                        await new Promise(resolve=>{
                            window.held.push(resolve);
                            document.body.dataset.held=window.held.length;
                        });
                    }
                    return response;
                };
            """)
            page.goto(origin)
            page.select_option("#dataset","1")
            page.click("#inspect")
            page.locator('body[data-held="2"]').wait_for()
            page.select_option("#dataset","2")
            page.locator("#log-rows").filter(has_text="second-2").wait_for()
            page.evaluate("window.held.forEach(resolve=>resolve())")
            page.locator("#attempted").filter(has_text="2").wait_for()
            assert "first" not in page.inner_text("#log-rows")
            assert page.input_value("#dataset") == "2"
            assert page.locator(".call").count() == 2


LIST_GATE = """
    const send=window.fetch.bind(window);
    window.lists=[];window.holdLists=false;window.holdSummary=false;window.summary=null;
    window.fetch=async (url,opts)=>{
        const u=new URL(url,location.href);
        if(u.pathname==='/api/monitor'&&window.holdSummary){
            const response=await send(url,opts);
            await new Promise(go=>{window.summary=go;});
            return response;
        }
        if(u.pathname!=='/api/monitor/datasets')return send(url,opts);
        const list={offset:u.searchParams.get('offset'),held:false,done:false,go:null};
        window.lists.push(list);
        const response=await send(url,opts);
        // A timer runs after the page has handled the answer, in the promise jobs before it.
        const settled=()=>setTimeout(()=>{list.done=true;});
        if(window.holdLists&&await new Promise(go=>{list.go=go;list.held=true;})==='fail'){
            settled();
            throw Error();
        }
        const read=response.json.bind(response);
        response.json=async ()=>{const data=await read();settled();return data;};
        return response;
    };
"""


class _Lists:
    """The monitor's requests for the dataset list, each held until the test lets it go."""

    def __init__(self, page, store):
        self.page, self.store = page, store

    def asked(self):
        return self.page.evaluate("()=>window.lists.map(l=>l.offset)")

    def hold(self):
        self.page.evaluate("()=>{window.lists=[];window.holdLists=true;}")

    def wait_held(self, i):
        self.page.wait_for_function("i=>window.lists[i]?.held", arg=i)

    def release(self, i, how="answer"):
        self.wait_held(i)
        self.page.evaluate("([i,how])=>window.lists[i].go(how)", [i, how])
        self.page.wait_for_function("i=>window.lists[i].done", arg=i)

    def refresh(self):
        self.page.click("#refresh")  # disables #next until the summary has been handled
        self.page.wait_for_selector("#next:enabled")

    def shows(self, first):
        return self.page.locator("#dataset option").nth(1).get_attribute("value") == str(first)


@pytest.fixture
def lists(browser, tmp_path):
    """A paused monitor of 251 datasets, on the first of three pages of the list."""
    from tests.test_monitor_datasets import make

    store = DecisionStore(tmp_path)
    store.sync([make(f"ds-{i}", i) for i in range(1, 252)])
    key = secrets.token_hex(32)
    app = SecurityHeaders(BridgeAuth(create_monitor(tmp_path), key.encode()))
    with closing(_serve(app)) as server:
        origin = next(server)
        with browser.new_context(http_credentials={"username": "s1ops", "password": key, "origin": origin}) as ctx:
            page = ctx.new_page()
            page.set_default_timeout(8000)
            page.add_init_script(LIST_GATE)
            page.goto(origin)
            page.wait_for_function("()=>window.lists[0]?.done")
            page.click("#pause")
            yield _Lists(page, store)


def test_a_summary_does_not_drop_the_page_of_datasets_asked_for(lists):
    page = lists.page
    lists.hold()
    page.evaluate("()=>{window.holdSummary=true;}")
    page.select_option("#dataset", "1")
    page.wait_for_function("()=>window.summary")
    page.click("#ds-more")
    lists.wait_held(0)
    page.evaluate("()=>window.summary()")
    page.locator("#overview").wait_for()
    assert lists.asked() == ["100"]
    lists.release(0)
    assert lists.shows(101)
    lists.release(1)  # the refresh, which waited
    assert lists.asked() == ["100", "100"]
    assert page.locator('#dataset option[value="101"]').count() == 1
    assert page.input_value("#dataset") == "1"


def test_two_quick_clicks_move_one_page_and_the_newer_one_holds_the_refresh(lists):
    lists.hold()
    lists.page.click("#ds-more")
    lists.page.click("#ds-more")
    lists.wait_held(1)
    lists.release(0)  # outdated: it neither changes the list nor lets a refresh start
    assert lists.shows(1)
    lists.refresh()
    assert lists.asked() == ["100", "100"]
    lists.release(1)
    assert lists.shows(101)
    lists.release(2)
    assert lists.asked() == ["100", "100", "100"] and lists.shows(101)


def test_refreshes_during_a_slow_list_ask_for_it_once_more(lists):
    lists.hold()
    lists.page.click("#ds-more")
    lists.wait_held(0)
    for _ in range(3):
        lists.refresh()
    assert lists.asked() == ["100"]
    lists.release(0)
    assert lists.shows(101)
    lists.release(1)
    assert lists.asked() == ["100", "100"] and lists.shows(101)


def test_a_dataset_added_during_a_slow_list_is_shown(lists):
    from tests.test_monitor_datasets import make

    page = lists.page
    page.click("#ds-more")
    page.wait_for_selector('#dataset option[value="101"]', state="attached")
    lists.hold()
    page.click("#ds-more")
    lists.wait_held(0)  # answered, so without the dataset added now
    lists.store.sync([make("late", 252)])
    lists.refresh()
    lists.release(0)
    assert lists.shows(201) and page.locator('#dataset option[value="252"]').count() == 0
    lists.release(1)
    assert lists.asked() == ["200", "200"]
    assert page.locator('#dataset option[value="252"]').count() == 1


@pytest.mark.parametrize("waiting", [False, True])
def test_a_refresh_after_a_failed_list_loads_the_page_shown(lists, waiting):
    lists.page.click("#ds-more")
    lists.page.wait_for_selector('#dataset option[value="101"]', state="attached")
    lists.hold()
    lists.page.click("#ds-more")
    lists.wait_held(0)
    if waiting:
        lists.refresh()
    lists.release(0, "fail")
    lists.page.locator("#scope-note").filter(has_text="Press Refresh to retry").wait_for()
    if not waiting:
        assert lists.asked() == ["200"]
        lists.refresh()
    lists.release(1)
    assert lists.asked() == ["200", "100"] and lists.shows(101)
    lists.page.click("#ds-more")
    lists.release(2)
    assert lists.asked() == ["200", "100", "200"] and lists.shows(201)


@pytest.mark.parametrize("width,theme", [(320, "dark"), (1360, "light")])
def test_analysis_guide_and_drilldown(browser, tmp_path, width, theme, axe_source):
    from tests.test_monitor_datasets import make

    store = DecisionStore(tmp_path)
    store.sync([make("sales", i) for i in range(31)] + [make("other", 2)])
    key = secrets.token_hex(32)
    app = SecurityHeaders(BridgeAuth(create_monitor(tmp_path), key.encode()))
    with closing(_serve(app)) as server:
        origin = next(server)
        with browser.new_context(http_credentials={"username": "s1ops", "password": key, "origin": origin},
                                 color_scheme=theme, reduced_motion="reduce",
                                 viewport={"width": width, "height": 860}) as ctx:
            page = ctx.new_page()
            page.set_default_timeout(9000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(origin)
            page.click("#connect")
            page.click("#via-sdk")
            _settled_btn = """async el => {
              await Promise.all(el.getAnimations().map(a => a.finished.catch(() => {})));
              const s = getComputedStyle(el);
              return [s.backgroundColor, s.borderColor, s.color];
            }"""
            page.hover("#via-file")
            off_hover = page.eval_on_selector("#via-file", _settled_btn)
            page.hover("#via-sdk")
            on_hover = page.eval_on_selector("#via-sdk", _settled_btn)
            assert all(a != b for a, b in zip(on_hover, off_hover)), (on_hover, off_hover)
            assert page.is_visible("#guide-sdk") and page.is_hidden("#guide-file")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.click("#via-file")
            page.click("#pick")
            assert page.is_visible("#dialog")
            page.click("#close")
            page.select_option("#dataset", "1")
            page.click("#finish")
            page.fill("#min-ms", "10")
            page.select_option("#threshold", "0.7")
            page.select_option("#period", "3600")
            page.locator("#comparison").filter(has_text="29/29").wait_for()
            page.click(".bin")
            page.locator("#log-status").filter(has_text="1–25 of 29").wait_for()
            store.sync([make("sales", 32)])
            page.click("#log-next")
            page.locator("#log-status").filter(has_text="26–29 of 29").wait_for()
            page.select_option("#language", "ko")
            assert "현재 기간" in page.inner_text("#slice")
            assert "이전 기간" in page.inner_text("#comparison") and "자동 분류" in page.inner_text("#comparison")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            violations = _axe(page, axe_source)
            assert not violations, _describe(violations)
            page.click("#unslice")
            page.select_option("#dataset", "2")
            assert page.input_value("#min-ms") == ""
            page.select_option("#dataset", "1")
            assert page.input_value("#min-ms") == "10"
            page.reload()
            page.select_option("#dataset", "1")
            page.click("#inspect")
            assert page.input_value("#period") == "3600"
            assert page.input_value("#threshold") == "0.7"
            page.click("#reset-log")
            assert page.input_value("#period") == "0"
            page.click("#follow")
            page.locator("#comparison").filter(has_text="31/31").wait_for()
            store.sync([make("sales", 33)])
            page.locator("#comparison").filter(has_text="32/32").wait_for(timeout=15000)
            page.locator(".bin").last.click()
            assert page.get_attribute("#follow", "aria-pressed") == "false"
            # Walking focus upward in a short viewport never leaves a control obscured behind the header (WCAG 2.4.11).
            page.set_viewport_size({"width": width, "height": 500})
            page.click("#connect")
            obscured = page.evaluate("""() => {
              const controls = Array.from(document.querySelectorAll("button, a[href], input, select"))
                .filter(el => el.offsetParent !== null && !el.disabled);
              window.scrollTo(0, document.documentElement.scrollHeight);
              const bad = [];
              for (const el of controls.reverse()) {
                el.focus();
                const r = el.getBoundingClientRect();
                const hdr = document.querySelector("header").getBoundingClientRect();
                const cx = Math.max(0, Math.min(window.innerWidth - 1, r.left + r.width / 2));
                const cy = Math.max(0, Math.min(window.innerHeight - 1, r.top + r.height / 2));
                const hit = document.elementFromPoint(cx, cy);
                if (r.bottom <= 0 || r.top >= window.innerHeight || (hdr.bottom > 0 && hit && document.querySelector("header").contains(hit) && !document.querySelector("header").contains(el))) {
                  bad.push(el.id || el.tagName);
                }
              }
              return bad;
            }""")
            assert obscured == [], obscured
            # In forced-colors mode, focused select/filter inputs keep an outline and histogram bars render visibly.
            page.emulate_media(forced_colors="active")
            for sel in ("#language", "#dataset", "#search", "#min-ms"):
                page.focus(sel)
                assert page.eval_on_selector(sel, "el => getComputedStyle(el).outlineStyle") != "none", sel
            filled_bar = page.locator('.bin progress:not([value="0"])').first
            assert filled_bar.evaluate("el => getComputedStyle(el).appearance") != "none"
            assert filled_bar.evaluate("el => getComputedStyle(el).borderTopStyle") == "solid"
            page.emulate_media(forced_colors="none")
            assert not errors
