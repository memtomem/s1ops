"""A directional control in a served string: the page shows it as its escape, and keeps it as it is in
the attributes it reads back, where a changed character would name another group."""

from __future__ import annotations

import html as html_lib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from s1ops.cli import _one_line
from tests import test_web_harness as harness
from tests.test_web_charts import GROUPS7, _js, _list, needs_node
from tests.test_web_harness import payloads  # noqa: F401  (a fixture)

PAGE = Path(__file__).resolve().parents[1] / "src" / "s1ops" / "web" / "static" / "index.html"
# The marks, embeddings, overrides and isolates of the Unicode bidirectional algorithm.
CONTROLS = [0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A)]
# Read back by the page's code or by the browser, never read by a person.
READ_BACK = re.compile(r"data-(?!tip$)[\w-]*|value|id|class|aria-details|for|name|href")


@needs_node
@pytest.mark.parametrize("point", CONTROLS, ids=[f"U+{p:04X}" for p in CONTROLS])
def test_a_directional_control_is_shown_as_the_escape_the_command_line_prints(point) -> None:
    text = f"policy.json: {chr(point)}gnp.exe <b>"
    shown, kept, plain = _js(f"[esc({json.dumps(text)}), escAttr({json.dumps(text)}), shownText({json.dumps(text)})]")
    assert plain == _one_line(text) == f"policy.json: BSu{point:04x}gnp.exe <b>".replace("BS", chr(92))
    assert shown == plain.replace("<", "&lt;").replace(">", "&gt;")
    assert kept == text.replace("<", "&lt;").replace(">", "&gt;")


@needs_node
def test_a_carriage_return_is_written_as_a_reference() -> None:
    # As a plain character the HTML parser makes it a line feed, and an id read back is another one
    # (e2e's test_an_id_with_a_carriage_return_opens_its_own_question has the browser's side).
    assert _js('[escAttr("a\\rb\\r\\nc"), esc("a\\rb"), escAttr("a\\nb")]') == ["a&#13;b&#13;\nc", "a&#13;b", "a\nb"]


@needs_node
def test_other_text_is_shown_as_it_is() -> None:
    # A joiner inside an emoji, Hebrew letters, a zero-width space and text that only looks like an escape.
    for text in ("\U0001F468\u200D\U0001F469", "\u05E9\u05DC\u05D5\u05DD", "a\u200Bb", "a" + chr(92) + "u202eb", ""):
        assert _js(f"[esc({json.dumps(text)}), shownText({json.dumps(text)})]") == [text, text]
    assert _js("[esc(null), esc(undefined), shownText(null), esc(0)]") == ["", "", "", "0"]


def test_the_page_itself_holds_no_directional_control() -> None:
    text = PAGE.read_text(encoding="utf-8")
    assert [f"U+{ord(c):04X}" for c in text if ord(c) in CONTROLS] == []


class _Page(HTMLParser):
    """What a rendered view holds, read by the standard library's parser: its text, and each attribute's value."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.text: list[str] = []
        self.attributes: list[tuple[str, str]] = []
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs) -> None:
        self.attributes += [(name, value or "") for name, value in attrs]

    def handle_data(self, data) -> None:
        self.text.append(data)


MARK = "a" + chr(0x202E) + "b"
SHOWN = "aBSu202eb".replace("BS", chr(92))


def _misplaced(html: str) -> list[tuple[str, str]]:
    """A control left where a person reads it, and an escape written where the page reads its own value back."""
    page = _Page(html)
    wrong = [("text", t) for t in page.text if chr(0x202E) in t]
    for name, value in page.attributes:
        if name == "data-points":  # JSON the page parses: the texts in it are the ones shown
            wrong += [(name, tip) for _, tip in json.loads(value) if chr(0x202E) in tip]
        elif chr(0x202E) in value if not READ_BACK.fullmatch(name) else SHOWN in value:
            wrong.append((name, value))
    return wrong


def _marked(monkeypatch, routes: dict) -> dict:
    """The harness's hostile payloads, with the directional string in place of its markup."""
    monkeypatch.setattr(harness, "HOSTILE", MARK)
    return harness._hostile_routes(routes)


@needs_node
@pytest.mark.parametrize("case", sorted(harness.LOADERS))
def test_every_view_shows_the_escape_and_reads_back_the_character(payloads, monkeypatch, case) -> None:  # noqa: F811
    html = "".join(harness._render(harness.LOADERS[case], _marked(monkeypatch, payloads[case])))
    assert SHOWN in html  # the strings did reach the page: the case exercised its rendering
    assert _misplaced(html) == []


@needs_node
@pytest.mark.parametrize("case, old, new, found", [
    # A group's buttons, a table's id, an option's value: read back, so the character has to stay.
    ("audit-noul", 'data-model="${escAttr(g.model_served)}" data-prim="${escAttr(g.primitive)}" data-view=', 'data-model="${esc(g.model_served)}" data-prim="${escAttr(g.primitive)}" data-view=', "data-model"),
    ("compare", '<option value="${escAttr(name)}"', '<option value="${esc(name)}"', "value"),
    # A caption and an accessible name: read by a person, so the escape has to be shown.
    ("lint", '<span class="tk-title">${esc(spec.caption)}</span>', '<span class="tk-title">${escAttr(spec.caption)}</span>', "text"),
    ("lint", '<table aria-label="${esc(tableName(spec))}">', '<table aria-label="${escAttr(tableName(spec))}">', "aria-label"),
])
def test_the_check_sees_either_function_in_the_other_s_place(payloads, monkeypatch, case, old, new, found) -> None:  # noqa: F811
    html = "".join(harness._render(harness.LOADERS[case], _marked(monkeypatch, payloads[case]), functions=harness._mutated(old, new)))
    assert found in {where for where, _ in _misplaced(html)}


def test_the_reader_tells_text_from_each_kind_of_attribute() -> None:
    mark = chr(0x202E)
    points = lambda tip: html_lib.escape(json.dumps([[1, tip]]), quote=True)
    assert _misplaced(f'<p data-q="{mark}" aria-label="{SHOWN}" data-points="{points(SHOWN)}">{SHOWN}</p>') == []
    assert _misplaced(f"<p data-q='{SHOWN}' title='{mark}' data-tip='{mark}'>{mark}</p>") == [
        ("text", mark), ("data-q", SHOWN), ("title", mark), ("data-tip", mark)]
    # In JSON the escape itself is the character again, which is how `esc()` over the JSON would write it.
    assert _misplaced(f'<svg><rect data-points="{points(mark)}" /><rect data-points="[[1, &quot;{SHOWN}&quot;]]" /></svg>') == [
        ("data-points", mark), ("data-points", MARK)]


@needs_node
def test_a_group_s_buttons_keep_the_name_they_send_and_show_its_escape() -> None:
    name = "m" + chr(0x202E) + "x"
    (html,) = _list([{**g, "model_served": name} for g in GROUPS7])
    assert html.count(f'data-model="{name}"') == html.count("data-model=") == 7
    assert html.count(chr(0x202E)) == 7  # nowhere but in those attributes
    shown = "mBSu202ex".replace("BS", chr(92))
    assert html.count(f'aria-label="Audit this group: q-6 · {shown} · noul"') == 1
    assert f">{shown}</td>" in html


@needs_node
def test_a_hover_point_s_text_is_written_as_it_is_shown() -> None:
    """An escape written into the JSON by `esc()` would be read back from it as the character."""
    tip = "m" + chr(0x202E) + "x: 0.5"
    html = _js(f"svgHoverPlot([{{x: 1, tip: {json.dumps(tip)}}}, {{x: 1, tip: {json.dumps(tip)}}}], {{left: 0, right: 10, top: 0, bottom: 10}})")
    (points,) = re.findall(r'data-points="([^"]*)"', html)
    shown = "mBSu202ex: 0.5".replace("BS", chr(92))
    assert json.loads(points.replace("&quot;", '"')) == [[1, shown + "\n\n" + shown]]


@needs_node
def test_a_table_s_filter_finds_a_name_by_what_its_cell_shows() -> None:
    name = "m" + chr(0x202E) + "x"
    spec = {"id": "t", "columns": [{"key": "name", "name": "Name", "kind": "text"}]}
    rows = [{"name": name}, {"name": "mux"}]
    shown = "mBSu202eX".replace("BS", chr(92))  # as the cell shows it, in another case
    found = lambda q: [r["name"] for r in _js(f"filterRows({json.dumps(spec)}, {json.dumps(rows)}, {json.dumps(q)})")]
    assert found(shown) == found(name) == found(chr(0x202E)) == [name]
    assert found("m") == [name, "mux"] and found("mx") == []
    # The rows the filter kept are the served ones, so both exports of the filtered view keep the name as served.
    exported = _js(f"(rows => [toCsv({json.dumps(spec)}, rows), toJsonRows({json.dumps(spec)}, rows)])(viewRows({json.dumps(spec)}, {json.dumps(rows)}, {{q: {json.dumps(shown)}}}))")
    assert [text.count(chr(0x202E)) for text in exported] == [1, 1] and json.loads(exported[1]) == [{"name": name}]


@needs_node
def test_a_lane_s_name_is_measured_as_it_is_shown() -> None:
    name = "abcdefgh" + chr(0x202E) * 3 + "ijklmnop"  # 19 characters, 34 cells once each control is its escape
    escape = "BSu202e".replace("BS", chr(92))
    assert _js(f"laneName({json.dumps(name)}, 34)") == "abcdefgh" + escape * 3 + "ijklmnop"
    assert _js(f"laneName({json.dumps(name)}, 18)") == "abcdefgh" + escape + "BSu2".replace("BS", chr(92)) + "…"
    assert _js("[laneName('abcdefghij', 10), laneName('abcdefghijk', 10)]") == ["abcdefghij", "abcdefghi…"]
