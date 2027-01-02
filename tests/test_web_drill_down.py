"""Drill-down between views: a group's card in Calibration, the Simulator and Slices opens the same
group in the others (and its question in Compare and Drift), and a drift question opens its one group,
or Compare when it pools more than one model."""

from __future__ import annotations

import html as html_lib
import json
import re
import shutil

import pytest

from tests.test_web_harness import LOADERS, _render, payloads  # noqa: F401  (the module's fixture)
from tests.test_web_render import _all_functions, _node

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the page's functions")

BUTTON = re.compile(r'<button type="button" class="tool" data-act="(open-group|open-question)"([^>]*)>([^<]*)</button>')


def _js(expr: str):
    return _node(f"{_all_functions()}\nprocess.stdout.write(JSON.stringify({expr}));")


def _buttons(html: str) -> list[dict]:
    out = []
    for act, attrs, text in BUTTON.findall(html):
        data = {k: html_lib.unescape(v) for k, v in re.findall(r'(data-\w+|aria-label)="([^"]*)"', attrs)}
        out.append({"act": act, "text": text, **data})
    return out


GROUP = {"question_id": "q-1", "model_served": "m-1", "primitive": "noul"}


@needs_node
@pytest.mark.parametrize("here", ["calib", "policy", "slices", "compare", "drift"])
def test_a_group_opens_in_every_other_view(here) -> None:
    buttons = _buttons(_js(f"groupLinksHtml({json.dumps(GROUP)}, {json.dumps(here)})"))
    views = ["calib", "policy", "slices", "compare", "drift"]
    assert [b["data-view"] for b in buttons] == [v for v in views if v != here]
    for b in buttons:
        assert b["act"] == "open-group"
        assert (b["data-qid"], b["data-model"], b["data-prim"]) == ("q-1", "m-1", "noul")
        assert b["aria-label"] == f"{b['text']}: q-1 · m-1 · noul"  # the visible name first, then the group


@needs_node
def test_the_buttons_are_a_named_group() -> None:
    html = _js(f"groupLinksHtml({json.dumps(GROUP)}, 'calib')")
    assert html.startswith('<div class="group-links" role="group" aria-label="Open q-1 · m-1 · noul in another view">')


@needs_node
@pytest.mark.parametrize("missing", ["question_id", "model_served", "primitive"])
def test_a_group_without_its_whole_key_has_no_buttons(missing) -> None:
    assert _js(f"groupLinksHtml({json.dumps({**GROUP, missing: None})}, 'calib')") == ""


@needs_node
def test_hostile_names_are_escaped() -> None:
    g = {"question_id": '"><img src=x>', "model_served": "a&b", "primitive": "noul"}
    html = _js(f"groupLinksHtml({json.dumps(g)}, 'calib')")
    assert "<img" not in html and "&quot;&gt;&lt;img src=x&gt;" in html and "a&amp;b" in html


@needs_node
def test_a_drift_question_of_one_model_opens_its_group() -> None:
    q = {"question_id": "q-1", "primitive": "score", "ref_models": ["m"], "cur_models": ["m"]}
    buttons = _buttons(_js(f"driftLinksHtml({json.dumps(q)})"))
    assert [b["data-view"] for b in buttons] == ["calib", "policy", "slices", "compare"]
    assert {(b["data-qid"], b["data-model"], b["data-prim"]) for b in buttons} == {("q-1", "m", "score")}


@needs_node
@pytest.mark.parametrize(
    ("ref", "cur", "en_reason", "ko_reason"),
    [
        (
            ["a"],
            ["b"],
            "Reference and current records name different models, so this question spans two groups: open it in",
            "기준 기록과 현재 기록의 응답 모델이 서로 달라 단일 그룹으로 볼 수 없습니다. 다음에서 열기",
        ),
        (
            ["a", "b"],
            ["a"],
            "Reference records name 2 models and current records 1 model, so this question is no one group: open it in",
            "기준 기록은 모델 2개, 현재 기록은 모델 1개이므로 단일 그룹으로 볼 수 없습니다. 다음에서 열기",
        ),
        (
            ["m"],
            ["m", "m2"],
            "Reference records name 1 model and current records 2 models, so this question is no one group: open it in",
            "기준 기록은 모델 1개, 현재 기록은 모델 2개이므로 단일 그룹으로 볼 수 없습니다. 다음에서 열기",
        ),
        (
            [],
            [],
            "Neither side has an answered record, so this question has no group: open it in",
            "양쪽 모두 응답 기록이 없어 그룹을 특정할 수 없습니다. 다음에서 열기",
        ),
        (
            [],
            ["m"],
            "The reference side has no answered record, so this question is no one group: open it in",
            "기준 쪽에 응답 기록이 없어 단일 그룹으로 볼 수 없습니다. 다음에서 열기",
        ),
        (
            ["m"],
            [],
            "The current side has no answered record, so this question is no one group: open it in",
            "현재 쪽에 응답 기록이 없어 단일 그룹으로 볼 수 없습니다. 다음에서 열기",
        ),
    ],
)
def test_a_drift_question_without_one_shared_group_explains_why_and_opens_compare(ref, cur, en_reason, ko_reason) -> None:
    q = {"question_id": "q-1", "primitive": "noul", "ref_models": ref, "cur_models": cur}
    en_html, ko_html = _js(
        f"(() => {{ const q = {json.dumps(q)}; const en = driftLinksHtml(q); uiText.language = 'ko'; return [en, driftLinksHtml(q)]; }})()"
    )
    assert _buttons(en_html) == [
        {"act": "open-question", "text": "Compare", "data-qid": "q-1", "data-view": "compare", "aria-label": "Compare: q-1"}
    ]
    assert _buttons(ko_html) == [
        {"act": "open-question", "text": "비교", "data-qid": "q-1", "data-view": "compare", "aria-label": "비교 q-1"}
    ]
    assert f'<span class="sub">{en_reason}</span>' in en_html
    assert f'<span class="sub">{ko_reason}</span>' in ko_html


@needs_node
@pytest.mark.parametrize("missing", ["primitive", "model"])
def test_a_drift_question_of_one_model_without_its_whole_key_still_opens_compare(missing) -> None:
    m = "" if missing == "model" else "m"
    q = {"question_id": "q-1", "primitive": None if missing == "primitive" else "noul", "ref_models": [m], "cur_models": [m]}
    en_html, ko_html = _js(
        f"(() => {{ const q = {json.dumps(q)}; const en = driftLinksHtml(q); uiText.language = 'ko'; return [en, driftLinksHtml(q)]; }})()"
    )
    assert [(b["act"], b["data-view"]) for b in _buttons(en_html)] == [("open-question", "compare")]
    assert "This question has an incomplete group key, so open it in" in en_html
    assert "이 질문은 그룹 정보가 완전하지 않습니다. 다음에서 열기" in ko_html


@needs_node
def test_a_hostile_drift_question_of_two_models_is_escaped() -> None:
    q = {"question_id": '"><img src=x>', "primitive": "noul", "ref_models": ["a"], "cur_models": ["b"]}
    html = _js(f"driftLinksHtml({json.dumps(q)})")
    assert "<img" not in html and html.count("&quot;&gt;&lt;img src=x&gt;") == 3


# ---- in the views, over the demo's payloads ----


@needs_node
@pytest.mark.parametrize("case, here", [("audit-noul", "calib"), ("audit-categorical", "calib"), ("policy-noul", "policy"),
                                        ("policy-choice", "policy"), ("slices", "slices"), ("slices-categorical", "slices")])
def test_every_group_card_has_its_buttons(payloads, case, here) -> None:  # noqa: F811
    html = "".join(_render(LOADERS[case], payloads[case]))
    buttons = [b for b in _buttons(html) if b["act"] == "open-group"]
    assert buttons and all(b["data-view"] != here for b in buttons)
    cards = html.count('<div class="group-links"')
    assert cards >= 1 and len(buttons) == 4 * cards


@needs_node
def test_the_demo_drift_question_pools_two_models_so_it_opens_compare(payloads) -> None:  # noqa: F811
    html = "".join(_render(LOADERS["drift"], payloads["drift"]))
    (q,) = payloads["drift"]["/api/drift/histograms"]["report"]["questions"]
    assert len(set(q["ref_models"]) | set(q["cur_models"])) > 1  # the canary's candidate third
    assert [b["act"] for b in _buttons(html)] == ["open-question"]


# ---- the shell ----


def _shell(call: str) -> dict:
    return _node(f"""
let STATE = {{view: "calib", qid: "", model: "", prim: "", dq: "dq0", cq: "cq0"}};
const commits = [], focused = [];
const document = {{getElementById: id => ({{focus: () => focused.push(id)}})}};
{_all_functions()}
commit = (st, how) => {{ commits.push([st, how]); }};
{call};
process.stdout.write(JSON.stringify({{commits, focused}}));
""")


@needs_node
def test_open_question_changes_the_views_question_and_no_group() -> None:
    out = _shell('openQuestion("q-9", "compare")')
    ((st, how),) = out["commits"]
    assert how == "push" and (st["view"], st["cq"], st["dq"], st["qid"], st["model"]) == ("compare", "q-9", "dq0", "", "")
    assert out["focused"] == ["nav-compare"]


@needs_node
@pytest.mark.parametrize("qid, view", [("", "compare"), ("q-9", "calib"), ("q-9", "nope")])
def test_open_question_takes_only_compare_or_drift(qid, view) -> None:
    assert _shell(f"openQuestion({json.dumps(qid)}, {json.dumps(view)})") == {"commits": [], "focused": []}


@needs_node
@pytest.mark.parametrize("case", ["policy-noul", "policy-choice"])
def test_simulator_redraw_restores_focus_to_the_focused_open_in_button(payloads, case) -> None:  # noqa: F811
    payload = payloads[case]["/api/simulate-policy"]
    js = f"""
let GROUPS = [], TSTATE = {{}}, viewData = {{}}, policySeq = 0;
const inputs = {{"inp-tau-low": "0.20", "inp-tau-high": "0.80", "inp-cost-s1": "0.00004", "inp-cost-s2": "0.004", "inp-err-budget": "0.10", "inp-dist": "", "inp-group": ""}};
const makeButtons = html => {{
  const out = [];
  const re = /<button type="button" class="tool" data-act="([^"]*)"([^>]*)>/g;
  let m;
  while ((m = re.exec(html)) !== null) {{
    const dataset = {{act: m[1]}};
    const attrs = {{}};
    for (const [, k, v] of m[2].matchAll(/([\\w-]+)="([^"]*)"/g)) {{
      attrs[k] = v;
      if (k.startsWith("data-")) dataset[k.slice(5)] = v;
    }}
    const btn = {{dataset, disabled: false, getAttribute: k => attrs[k] || "", focus(opts) {{ document.activeElement = btn; btn.focusedWith = opts; }}}};
    out.push(btn);
  }}
  return out;
}};
const box = {{
  _html: "",
  buttons: [],
  set innerHTML(v) {{
    this._html = v;
    if (this.contains(document.activeElement)) document.activeElement = body;
    this.buttons = makeButtons(v);
  }},
  get innerHTML() {{ return this._html; }},
  contains(el) {{ return this.buttons.includes(el); }},
  querySelectorAll() {{ return this.buttons; }},
}};
const body = {{id: "body"}};
const document = {{
  activeElement: body,
  getElementById: id => id === "policy-container" ? box : ({{value: inputs[id] ?? "", textContent: ""}}),
  querySelectorAll: () => [],
}};
const fetchJson = async () => ({json.dumps(payload)});
{_all_functions()}
(async () => {{
  await loadPolicy({{inPlace: false}});
  const before = box.buttons.find(b => b.dataset.act === "open-group" && b.dataset.view === "slices");
  before.focus();
  await loadPolicy({{inPlace: true}});
  const after = document.activeElement;
  process.stdout.write(JSON.stringify({{
    replaced: after !== before,
    onBody: after === body,
    act: after.dataset && after.dataset.act,
    view: after.dataset && after.dataset.view,
    qid: after.dataset && after.dataset.qid,
    opts: after.focusedWith,
  }}));
}})();
"""
    out = _node(js)
    assert out == {
        "replaced": True,
        "onBody": False,
        "act": "open-group",
        "view": "slices",
        "qid": payload["group"]["question_id"],
        "opts": {"preventScroll": True},
    }
