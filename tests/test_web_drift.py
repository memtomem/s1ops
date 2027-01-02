"""The drift view rendered in node over real /api/drift/histograms payloads: the questions table,
each question's distribution overlay, quantiles and tables, empty sides, and the shell keeping a
response only once it is on screen."""

from __future__ import annotations

import html as html_lib
import json
import re
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops.demo import generate_workspace
from s1ops.web.app import create_app
from tests.test_drift_histograms import _row, _write
from tests.test_web_harness import ESCAPED, HOSTILE, _mutated
from tests.test_web_render import _all_functions, _node, _strip_table_regions

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the page's functions")


def _get(root: Path) -> dict:
    r = TestClient(create_app(workspace_dir=root)).get("/api/drift/histograms")
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(scope="module")
def payloads(tmp_path_factory) -> dict[str, dict]:
    root = tmp_path_factory.mktemp("ws")
    ws = generate_workspace(root / "noul")
    # Choice and score: the demo's categorical records split in two (the demo has no categorical canary).
    cat = root / "categorical"
    cat.mkdir()
    lines = Path(ws["records_categorical"]).read_text(encoding="utf-8").splitlines(keepends=True)
    (cat / "records.jsonl").write_text("".join(lines[::2]), encoding="utf-8")
    (cat / "records_canary.jsonl").write_text("".join(lines[1::2]), encoding="utf-8")
    # One side without an answered record, and neither side.
    empty = root / "empty-cur"
    empty.mkdir()
    _write(empty / "records.jsonl", [_row("noul", i, 0.1 + i / 50) for i in range(30)] + [_row("noul", 0, 0.5, qid="q2", served=None)])
    _write(empty / "records_canary.jsonl", [_row("noul", i, 0.0, served=None) for i in range(5)] + [_row("noul", 1, 0.5, qid="q2", served=None)])
    return {"noul": _get(root / "noul"), "categorical": _get(cat), "empty": _get(empty)}


def _render(d: dict, dq: str = "", hist: bool = True) -> str:
    opts = "driftOpts(d, {tstate: {}})" if hist else "undefined"
    return _node(f"const d = {json.dumps(d)};\n{_all_functions()}\nprocess.stdout.write(JSON.stringify(renderDrift(d.report, {json.dumps(dq)}, {opts})));")


def _js(expr: str, prelude: str = "") -> object:
    return _node(f"{prelude}\n{_all_functions()}\nprocess.stdout.write(JSON.stringify({expr}));")


def _cards(html: str) -> list[str]:
    return re.split(r'<div class="card">\n            <h3[^>]*>Drift Monitor:', html)[1:]


def _svg(card: str, title: str) -> str:
    m = re.search(rf'<svg class="chart"[^>]*>(?:(?!</svg>).)*?<title>{title}.*?</svg>', card, re.S)
    assert m, title
    return m.group(0)


# --- the overlay ---------------------------------------------------------------------------------


@needs_node
@pytest.mark.parametrize("case", ["noul", "categorical"])
def test_each_side_draws_a_bar_per_bin_it_has_records_in(payloads, case) -> None:
    d = payloads[case]
    html = _render(d)
    cards = _cards(html)
    assert len(cards) == len(d["report"]["questions"])
    for q, card in zip(d["report"]["questions"], cards):
        h = next(h for h in d["histograms"]["questions"] if h["question_id"] == q["question_id"])
        svg = _svg(card, "Score distribution of")
        drawn = []
        for cls, side in (("ser-1", "ref"), ("ser-2", "cur")):
            bars = re.findall(rf'<rect class="bar {cls}" x="[^"]+" y="[^"]+" width="[^"]+" height="([^"]+)"', svg)
            counts = [c for c in h[side]["counts"] if c > 0]
            assert len(bars) == len(counts)
            drawn += [(float(b), c / h[side]["n_answered"]) for b, c in zip(bars, counts)]
        # Heights are the shares, on one scale for both sides (pixels are written to 0.1).
        tallest = max(drawn)
        ratio = tallest[0] / tallest[1]
        assert all(abs(hh - s * ratio) <= 0.2 for hh, s in drawn)
        # The chart names its card's bins table, which holds all ten bins of both sides.
        target = re.search(r'aria-details="([^"]+)"', svg).group(1)
        assert f'data-table="drift:bins:{q["question_id"]}" id="{target}"' in card
        table = card[card.index(f'id="{target}"'):]
        table = table[:table.index("</table>")]
        assert table.count("<tr>") == 1 + len(h["ref"]["counts"]) == 11
    if case == "categorical":
        assert "at least 1/K" in html and {q["primitive"] for q in d["report"]["questions"]} == {"choice", "score"}
    else:
        assert "at least 1/K" not in html


@needs_node
def test_the_bins_and_metrics_tables_hold_every_mark(payloads) -> None:
    d = payloads["noul"]
    q = d["report"]["questions"][0]
    tables = _js(f"Object.fromEntries(Object.entries(driftTables({json.dumps(d)}, {{}})).map(([k, t]) => [k, t.rows]))")
    bins = tables["drift:bins:" + q["question_id"]]
    h = d["histograms"]["questions"][0]
    assert [r["ref_count"] for r in bins] == h["ref"]["counts"] and [r["cur_count"] for r in bins] == h["cur"]["counts"]
    assert [r["psi_term"] for r in bins] == h["psi_terms"]
    assert [r["closed"] for r in bins] == [False] * 9 + [True]
    metrics = {r["metric"]: r for r in tables["drift:metrics:" + q["question_id"]]}
    for k in ("p10", "p50", "p90", "mean"):
        assert (metrics["score " + k]["ref"], metrics["score " + k]["cur"]) == (q["quantiles_ref"][k], q["quantiles_cur"][k])
    assert metrics["mean entropy (bits)"]["change"] == q["entropy_delta"]
    assert metrics["latency p95 (ms)"]["ref"] == q["latency_ref"]["p95_ms"]
    # The quantile chart names the metrics table.
    card = _cards(_render(d))[0]
    target = re.search(r'aria-details="([^"]+)"', _svg(card, "Score quantiles of")).group(1)
    assert f'data-table="drift:metrics:{q["question_id"]}" id="{target}"' in card


@needs_node
def test_a_bar_tooltip_is_its_own_bins_numbers(payloads) -> None:
    d = payloads["noul"]
    h = d["histograms"]["questions"][0]
    svg = _svg(_cards(_render(d))[0], "Score distribution of")
    for cls, side, name in (("ser-1", "ref", "reference"), ("ser-2", "cur", "current")):
        tips = [html_lib.unescape(t) for t in re.findall(rf'<rect class="bar {cls}"[^>]* data-tip="([^"]*)"', svg)]
        bins = [i for i, c in enumerate(h[side]["counts"]) if c > 0]
        assert len(tips) == len(bins)
        for tip, i in zip(tips, bins):
            lo, hi = h["edges"][i], h["edges"][i + 1]
            # The edges as the PSI uses them, so a score that prints as the upper edge is not shown as excluded.
            assert tip.startswith(f"{name}, bin [{lo!r}, {hi!r}{']' if i == 9 else ')'}".replace("0.0,", "0,").replace("1.0]", "1]"))
            assert f"\n{h[side]['counts'][i]} of {h[side]['n_answered']} answered" in tip
            assert f"PSI term {h['psi_terms'][i]:.4f}" in tip


# --- empty sides -----------------------------------------------------------------------------------


@needs_node
def test_a_side_without_answers_shows_no_measurement(payloads) -> None:
    d = payloads["empty"]
    by_q = {q["question_id"]: q for q in d["report"]["questions"]}
    assert by_q["q"]["n_cur_answered"] == 0 and by_q["q"]["quantiles_cur"]["p50"] == 0.0  # the report's zeros
    cards = dict(zip([q["question_id"] for q in d["report"]["questions"]], _cards(_render(d))))
    one = cards["q"]
    assert "No answered records" in _svg(one, "Score quantiles of")
    assert '<rect class="bar ser-2"' not in one
    assert re.search(r'<div class="kpi">[0-9.]+ → N/A</div>', one)
    tables = _js(f"Object.fromEntries(Object.entries(driftTables({json.dumps(d)}, {{}})).map(([k, t]) => [k, t.rows]))")
    metrics = {r["metric"]: r for r in tables["drift:metrics:q"]}
    assert metrics["score p50"]["cur"] is None and metrics["score p50"]["change"] is None
    assert metrics["mean entropy (bits)"]["cur"] is None and metrics["mean entropy (bits)"]["change"] is None
    assert {r["cur_share"] for r in tables["drift:bins:q"]} == {None}
    rows = {r["question_id"]: r for r in _js(f"driftQuestionsTable({json.dumps(d['report'])}).rows")}
    assert rows["q"]["p50_cur"] is None and rows["q"]["p50_ref"] is not None
    assert "Neither side has an answered record." in cards["q2"] and '<svg class="chart"' not in cards["q2"]


@needs_node
def test_latency_prints_zero_and_none() -> None:
    assert _js('[fmtMs(0), fmtMs(39.71), fmtMs(null), fmtMs(undefined)]') == ["0 ms", "39.71 ms", "N/A", "N/A"]


@needs_node
def test_a_measured_zero_latency_is_printed(payloads) -> None:
    d = json.loads(json.dumps(payloads["noul"]))
    d["report"]["questions"][0]["latency_ref"]["p95_ms"] = 0
    assert "p95 Latency: 0 ms → " in _render(d)


@needs_node
def test_a_card_shows_the_ks_test_and_no_badge_on_a_single_alert(payloads) -> None:
    """A KS warning beside a model change must not read as critical: the status is the question's worst."""
    d = json.loads(json.dumps(payloads["noul"]))
    q = d["report"]["questions"][0]
    q.update(status="CRITICAL", alerts=["model_served changed", "score distribution shift: KS D=0.080 >= 0.05"], ks_statistic=0.08, ks_p_value=0.00001)
    html = _render(d)
    card = _cards(html)[0]
    assert "KS D = 0.080000 · p = &lt; 0.0001" in card
    for alert in q["alerts"]:
        assert f'<div style="margin:4px 0;">{alert.replace(">", "&gt;")}</div>' in card
    assert card.count(">CRITICAL</span>") == 1
    assert "WARN needs PSI ≥ 0.10 and p &lt; 0.01, CRITICAL PSI ≥ 0.25 and p &lt; 0.01." in html
    assert "Where PSI does not alert, a KS D ≥ 0.05 with p &lt; 0.05 is a WARN." in html
    d["report"]["ks_test"]["alerts"] = False
    assert "The KS test is shown and does not alert." in _render(d)


@needs_node
def test_the_questions_table_and_its_exports_carry_the_ks_test(payloads) -> None:
    report = json.loads(json.dumps(payloads["noul"]["report"]))
    report["questions"][0].update(ks_statistic=0.08, ks_p_value=0.00001)
    code = "(() => { const t = driftQuestionsTable(%s); return {csv: toCsv(t.spec, t.rows).split('\\r\\n')[0], json: JSON.parse(toJsonRows(t.spec, t.rows))[0], names: t.spec.columns.map(c => c.name)}; })()"
    out = _js(code % json.dumps(report))
    assert ",psi,psi_p_value,ks_statistic,ks_p_value,js_divergence," in out["csv"]
    assert (out["json"]["ks_statistic"], out["json"]["ks_p_value"]) == (0.08, 0.00001)
    assert {"PSI p", "KS D", "KS p"} <= set(out["names"]) and "p" not in out["names"]


@needs_node
def test_ks_numbers_by_their_limits_do_not_read_as_the_limits(payloads) -> None:
    d = json.loads(json.dumps(payloads["noul"]))
    d["report"]["questions"][0].update(ks_statistic=0.049988, ks_p_value=0.04998)
    html = _render(d)
    assert "KS D = 0.049988 · p = 0.049980" in html and ">0.049988</td>" in html and ">0.049980</td>" in html


@needs_node
def test_a_report_from_before_the_ks_test_still_draws(payloads) -> None:
    d = json.loads(json.dumps(payloads["noul"]))
    del d["report"]["ks_test"]
    for q in d["report"]["questions"]:
        del q["ks_statistic"], q["ks_p_value"]
    html = _render(d)
    assert "KS D = N/A · p = N/A" in html and "a KS D ≥" not in html and "The KS test" not in html
    row = _js(f"(() => {{ const t = driftQuestionsTable({json.dumps(d['report'])}); return JSON.parse(toJsonRows(t.spec, t.rows))[0]; }})()")
    assert row["ks_statistic"] is None and row["ks_p_value"] is None


# --- the questions table -----------------------------------------------------------------------------


def _three(d: dict) -> dict:
    q = d["report"]["questions"][0]
    qs = [{**q, "question_id": f"q-{s.lower()}", "status": s} for s in ("OK", "CRITICAL", "WARN")]
    return {**d["report"], "questions": qs}


@needs_node
def test_questions_are_listed_most_severe_first_and_sort_by_severity(payloads) -> None:
    report = _three(payloads["noul"])
    out = _js(f"""(() => {{
      const t = driftQuestionsTable({json.dumps(report)});
      return {{given: t.rows.map(r => r.status), asc: sortRows(t.spec, t.rows, "status", "asc").map(r => r.status),
               desc: sortRows(t.spec, t.rows, "status", "desc").map(r => r.status), csv: toCsv(t.spec, t.rows).split("\\r\\n")[0]}};
    }})()""")
    assert out["given"] == ["CRITICAL", "WARN", "OK"]
    assert out["asc"] == ["OK", "WARN", "CRITICAL"] and out["desc"] == ["CRITICAL", "WARN", "OK"]
    assert out["csv"].startswith("status,severity,question_id,")


@needs_node
def test_show_chooses_the_question_and_names_it(payloads) -> None:
    report = _three(payloads["noul"])
    html = _js(f"renderDrift({json.dumps(report)}, '', undefined)")
    for qid in ("q-ok", "q-critical", "q-warn"):
        assert f'data-act="drift-show" data-qid="{qid}" aria-label="Show: {qid}">Show</button>' in html
    # The whole report's table stays above one chosen question's card.
    one = _js(f"renderDrift({json.dumps(report)}, 'q-warn', undefined)")
    assert one.count('data-act="drift-show"') == 3 and len(_cards(one)) == 1
    assert "Distribution not loaded." in one


def _many(d: dict, n: int) -> dict:
    """The payload with its first question and histogram repeated under `n` question ids,
    each histogram's reference counts its own: 100 more in the first bin for each question before it."""
    q, h = d["report"]["questions"][0], d["histograms"]["questions"][0]
    ids = [f"q-{i:02d}" for i in range(n)]
    return {**d, "report": {**d["report"], "questions": [{**q, "question_id": i} for i in ids]},
            "histograms": {**d["histograms"], "questions": [
                {**h, "question_id": i, "ref": {**h["ref"], "counts": [h["ref"]["counts"][0] + 100 * k, *h["ref"]["counts"][1:]]}}
                for k, i in enumerate(ids)]}}


@needs_node
def test_many_questions_are_listed_not_opened(payloads) -> None:
    assert _js("driftCardLimit()") == 6
    six, seven = _many(payloads["noul"], 6), _many(payloads["noul"], 7)
    html = _render(six)
    assert html.count("Drift Monitor:") == 6 and "choose one" not in html
    # One more than the limit: the table of every question, no card and no chart.
    html = _render(seven)
    assert "Drift Monitor:" not in html and "<svg" not in html
    assert html.count('data-act="drift-show"') == 7
    assert "7 questions: choose one (Show, or the picker) to open its details." in html
    # A chosen question opens its own card, under its number in the whole report.
    html = _render(seven, dq="q-03")
    assert html.count("Drift Monitor:") == 1 and "Score distribution of q-03" in html and "question 4: q-03" in html
    assert html.count('data-act="drift-show"') == 7 and "choose one" not in html
    # An id the report lacks is said so, and is not the prompt to choose.
    html = _render(seven, dq="q-99")
    assert "Drift Monitor:" not in html and "No question q-99 in the drift report." in html and "choose one" not in html


@needs_node
@pytest.mark.parametrize("n, dq", [(6, ""), (7, ""), (7, "q-03"), (7, "q-99"), (6, "q-03")])
def test_the_view_builds_the_tables_it_shows_and_no_other(payloads, n: int, dq: str) -> None:
    d = _many(payloads["noul"], n)
    tables = _js(f"Object.fromEntries(Object.entries(driftTables({json.dumps(d)}, {{}}, {json.dumps(dq)})).map(([k, t]) => [k, t.spec.context || null]))")
    html = _render(d, dq=dq)
    assert sorted(tables) == sorted(set(re.findall(r'data-table="([^"]+)"', html)))
    assert all(c is None or c in html for c in tables.values())


@needs_node
def test_the_shell_shows_the_chosen_question_past_the_limit_and_finds_its_tables(payloads) -> None:
    d = _many(payloads["noul"], 7)
    out = _shell_run("""
  const shown = () => ({html: el("drift-container").innerHTML, tables: Object.keys(currentTables())});
  runView("drift");
  pending.shift().resolve(payload);
  await tick(); await tick();
  out.listed = shown();
  STATE = {...STATE, dq: "q-03"};
  runView("drift");
  out.chosen = shown();
  out.counts = currentTables()["drift:bins:q-03"].rows.map(r => r.ref_count);
  STATE = {...STATE, dq: ""};
  runView("drift");
  out.back = shown();
  out.requests = pending.length;
""", d)
    for state in (out["listed"], out["back"]):
        assert state["tables"] == ["drift:questions"]
        assert "Drift Monitor:" not in state["html"] and "7 questions: choose one" in state["html"]
    html = out["chosen"]["html"]
    assert html.count("Drift Monitor:") == 1 and "Score distribution of q-03" in html
    assert sorted(out["chosen"]["tables"]) == sorted(set(re.findall(r'data-table="([^"]+)"', html)))
    # The distribution is the chosen question's own, in the kept tables and on the page.
    first = d["histograms"]["questions"][3]["ref"]["counts"][0]
    assert out["counts"][0] == first and f">{first}</td>" in html
    assert out["requests"] == 0


# --- the shell keeps a response only once it is on screen ---------------------------------------


def _shell_run(steps: str, payload: dict, functions: str | None = None) -> dict:
    js = f"""
let STATE = {{view: "drift"}};
let viewSeq = {{}}, loadedSig = {{}}, viewData = {{}}, generation = 0, TSTATE = {{}}, policySeq = 0;
let GROUPS = [], groupsState = "ok", groupsError = "";
const els = {{}};
const el = id => (els[id] ??= {{id, innerHTML: "", textContent: "", value: "", attrs: {{}},
  setAttribute(k, v) {{ this.attrs[k] = v; }}, removeAttribute(k) {{ delete this.attrs[k]; }}}});
const document = {{getElementById: el, querySelectorAll: () => [], createElement: () => ({{value: "", textContent: "", remove() {{}}}})}};
const pending = [];
const fetchJson = url => new Promise((resolve, reject) => pending.push({{url, resolve, reject}}));
const tick = () => new Promise(r => setTimeout(r, 0));
const payload = {json.dumps(payload)};
const out = {{}};
{functions if functions is not None else _all_functions()}
STATE = {{...defaultState(), view: "drift"}};
(async () => {{
{steps}
process.stdout.write(JSON.stringify(out));
}})();
"""
    return _node(js)


RERENDER_STEPS = """
  runView("drift");
  out.url = pending[0].url;
  pending.shift().resolve(payload);
  await tick(); await tick();
  const qid = payload.report.questions[0].question_id;
  out.first = el("drift-container").innerHTML.includes("<title>Score distribution of");
  // Choosing the question re-renders from what is kept (no request), and so does coming back.
  STATE = {...STATE, dq: qid};
  runView("drift");
  out.requests = pending.length;
  out.chosen = el("drift-container").innerHTML.includes("<title>Score distribution of");
  STATE = {...STATE, view: "lint"};
  STATE = {...STATE, view: "drift"};
  runView("drift");
  out.back = el("drift-container").innerHTML.includes("<title>Score distribution of");
  const t = currentTables()["drift:bins:" + qid];
  out.binRows = t ? t.rows.length : 0;
  out.binCounts = t ? t.rows.map(r => r.ref_count) : null;
"""


@needs_node
def test_a_question_chosen_after_loading_keeps_its_overlay_and_tables(payloads) -> None:
    d = payloads["noul"]
    out = _shell_run(RERENDER_STEPS, d)
    assert out["url"] == "/api/drift/histograms"
    assert (out["first"], out["requests"], out["chosen"], out["back"]) == (True, 0, True, True)
    assert out["binRows"] == 10 and out["binCounts"] == d["histograms"]["questions"][0]["ref"]["counts"]


@needs_node
def test_the_rerender_check_catches_a_misread_kept_response(payloads) -> None:
    # The round 2 finding: a re-render reading another key than the loader's loses the overlay.
    functions = _mutated("hist: d && d.histograms ? d.histograms : null", "hist: d && d.hist ? d.hist : null")
    out = _shell_run(RERENDER_STEPS, payloads["noul"], functions=functions)
    assert out["first"] is False and out["chosen"] is False


FAIL_STEPS = """
  runView("drift");
  pending.shift().reject(Object.assign(new Error("boom"), {status: 400}));
  await tick(); await tick();
  out.failedError = el("drift-container").innerHTML.includes("ERROR</span> boom");
  out.failedKept = "drift" in viewData;
  // A response the renderer throws on (a question without its quantiles): the error card, nothing kept.
  generation += 1;
  loadedSig = {};
  runView("drift");
  pending.shift().resolve({...payload, report: {...payload.report, questions: [{...payload.report.questions[0], quantiles_ref: null}]}});
  await tick(); await tick();
  out.error = el("drift-container").innerHTML.includes("ERROR</span>");
  out.kept = "drift" in viewData;
  out.tables = Object.keys(currentTables()).length;
"""


@needs_node
def test_a_failed_or_unrenderable_response_keeps_nothing(payloads) -> None:
    assert _shell_run(FAIL_STEPS, payloads["noul"]) == {"failedError": True, "failedKept": False, "error": True, "kept": False, "tables": 0}
    # Kept before rendering, it would stay behind the error card.
    functions = _mutated(
        '      document.getElementById("drift-container").innerHTML = renderDrift(d.report, ctx.dq ? ctx.dq() : "", driftOpts(d, ctx.opts ? ctx.opts() : {}));\n      if (ctx.keep) ctx.keep(d);\n',
        '      if (ctx.keep) ctx.keep(d);\n      document.getElementById("drift-container").innerHTML = renderDrift(d.report, ctx.dq ? ctx.dq() : "", driftOpts(d, ctx.opts ? ctx.opts() : {}));\n',
    )
    assert _shell_run(FAIL_STEPS, payloads["noul"], functions=functions)["kept"] is True


REFRESH_STEPS = """
  runView("drift");
  generation += 1;
  loadedSig = {};
  viewData = {};
  pending.shift().resolve(payload);
  await tick(); await tick();
  out.kept = "drift" in viewData;
  out.rendered = el("drift-container").innerHTML.includes("<title>Score distribution of");
"""


@needs_node
def test_a_request_a_refresh_outdated_keeps_and_renders_nothing(payloads) -> None:
    assert _shell_run(REFRESH_STEPS, payloads["noul"]) == {"kept": False, "rendered": False}


@needs_node
def test_the_quantile_marks_sit_on_the_served_quantiles(payloads) -> None:
    d = payloads["noul"]
    q = d["report"]["questions"][0]
    svg = _svg(_cards(_render(d))[0], "Score quantiles of")
    x = lambda v: 76 + v * (460 - 14 - 76)  # the chart's scale: [0, 1] onto [ml, W - mr]
    bars = re.findall(r'<rect class="bar (ser-[12])" x="([^"]+)" y="[^"]+" width="([^"]+)"', svg)
    ticks = re.findall(r'<polyline class="line (ser-[12])" points="([^ ]+),[^ ]+ ([^,]+),', svg)
    dots = re.findall(r'<path class="dot (ser-[12])" d="M([^ ]+) ', svg)
    for cls, side in (("ser-1", "quantiles_ref"), ("ser-2", "quantiles_cur")):
        qs = q[side]
        bx, bw = next((float(b[1]), float(b[2])) for b in bars if b[0] == cls)
        assert abs(bx - (x(qs["p10"]) + 1)) <= 0.06 and abs(bw - (x(qs["p90"]) - x(qs["p10"]) - 2)) <= 0.11
        tx = next(float(t[1]) for t in ticks if t[0] == cls)
        assert abs(tx - x(qs["p50"])) <= 0.06
        mx = next(float(m[1]) for m in dots if m[0] == cls)
        assert abs(mx - x(qs["mean"])) <= 0.06


@needs_node
def test_only_a_chosen_cards_heading_can_take_the_focus(payloads) -> None:
    d = payloads["categorical"]
    qid = d["report"]["questions"][0]["question_id"]
    assert "tabindex" not in _strip_table_regions(_render(d))
    one = _render(d, qid)
    assert one.count('tabindex="-1"') == 1 and '<h3 tabindex="-1">Drift Monitor:' in one


# --- per-model distribution split (#166) -----------------------------------------------------------


@needs_node
def test_demo_canary_splits_current_distribution_by_served_model(payloads) -> None:
    d = payloads["noul"]
    q = d["report"]["questions"][0]
    h = d["histograms"]["questions"][0]
    card = _cards(_render(d))[0]
    # Current has 2 served models (jev-1.13.0 and jev-1.14.0-rc1), reference has 1.
    svg = _svg(card, "Current score distribution by served model of")
    assert "Reference score distribution by served model of" not in card
    assert "jev-1.13.0 (n=80)" in svg and "jev-1.14.0-rc1 (n=40)" in svg
    # Each current model lane draws pooled reference bars (ser-1) beside that model's bars (ser-2).
    ref_nonzero = sum(1 for c in h["ref"]["counts"] if c > 0)
    cur_nonzero = sum(sum(1 for c in m["counts"] if c > 0) for m in h["cur_by_model"])
    assert len(re.findall(r'<rect class="bar ser-1"', svg)) == 2 * ref_nonzero
    assert len(re.findall(r'<rect class="bar ser-2"', svg)) == cur_nonzero
    assert "jev-1.14.0-rc1 (current), bin" in html_lib.unescape(svg)
    assert "reference (pooled), bin" in html_lib.unescape(svg)
    # The chart links to drift:model-bins:<qid>, which holds 2 models x 10 bins with no per-model PSI.
    target = re.search(r'aria-details="([^"]+)"', svg).group(1)
    assert f'data-table="drift:model-bins:{q["question_id"]}" id="{target}"' in card
    assert "tabindex" not in _strip_table_regions(card)
    out = _js(f"""(() => {{
      const t = driftTables({json.dumps(d)}, {{}})["drift:model-bins:" + {json.dumps(q["question_id"])}];
      return {{rows: t.rows, csvHead: toCsv(t.spec, t.rows).split("\\r\\n")[0]}};
    }})()""")
    assert len(out["rows"]) == 20
    assert {r["side"] for r in out["rows"]} == {"current"}
    assert [r["count"] for r in out["rows"] if r["model_served"] == "jev-1.13.0"] == h["cur_by_model"][0]["counts"]
    assert [r["count"] for r in out["rows"] if r["model_served"] == "jev-1.14.0-rc1"] == h["cur_by_model"][1]["counts"]
    assert out["csvHead"] == "question_id,primitive,side,model_served,n_answered,bin,lo,hi,count,share"


@needs_node
@pytest.mark.parametrize("case", ["categorical", "empty"])
def test_single_model_sides_omit_the_per_model_split(payloads, case) -> None:
    d = payloads[case]
    html = _render(d)
    assert "by served model" not in html
    keys = _js(f"Object.keys(driftTables({json.dumps(d)}, {{}}))")
    assert not any(k.startswith("drift:model-bins:") for k in keys)


@needs_node
def test_both_sides_split_and_hostile_model_names_are_escaped(payloads) -> None:
    d = json.loads(json.dumps(payloads["noul"]))
    q = d["report"]["questions"][0]
    h = d["histograms"]["questions"][0]
    h["ref_by_model"] = [
        {"model_served": HOSTILE, "n_answered": 60, "counts": [6] * 10},
        {"model_served": "ref-b", "n_answered": 100, "counts": [10] * 10},
    ]
    h["cur_by_model"][0]["model_served"] = HOSTILE
    card = _cards(_render(d))[0]
    assert "<img" not in card and ESCAPED in card
    cur_svg = _svg(card, "Current score distribution by served model of")
    ref_svg = _svg(card, "Reference score distribution by served model of")
    assert "<img" not in cur_svg and "<img" not in ref_svg
    assert ESCAPED in cur_svg and ESCAPED in ref_svg
    rows = _js(f'driftTables({json.dumps(d)}, {{}})["drift:model-bins:" + {json.dumps(q["question_id"])}].rows')
    assert len(rows) == 40
    assert {r["side"] for r in rows} == {"reference", "current"}


@needs_node
def test_current_split_with_empty_reference_draws_current_models_only(payloads) -> None:
    d = json.loads(json.dumps(payloads["noul"]))
    d["report"]["questions"][0]["n_ref_answered"] = 0
    h = d["histograms"]["questions"][0]
    h["ref"] = {"n_answered": 0, "counts": [0] * 10}
    h["ref_by_model"] = []
    svg = _svg(_cards(_render(d))[0], "Current score distribution by served model of")
    assert '<rect class="bar ser-1"' not in svg
    assert '<rect class="bar ser-2"' in svg
    assert "NaN" not in svg and "Infinity" not in svg


@needs_node
@pytest.mark.parametrize("empty", [("n_ref_answered",), ("n_cur_answered",), ("n_ref_answered", "n_cur_answered")])
def test_a_shift_nobody_measured_is_not_zero(payloads, empty) -> None:
    d = json.loads(json.dumps(payloads["noul"]))
    q = d["report"]["questions"][0]
    q["psi"] = q["js_divergence"] = 0.0  # as the report serves them for an empty side
    measured = _js(f'driftTables({json.dumps(d)}, {{}})["drift:questions"].rows')[0]
    assert (measured["psi"], measured["js_divergence"]) == (0, 0)
    card = _cards(_render(d))[0]
    assert "PSI = 0.0000" in card and "JS Divergence: 0.0000" in card
    for side in empty:
        q[side] = 0
    row = _js(f'driftTables({json.dumps(d)}, {{}})["drift:questions"].rows')[0]
    assert (row["psi"], row["js_divergence"]) == (None, None)
    card = _cards(_render(d))[0]
    assert "PSI = N/A" in card and "JS Divergence: N/A" in card


def _sides(payloads, empty: tuple[str, ...], **served) -> dict:
    """The demo's first question as the report serves it with those sides unanswered: a side without an
    answered record names no model and has no escalation rate."""
    d = json.loads(json.dumps(payloads["noul"]))
    q = d["report"]["questions"][0]
    q.update(escalation_rate_ref=0.1, escalation_rate_cur=0.25)
    for side in empty:
        q.update({f"n_{side}_answered": 0, f"{side}_models": [], f"escalation_rate_{side}": None})
    q["model_drift_detected"] = q["ref_models"] != q["cur_models"]
    q.update(served)
    return d


def _lineage(d: dict) -> tuple[str, str, object]:
    """The badge of the first card's model line, that line, and the table's `model_changed`."""
    card = _cards(_render(d))[0]
    block = card[card.index("Served Model Lineage"):card.index("Median Probability")]
    badge = re.search(r'<span class="badge (badge-[a-z]+)">\s*(.*?)\s*</span>', block, re.S)
    line = re.search(r'<div class="kpi">(.*?)</div>', block).group(1)
    row = _js(f'driftTables({json.dumps(d)}, {{}})["drift:questions"].rows').pop(0)
    return f"{badge.group(1)}: {badge.group(2)}", line, row["model_changed"]


@needs_node
def test_models_are_called_changed_or_stable_only_where_both_sides_name_one(payloads) -> None:
    model = payloads["noul"]["report"]["questions"][0]["ref_models"][0]
    assert _lineage(_sides(payloads, (), cur_models=[model], model_drift_detected=False)) == ("badge-ok: Lineage Stable", f"{model} → {model}", "no")
    changed = _sides(payloads, (), cur_models=["other"], model_drift_detected=True, model_mismatch_count_cur=3)
    assert _lineage(changed) == ("badge-err: Model Drift (3 mismatches)", f"{model} → other", "yes")
    unknown = "badge-none: Not compared: a side has no answered record"
    # The report's flag compares a list with an empty one: true for one empty side, false for two.
    assert _sides(payloads, ("ref",))["report"]["questions"][0]["model_drift_detected"] is True
    assert _sides(payloads, ("ref", "cur"))["report"]["questions"][0]["model_drift_detected"] is False
    cur = _sides(payloads, (), cur_models=[model])["report"]["questions"][0]["cur_models"]
    assert _lineage(_sides(payloads, ("ref",), cur_models=cur)) == (unknown, f"none → {model}", None)
    assert _lineage(_sides(payloads, ("cur",))) == (unknown, f"{model} → none", None)
    assert _lineage(_sides(payloads, ("ref", "cur"))) == (unknown, "none → none", None)


NOTES = {  # (reference answered, current answered, reference rate, current rate): the sentence, English and Korean
    (True, True, 0.1, 0.25): ("Share of answers the policy sends to System 2", "정책에 따라 System 2로 이관하는 응답 비율"),
    (True, True, None, None): ("No policy for this group", "그룹 정책 없음"),
    # A policy is of one model: one side's records may have one and the other's none.
    (True, True, None, 0.25): ("No policy covers the reference records", "기준 기록에 적용되는 정책이 없음"),
    (True, True, 0.1, None): ("No policy covers the current records", "현재 기록에 적용되는 정책이 없음"),
    (False, True, None, 0.25): ("The reference side has no answered record", "기준 쪽에 응답 기록이 없음"),
    (True, False, 0.1, None): ("The current side has no answered record", "현재 쪽에 응답 기록이 없음"),
    (False, True, None, None): ("No policy for this group · The reference side has no answered record", "그룹 정책 없음 · 기준 쪽에 응답 기록이 없음"),
    (True, False, None, None): ("No policy for this group · The current side has no answered record", "그룹 정책 없음 · 현재 쪽에 응답 기록이 없음"),
    (False, False, None, None): ("Neither side has an answered record", "양쪽 모두 응답 기록이 없음"),
}
# With a policy file that was not read, every rate is null and nothing is said of coverage.
UNREAD_NOTES = {
    (True, True): ("Policy file not read", "정책 파일을 읽지 못함"),
    (False, True): ("Policy file not read · The reference side has no answered record", "정책 파일을 읽지 못함 · 기준 쪽에 응답 기록이 없음"),
    (True, False): ("Policy file not read · The current side has no answered record", "정책 파일을 읽지 못함 · 현재 쪽에 응답 기록이 없음"),
    (False, False): ("Policy file not read · Neither side has an answered record", "정책 파일을 읽지 못함 · 양쪽 모두 응답 기록이 없음"),
}


def _note(ref: bool, cur: bool, rate_ref, rate_cur, unread: bool, language: str) -> str:
    q = {"n_ref_answered": 30 * ref, "n_cur_answered": 20 * cur, "escalation_rate_ref": rate_ref, "escalation_rate_cur": rate_cur}
    return _js(f"escalationNote({json.dumps(q)}, {json.dumps([{}] * unread)})", f"uiText.language = {json.dumps(language)};")


@needs_node
def test_a_missing_escalation_rate_is_given_its_own_reason() -> None:
    for (ref, cur, rate_ref, rate_cur), words in NOTES.items():
        assert (_note(ref, cur, rate_ref, rate_cur, False, "en"), _note(ref, cur, rate_ref, rate_cur, False, "ko")) == words
    for (ref, cur), words in UNREAD_NOTES.items():
        assert (_note(ref, cur, None, None, True, "en"), _note(ref, cur, None, None, True, "ko")) == words
    # A rate of 0 is a rate.
    assert _note(True, True, 0, 0.0, False, "en") == NOTES[(True, True, 0.1, 0.25)][0]


@needs_node
@pytest.mark.parametrize("empty, served", [((), {}), (("ref",), {}), (("cur",), {"escalation_rate_ref": None}), (("ref", "cur"), {})])
def test_the_card_puts_that_sentence_under_the_rates_it_shows(payloads, empty, served) -> None:
    d = _sides(payloads, empty, **served)
    q = d["report"]["questions"][0]
    card = _cards(_render(d))[0]
    block = card[card.index("Escalation Rate under the policy file"):]
    key = (q["n_ref_answered"] > 0, q["n_cur_answered"] > 0, q["escalation_rate_ref"], q["escalation_rate_cur"])
    assert re.search(r'<span class="sub">(.*?)</span>', block).group(1) == NOTES[key][0]
    rate = lambda v: "N/A" if v is None else f"{v * 100:.1f}%"
    assert f'<div class="kpi">{rate(q["escalation_rate_ref"])} → {rate(q["escalation_rate_cur"])}</div>' in block


@needs_node
def test_the_korean_card_says_which_side_and_that_nothing_was_compared(payloads) -> None:
    for empty, note in ((("ref",), "기준 쪽에 응답 기록이 없음"), (("cur",), "현재 쪽에 응답 기록이 없음"), (("ref", "cur"), "양쪽 모두 응답 기록이 없음")):
        d = _sides(payloads, empty)
        d["report"]["questions"] = d["report"]["questions"][:1]  # the one card
        card = _korean(d)
        q = d["report"]["questions"][0]
        rate = lambda v: "해당 없음" if v is None else f"{v * 100:.1f}%"
        block = card[card.index("정책에 따른 이관율 (기준 → 현재)"):]
        assert re.search(r'<div class="kpi">(.*?)</div>\s*<span class="sub">(.*?)</span>', block, re.S).groups() == (
            f'{rate(q["escalation_rate_ref"])} → {rate(q["escalation_rate_cur"])}', note)
        assert '<span class="badge badge-none">비교 불가 · 응답 기록이 없는 쪽이 있음</span>' in card and "동일 모델" not in card


@needs_node
def test_the_report_of_unanswered_sides_claims_no_comparison(payloads) -> None:
    """The same through a real report: a current side of failed records, and a question neither side answered."""
    d = payloads["empty"]
    by_id = {q["question_id"]: (q, card) for q, card in zip(d["report"]["questions"], _cards(_render(d)))}
    assert sorted((q["n_ref_answered"], q["n_cur_answered"]) for q, _ in by_id.values()) == [(0, 0), (30, 0)]
    for q, card in by_id.values():
        assert "Not compared: a side has no answered record" in card
        assert "Lineage Stable" not in card and "Model Drift" not in card
        # This workspace has no policy file, which is said of the side that has answers to route.
        note = "No policy for this group · The current side has no answered record" if q["n_ref_answered"] else "Neither side has an answered record"
        assert f'<span class="sub">{note}</span>' in card
    rows = _js(f'driftTables({json.dumps(d)}, {{}})["drift:questions"].rows')
    assert [r["model_changed"] for r in rows] == [None, None]
    csv = _js(f'(t => toCsv(t.spec, t.rows))(driftTables({json.dumps(d)}, {{}})["drift:questions"])')
    assert ",yes," not in csv and ",no," not in csv


# --- Korean --------------------------------------------------------------------------------------

# What the Korean view keeps in English: served ids and status codes, primitives, file formats and
# the statistics' own names. The report's alerts and notes are the server's sentences.
KEPT = {"noul", "choice", "score", "CRITICAL", "WARN", "OK", "PSI", "JSD", "JS", "KS", "ID", "ms", "System", "CSV", "JSON", "SVG", "PNG"}


def _korean(d: dict) -> str:
    return _node(f"const d = {json.dumps(d)};\n{_all_functions()}\nuiText.language = 'ko';\n"
                 "process.stdout.write(JSON.stringify(renderDrift(d.report, '', driftOpts(d, {tstate: {}}))));")


def _english_words(html: str, served: set[str]) -> set[str]:
    texts = re.findall(r'(?:data-tip|aria-label|title|placeholder)="([^"]*)"', html) + re.findall(r">([^<>]+)<", html)
    words = set()
    for text in map(html_lib.unescape, texts):
        for value in sorted(served, key=len, reverse=True):
            text = text.replace(value, " ")
        words |= set(re.findall(r"[A-Za-z]{2,}", text))
    return words - KEPT


@needs_node
@pytest.mark.parametrize("case", ["noul", "categorical", "empty"])
def test_the_korean_view_leaves_no_english_of_the_pages_own(payloads, case) -> None:
    d = payloads[case]
    served = set()
    for q in d["report"]["questions"]:
        served |= {q["question_id"], *q["ref_models"], *q["cur_models"], *q["alerts"], *q["notes"]}
    assert _english_words(_korean(d), {s for s in served if len(s) > 1}) == set()


@needs_node
@pytest.mark.parametrize("served, shown", [("raw", "보정 전 확률"), ("calibrated", "보정 후 확률"), ("other", "other 확률")])
def test_the_korean_view_names_the_served_distribution(payloads, served, shown) -> None:
    d = {**payloads["noul"], "report": {**payloads["noul"]["report"], "distribution": served}}
    assert shown in _korean(d)


@needs_node
def test_an_empty_report_names_both_files() -> None:
    empty = {"report": {"questions": []}, "histograms": None}
    for html in (_render(empty), _korean(empty)):
        assert "records.jsonl" in html and "records_canary.jsonl" in html
        assert "badge-err" not in html


@needs_node
def test_files_that_share_no_question_are_not_called_missing(tmp_path) -> None:
    _write(tmp_path / "records.jsonl", [_row("noul", i, 0.5, qid="q1") for i in range(3)])
    _write(tmp_path / "records_canary.jsonl", [_row("noul", i, 0.5, qid="q2") for i in range(3)])
    d = _get(tmp_path)
    assert d["report"]["questions"] == []
    assert "or the two share no question ID" in _render(d) and "같은 질문 ID가 없습니다" in _korean(d)


LATE_GROUPS_STEPS = """
  let writes = 0;
  const driftEl = el("drift-container");
  let driftHtml = "";
  Object.defineProperty(driftEl, "innerHTML", {
    get() { return driftHtml; },
    set(v) { driftHtml = v; writes += 1; },
  });
  const bodyEl = {innerHTML: ""};
  const countEl = {textContent: ""};
  const pagerEl = {innerHTML: "", contains: () => false, querySelectorAll: () => []};
  const tkBox = {
    dataset: {table: "drift:questions"},
    querySelector: sel => sel === ".tk-body" ? bodyEl : (sel === ".tk-count" ? countEl : pagerEl),
  };
  ["flt-group", "inp-group"].forEach(id => {
    Object.assign(el(id), {querySelectorAll: () => [], querySelector: () => null, appendChild() {}});
  });
  el("filter-bar").classList = {toggle() {}};
  document.createElement = () => ({value: "", textContent: "", remove() {}});
  document.querySelectorAll = sel => sel === ".tk" ? [tkBox] : [];
  const history = {pushState() {}, replaceState() {}};
  const location = {hash: "", pathname: "/", search: ""};
  globalThis.history = history;
  globalThis.location = location;
  globalThis.hideTip = hideTip;
  groupsState = "loading";
  GROUPS = [];
  render();
  pending.shift().resolve(payload);
  await tick(); await tick();
  const afterLoad = writes;
  const filterKey = payload.report.questions[0].question_id.slice(0, 4);
  filterTable("drift:questions", filterKey);
  out.afterFilter = writes - afterLoad;
  out.filteredBody = bodyEl.innerHTML.includes(payload.report.questions[0].question_id);
  fillGroupPicker([{question_id: payload.report.questions[0].question_id, model_served: "m1", primitive: "noul", n: 10}]);
  out.afterFillGroups = writes - afterLoad;
  groupsFailed(new Error("groups unavailable"));
  out.afterGroupsError = writes - afterLoad;
  STATE = {...STATE, view: "lint"};
  render();
  pending.shift().resolve({questions_file: null, rules: [], probe_audit: []});
  await tick(); await tick();
  STATE = {...STATE, view: "drift"};
  render();
  out.afterReturn = writes - afterLoad;
  STATE = {...STATE, dq: payload.report.questions[0].question_id};
  render();
  out.afterPickQuestion = writes - afterLoad;
"""


@needs_node
def test_late_groups_do_not_redraw_drift_while_filtering(payloads) -> None:
    out = _shell_run(LATE_GROUPS_STEPS, payloads["noul"])
    assert out == {
        "afterFilter": 0,
        "filteredBody": True,
        "afterFillGroups": 0,
        "afterGroupsError": 0,
        "afterReturn": 0,
        "afterPickQuestion": 1,
    }
    mutant = _mutated("        if (renderedViews()[view] !== rsig) rerenderView(view);\n", "        rerenderView(view);\n")
    broken = _shell_run(LATE_GROUPS_STEPS, payloads["noul"], functions=mutant)
    assert broken["afterFillGroups"] == 1 and broken["afterGroupsError"] == 2 and broken["afterReturn"] == 3


@needs_node
def test_late_groups_leave_other_kept_views_untouched_until_their_slice_or_language_moves(tmp_path) -> None:
    ws = generate_workspace(tmp_path / "w")
    client = TestClient(create_app(Path(ws["records"]).parent))
    samples = {
        "compare": client.get("/api/compare").json(),
        "lint": client.get("/api/lint").json(),
        "checkpoints": client.get("/api/checkpoints").json(),
        "review": {
            "sheet": {
                "file_name": "blind_sheet.md",
                "sheet_sha256": "0" * 64,
                "question_id": "q1",
                "header": "",
                "options": ["true", "false"],
                "pieces": ["a", "b", "c"],
                "items": [{"state": "item one", "answer": None}, {"state": "item two", "answer": None}],
                "temporary_demo": True,
            }
        },
        "calib": client.get("/api/audit", params={"n_boot": 20}).json(),
    }
    js = f"""
let STATE = {{view: "compare"}};
let viewSeq = {{}}, loadedSig = {{}}, viewData = {{}}, generation = 0, TSTATE = {{}}, policySeq = 0;
let GROUPS = [], groupsState = "loading", groupsError = "", demoAnswers = null;
const writes = {{}};
const els = {{}};
const el = id => {{
  if (!els[id]) {{
    let html = "";
    writes[id] = 0;
    els[id] = {{
      id, textContent: "", value: "", attrs: {{}},
      classList: {{toggle() {{}}}},
      querySelectorAll: () => [],
      querySelector: () => null,
      appendChild() {{}},
      setAttribute(k, v) {{ this.attrs[k] = v; }},
      removeAttribute(k) {{ delete this.attrs[k]; }},
    }};
    Object.defineProperty(els[id], "innerHTML", {{
      get() {{ return html; }},
      set(v) {{ html = v; writes[id] += 1; }},
    }});
  }}
  return els[id];
}};
const document = {{getElementById: el, querySelectorAll: () => [], createElement: () => ({{value: "", textContent: "", remove() {{}}}})}};
const history = {{pushState() {{}}, replaceState() {{}}}};
const location = {{hash: "", pathname: "/", search: ""}};
const pending = [];
const fetchJson = url => new Promise((resolve, reject) => pending.push({{url, resolve, reject}}));
const tick = () => new Promise(r => setTimeout(r, 0));
const samples = {json.dumps(samples)};
const out = {{}};
{_all_functions()}
(async () => {{
  for (const view of ["compare", "lint", "checkpoints", "review"]) {{
    groupsState = "loading";
    GROUPS = [];
    STATE = {{...defaultState(), view}};
    render();
    pending.shift().resolve(samples[view]);
    await tick(); await tick();
    const box = view + "-container";
    const base = writes[box];
    fillGroupPicker([{{question_id: "q1", model_served: "m1", primitive: "noul", n: 10}}]);
    const afterOk = writes[box] - base;
    groupsFailed(new Error("groups failed"));
    const afterErr = writes[box] - base;
    out[view] = [afterOk, afterErr];
  }}
  const cqBase = writes["compare-container"];
  STATE = {{...STATE, view: "compare", cq: samples.compare.shadow.questions[0].question_id}};
  render();
  out.compareSlice = writes["compare-container"] - cqBase;

  const ckBase = writes["checkpoints-container"];
  STATE = {{...STATE, view: "checkpoints", ck: samples.checkpoints.checkpoints[0].checkpoint}};
  render();
  out.checkpointsSlice = writes["checkpoints-container"] - ckBase;

  const revBase = writes["review-container"];
  STATE = {{...STATE, view: "review", item: 2}};
  render();
  uiText.language = "ko";
  render();
  uiText.language = "en";
  out.reviewMoves = writes["review-container"] - revBase;

  const g = samples.calib.groups[0];
  fillGroupPicker([{{question_id: g.question_id, model_served: g.model_served, primitive: g.primitive, n: g.n}}]);
  STATE = {{...defaultState(), view: "calib"}};
  render();
  pending.shift().resolve(samples.calib);
  await tick(); await tick();
  const calBase = writes["calib-container"];
  render();
  const calSame = writes["calib-container"] - calBase;
  STATE = {{...STATE, cbins: "width"}};
  render();
  out.calibMoves = [calSame, writes["calib-container"] - calBase];

  process.stdout.write(JSON.stringify(out));
}})();
"""
    assert _node(js) == {
        "compare": [0, 0],
        "lint": [0, 0],
        "checkpoints": [0, 0],
        "review": [0, 0],
        "compareSlice": 1,
        "checkpointsSlice": 1,
        "reviewMoves": 2,
        "calibMoves": [0, 1],
    }
