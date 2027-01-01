"""The shape the page's tests depend on, and every tab rendering hostile workspace strings as text.

The escape scan in tests/test_web_errors.py reads the template literals; it cannot see a string
that reaches `innerHTML` through a helper or as a mapping key. Here each loader runs in node over
real API responses whose strings, and an extra key in every object, are all hostile."""

from __future__ import annotations

import contextlib
import copy
import html as html_lib
import io
import json
import re
import shutil

import pytest
from fastapi.testclient import TestClient

from s1ops import registry
from s1ops.cli import main as cli_main
from s1ops.contracts.schemas import save_policies
from s1ops.demo import generate_workspace
from s1ops.eval.compare import compare_records
from s1ops.improve.trainrun import load_trainrun
from s1ops.web.app import STATIC_DIR, create_app
from s1ops.web.projects import create_projects_app
from tests.test_checkpoints import build_workspace, policy_entry
from tests.test_promotion import promotion_doc
from tests.test_web_render import DECLARATION, _all_functions, _declarations, _node, _script

HTML = (STATIC_DIR / "index.html").read_text()
HOSTILE = "\"'><img src=x onerror=alert(1)>"
ESCAPED = "&lt;img src=x onerror=alert(1)&gt;"

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the page's functions")


# --- structure ---------------------------------------------------------------------------------


def test_the_page_has_one_script_element() -> None:
    # Every extraction slices from the first `<script>` to the first `</script>`.
    assert HTML.count("<script") == 1
    assert HTML.count("</script>") == 1


def test_every_top_level_function_is_extracted_once() -> None:
    # Found by a looser pattern than the extractor's, so a declaration shape it does not know (an
    # extra space, a generator) shows here instead of being left out.
    starts = re.findall(r"^    (?:async\s+)?function\b\s*\*?\s*(\w+)", _script(), re.M)
    names = [name for name, _ in _declarations()]
    assert names == starts
    assert len(names) == len(set(names))


def _parse_failures(declarations: dict[str, str], top_level: str) -> list[str]:
    """Names of the declarations that do not parse as one function expression, and "(top level)"
    when the remaining code does not parse as a script."""
    js = f"""
const vm = require("vm");
const parses = src => {{ try {{ new vm.Script(src); return true; }} catch (_) {{ return false; }} }};
const declarations = {json.dumps(declarations)};
const broken = Object.keys(declarations).filter(name => !parses("(" + declarations[name] + "\\n)"));
if (!parses({json.dumps(top_level)})) broken.push("(top level)");
process.stdout.write(JSON.stringify(broken));
"""
    return _node(js)


def _whole_problems(script: str) -> list[str]:
    """Why the page's declarations would not extract exactly: an extraction that is not one function
    expression, or the code left once every declaration is cut out not parsing.

    A body line that is exactly four spaces and a closing brace ends an extraction early, leaving
    the cut-off tail at the top level even when the head happens to parse. A closing line that is
    not exactly that (`    };`) runs the extraction on into the next top-level block, which would
    then run in every test; wrapped in parentheses, the over-long source no longer parses."""
    declarations = _declarations(script)
    rest = script
    for _, src in declarations:
        rest = rest.replace(src, "", 1)
    return _parse_failures(dict(declarations), rest)


@needs_node
def test_every_extracted_function_is_whole() -> None:
    assert _whole_problems(_script()) == []


@needs_node
def test_a_closing_line_inside_a_body_is_caught() -> None:
    script = _script()
    old = "        return;\n      }\n      const data = await fetchJson(apiUrl(\"/api/audit\""
    assert script.count(old) == 1
    assert _whole_problems(script.replace(old, "        return;\n      }\n    }\n      const data = await fetchJson(apiUrl(\"/api/audit\"")) == ["(top level)"]


@needs_node
def test_an_extraction_running_into_top_level_code_is_caught() -> None:
    script = _script()
    old = "\"'\": \"&#39;\"}[c]));\n    }\n"
    assert script.count(old) == 1
    overrun = "\"'\": \"&#39;\"}[c]));\n    };\n    if (true) {\n      run(loadAudit, \"calib-container\");\n    }\n"
    mutated = script.replace(old, overrun)
    assert "run(loadAudit" in dict(_declarations(mutated))["escAttr"]  # the overrun this guards against
    assert _whole_problems(mutated) == ["escAttr"]


def test_the_declaration_pattern_needs_the_closing_line_alone() -> None:
    assert DECLARATION.search("    function f() {\n      return 1;\n    }\n")
    assert not DECLARATION.search("    function f() {\n      return 1;\n    });\n")


@pytest.mark.parametrize("head", ["function f(", "async function f(", "function* f(", "function *f(", "async function* f("])
def test_the_declaration_pattern_extracts_every_declaration_shape(head) -> None:
    script = f"    {head}) {{\n      return 1;\n    }}\n"
    assert _declarations(script) == [("f", script.rstrip("\n"))]
    assert not DECLARATION.search("    functionf() {\n      return 1;\n    }\n")


# --- hostile strings ---------------------------------------------------------------------------


def _hostile(value: object) -> object:
    """Every string replaced, and every non-empty object given one more key, hostile, holding a copy
    of its first value: a renderer that reads fields by name ignores the key, while one that
    iterates an object (criterion names, for one) renders it."""
    if isinstance(value, str):
        return HOSTILE
    if isinstance(value, list):
        return [_hostile(v) for v in value]
    if isinstance(value, dict):
        out = {k: _hostile(v) for k, v in value.items()}
        if value:
            out[HOSTILE] = _hostile(next(iter(value.values())))
        return out
    return value


# Inputs the policy loader reads, at the page's defaults.
_INPUTS = {
    "inp-tau-low": "0.25", "inp-tau-high": "0.75", "inp-cost-s1": "0.00004", "inp-cost-s2": "0.004",
    "inp-err-budget": "0.10", "inp-dist": "", "inp-group": "",
}


def _render(loader: str, routes: dict[str, dict], functions: str | None = None) -> list[str]:
    """Run `loader` with `fetchJson` answering from `routes` (by path, query ignored) and return the
    HTML of every element it wrote."""
    js = f"""
let policySeq = 0;
let GROUPS = [];
let viewData = {{}}, TSTATE = {{}};
const els = {{}};
const inputs = {json.dumps(_INPUTS)};
const el = id => (els[id] ??= {{value: inputs[id] ?? "", textContent: "", innerHTML: "", style: {{}}}});
const document = {{getElementById: el, querySelectorAll: () => []}};
const routes = {json.dumps(routes)};
const fetchJson = async url => {{
  const path = url.split("?")[0];
  if (!(path in routes)) throw new Error("no route for " + path);
  return routes[path];
}};
{functions if functions is not None else _all_functions()}
{loader}().then(() => process.stdout.write(JSON.stringify(Object.values(els).map(e => e.innerHTML).filter(Boolean))));
"""
    return _node(js)


@pytest.fixture(scope="module")
def payloads(tmp_path_factory) -> dict[str, dict[str, dict]]:
    """Each loader's routes, read from the demo workspace through the real API."""
    root = tmp_path_factory.mktemp("ws")
    ws = generate_workspace(root / "w")
    client = TestClient(create_app(workspace_dir=root / "w"))
    cat = TestClient(create_app(workspace_dir=root / "w", records_path=ws["records_categorical"], fits_path=ws["fits_categorical"]))
    # The demo's choice and score policies, so the simulator's current-policy table is drawn for them.
    cat_policy = TestClient(create_app(workspace_dir=root / "w", records_path=ws["records_categorical"], fits_path=ws["fits_categorical"],
                                       policy_path=ws["policy_categorical"]))

    def get(c: TestClient, url: str, **params) -> dict:
        r = c.get(url, params=params)
        assert r.status_code == 200, r.text
        return r.json()

    lint, drift = get(client, "/api/lint"), get(client, "/api/drift/histograms")
    # Strings the demo leaves empty or null, filled so that their rendering is exercised too.
    lint_filled, drift_filled = copy.deepcopy(lint), copy.deepcopy(drift)
    for p in lint_filled["probe_audit"]:
        p["inverse_source"] = p["inverse_source"] or "generated"
    for q in drift_filled["report"]["questions"]:
        q["notes"] = q["notes"] or ["a note"]
        q["alerts"] = q["alerts"] or ["an alert"]
    # A file-level finding: no question, no evidence.
    lint_file_level = copy.deepcopy(lint)
    lint_file_level["findings"].append({
        "rule": "JL000", "severity": "error", "question": None, "question_id": None,
        "message": "m", "fix": "f", "evidence": None,
    })
    # Two checkpoints with manifests, run records, step metrics and trained items; the second's
    # manifest is exported again and its policy names the first's run, so every note is rendered.
    (root / "checkpoints").mkdir()
    ck = build_workspace(root / "checkpoints")
    save_policies([policy_entry("tickets-r2", load_trainrun(ck / "trainrun.json").trainrun_id)], ck / "policy.json")
    r2_manifest = ck / "training_manifest-r2.json"
    r2_manifest.write_text(r2_manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    (ck / "trainrun-r2.json").rename(root / "trainrun-r2.json")
    # An `s1 promote` report for the second, not replaceable and run with the first's record, so
    # both of its notes and its table are rendered.
    (ck / "promotion-r2").mkdir()
    (ck / "promotion-r2" / "promotion.json").write_text(json.dumps(promotion_doc(
        "tickets-r2", replaceable=False, trainrun_id=load_trainrun(ck / "trainrun.json").trainrun_id)), encoding="utf-8")
    checkpoints = get(TestClient(create_app(workspace_dir=ck, training_run_paths=[root / "trainrun-r2.json"])), "/api/checkpoints")
    # The review sheet README's walkthrough writes, read by a loopback client (the route refuses the
    # test client's own address and Host).
    sheet, key = root / "blind_sheet.md", root / "blind_key.json"
    with contextlib.redirect_stdout(io.StringIO()):
        assert cli_main(["labelaudit", "sheet", ws["records"], "--states", ws["states_local"], "--questions", ws["questions"],
                         "-o", str(sheet), "-k", str(key), "--top", "3", "--controls", "3"]) == 0
    loopback = TestClient(create_app(workspace_dir=root / "w", sheet_path=sheet), client=("127.0.0.1", 50000), base_url="http://127.0.0.1:8765")
    review = get(loopback, "/api/sheet")
    # Item 1 answered in the file, and no question named (a 0.6.0 sheet): both lines are rendered.
    review_answered = copy.deepcopy(review)
    review_answered["sheet"]["items"][0]["answer"] = review_answered["sheet"]["options"][0]
    review_answered["sheet"]["question_id"] = None
    # A registry of two projects and an empty one, each read by a loopback client (the registry's
    # workbench refuses every other).
    db, empty_db = root / "projects.db", root / "empty.db"
    registry.init_registry(db)
    registry.init_registry(empty_db)
    registry.add_project(db, "alpha", str(root / "w"), "Alpha tickets")
    registry.add_project(db, "beta", str(ck))
    local = {"client": ("127.0.0.1", 50000), "base_url": "http://127.0.0.1:8765"}
    projects = get(TestClient(create_projects_app(db), **local), "/api/registry/projects")
    projects_empty = get(TestClient(create_projects_app(empty_db), **local), "/api/registry/projects")
    assert [p["slug"] for p in projects["projects"]] == ["alpha", "beta"] and projects_empty["projects"] == []
    audit_filled = get(client, "/api/audit")
    for g in audit_filled["groups"]:
        g["warnings"] = g["warnings"] or ["a warning"]
    # A policy file that cannot be read: the three views that read it are computed without it.
    shutil.copytree(root / "w", root / "unread")
    (root / "unread" / "policy.json").write_text("{not json", encoding="utf-8")
    unread = TestClient(create_app(workspace_dir=root / "unread"))
    # A fit file that cannot be read, for the three views that read it.
    shutil.copytree(root / "w", root / "unread-fits")
    (root / "unread-fits" / "fits.json").write_text("{not json", encoding="utf-8")
    no_fits = TestClient(create_app(workspace_dir=root / "unread-fits"))
    # Two trained checkpoints, one's manifest, the other's run record (its parent) and a promotion
    # report not read: each note and line that only such a file brings is drawn.
    training = root / "unread-training"
    shutil.copytree(ck, training)
    shutil.copy(root / "trainrun-r2.json", training)
    for name in ("training_manifest-r2.json", "trainrun.json", "promotion-x.json"):
        (training / name).write_text("{not json", encoding="utf-8")
    no_training = get(TestClient(create_app(workspace_dir=training)), "/api/checkpoints")
    r1, r2 = (next(c for c in no_training["checkpoints"] if c["checkpoint"] == name) for name in ("tickets-r1", "tickets-r2"))
    assert (r2["run"]["manifest_loaded"], r2["run"]["parent_loaded"], r1["n_trained"]) == (None, None, None) and r1["n_trained_hits"] > 0
    # A features file, a probe records file, shadow records and judge grades that cannot be read.
    shutil.copytree(root / "w", root / "unread-inputs")
    for name in ("features.jsonl", "probe_records.jsonl", "records_kev.jsonl", "judge_grades.jsonl"):
        (root / "unread-inputs" / name).write_text("{not json", encoding="utf-8")
    no_inputs = TestClient(create_app(workspace_dir=root / "unread-inputs"))
    return {
        "slices-unread-features": {"/api/slices": get(no_inputs, "/api/slices"), "/api/labelaudit": get(no_inputs, "/api/labelaudit")},
        "lint-unread": {"/api/lint": get(no_inputs, "/api/lint")},
        "compare-unread": {"/api/compare": get(no_inputs, "/api/compare")},
        "overview-unread": {"/api/overview": get(no_fits, "/api/overview")},
        "audit-unread": {"/api/audit": get(no_fits, "/api/audit")},
        "slices-unread": {"/api/slices": get(no_fits, "/api/slices"), "/api/labelaudit": get(no_fits, "/api/labelaudit")},
        "policy-unread": {"/api/simulate-policy": get(unread, "/api/simulate-policy")},
        "drift-unread": {"/api/drift/histograms": get(unread, "/api/drift/histograms")},
        "checkpoints-unread": {"/api/checkpoints": get(unread, "/api/checkpoints")},
        "checkpoints-unread-inputs": {"/api/checkpoints": no_training},
        "overview": {"/api/overview": get(client, "/api/overview")},
        "audit-noul": {"/api/audit": get(client, "/api/audit")},
        "audit-categorical": {"/api/audit": get(cat, "/api/audit")},
        "audit-filled": {"/api/audit": audit_filled},
        "policy-noul": {"/api/simulate-policy": get(client, "/api/simulate-policy")},
        "policy-choice": {"/api/simulate-policy": get(cat, "/api/simulate-policy", primitive="choice")},
        "policy-score": {"/api/simulate-policy": get(cat, "/api/simulate-policy", primitive="score")},
        "policy-choice-current": {"/api/simulate-policy": get(cat_policy, "/api/simulate-policy", primitive="choice")},
        "lint": {"/api/lint": lint},
        "lint-filled": {"/api/lint": lint_filled},
        "lint-file-level": {"/api/lint": lint_file_level},
        "slices": {"/api/slices": get(client, "/api/slices"), "/api/labelaudit": get(client, "/api/labelaudit")},
        "slices-categorical": {"/api/slices": get(cat, "/api/slices"), "/api/labelaudit": get(cat, "/api/labelaudit")},
        "compare": {"/api/compare": get(client, "/api/compare")},
        "compare-categorical": {"/api/compare": {"shadow": _categorical_compare(), "judge": None}},
        "drift": {"/api/drift/histograms": drift},
        "drift-filled": {"/api/drift/histograms": drift_filled},
        "checkpoints": {"/api/checkpoints": checkpoints},
        "checkpoints-demo": {"/api/checkpoints": get(client, "/api/checkpoints")},
        "review": {"/api/sheet": review},
        "review-answered": {"/api/sheet": review_answered},
        "projects": {"/api/registry/projects": projects},
        "projects-empty": {"/api/registry/projects": projects_empty},
    }


def _categorical_compare() -> dict:
    """A comparison report whose flipped pairs hold option names (choice) and levels (score), which
    the demo's noul question never does."""
    def row(kind: str, qid: str, probs: dict[str, float], model: str, **extra: object) -> dict:
        return {"schema": "s1-record/1", "primitive": kind, "question_id": qid, "dataset": "d", "item_id": "i0",
                "model_served": model, "probabilities": probs, **extra}

    primary = [row("choice", "q-choice", {"refund": 0.7, "other": 0.3}, "old", choice="refund", label="refund"),
               row("score", "q-score", {"0": 0.1, "1": 0.9}, "old")]
    shadow = [row("choice", "q-choice", {"refund": 0.2, "other": 0.8}, "new", choice="other", label="refund"),
              row("score", "q-score", {"0": 0.8, "1": 0.2}, "new")]
    return compare_records(primary, shadow)


LOADERS = {
    "slices-unread-features": "loadSlicesAndLabels",
    "lint-unread": "loadLint",
    "compare-unread": "loadCompare",
    "overview-unread": "loadOverview",
    "audit-unread": "loadAudit",
    "slices-unread": "loadSlicesAndLabels",
    "policy-unread": "loadPolicy",
    "drift-unread": "loadDrift",
    "checkpoints-unread": "loadCheckpoints",
    "checkpoints-unread-inputs": "loadCheckpoints",
    "overview": "loadOverview",
    "audit-noul": "loadAudit",
    "audit-categorical": "loadAudit",
    "audit-filled": "loadAudit",
    "policy-noul": "loadPolicy",
    "policy-choice": "loadPolicy",
    "policy-score": "loadPolicy",
    "policy-choice-current": "loadPolicy",
    "lint": "loadLint",
    "lint-filled": "loadLint",
    "lint-file-level": "loadLint",
    "slices": "loadSlicesAndLabels",
    "slices-categorical": "loadSlicesAndLabels",
    "compare": "loadCompare",
    "compare-categorical": "loadCompare",
    "drift": "loadDrift",
    "drift-filled": "loadDrift",
    "checkpoints": "loadCheckpoints",
    "checkpoints-demo": "loadCheckpoints",
    "review": "loadReview",
    "review-answered": "loadReview",
    "projects": "loadProjects",
    "projects-empty": "loadProjects",
}


def _hostile_routes(routes: dict[str, dict]) -> dict[str, dict]:
    """The payloads made hostile. An unread file keeps its role, the server's own word, by which a view
    finds the card to draw."""
    out = {path: _hostile(body) for path, body in routes.items()}
    for path, body in routes.items():
        for got, plain in zip(out[path].get("unread_files", []), body.get("unread_files", [])):
            got["role"] = plain["role"]
    return out


@needs_node
@pytest.mark.parametrize("case", sorted(LOADERS))
@pytest.mark.parametrize("language", ["en", "ko"])
def test_every_tab_renders_hostile_strings_as_text(payloads, case, language) -> None:
    functions = _all_functions() + f'\nuiText.language = "{language}";'
    html = "".join(_render(LOADERS[case], _hostile_routes(payloads[case]), functions=functions))
    assert "<img" not in html
    # The hostile strings did reach the page, escaped: the case exercised its rendering.
    assert ESCAPED in html


@needs_node
@pytest.mark.parametrize("case", sorted(LOADERS))
def test_every_tab_renders_the_unchanged_payload(payloads, case) -> None:
    # The same loaders over the payloads as served, so a hostile-only failure is the escaping's.
    assert _render(LOADERS[case], payloads[case])


# What the Korean page keeps in English: status and severity codes, primitives' and statistics' own
# names, file formats. Commands and options are in <code>, file names hold a dot or an underscore.
KOREAN_KEEPS = set(
    "sha rows items source_sha inherited_items "  # a run record's fields, as its file names them
    "noul choice score CRITICAL WARN OK error warning info PSI JSD JS KS ID ms System CSV JSON SVG PNG CLI POSIX Docker Python SHA USD "
    "p_yes p_inverse p_holm policy_sha top_k item_id ece_floor ECE Brier LogLoss NLL MAE McNemar Holm TVD Benjamini Hochberg Clopper Pearson CP TP FP FN TN FDR JL ro safe true false dataset".split()
)


# Mappings whose keys are the reader's own names (criteria, trainer settings, metrics, weight files).
_NAMED_BY_THE_READER = {"by_criterion", "trainer", "weights_sha256", "steps"}


def _served(value: object, named: bool = False) -> set[str]:
    """Every string value of a response, and the keys that are the reader's own names. No other key
    is exempt: the page has its own words for them."""
    if isinstance(value, str):
        return {value}
    if isinstance(value, dict):
        own = set(value) - {"step"} if named else set()
        return own | {s for k, v in value.items() for s in _served(v, k in _NAMED_BY_THE_READER or (k == "summary" and "trainer" in value))}
    return {s for v in value for s in _served(v, named)} if isinstance(value, list) else set()


def _own_english(html: str, served: set[str]) -> list[str]:
    """Texts and labels of `html` that hold an English word which is neither served nor kept."""
    html = re.sub(r"<code[^>]*>.*?</code>", " ", html, flags=re.S)
    texts = re.findall(r'(?:data-tip|aria-label|title|placeholder)="([^"]*)"', html) + re.findall(r">([^<>]+)<", html)
    longest = sorted((s for s in served if len(s) > 1), key=len, reverse=True)
    sentences = [s for s in longest if re.search(r"[\s=/]", s)]
    words = [s for s in longest if not re.search(r"[\s=/]", s)]
    found = []
    for text in map(html_lib.unescape, texts):
        # Served sentences whole, then commands and names in the page's prose, then served words.
        rest = text
        for value in sentences:
            rest = rest.replace(value, " ")
        rest = re.sub(r"s1ops|s1(?: [a-z]+)+", " ", rest)
        rest = re.sub(r"[\w-]+(?:\.[\w-]+)*\.(?:jsonl|json|md|pt)\b|\S*…", " ", rest, flags=re.A)
        for value in words:
            rest = re.sub(rf"(?<![A-Za-z]){re.escape(value)}(?![A-Za-z])", " ", rest)
        if set(re.findall(r"[A-Za-z][A-Za-z_]+", rest)) - KOREAN_KEEPS:
            found.append(text)
    return found


# Each view's own English words, given to the check as if served, would hide a missing translation.
_VOCABULARY = {"raw", "calibrated", "before", "after", "reference", "current", "yes", "no", "mean", "accuracy", "n"}


def _as_served(payloads, case: str) -> set[str]:
    """What the Korean check takes as the server's. In the lint view that includes the rule catalog's Korean
    sentences, whole: they keep what a reader types as written (a question type, an option name, code), and
    `tests/test_web_lint.py` holds each of them to a sentence written out there, word for word."""
    served = _served(payloads[case]) - _VOCABULARY
    if case.startswith("lint"):
        served |= set(_node(f"{_all_functions()}\nprocess.stdout.write(JSON.stringify(Object.values(lintRuleLabels())));"))
    return served


@needs_node
@pytest.mark.parametrize("case", sorted(LOADERS))
def test_the_korean_page_leaves_no_english_of_its_own(payloads, case) -> None:
    functions = _all_functions() + '\nuiText.language = "ko";'
    html = "".join(_render(LOADERS[case], payloads[case], functions=functions))
    assert _own_english(html, _as_served(payloads, case)) == []


def _mutated(old: str, new: str) -> str:
    script = _script()
    assert script.count(old) == 1, old
    return _all_functions(script=script.replace(old, new))


@needs_node
@pytest.mark.parametrize(
    "case, old, new",
    [
        pytest.param("drift", '드리프트 모니터 ")}<span class="badge badge-info badge-id">${esc(q.question_id)}',
                     '드리프트 모니터 ")}<span class="badge badge-info badge-id">${q.question_id}', id="string-value"),
        pytest.param("policy-noul", """확률 유형 {0}", esc(distributionName(d.distribution)))""",
                     """확률 유형 {0}", distributionName(d.distribution))""", id="policy-value"),
        # Empty or null in the demo: caught only by the filled cases.
        pytest.param("drift-filled", "margin:4px 0;\">${esc(n)}</div>", "margin:4px 0;\">${n}</div>", id="drift-note"),
        # The calibration view's kits: a table cell (metric names are mapping keys), the chart's
        # title, and the warnings (empty in the demo).
        pytest.param("audit-noul", "${esc(cellText(c, r))}</td>", "${cellText(c, r)}</td>", id="table-cell"),
        pytest.param("audit-noul", "<title>${esc(spec.title)}</title>", "<title>${spec.title}</title>", id="chart-title"),
        pytest.param("audit-filled", "WARN</span> ${esc(w)}${", "WARN</span> ${w}${", id="audit-warning"),
        # The simulator's sections: the recommended band (a served string), a band in a tooltip, a
        # chart's title and a band cell of the table kit.
        pytest.param("policy-noul", '<div class="kpi">${esc(rec.band)}</div>', '<div class="kpi">${rec.band}</div>', id="policy-recommended"),
        pytest.param("policy-noul", 'r="10" data-tip="${esc(s.tip)}" />', 'r="10" data-tip="${s.tip}" />', id="policy-band-tip"),
        pytest.param("policy-choice", "<title>${esc(spec.title)}</title>", "<title>${spec.title}</title>", id="policy-chart-title"),
        pytest.param("policy-noul", "${esc(cellText(c, r))}</td>", "${cellText(c, r)}</td>", id="policy-table-cell"),
        # The drift view's kits: a questions-table cell, a row button's name (it holds a question
        # id), and the overlay's title.
        pytest.param("drift", "${esc(cellText(c, r))}</td>", "${cellText(c, r)}</td>", id="drift-table-cell"),
        pytest.param("drift", 'aria-label="${esc(c.text + ": " + r[c.labelKey])}"', 'aria-label="${c.text + ": " + r[c.labelKey]}"', id="drift-show-name"),
        pytest.param("drift", "<title>${esc(spec.title)}</title>", "<title>${spec.title}</title>", id="drift-chart-title"),
        # The slices view: a lane's name, a mark's tooltip (both hold a slice or feature name), the
        # chart's title, a table cell (the ranking's ids), and the two served distributions.
        pytest.param("slices", 'text-anchor="end">${esc(text)}</text>', 'text-anchor="end">${text}</text>', id="slices-lane-name"),
        pytest.param("slices", 'r="10" data-tip="${esc(p.tip)}" />', 'r="10" data-tip="${p.tip}" />', id="slices-mark-tip"),
        pytest.param("slices", "<title>${esc(spec.title)}</title>", "<title>${spec.title}</title>", id="slices-chart-title"),
        pytest.param("slices-categorical", "${esc(cellText(c, r))}</td>", "${cellText(c, r)}</td>", id="slices-table-cell"),
        pytest.param("slices", 'esc(distributionName(l.distribution))', 'distributionName(l.distribution)', id="slices-ranking-distribution"),
        pytest.param("slices-categorical", "esc(distributionName(o.dist))", "distributionName(o.dist)", id="slices-distribution"),
        # The compare view: a lane's name and a mark's tooltip (both hold a question id), a flipped
        # pair's cell (an option name), and a model's name in a card.
        pytest.param("compare", 'text-anchor="end">${esc(text)}</text>', 'text-anchor="end">${text}</text>', id="compare-lane-name"),
        pytest.param("compare", 'r="10" data-tip="${esc(p.tip)}" />', 'r="10" data-tip="${p.tip}" />', id="compare-mark-tip"),
        pytest.param("compare-categorical", "${esc(cellText(c, r))}</td>", "${cellText(c, r)}</td>", id="compare-table-cell"),
        pytest.param("compare", 'esc(q.primary_model), esc(q.shadow_model)', 'q.primary_model, esc(q.shadow_model)', id="compare-model"),
        # The lint view: a probe item's tooltip, a table cell, the questions file's path and a probe
        # group's name in its block heading.
        pytest.param("lint", 'r="10" data-tip="${esc(s.tip)}" />', 'r="10" data-tip="${s.tip}" />', id="lint-point-tip"),
        pytest.param("lint-file-level", "${esc(cellText(c, r))}</td>", "${cellText(c, r)}</td>", id="lint-table-cell"),
        pytest.param("lint", '<span class="mono">${esc(d.questions_file)}</span>', '<span class="mono">${d.questions_file}</span>', id="lint-file-path"),
        pytest.param("lint", 'Number(index) + 1, esc(p.probe_question)', 'Number(index) + 1, p.probe_question', id="lint-probe-name"),
        # The checkpoint view: a name in a card's heading, a note's item, a picker's option, a step
        # metric's name (a mapping key) as an axis name, and a table cell.
        pytest.param("checkpoints", '<span class="badge badge-info badge-id">${esc(c.checkpoint)}</span>',
                     '<span class="badge badge-info badge-id">${c.checkpoint}</span>', id="checkpoint-name"),
        pytest.param("checkpoints", '<span class="mono">${esc(itemText(hit.first_trained_hit))}</span>',
                     '<span class="mono">${itemText(hit.first_trained_hit)}</span>', id="checkpoint-trained-item"),
        pytest.param("checkpoints", "${selected}>${esc(name)}</option>", "${selected}>${name}</option>", id="checkpoint-picker"),
        pytest.param("checkpoints", 'text-anchor="middle">${esc(ax.yName)}</text>', 'text-anchor="middle">${ax.yName}</text>', id="checkpoint-metric-name"),
        pytest.param("checkpoints", 'esc(p.question_id), esc(p.trainrun_id)', 'esc(p.question_id), p.trainrun_id', id="checkpoint-policy-run"),
        pytest.param("checkpoints", 'esc(baseName(p.path)), esc(p.trainrun_id)', 'esc(baseName(p.path)), p.trainrun_id', id="checkpoint-promotion-run"),
        pytest.param("checkpoints", 'esc((p.current_models || []).map(String).join(", "))',
                     '(p.current_models || []).map(String).join(", ")', id="checkpoint-promotion-current"),
        pytest.param("checkpoints-demo", "${esc(cellText(c, r))}</td>", "${cellText(c, r)}</td>", id="checkpoint-table-cell"),
        # The review view: an item's state text, the sheet's header and file name, an option's label
        # (a radio names its option by position), and the shown answer (only in a sheet that has one).
        pytest.param("review", '<pre class="review-state">\\n${esc(it.state)}</pre>', '<pre class="review-state">\\n${it.state}</pre>', id="review-state"),
        pytest.param("review", '<pre class="review-state">\\n${esc(sheet.header)}</pre>', '<pre class="review-state">\\n${sheet.header}</pre>', id="review-header"),
        pytest.param("review", 'esc(sheet.file_name)', 'sheet.file_name', id="review-file-name"),
        pytest.param("review", '` : ""}${esc(opt)}</label>`', '` : ""}${opt}</label>`', id="review-option-label"),
        pytest.param("review-answered", '<strong>${esc(answer)}</strong>', '<strong>${answer}</strong>', id="review-answer"),
    ],
)
def test_the_hostile_check_catches_a_dropped_esc(payloads, case, old, new) -> None:
    html = "".join(_render(LOADERS[case], _hostile_routes(payloads[case]), functions=_mutated(old, new)))
    assert "<img" in html


def _column(html: str, caption: str, index: int) -> list[str]:
    """The cells of one column of the table named `caption`, as written (still escaped)."""
    table = re.search(rf'<table aria-label="{re.escape(caption)}">.*?</table>', html, re.S).group(0)
    rows = re.findall(r"<tr>(.*?)</tr>", table.split("<tbody>")[1], re.S)
    return [re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)[index] for row in rows]


def _escaped_once(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;").replace("'", "&#39;")


@needs_node
@pytest.mark.parametrize("view", ["calib", "slices", "drift"])
def test_card_table_names_distinguish_cards_and_survive_a_filter(payloads, view) -> None:
    if view == "drift":
        data = copy.deepcopy(payloads["drift"]["/api/drift/histograms"])
        questions = data["report"]["questions"]
        # These IDs sound the same when accessible-name whitespace is collapsed.
        questions[:] = [dict(questions[0], question_id=qid) for qid in ("q a", "q  a")]
        contexts = ["question 1: q a", "question 2: q  a"]
        captions = ["Score bins, reference and current", "Reference and current"]
        render = 'renderDrift(d.report, "", driftOpts(d))'
    else:
        if view == "calib":
            data = copy.deepcopy(payloads["audit-noul"]["/api/audit"])
            groups = data["groups"]
            captions = ["Reliability bins", "Metrics with bootstrap 95% CIs"]
            render = "renderCalib(d)"
        else:
            data = {"slices": copy.deepcopy(payloads["slices"]["/api/slices"]), "fdrq": 0.2}
            groups = data["slices"]["groups"]
            captions = ["Answerability by slice", "Error slices (Benjamini-Hochberg, q ≤ 0.20)"]
            render = "renderSlices(d)"
        # Two different group keys have the same text when joined.
        groups[:] = [dict(groups[0], question_id=q, model_served=m, primitive="noul")
                     for q, m in [("a · b", "<c>"), ("a", "b · <c>")]]
        contexts = [f"group {n}: a · b · &lt;c&gt; · noul" for n in (1, 2)]

    html, refreshed = _node(f"""
const d = {json.dumps(data)}, STATE = {{view: {json.dumps(view)}}}, viewData = {{[STATE.view]: d}}, TSTATE = {{}};
{_all_functions()}
const bodies = Object.values(currentTables()).map(t => tableBodyHtml(t.spec, t.rows, {{q: "missing"}}));
process.stdout.write(JSON.stringify([{render}, bodies.join("")]));
""")
    for caption in captions:
        assert html.count(f'<span class="tk-title">{caption}</span>') == 2
        for context in contexts:
            name = f"{caption} for {context}"
            assert html.count(f'<div class="tk-body" role="region" aria-label="{name}" tabindex="0">') == 1
            assert html.count(f'<table aria-label="{name}">') == refreshed.count(f'<table aria-label="{name}">') == 1
            for control in ("Filter rows", "CSV", "JSON"):
                assert html.count(f'aria-label="{control}: {name}"') == 1


# One case per view that draws a chart, and the tables its charts name as their details.
CHART_TABLES = {
    "audit-noul": ("calib", {"calib:bins"}),
    "policy-noul": ("policy", {"policy:bands", "policy:curve"}),
    "drift": ("drift", {"drift:bins", "drift:metrics", "drift:model-bins"}),
    "slices": ("slices", {"slices:answerability", "slices:errors"}),
    "compare": ("compare", {"compare:questions"}),
    "lint": ("lint", {"lint:points"}),
    "checkpoints": ("checkpoints", {"checkpoints:steps"}),
}


def _long_tables(view: str, loader: str, routes: dict) -> dict[str, dict]:
    """Every table the view draws, by id, its rows repeated past one page: the rows and pager shown when
    drawn, and after a sort and a filter (`refreshTable`, from the table the page then looks up)."""
    out = _node(f"""
let policySeq = 0, GROUPS = [], viewData = {{}}, TSTATE = {{}};
let STATE = {{view: {json.dumps(view)}}};
const els = {{}};
const inputs = {json.dumps(_INPUTS)};
const el = id => (els[id] ??= {{value: inputs[id] ?? "", textContent: "", innerHTML: "", style: {{}}}});
const routes = {json.dumps(routes)};
const fetchJson = async url => routes[url.split("?")[0]];
const parts = {{".tk-body": {{}}, ".tk-count": {{}}, ".tk-pager": {{contains: () => false}}}};
let boxId = "";
const document = {{getElementById: el, activeElement: null,
  querySelectorAll: q => q === ".tk" && boxId ? [{{dataset: {{table: boxId}}, querySelector: s => parts[s], querySelectorAll: () => []}}] : []}};
{_all_functions()}
const many = rows => Array(60).fill(rows).flat();
const count = html => (html.split("<tbody>")[1].match(/<tr>/g) || []).length;
const drawn = {{}};
const draw = tableHtml;
tableHtml = (spec, rows, tstate) => {{
  const html = draw(spec, many(rows), tstate);
  drawn[spec.id] = {{domId: spec.domId, rows: rows.length, shown: count(html), pager: html.includes("tk-range")}};
  return html;
}};
const registered = currentTables;
currentTables = () => Object.fromEntries(Object.entries(registered()).map(([id, t]) => [id, {{...t, rows: many(t.rows)}}]));
(async () => {{
  await {loader}({{keep: d => {{ viewData[STATE.view] = d; }}}});
  const html = Object.values(els).map(e => e.innerHTML).join("");
  const named = new Set(Array.from(html.matchAll(/aria-details="([^"]+)"/g), m => m[1]));
  const out = {{}};
  for (const [id, first] of Object.entries(drawn)) {{
    if (!first.rows) continue;
    const t = currentTables()[id];
    const shown = act => {{
      boxId = id;
      parts[".tk-body"].innerHTML = "";
      act();
      return [count(parts[".tk-body"].innerHTML), parts[".tk-pager"].innerHTML.includes("tk-range")];
    }};
    // Text a row of the table holds, so the filter keeps that row's 60 copies at least.
    const q = t.spec.columns.map(c => String(t.rows[0][c.key] ?? "")).find(v => v && viewRows(t.spec, t.rows, {{...tableState({{}}, id), q: v}}).length >= 60);
    const column = t.spec.columns.find(c => !c.exportOnly && c.kind !== "button").key;
    out[id] = {{
      charted: named.delete(first.domId), rows: t.rows.length, q: q ?? null,
      matching: viewRows(t.spec, t.rows, {{...tableState({{}}, id), q: q ?? ""}}).length,
      drawn: [first.shown, first.pager], sorted: shown(() => sortTable(id, column)), filtered: shown(() => filterTable(id, q ?? "")),
    }};
  }}
  process.stdout.write(JSON.stringify({{tables: out, unmatched: [...named]}}));
}})();
""")
    assert out["unmatched"] == []  # every chart names a table the view drew
    return out["tables"]


@needs_node
@pytest.mark.parametrize("case", sorted(CHART_TABLES))
def test_a_charts_table_keeps_every_row_when_drawn_and_after_a_sort_or_filter(payloads, case) -> None:
    view, expected = CHART_TABLES[case]
    tables = _long_tables(view, LOADERS[case], payloads[case])
    assert {":".join(id_.split(":")[:2]) for id_, t in tables.items() if t["charted"]} == expected
    for id_, t in tables.items():
        assert t["q"] and t["matching"] >= 60, id_
        if t["charted"]:
            assert (t["drawn"], t["sorted"], t["filtered"]) == ([t["rows"], False], [t["rows"], False], [t["matching"], False]), id_
        else:
            assert t["drawn"] == t["sorted"] == t["filtered"] == [50, True], id_


@needs_node
@pytest.mark.parametrize("case, table", [("checkpoints", "checkpoints:steps:"), ("compare", "compare:questions"), ("lint", "lint:points:")])
def test_a_table_whose_chart_has_nothing_to_draw_is_paged(payloads, case, table) -> None:
    routes = copy.deepcopy(payloads[case])
    if case == "checkpoints":  # steps that record no metric
        for c in routes["/api/checkpoints"]["checkpoints"]:
            if c["run"]:
                c["run"]["record"]["steps"] = [{"step": s["step"]} for s in c["run"]["record"]["steps"]]
    elif case == "compare":  # no labeled pair
        for q in routes["/api/compare"]["shadow"]["questions"]:
            q["primary_accuracy"] = q["shadow_accuracy"] = None
    else:  # no twin or inverse answer
        for p in routes["/api/lint"]["probe_audit"]:
            for point in p["points"]:
                point["p_twin_yes"] = point["p_inverse"] = None
    tables = {id_: t for id_, t in _long_tables(CHART_TABLES[case][0], LOADERS[case], routes).items() if id_.startswith(table)}
    assert tables
    for id_, t in tables.items():
        assert t["charted"] is False and t["drawn"] == t["sorted"] == t["filtered"] == [50, True], id_


@needs_node
@pytest.mark.parametrize("case", ["criterion", "inverse-wording"])
def test_one_hostile_value_reaches_its_own_cell_escaped_once(payloads, case) -> None:
    # The two values the page once wrote by hand (a criterion name, which is a mapping key, and a
    # probe group's inverse wording) now go through the table kit. Only that value is hostile here,
    # so the check cannot pass on another cell's: it must be in its own column, escaped once, and
    # the kit's cell escape must be what keeps it text.
    if case == "criterion":
        loader, route, caption, index = "loadCompare", "/api/compare", "Judge agreement by criterion", 0
        body = copy.deepcopy(payloads["compare"][route])
        name = next(iter(body["judge"]["by_criterion"]))
        body["judge"]["by_criterion"] = {HOSTILE: body["judge"]["by_criterion"].pop(name), **body["judge"]["by_criterion"]}
    else:
        loader, route, caption, index = "loadLint", "/api/lint", "Probe groups", 9
        body = copy.deepcopy(payloads["lint"][route])
        body["probe_audit"][0]["inverse_source"] = HOSTILE
    html = "".join(_render(loader, {route: body}))
    assert "<img" not in html
    assert _column(html, caption, index).count(_escaped_once(HOSTILE)) == 1
    mutant = "".join(_render(loader, {route: body}, functions=_mutated("${esc(cellText(c, r))}</td>", "${cellText(c, r)}</td>")))
    assert _column(mutant, caption, index).count(HOSTILE) == 1


# --- hostile error messages --------------------------------------------------------------------

# Each view's loader and the container its errors replace. A 400's detail names workspace files and
# identifiers, which reach innerHTML through showError's interpolation of `err.message`.
CONTAINERS = {
    "loadOverview": "overview-container",
    "loadAudit": "calib-container",
    "loadPolicy": "policy-container",
    "loadLint": "lint-container",
    "loadSlicesAndLabels": "slices-container",
    "loadCompare": "compare-container",
    "loadDrift": "drift-container",
    "loadCheckpoints": "checkpoints-container",
    "loadReview": "review-container",
    "loadProjects": "projects-container",
}


def test_the_error_containers_are_the_pages_own() -> None:
    # The views' table in the page (`viewDefs`), which the shell runs each loader from.
    defs = re.findall(r'^        \w+: \{loader: (\w+), container: "([^"]+)"', _script(), re.M)
    # The nine views of a workbench and the projects list of a registry's page.
    assert len(defs) == 10
    assert CONTAINERS == dict(defs)
    assert set(CONTAINERS) == set(LOADERS.values())


def _render_error(loader: str, functions: str | None = None) -> list[list[str]]:
    """Run `run(loader, container)` with `fetchJson` failing with a hostile message, as it does for a
    400 whose detail holds a workspace identifier; return `[id, html]` for every element written."""
    js = f"""
let policySeq = 0;
let GROUPS = [];
let viewData = {{}}, TSTATE = {{}};
const els = {{}};
const inputs = {json.dumps(_INPUTS)};
const el = id => (els[id] ??= {{value: inputs[id] ?? "", textContent: "", innerHTML: "", style: {{}}}});
const document = {{getElementById: el, querySelectorAll: () => []}};
const fetchJson = async () => {{ throw new Error({json.dumps(HOSTILE)}); }};
{functions if functions is not None else _all_functions()}
run({loader}, {json.dumps(CONTAINERS[loader])}).then(() => process.stdout.write(JSON.stringify(
  Object.entries(els).filter(([, e]) => e.innerHTML).map(([id, e]) => [id, e.innerHTML]))));
"""
    return _node(js)


@needs_node
@pytest.mark.parametrize("loader", sorted(CONTAINERS))
def test_every_tab_shows_a_hostile_error_message_as_text(loader) -> None:
    written = _render_error(loader)
    assert [id_ for id_, _ in written] == [CONTAINERS[loader]]
    html = written[0][1]
    assert "<img" not in html
    assert ESCAPED in html


@needs_node
def test_the_error_check_catches_a_dropped_esc() -> None:
    functions = _mutated("ERROR</span> ${esc(err.message)}</div>", "ERROR</span> ${err.message}</div>")
    assert "<img" in _render_error("loadAudit", functions=functions)[0][1]


@needs_node
@pytest.mark.parametrize("case, old, new", [
    ("checkpoints", 'xName: uiText("step", "단계")', 'xName: "step"'),
    ("lint", 'uiText("suppressed", "숨김")', '"suppressed"'),
    ("compare", 'name: uiText("shadow", "섀도 모델"), cls', 'name: "shadow", cls'),
    ("compare", 'uiText("replaceable", "교체 가능")', '"replaceable"'),
    ("compare-categorical", 'uiText("not replaceable", "교체 불가")', '"not replaceable"'),
    ("audit-noul", 'log_loss: "로그 손실", ', ""),
    ("audit-categorical", 'mae: "평균 절대 오차 (MAE)",', ""),
    ("policy-noul", 'name: uiText("total", "합계"), cls', 'name: "total", cls'),
    ("slices", 'raw") return uiText("raw", "보정 전")', 'raw") return "raw"'),
    ("drift", 'uiText("mean", "평균"), cls', '"mean", cls'),
])
def test_the_korean_check_catches_a_word_left_in_english(payloads, case, old, new) -> None:
    script = _script()
    if case == "compare" and "replaceable" in old:  # the demo's question is not replaceable
        payloads = copy.deepcopy(payloads)
        payloads[case]["/api/compare"]["shadow"]["questions"][0]["replaceable"] = True
    assert script.count(old) == 1, old
    functions = _all_functions(script=script.replace(old, new)) + '\nuiText.language = "ko";'
    html = "".join(_render(LOADERS[case], payloads[case], functions=functions))
    served = _as_served(payloads, case)
    assert _own_english("".join(_render(LOADERS[case], payloads[case], functions=_all_functions() + '\nuiText.language = "ko";')), served) == []
    assert _own_english(html, served)
