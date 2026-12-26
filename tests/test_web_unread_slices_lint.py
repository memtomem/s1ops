"""A features file or a probe records file that is there but cannot be read does not take down the
view it feeds: the slices report is computed as with no features file, the question findings are
shown without the probe audit, and each says which file was not read and why."""

from __future__ import annotations

import html as html_lib
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops import registry
from s1ops.cli import main as cli_main
from s1ops.demo import generate_workspace
from s1ops.web import app as web_app
from s1ops.web.app import create_app
from s1ops.web.projects import create_projects_app
from tests.test_web_overview import _check_run
from tests.test_web_render import _all_functions, _node
from tests.test_web_sheet import LOOPBACK
from tests.test_web_slices import _shell_run
from tests.test_web_unread_policy import BREAKS, HOSTILE, _get, _not_json, needs_node

SLICES, RANKING, LINT = "/api/slices", "/api/labelaudit", "/api/lint"
# Each route, the `role` its unread file is listed under, and the demo's file.
CASES = [(SLICES, "features", "features.jsonl"), (LINT, "probe_records", "probe_records.jsonl")]


@pytest.fixture(scope="module")
def demo(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("ws") / "w"
    generate_workspace(root)
    return root


@pytest.fixture
def root(demo: Path, tmp_path: Path) -> Path:
    shutil.copytree(demo, tmp_path / "w")
    return tmp_path / "w"


def _client(root: Path) -> TestClient:
    return TestClient(create_app(workspace_dir=root), raise_server_exceptions=False)


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


# --- the responses ---------------------------------------------------------------------------


@pytest.mark.parametrize("url, role, name", CASES)
@pytest.mark.parametrize("break_it", BREAKS)
def test_each_view_is_the_one_without_the_file_and_names_it(root: Path, break_it, url: str, role: str, name: str) -> None:
    path = root / name
    client = _client(root)
    path.unlink()
    absent = client.get(url).json()
    break_it(path)
    r = _get(client, url, path)
    assert r.status_code == 200, r.text
    got = r.json()
    (entry,) = got.pop("unread_files")
    assert (entry["role"], entry["file"]) == (role, str(path)) and entry["detail"].startswith(f"{path}: ")
    assert got == absent
    if url == SLICES:
        assert [[s["slice"] for s in g["answerability"]] for g in got["groups"]] == [["default"]]
    else:
        assert got["n_findings"] == len(got["findings"]) > 0 and got["probe_audit"] == []


@pytest.mark.parametrize("url, role, name", CASES)
def test_a_workspace_whose_files_are_read_has_no_such_key(root: Path, url: str, role: str, name: str) -> None:
    client = _client(root)
    for state in ("read", "empty", "absent"):
        r = client.get(url)
        assert r.status_code == 200 and "unread_files" not in r.json(), state
        if state == "read":
            (root / name).write_text("", encoding="utf-8")
        else:
            (root / name).unlink(missing_ok=True)


def _second(rows: list[dict], role: str) -> dict:
    return [r for r in rows if r.get("probe_role") == role][1]


@pytest.mark.parametrize("change, sentence", [
    (lambda rows: _second(rows, "twin").update(probe_role="sibling"), "'probe_role' must be one of noul, twin, inverse"),
    (lambda rows: _second(rows, "noul").update(probe_inverse="generated"), "'probe_inverse'"),
    (lambda rows: _second(rows, "noul").update(question_id="q-0123456789abcdef"), "is worded differently from line"),
    (lambda rows: rows.append(dict(rows[0])), "a second '"),
], ids=["role", "inverse-tag", "wording", "repeated"])
def test_probes_that_cannot_be_paired_are_an_unread_file(root: Path, change, sentence: str) -> None:
    path = root / "probe_records.jsonl"
    rows = _rows(path)
    path.unlink()
    client = _client(root)
    absent = client.get(LINT).json()
    change(rows)
    _write(path, rows)
    r = client.get(LINT)
    assert r.status_code == 200, r.text
    got = r.json()
    (entry,) = got.pop("unread_files")
    assert entry.keys() == {"role", "file", "detail"} and (entry["role"], entry["file"]) == ("probe_records", str(path))
    assert entry["detail"].startswith(f"{path}: line ") and sentence in entry["detail"]
    assert got == absent and got["findings"]


def test_features_are_named_without_any_record_too(root: Path) -> None:
    (root / "records.jsonl").unlink()
    _not_json(root / "features.jsonl")
    d = _client(root).get(SLICES).json()
    assert d["groups"] == [] and [u["role"] for u in d["unread_files"]] == ["features"]


DEEP = "[" * 200_000 + "]" * 200_000
NESTED = "not valid JSON: nested too deeply"


def _lone(code: str) -> str:
    return f"a string holds a lone surrogate (U+{code}), which is not a character"


def _as_array(rows: list[dict]) -> str:
    return "[" + ",\n".join(json.dumps(r) for r in rows) + "]"


def _is_unread(root: Path, text: str, sentence: str) -> None:
    path = root / "features.jsonl"
    path.unlink()
    client = _client(root)
    absent = client.get(SLICES).json()
    path.write_text(text, encoding="utf-8")
    r = client.get(SLICES)
    assert r.status_code == 200, r.text
    got = r.json()
    assert got.pop("unread_files") == [{"role": "features", "file": str(path), "detail": f"{path}: {sentence}"}]
    assert got == absent


@pytest.mark.parametrize("text, sentence", [
    ("{}\n" + DEEP + "\n", f"line 2: {NESTED}"),
    ('{"item_id": "a", "note": ' + DEEP + "}\n", f"line 1: {NESTED}"),
    ("[" * 200_000, NESTED),
    ('[{"item_id": "a", "note": ' + DEEP + "}]", NESTED),
], ids=["line", "row", "array-open", "array"])
def test_features_nested_too_deeply_are_an_unread_file(root: Path, text: str, sentence: str) -> None:
    _is_unread(root, text, sentence)


@pytest.mark.parametrize("change, code", [
    (lambda i, r: r.update(slice="\ud800") if i == 2 else None, "D800"),
    (lambda i, r: (r.pop("slice", None), r["features"].update(slice="a\udfff")) if i == 2 else None, "DFFF"),
    (lambda i, r: r["features"].update({"x\ud800": "a"}) if i >= 2 and i % 2 == 0 else None, "D800"),
    (lambda i, r: r["features"].update(x="\ud800") if i >= 2 and i % 2 == 0 else None, "D800"),
    # Never served, so these answered as if nothing were wrong; the rule is the whole row's.
    (lambda i, r: r["features"].update(x="\udc00"), "DC00"),
    (lambda i, r: r.update(item_id="\ud800") if i == 2 else None, "D800"),
    (lambda i, r: r.update(note=[{"\ud800": 1}]) if i == 2 else None, "D800"),
], ids=["slice", "features-slice", "name", "value", "value-of-every-item", "item-id", "nested-unknown-key"])
@pytest.mark.parametrize("form", ["jsonl", "array", "upper-case"])
def test_features_with_a_lone_surrogate_are_an_unread_file(root: Path, change, code: str, form: str) -> None:
    rows = _rows(root / "features.jsonl")
    before = json.dumps(rows[0])
    for i, r in enumerate(rows):
        change(i, r)
    first = 2 if json.dumps(rows[0]) == before else 0
    text = _as_array(rows) if form == "array" else "".join(json.dumps(r) + "\n" for r in rows)
    if form == "upper-case":
        text = text.replace("\\ud", "\\uD")
    _is_unread(root, text, (f"element {first}: " if form == "array" else f"line {first + 1}: ") + _lone(code))


@pytest.mark.parametrize("escaped", [True, False])
@pytest.mark.parametrize("array", [False, True])
def test_a_character_outside_ascii_is_kept_however_it_is_written(root: Path, array: bool, escaped: bool) -> None:
    path = root / "features.jsonl"
    rows = _rows(path)
    for i, r in enumerate(rows):
        r["slice"] = "\U0001f600" if i % 2 else "\ud55c"  # an escaped pair, and U+D55C, a Hangul syllable
    lines = [json.dumps(r, ensure_ascii=escaped) for r in rows]
    path.write_text("[" + ",\n".join(lines) + "]" if array else "\n".join(lines), encoding="utf-8")
    assert ("\\ud" in path.read_text(encoding="utf-8")) is escaped
    d = _client(root).get(SLICES).json()
    assert "unread_files" not in d
    assert {s["slice"] for g in d["groups"] for s in g["answerability"]} == {"\U0001f600", "\ud55c"}


def test_the_cli_still_takes_features_with_a_lone_surrogate(root: Path, capsys) -> None:
    # It prints ASCII JSON, which can hold the escape.
    rows = _rows(root / "features.jsonl")
    rows[2]["slice"] = "\ud800"
    _write(root / "features.jsonl", rows)
    assert cli_main(["slice", "answerable", str(root / "records.jsonl"), "--features", str(root / "features.jsonl")]) == 0
    assert "\\ud800" in capsys.readouterr().out


def test_the_refusals_of_the_records_stay_beside_an_unread_features_file(root: Path) -> None:
    client = _client(root)
    records = root / "records.jsonl"
    rows = _rows(records)
    _not_json(root / "features.jsonl")
    # What use_calib refuses: a record without a calib, one from another fit, a fit hash that is no
    # string. Then an item given
    # twice, which is refused whatever group is asked for; then a file that is not records.
    assert client.get(SLICES, params={"use_calib": "true"}).status_code == 200
    for changed, sentence in (
        ({k: v for k, v in rows[0].items() if k != "calib"}, "has no calibrated probabilities"),
        ({**rows[0], "calib": {**rows[0]["calib"], "fit_sha256": "0" * 64}}, "calibrated through different fits"),
        ({**rows[0], "calib": {**rows[0]["calib"], "fit_sha256": 7}}, "calib.fit_sha256 must be a string"),
    ):
        _write(records, [changed, *rows[1:]])
        r = client.get(SLICES, params={"use_calib": "true"})
        assert r.status_code == 400 and r.json()["detail"].startswith("records.jsonl: ") and sentence in r.json()["detail"], r.text
    _write(records, [*rows, rows[0]])
    for params in ({}, {"question_id": rows[0]["question_id"]}, {"question_id": "q-another"}):
        r = client.get(SLICES, params=params)
        assert r.status_code == 400 and "appears twice" in r.json()["detail"], params
    _not_json(records)
    r = client.get(SLICES)
    assert r.status_code == 400 and r.json()["detail"].startswith(f"{records}: ")


@pytest.mark.parametrize("url, name, target", [
    (SLICES, "features.jsonl", "slice_report"), (SLICES, "features.jsonl", "mine_error_slices"), (LINT, "probe_records.jsonl", "audit_probe"),
])
def test_a_bug_in_the_computation_is_not_an_unread_file(root: Path, monkeypatch, url: str, name: str, target: str) -> None:
    def bug(*args, **kwargs):
        raise ValueError("a bug")

    monkeypatch.setattr(web_app, target, bug)
    assert _client(root).get(url).status_code == 500


@pytest.mark.parametrize("url, role, name", CASES)
def test_a_project_of_a_registry_answers_the_same(root: Path, tmp_path: Path, url: str, role: str, name: str) -> None:
    _not_json(root / name)
    db = tmp_path / "projects.db"
    registry.init_registry(db)
    project = registry.add_project(db, "alpha", str(root))
    client = TestClient(create_projects_app(db), **LOOPBACK)
    r = client.get(f"/p/{project.id}{url}")
    assert r.status_code == 200 and r.json() == _client(root).get(url).json()
    assert [u["role"] for u in r.json()["unread_files"]] == [role]


# --- the page --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def served(demo: Path, tmp_path_factory) -> dict[str, dict]:
    root = tmp_path_factory.mktemp("page") / "w"
    shutil.copytree(demo, root)
    client = _client(root)
    urls = (SLICES, RANKING, LINT)
    out = {"read": {url: client.get(url).json() for url in urls}}
    for _, _, name in CASES:
        (root / name).unlink()
    out["absent"] = {url: client.get(url).json() for url in urls}
    for _, _, name in CASES:
        _not_json(root / name)
    out["unread"] = {url: client.get(url).json() for url in urls}
    _not_json(root / "fits.json")
    out["fits_too"] = {url: client.get(url).json() for url in urls}
    return out


BADGE = {"en": "FILE NOT READ", "ko": "파일을 읽지 못함"}


def _card(language: str = "en") -> str:
    return f'<div class="card"><div><span class="badge badge-warn">{BADGE[language]}</span> '


def _load(loader: str, d: dict, language: str = "en", failing: str = "") -> dict:
    """What `loader` draws and returns, each request answered from `d`; one under `failing` is refused."""
    return _node(f"""
const els = {{}};
const document = {{getElementById: id => (els[id] ??= {{innerHTML: ""}})}};
const d = {json.dumps(d)};
const fetchJson = async url => {{
  const path = url.split("?")[0];
  if (path === {json.dumps(failing)}) throw Object.assign(new Error("records.jsonl: bad"), {{status: 400}});
  return d[path];
}};
{_all_functions()}
uiText.language = {json.dumps(language)};
{loader}().then(outcome => process.stdout.write(JSON.stringify({{
  outcome: outcome ?? null, html: (els["slices-container"] || els["lint-container"]).innerHTML}})));
""")


def _run(d: dict, code: str):
    return _node(f"const d = {json.dumps(d)};\n{_all_functions()}\nprocess.stdout.write(JSON.stringify({code}));")


@needs_node
@pytest.mark.parametrize("language, without, reason, rule", [
    ("en", "records are in one slice named default, and no feature was tested.",
     "The features file could not be read: these records are not split into slices", "A feature is tested when"),
    ("ko", "기록을 default 구간 하나로 묶었고 특성은 검사하지 않았습니다.", "특성 파일을 읽지 못해 구간을 나누지 않았고", "그룹에서 특성이 있는 항목이"),
])
def test_the_slices_view_draws_only_the_table_and_the_reason(served, language: str, without: str, reason: str, rule: str) -> None:
    got, plain = (_load("loadSlicesAndLabels", served[k], language) for k in ("unread", "absent"))
    assert got["html"].lstrip().startswith(_card(language)) and got["html"].count(_card(language)) == 1
    assert _card(language) not in plain["html"]
    assert got["html"].count(without) == 1 and without not in plain["html"]
    assert got["html"].count(reason) == len(served["unread"][SLICES]["groups"]) == 1 and reason not in plain["html"]
    # No chart to download and no five-item rule, which is not why nothing was tested.
    assert "<figure" not in got["html"] and rule not in got["html"]
    assert "<figure" in plain["html"] and rule in plain["html"]
    assert "slices-answerability-table-0" in got["html"] and "slices-errors-table-0" not in got["html"]
    assert got["outcome"]["partial"].endswith("features.jsonl") and plain["outcome"] is None


@needs_node
def test_the_slices_card_says_nothing_of_groups_where_there_is_none(served) -> None:
    d = {**served["unread"], SLICES: {**served["unread"][SLICES], "groups": []}}
    html = _load("loadSlicesAndLabels", d)["html"]
    assert html.lstrip().startswith(_card()) and "No labeled groups found" in html
    assert "The slices report is made without it." in html and "slice named default" not in html


@needs_node
def test_the_answerability_export_says_the_features_file_was_not_read(served) -> None:
    code = """Object.fromEntries(Object.entries(slicesTables({slices: d["/api/slices"], labels: d["/api/labelaudit"]})).map(([id, t]) => [id.split(":")[1], {
      header: toCsv(t.spec, t.rows).split("\\r\\n")[0].split(","), json: JSON.parse(toJsonRows(t.spec, t.rows)).map(r => r.features_file ?? null),
      shown: t.spec.columns.filter(c => !c.exportOnly).map(c => c.key)}]))"""
    unread, absent = _run(served["unread"], code), _run(served["absent"], code)
    assert set(unread) == {"answerability", "flags"} and set(absent) == {"answerability", "errors", "flags"}
    assert unread["flags"] == absent["flags"]
    got, plain = unread["answerability"], absent["answerability"]
    assert got["json"] == ["not read"] and plain["json"] == [None]
    assert got["header"] == [*plain["header"], "features_file"] and got["shown"] == plain["shown"]


@needs_node
def test_the_status_line_names_the_files_of_both_reports(served) -> None:
    both = _load("loadSlicesAndLabels", served["fits_too"])
    assert both["outcome"] == {"partial": "Partially loaded Slices. Not read: features.jsonl, fits.json"}
    assert both["html"].count(_card()) == 2
    failed = {f: _load("loadSlicesAndLabels", served["fits_too"], failing=f)["outcome"]["partial"] for f in (SLICES, RANKING)}
    assert failed[SLICES] == "Partially loaded Slices. Failed to load Slices: records.jsonl: bad. Not read: fits.json"
    assert failed[RANKING] == "Partially loaded Slices. Failed to load Label audit: records.jsonl: bad. Not read: features.jsonl"


@needs_node
def test_listed_groups_keep_the_rankings_unread_fit_file(served) -> None:
    # Past the group limit /api/slices is not asked, so only the ranking's file is known.
    groups = [{"question_id": f"q-{i}", "model_served": "m", "primitive": "noul", "n": 5} for i in range(13)]
    out = _shell_run("""
  runView("slices");
  out.urls = pending.map(p => p.url.split("?")[0]);
  pending.shift().resolve(payload.labels); await tick(); await tick();
  out.status = el("loaded-at").textContent; out.html = shown();
  out.marked = currentTables()["slices:flags"].rows.filter(r => r.fit_file === "not read").length;
""", {"labels": served["fits_too"][RANKING]}, groups=groups)
    assert out["urls"] == [RANKING] and out["marked"] == len(served["fits_too"][RANKING]["top_flags"]) > 0
    assert "fits.json" in out["status"] and "features.jsonl" not in out["status"] and out["html"].count(_card()) == 1


@needs_node
@pytest.mark.parametrize("language, without, unknown, missing", [
    ("en", "The question findings do not depend on it.", "whether it holds a probe group is unknown", "is missing or holds no answered record"),
    ("ko", "질문 정적 검사 결과에는 영향이 없습니다.", "검사 그룹이 있는지 알 수 없습니다", "검사 기록 파일이 없거나"),
])
def test_the_lint_view_keeps_its_findings_and_says_the_probes_are_unknown(served, language: str, without: str, unknown: str, missing: str) -> None:
    got, plain = (_load("loadLint", served[k], language) for k in ("unread", "absent"))
    assert got["html"].count(_card(language)) == 1 and _card(language) not in plain["html"]
    assert got["html"].count(without) == 1 and without not in plain["html"]
    assert unknown in got["html"] and missing not in got["html"]
    assert unknown not in plain["html"] and missing in plain["html"]
    # The card is above the probes; the findings before it are the ones of any workspace.
    before = got["html"][:got["html"].index(_card(language))]
    assert "JL0" in before and plain["html"].startswith(before)
    assert got["outcome"]["partial"].endswith("probe_records.jsonl") and plain["outcome"] is None


@needs_node
def test_no_probe_table_is_registered_without_a_probe_group(served) -> None:
    tables = {k: _run(served[k][LINT], 'Object.keys(lintTables(d)).map(id => id.split(":")[1])') for k in ("read", "absent", "unread")}
    assert tables == {"read": ["findings", "rules", "probes", "points"], "absent": ["findings", "rules"], "unread": ["findings", "rules"]}


@needs_node
@pytest.mark.parametrize("url, loader", [(SLICES, "loadSlicesAndLabels"), (LINT, "loadLint")])
def test_the_servers_sentence_is_shown_as_text(served, url: str, loader: str) -> None:
    d = json.loads(json.dumps(served["unread"]))
    d[url]["unread_files"][0].update(detail=HOSTILE, file="/w/" + HOSTILE)
    html = _load(loader, d)["html"]
    assert "<img" not in html
    assert html_lib.escape(HOSTILE, quote=True).replace("&#x27;", "&#39;") + "</div>" in html


@needs_node
@pytest.mark.parametrize("route, url", [("slices", SLICES), ("lint", LINT)])
def test_the_overviews_row_is_an_error_until_the_file_is_read(served, route: str, url: str) -> None:
    got = _check_run(f"""
  checkRoute({json.dumps(route)});
  pending.shift().resolve({json.dumps(served["unread"][url])}); await tick(); await tick();
  const e = entry({json.dumps(route)});
  Object.assign(out, {{state: e.state, detail: e.detail, counts: [e.attention ?? null, e.warnings ?? null, e.ok ?? null]}});
  checkRoute({json.dumps(route)});
  pending.shift().resolve({json.dumps(served["read"][url])}); await tick(); await tick();
  out.after = entry({json.dumps(route)}).state;
""")
    assert got == {"state": "error", "detail": served["unread"][url]["unread_files"][0]["detail"], "counts": [None, None, None], "after": "counted"}
