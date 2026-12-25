"""A fit file that is there but cannot be read does not take down the views that work without one:
the calibration view and the label ranking are computed as with no fit file, the overview shows the
rest of the workspace, and each says which file was not read and why. The overview also opens when
any other optional file cannot be inspected."""

from __future__ import annotations

import html as html_lib
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops import registry
from s1ops.demo import generate_workspace
from s1ops.web.app import create_app
from s1ops.web.projects import create_projects_app
from tests.test_web_overview import _check_run
from tests.test_web_render import _all_functions, _node
from tests.test_web_sheet import LOOPBACK
from tests.test_web_unread_policy import BREAKS, HOSTILE, _dangling, _directory, _fifo, _get, _load, _loop, _not_json, needs_node

OVERVIEW, AUDIT, RANKING, SLICES = "/api/overview", "/api/audit", "/api/labelaudit", "/api/slices"
ROUTES = (OVERVIEW, AUDIT, RANKING)
# The overview's optional files but the fit file: `files` key, and the demo's file.
OTHERS = {
    "compare_records": "records_kev.jsonl", "questions": "questions.json", "probe_records": "probe_records.jsonl",
    "features": "features.jsonl", "judge_grades": "judge_grades.jsonl", "records_canary": "records_canary.jsonl", "policy": "policy.json",
}


@pytest.fixture(scope="module")
def demo(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("ws") / "w"
    generate_workspace(root)
    return root


@pytest.fixture
def root(demo: Path, tmp_path: Path) -> Path:
    shutil.copytree(demo, tmp_path / "w")
    return tmp_path / "w"


def _client(root: Path, **kwargs) -> TestClient:
    return TestClient(create_app(workspace_dir=root, **kwargs), raise_server_exceptions=False)


@pytest.mark.parametrize("break_it", BREAKS)
def test_each_view_is_the_one_without_a_fit_file_and_names_the_unread_one(root: Path, break_it) -> None:
    fits = root / "fits.json"
    client = _client(root)
    fits.unlink()
    absent = {url: client.get(url).json() for url in ROUTES}
    break_it(fits)
    seen = []
    for url in ROUTES:
        r = _get(client, url, fits)
        assert r.status_code == 200, (url, r.text)
        got, want = r.json(), json.loads(json.dumps(absent[url]))
        (entry,) = got.pop("unread_files")  # one entry, also where the path itself is refused
        assert (entry["role"], entry["file"]) == ("fits", str(fits)) and entry["detail"].startswith(f"{fits}: ")
        seen.append(entry["detail"])
        if url == OVERVIEW:
            # There, so not missing, and which groups it has a fit for is unknown.
            assert want["files"]["fits"] is None and got["files"]["fits"] == str(fits)
            want["files"]["fits"] = str(fits)
            want["missing_files"].remove("fits.json")
            assert {g["has_fit"] for g in want["groups"]} == {False} and want["groups"]
            for g in want["groups"]:
                g["has_fit"] = None
        assert got == want, url
    assert len(set(seen)) == 1
    assert absent[RANKING]["distribution"] == "raw" and absent[RANKING]["top_flags"]


def test_a_workspace_whose_files_are_read_has_no_such_key(root: Path) -> None:
    client = _client(root)
    assert any(g["has_fit"] is True for g in client.get(OVERVIEW).json()["groups"])
    for state in ("read", "absent"):
        for url in ROUTES:
            r = client.get(url)
            assert r.status_code == 200 and "unread_files" not in r.json(), (state, url)
        (root / "fits.json").unlink(missing_ok=True)


def test_a_fit_file_that_was_read_and_has_no_fit_for_the_group_is_still_refused_by_the_ranking(root: Path) -> None:
    doc = json.loads((root / "fits.json").read_text(encoding="utf-8"))
    (root / "fits.json").write_text(json.dumps({**doc, "fits": []}), encoding="utf-8")
    client = _client(root)
    r = client.get(RANKING)
    assert r.status_code == 400 and r.json()["detail"].startswith("records.jsonl vs fits.json: ")
    assert "unread_files" not in client.get(OVERVIEW).json() and client.get(AUDIT).status_code == 200


def test_the_records_are_not_optional(root: Path) -> None:
    _not_json(root / "fits.json")
    (root / "records.jsonl").unlink()
    client = _client(root)
    # Without records two routes answer before the fit file is read; the overview always reads it.
    assert client.get(AUDIT).json() == {"groups": []} and "unread_files" not in client.get(RANKING).json()
    assert [u["role"] for u in client.get(OVERVIEW).json()["unread_files"]] == ["fits"]
    _dangling(root / "records.jsonl")
    for url in ROUTES:
        r = client.get(url)
        assert r.status_code == 400 and r.json()["detail"].startswith(f"{root / 'records.jsonl'}: "), url


@pytest.mark.parametrize("break_it", [_dangling, _loop, _fifo])
@pytest.mark.parametrize("role", OTHERS)
def test_the_overview_opens_when_another_optional_file_cannot_be_inspected(root: Path, role: str, break_it) -> None:
    path = root / OTHERS[role]
    client = _client(root)
    want = client.get(OVERVIEW).json()
    path.unlink()
    break_it(path)
    r = _get(client, OVERVIEW, path)
    assert r.status_code == 200, r.text
    got = r.json()
    (entry,) = got.pop("unread_files")
    assert (entry["role"], entry["file"]) == (role, str(path)) and entry["detail"].startswith(f"{path}: ")
    assert got == want  # its path kept, nothing missing, every fit known


def test_the_overview_lists_each_unread_file_and_reads_only_the_fit_file(root: Path) -> None:
    for name in ("policy.json", "features.jsonl", "fits.json"):
        (root / name).unlink()
    _not_json(root / "policy.json")  # malformed, which only a view that reads it can tell
    _dangling(root / "features.jsonl")
    _directory(root / "fits.json")
    d = _client(root).get(OVERVIEW).json()
    assert sorted(u["role"] for u in d["unread_files"]) == ["features", "fits"]
    assert d["files"]["policy"] == str(root / "policy.json")


def test_a_bug_in_the_ranking_is_not_an_unread_file(root: Path, monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise OSError("bug")

    monkeypatch.setattr("s1ops.web.app.rank_with_skips", broken)
    assert _client(root).get(RANKING).status_code == 500


def test_a_project_of_a_registry_answers_the_same(root: Path, tmp_path: Path) -> None:
    db = tmp_path / "projects.db"
    registry.init_registry(db)
    registry.add_project(db, "alpha", str(root))
    _not_json(root / "fits.json")
    projects = TestClient(create_projects_app(db), **LOOPBACK)
    for url in ROUTES:
        alone, mine = _client(root).get(url), projects.get("/p/1" + url)
        assert (mine.status_code, mine.json()) == (200, alone.json()) and mine.json()["unread_files"], url


# ---- the page ----


@pytest.fixture(scope="module")
def served(demo: Path, tmp_path_factory) -> dict[str, dict]:
    root = tmp_path_factory.mktemp("page") / "w"
    shutil.copytree(demo, root)
    client = _client(root)
    (root / "fits.json").unlink()
    absent = {url: client.get(url).json() for url in (*ROUTES, SLICES)}
    _not_json(root / "fits.json")
    return {"unread": {url: client.get(url).json() for url in (*ROUTES, SLICES)}, "absent": absent}


LOADERS = {OVERVIEW: "loadOverview", AUDIT: "loadAudit", RANKING: "loadSlicesAndLabels"}
BADGE = {"en": "FILE NOT READ", "ko": "파일을 읽지 못함"}
UNREAD_WORDS = {
    OVERVIEW: {"en": "fit file not read", "ko": "보정 파일을 읽지 못함"},
    AUDIT: {"en": "without a fit", "ko": "보정 함수 없이 계산한"},
    RANKING: {"en": "(the fit file could not be read)", "ko": "보정 파일을 읽지 못해"},
}
ABSENT_WORDS = {
    OVERVIEW: {"en": ["no fit</span>", "s1 fit", "missing (optional)"], "ko": ["보정 없음", "s1 fit", "없음 (선택)"]},
    AUDIT: {"en": [], "ko": []},
    RANKING: {"en": ["no fit file was read"], "ko": ["보정 파일이 없어"]},
}


def _card(language: str) -> str:
    return f'<div class="card"><div><span class="badge badge-warn">{BADGE[language]}</span> '


@needs_node
@pytest.mark.parametrize("url", ROUTES)
@pytest.mark.parametrize("language", ["en", "ko"])
def test_a_view_shows_the_unread_file_and_never_says_there_is_none(served, url, language) -> None:
    got = _load(LOADERS[url], served["unread"], language)
    plain = _load(LOADERS[url], served["absent"], language)
    assert got["html"].count(_card(language)) == 1 and _card(language) not in plain["html"]
    assert UNREAD_WORDS[url][language] in got["html"] and UNREAD_WORDS[url][language] not in plain["html"]
    for words in ABSENT_WORDS[url][language]:
        assert words not in got["html"] and words in plain["html"], words
    assert set(got["outcome"]) == {"partial"} and got["outcome"]["partial"].endswith("fits.json") and plain["outcome"] is None


def _run(d: dict, code: str, language: str = "en"):
    return _node(f"const d = {json.dumps(d)};\n{_all_functions()}\nuiText.language = {json.dumps(language)};\nprocess.stdout.write(JSON.stringify({code}));")


@needs_node
def test_where_each_card_is(served) -> None:
    calib = _load("loadAudit", served["unread"])["html"]
    assert calib.lstrip().startswith(_card("en"))
    # Between the slices report, which does not read the fit file, and the ranking.
    slices = _load("loadSlicesAndLabels", served["unread"])["html"]
    at = slices.index(_card("en"))
    assert slices.index("Answerability") < at < slices.index("Blind Label Audit")
    # First in the overview's first block, for a sample too.
    for d in (served["unread"][OVERVIEW], {**served["unread"][OVERVIEW], "temporary_demo": True}):
        js = f"""
const els = {{}};
const document = {{getElementById: id => (els[id] ??= {{innerHTML: ""}})}};
const fetchJson = async () => ({json.dumps(d)});
{_all_functions()}
loadOverview().then(() => process.stdout.write(JSON.stringify(els["overview-next"].innerHTML)));
"""
        assert _node(js).lstrip().startswith(_card("en"))


@needs_node
def test_records_without_a_label_still_show_the_card(served) -> None:
    d = {**served["unread"][AUDIT], "groups": []}
    html = _run(d, "renderCalib(d, {})")
    assert html.startswith(_card("en")) and "No labeled records found" in html


@needs_node
def test_the_overview_counts_an_unread_file_as_neither_present_nor_missing(served) -> None:
    d = served["unread"][OVERVIEW]
    assert "8 / 9" in _run(d, "renderOverview(d)") and "1 not read" in _run(d, "renderOverview(d)")
    assert "all present" not in _run(d, "renderOverview(d)")
    row = next(r for r in _run(d, "renderOverview(d)").split("<tr>") if '<td class="mono">fits.json</td>' in r)
    assert '<span class="badge badge-warn">not read</span>' in row and "present</span>" not in row
    fewer = {**d, "files": {**d["files"], "features": None}, "missing_files": ["features.jsonl"]}
    html = _run(fewer, "renderOverview(d)")
    assert "7 / 9" in html and "1 not read · 1 optional not added" in html


@needs_node
def test_every_form_of_the_header_line_names_the_unread_file(served) -> None:
    d = served["unread"][OVERVIEW]
    unread = [{"role": "features", "file": "/w/features.jsonl", "detail": "x"}]
    early = {**d, "files": {**d["files"], "fits": None, "policy": None}, "unread_files": unread}
    for payload, name in ((d, "fits.json"), (early, "features.jsonl"), ({**early, "n_records": 0}, "features.jsonl")):
        assert _run(payload, "overviewMetaText(d)").endswith(" | Not read: " + name)
        assert "Not read" not in _run({**payload, "unread_files": []}, "overviewMetaText(d)")


@needs_node
def test_another_unread_file_is_not_said_to_hide_the_fits(served) -> None:
    d = {**served["absent"][OVERVIEW], "unread_files": [{"role": "features", "file": "/w/features.jsonl", "detail": "x"}]}
    html = _run(d, "overviewUnreadHtml(d) + renderOverview(d)")
    assert "The rest of the workspace is shown." in html and "has a fit is unknown" not in html and "fit file not read" not in html


@needs_node
def test_the_exports_say_the_fit_file_was_not_read(served) -> None:
    code = """(() => { const out = {};
      const tables = {...calibTables(d["/api/audit"], {}), ...slicesTables({labels: d["/api/labelaudit"]})};
      for (const [id, t] of Object.entries(tables)) {
        out[id] = {header: toCsv(t.spec, t.rows).split("\\r\\n")[0].split(","), json: JSON.parse(toJsonRows(t.spec, t.rows)).map(r => r.fit_file ?? null),
                   shown: t.spec.columns.filter(c => !c.exportOnly).map(c => c.key)};
      }
      return out; })()"""
    unread, absent = _run(served["unread"], code), _run(served["absent"], code)
    assert unread.keys() == absent.keys()
    marked = {i for i in unread if i.startswith("calib:metrics:") or i == "slices:flags"}
    assert len(marked) >= 2
    for table_id, t in unread.items():
        assert absent[table_id]["header"] == [c for c in t["header"] if c != "fit_file"] and "fit_file" not in t["shown"]
        assert set(absent[table_id]["json"]) == {None}
        assert set(t["json"]) == ({"not read"} if table_id in marked else {None}), table_id
        assert t["header"].count("fit_file") == (table_id in marked), table_id


@needs_node
@pytest.mark.parametrize("url", ROUTES)
def test_the_servers_sentence_is_shown_as_text(served, url) -> None:
    d = json.loads(json.dumps(served["unread"]))
    d[url]["unread_files"][0].update(detail=HOSTILE, file="/w/" + HOSTILE)
    got = _load(LOADERS[url], d)
    assert "<img" not in got["html"]
    assert html_lib.escape(HOSTILE, quote=True).replace("&#x27;", "&#39;") + "</div>" in got["html"]


@needs_node
def test_a_failed_slices_report_beside_an_unread_fit_file_names_both(served) -> None:
    js = f"""
const els = {{}};
const document = {{getElementById: id => (els[id] ??= {{innerHTML: ""}})}};
const labels = {json.dumps(served["unread"][RANKING])};
const fetchJson = async url => {{ if (url.startsWith("/api/slices")) throw Object.assign(new Error("features.jsonl: bad"), {{status: 400}}); return labels; }};
{_all_functions()}
loadSlicesAndLabels().then(o => process.stdout.write(JSON.stringify(o)));
"""
    assert _node(js) == {"partial": "Partially loaded Slices. Failed to load Slices: features.jsonl: bad. Not read: fits.json"}


@needs_node
def test_the_overviews_calibration_row_is_an_error_and_the_slices_row_is_counted(served) -> None:
    got = _check_run(f"""
  checkRoute("audit");
  pending.shift().resolve({json.dumps(served["unread"][AUDIT])}); await tick(); await tick();
  Object.assign(out, {{state: entry("calib").state, detail: entry("calib").detail}});
  checkRoute("slices");
  pending.shift().resolve({json.dumps(served["unread"][SLICES])}); await tick(); await tick();
  out.slices = entry("slices").state;
""")
    assert got == {"state": "error", "detail": served["unread"][AUDIT]["unread_files"][0]["detail"], "slices": "counted"}
