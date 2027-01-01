"""A policy file that is there but cannot be read does not take down the views that work without
one: the simulator, the drift view and the checkpoint view are computed as with no policy file, and
say which file was not read and why. `/api/drift` keeps its 400, as `s1 drift` refuses the file."""

from __future__ import annotations

import html as html_lib
import json
import os
import shutil
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from s1ops import registry
from s1ops.demo import generate_workspace
from s1ops.web.app import _optional, create_app, tuned_policy_name
from s1ops.web.projects import create_projects_app
from tests.test_web_harness import _INPUTS
from tests.test_web_inspect_files import _get_with_fifo_guard
from tests.test_web_overview import _check_run
from tests.test_web_render import _all_functions, _node
from tests.test_web_sheet import LOOPBACK

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the page's functions")

ROUTES = ("/api/simulate-policy", "/api/drift/histograms", "/api/checkpoints")
HOSTILE = "\"'><img src=x onerror=alert(1)>"


@pytest.fixture(scope="module")
def demo(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("ws") / "w"
    generate_workspace(root)
    return root


@pytest.fixture
def root(demo: Path, tmp_path: Path) -> Path:
    shutil.copytree(demo, tmp_path / "w")
    return tmp_path / "w"


def _not_json(path: Path) -> None:
    path.write_text("{not json", encoding="utf-8")


def _wrong_schema(path: Path) -> None:
    path.write_text(json.dumps({"schema": "s1-policy/1", "policies": [{"question_id": 1}]}), encoding="utf-8")


def _directory(path: Path) -> None:
    path.mkdir()


def _dangling(path: Path) -> None:
    path.symlink_to(path.with_name("gone"))


def _loop(path: Path) -> None:
    other = path.with_name(path.name + ".other")
    path.symlink_to(other)
    other.symlink_to(path)


def _fifo(path: Path) -> None:
    os.mkfifo(path)


BREAKS = [_not_json, _wrong_schema, _directory, _dangling, _loop, _fifo]


def _get(client: TestClient, url: str, fifo: Path):
    return _get_with_fifo_guard(client, url, fifo)


@pytest.mark.parametrize("break_it", BREAKS)
def test_each_view_is_the_one_without_a_policy_file_and_names_the_unread_one(root: Path, break_it) -> None:
    policy = root / "policy.json"
    policy.unlink()
    client = TestClient(create_app(workspace_dir=root))
    absent = {url: client.get(url).json() for url in ROUTES}
    break_it(policy)
    refused = _get(client, "/api/drift", policy)
    assert refused.status_code == 400 and refused.json()["detail"].startswith(f"{policy}: ")
    unread = [{"role": "policy", "file": str(policy), "detail": refused.json()["detail"]}]
    for url in ROUTES:
        r = _get(client, url, policy)
        assert r.status_code == 200, (url, r.text)
        got = r.json()
        assert got.pop("unread_files") == unread, url
        want = absent[url]
        if url == "/api/simulate-policy":
            # With no policy file the page says the copied command's policy is read next; with an
            # unread one that is unknown, since the file may hold this group's policy.
            assert want["display"]["tuned_policy_is_read"] is True and got["display"]["tuned_policy_is_read"] is False
            got["display"]["tuned_policy_is_read"] = True
        assert got == want, url
    assert absent["/api/checkpoints"]["display"]["files"]["policy"] is None


def test_a_workspace_whose_files_are_read_has_no_such_key(root: Path) -> None:
    client = TestClient(create_app(workspace_dir=root))
    for state in ("read", "absent"):
        for url in ROUTES:
            r = client.get(url)
            assert r.status_code == 200 and "unread_files" not in r.json(), (state, url)
        (root / "policy.json").unlink(missing_ok=True)


def test_only_a_400_of_the_read_is_taken_as_unread(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    path.write_text("{}", encoding="utf-8")

    def refuses(status: int):
        def load(_path: Path) -> None:
            raise HTTPException(status_code=status, detail="d")
        return load

    assert _optional(path, refuses(400), "policy") == (None, {"role": "policy", "file": str(path), "detail": "d"})
    with pytest.raises(HTTPException) as caught:
        _optional(path, refuses(503), "policy")
    assert caught.value.status_code == 503
    with pytest.raises(ZeroDivisionError):  # a bug in a loader stays a 500
        _optional(path, lambda _path: 1 / 0, "policy")


def _tuned_file(root: Path) -> Path:
    group = TestClient(create_app(workspace_dir=root)).get("/api/simulate-policy").json()["group"]
    return root / tuned_policy_name(group["question_id"], group["model_served"])


def test_the_tuned_file_is_not_shown_in_place_of_an_unread_policy_file(root: Path) -> None:
    tuned = _tuned_file(root)
    shutil.copy(root / "policy.json", tuned)
    client = TestClient(create_app(workspace_dir=root))
    (root / "policy.json").unlink()
    assert client.get("/api/simulate-policy").json()["current_policy"]["file"] == tuned.name
    _not_json(root / "policy.json")
    d = client.get("/api/simulate-policy").json()
    assert d["current_policy"] is None and d["unread_files"][0]["file"] == str(root / "policy.json")
    assert d["display"]["tuned_policy_is_read"] is False


@pytest.mark.parametrize("main", ["absent", "unread"])
@pytest.mark.parametrize("break_it", BREAKS)
def test_an_unreadable_tuned_file_stays_a_400(root: Path, main: str, break_it) -> None:
    # The file the copied command writes: refused whole, also when the policy file was not read and
    # nothing of the tuned file would be shown.
    tuned = _tuned_file(root)
    (root / "policy.json").unlink()
    if main == "unread":
        _not_json(root / "policy.json")
    break_it(tuned)
    r = _get(TestClient(create_app(workspace_dir=root)), "/api/simulate-policy", tuned)
    assert r.status_code == 400 and r.json()["detail"].startswith(f"{tuned}: ")


@pytest.mark.parametrize("how", ["hard link", "symbolic link"])
def test_a_tuned_file_that_is_the_records_stays_a_400_under_an_unread_policy_file(root: Path, how: str) -> None:
    # The copied command would write over the records through it: refused as with no policy file.
    tuned = _tuned_file(root)
    _not_json(root / "policy.json")
    if how == "hard link":
        os.link(root / "records.jsonl", tuned)
    else:
        tuned.symlink_to(root / "records.jsonl")
    r = TestClient(create_app(workspace_dir=root)).get("/api/simulate-policy")
    assert r.status_code == 400 and r.json()["detail"].startswith(f"{tuned}: ")


def test_an_explicit_policy_file_that_cannot_be_read_is_named(root: Path, tmp_path: Path) -> None:
    chosen = tmp_path / "chosen.json"
    _not_json(chosen)
    shutil.copy(root / "policy.json", _tuned_file(root))  # readable, and not shown: the explicit file comes first
    d = TestClient(create_app(workspace_dir=root, policy_path=chosen)).get("/api/simulate-policy").json()
    assert d["current_policy"] is None and [u["file"] for u in d["unread_files"]] == [str(chosen)]


@pytest.mark.parametrize("how", ["name", "symbolic link", "hard link"])
@pytest.mark.parametrize("break_it", BREAKS)
def test_an_unread_explicit_policy_file_that_the_command_would_write_stays_a_400(root: Path, tmp_path: Path, how: str, break_it) -> None:
    # As before this view answered without a policy: the command is never offered over a file it
    # could not replace (a FIFO would block it) or one that was refused as the explicit policy.
    tuned = _tuned_file(root)
    break_it(tuned)
    chosen = tuned
    if how != "name":
        if how == "hard link" and not tuned.is_file():
            pytest.skip("only a regular file has a hard link")
        chosen = tmp_path / "chosen.json"
        os.link(tuned, chosen) if how == "hard link" else chosen.symlink_to(tuned)
    r = _get(TestClient(create_app(workspace_dir=root, policy_path=chosen)), "/api/simulate-policy", tuned)
    assert r.status_code == 400 and r.json()["detail"].startswith(f"{tuned}: ")


def test_a_fifo_where_the_command_writes_is_a_400_under_an_unread_explicit_policy_file(root: Path, tmp_path: Path) -> None:
    chosen, tuned = tmp_path / "chosen.json", _tuned_file(root)
    _not_json(chosen)
    _fifo(tuned)
    r = _get(TestClient(create_app(workspace_dir=root, policy_path=chosen)), "/api/simulate-policy", tuned)
    assert r.status_code == 400 and r.json()["detail"] == f"{tuned}: not a regular file"


def test_a_project_of_a_registry_answers_the_same(root: Path, tmp_path: Path) -> None:
    db = tmp_path / "projects.db"
    registry.init_registry(db)
    registry.add_project(db, "alpha", str(root))
    _not_json(root / "policy.json")
    alone = TestClient(create_app(workspace_dir=root)).get("/api/checkpoints")
    mine = TestClient(create_projects_app(db), **LOOPBACK).get("/p/1/api/checkpoints")
    assert (mine.status_code, mine.json()) == (200, alone.json()) and mine.json()["unread_files"]


# ---- the page ----


@pytest.fixture(scope="module")
def served(demo: Path, tmp_path_factory) -> dict[str, dict]:
    """The three responses over an unread policy file, the same three with no policy file, and the
    refusal `/api/drift` makes."""
    root = tmp_path_factory.mktemp("page") / "w"
    shutil.copytree(demo, root)
    client = TestClient(create_app(workspace_dir=root))
    (root / "policy.json").unlink()
    absent = {url: client.get(url).json() for url in ROUTES}
    _not_json(root / "policy.json")
    return {"unread": {url: client.get(url).json() for url in ROUTES}, "absent": absent,
            "detail": client.get("/api/drift").json()["detail"]}


def _load(loader: str, routes: dict[str, dict], language: str = "en") -> dict:
    """Run `loader` over `routes`: the HTML it wrote and what it returned."""
    js = f"""
let policySeq = 0;
let GROUPS = [];
let viewData = {{}}, TSTATE = {{}};
const els = {{}};
const inputs = {json.dumps(_INPUTS)};
const el = id => (els[id] ??= {{value: inputs[id] ?? "", textContent: "", innerHTML: "", style: {{}}}});
const document = {{getElementById: el, querySelectorAll: () => []}};
const routes = {json.dumps(routes)};
const fetchJson = async url => routes[url.split("?")[0]];
{_all_functions()}
uiText.language = "{language}";
{loader}().then(outcome => process.stdout.write(JSON.stringify({{html: Object.values(els).map(e => e.innerHTML).join(""), outcome: outcome ?? null}})));
"""
    return _node(js)


VIEWS = {"/api/simulate-policy": "loadPolicy", "/api/drift/histograms": "loadDrift", "/api/checkpoints": "loadCheckpoints"}
# What each view says of a workspace without a policy, which an unread one must not be taken for.
UNREAD_WORDS = {
    "/api/simulate-policy": ["unknown whether there is a current policy for this group", "이 그룹의 현재 정책이 있는지 알 수 없습니다"],
    "/api/drift/histograms": ["Policy file not read", "정책 파일을 읽지 못함</span>"],
    "/api/checkpoints": ["unknown whether it holds a policy for this model", "이 모델의 정책이 있는지 알 수 없습니다"],
}
ABSENT_WORDS = {
    "/api/simulate-policy": ["No policy file was read", "정책 파일이 없어"],
    "/api/drift/histograms": ["No policy for this group", "그룹 정책 없음"],
    "/api/checkpoints": [],
}


@needs_node
@pytest.mark.parametrize("url", ROUTES)
@pytest.mark.parametrize("language", ["en", "ko"])
def test_a_view_leads_with_the_unread_file_and_never_says_there_is_none(served, url, language) -> None:
    got = _load(VIEWS[url], {url: served["unread"][url]}, language)
    badge = "FILE NOT READ" if language == "en" else "파일을 읽지 못함"
    assert got["html"].lstrip().startswith(f'<div class="card"><div><span class="badge badge-warn">{badge}</span> ')
    assert got["html"].count(f'<div class="card"><div><span class="badge badge-warn">{badge}</span> ') == 1
    for words in ABSENT_WORDS[url]:
        assert words not in got["html"], words
    assert UNREAD_WORDS[url][language == "ko"] in got["html"]
    assert UNREAD_WORDS[url][language == "ko"] not in _load(VIEWS[url], {url: served["absent"][url]}, language)["html"]
    # The status line says the view is partial and names the file.
    assert set(got["outcome"]) == {"partial"} and got["outcome"]["partial"].endswith(": policy.json" if language == "en" else " policy.json")
    # Without a policy file: no card, the usual status, and the words for none.
    plain = _load(VIEWS[url], {url: served["absent"][url]}, language)
    assert f">{badge}</span>" not in plain["html"] and plain["outcome"] is None
    assert any(words in plain["html"] for words in ABSENT_WORDS[url]) or not ABSENT_WORDS[url]


# Markup, an escaped lone surrogate as the reader's refusal spells one, and a directional override,
# which `esc()` shows as its escape, as it does in an error card (the same sentence).
SENTENCES = [HOSTILE, "policy.json: \\ud800 <b>", "policy.json: \u202e<i>gnp.exe"]


def _shown(sentence: str) -> str:
    """The sentence as the page shows it: markup escaped, a directional control as its escape."""
    return html_lib.escape(sentence.replace(chr(0x202E), "\\u202e"), quote=True).replace("&#x27;", "&#39;")


@needs_node
@pytest.mark.parametrize("url", ROUTES)
@pytest.mark.parametrize("sentence", SENTENCES)
def test_the_servers_sentence_is_shown_as_text(served, url, sentence) -> None:
    d = json.loads(json.dumps(served["unread"][url]))
    d["unread_files"][0].update(detail=sentence, file="/w/" + HOSTILE)
    got = _load(VIEWS[url], {url: d})
    assert "<img" not in got["html"] and "<b>" not in got["html"] and "<i>" not in got["html"]
    assert f'badge-warn">FILE NOT READ</span> {_shown(sentence)}</div>' in got["html"] and chr(0x202E) not in got["html"]
    # The status line is text (`textContent`), and holds the file's name alone.
    assert got["outcome"]["partial"].endswith(": " + HOSTILE.rsplit("/", 1)[-1])


@needs_node
def test_the_status_line_stays_short_for_a_policy_file_refused_row_by_row(root: Path) -> None:
    doc = json.loads((root / "policy.json").read_text(encoding="utf-8"))
    doc["policies"] = [{"question_id": i} for i in range(300)]
    (root / "policy.json").write_text(json.dumps(doc), encoding="utf-8")
    d = TestClient(create_app(workspace_dir=root)).get("/api/checkpoints").json()
    assert len(d["unread_files"][0]["detail"]) > 10_000
    got = _load("loadCheckpoints", {"/api/checkpoints": d})
    assert got["outcome"] == {"partial": "Partially loaded Checkpoints. Not read: policy.json"}
    assert html_lib.escape(d["unread_files"][0]["detail"], quote=True).replace("&#x27;", "&#39;") in got["html"]


@needs_node
@pytest.mark.parametrize("language", ["en", "ko"])
def test_a_chosen_checkpoints_card_says_the_policy_file_was_not_read(served, language) -> None:
    d = served["unread"]["/api/checkpoints"]
    name = d["checkpoints"][0]["checkpoint"]
    words = "unknown whether it holds a policy for this model" if language == "en" else "이 모델의 정책이 있는지 알 수 없습니다"
    code = f"uiText.language = {json.dumps(language)}; process.stdout.write(JSON.stringify(renderCheckpoints(d, {json.dumps(name)}, {{tstate: {{}}}})));"
    run = lambda d: _node(f"const d = {json.dumps(d)};\n{_all_functions()}\n{code}")
    html = run(d)
    card = html[html.index("<h3 tabindex"):]
    assert card.count(words) == 1
    assert words not in run(served["absent"]["/api/checkpoints"])


@needs_node
def test_an_entry_that_is_not_one_is_not_shown(served) -> None:
    url = "/api/checkpoints"
    for entries in ("policy.json", [None, "x", {"role": "policy"}, {"role": "policy", "detail": 3}], {"0": {"role": "policy", "detail": "x"}}):
        got = _load(VIEWS[url], {url: {**served["unread"][url], "unread_files": entries}})
        assert "FILE NOT READ" not in got["html"] and got["outcome"] is None, entries


@needs_node
def test_the_checkpoint_table_counts_no_policies_where_the_file_is_unread(served) -> None:
    code = "(() => { const t = checkpointsTable(d); return {rows: t.rows.map(r => r.policies), json: JSON.parse(toJsonRows(t.spec, t.rows)).map(r => 'policies' in r ? r.policies : 'no key')}; })()"
    run = lambda d: _node(f"const d = {json.dumps(d)};\n{_all_functions()}\nprocess.stdout.write(JSON.stringify({code}));")
    unread, absent = run(served["unread"]["/api/checkpoints"]), run(served["absent"]["/api/checkpoints"])
    assert unread["rows"] and set(unread["rows"]) == {None} and set(unread["json"]) == {None}
    assert set(absent["rows"]) == {0} and set(absent["json"]) == {0}


@needs_node
def test_the_drift_exports_say_the_policy_file_was_not_read(served) -> None:
    code = """(() => { const out = {};
      for (const [id, t] of Object.entries(driftTables(d, {tstate: {}}))) {
        if (!id.startsWith("drift:questions") && !id.startsWith("drift:metrics:")) continue;
        const lines = toCsv(t.spec, t.rows).split("\\r\\n").filter(Boolean), rows = JSON.parse(toJsonRows(t.spec, t.rows));
        const at = lines[0].split(",").indexOf("policy_file");
        out[id] = {header: lines[0].split(","), json: rows.map(r => r.policy_file), keyed: rows.map(r => "policy_file" in r),
                   cells: at < 0 ? null : lines.slice(1).map(l => l.split(",")[at]),
                   shown: t.spec.columns.filter(c => !c.exportOnly).map(c => c.key)};
      }
      return out; })()"""
    run = lambda d: _node(f"const d = {json.dumps(d)};\n{_all_functions()}\nprocess.stdout.write(JSON.stringify({code}));")
    unread, absent = run(served["unread"]["/api/drift/histograms"]), run(served["absent"]["/api/drift/histograms"])
    assert len(unread) >= 2 and unread.keys() == absent.keys()
    for table_id, t in unread.items():
        assert t["header"].count("policy_file") == 1 and t["json"] and set(t["json"]) == {"not read"}, table_id
        assert "policy_file" not in t["shown"], table_id
        # A report whose policy file was read or is absent exports what it did before.
        assert absent[table_id]["header"] == [c for c in t["header"] if c != "policy_file"], table_id
        assert set(t["cells"]) == {"not read"} and len(t["cells"]) == len(t["json"]) and set(t["keyed"]) == {True}, table_id
        assert absent[table_id]["cells"] is None and set(absent[table_id]["keyed"]) == {False}, table_id


@needs_node
def test_the_overview_counts_no_report_that_left_a_file_unread(served) -> None:
    got = _check_run(f"""
  checkRoute("checkpoints");
  pending.shift().resolve({json.dumps(served["unread"]["/api/checkpoints"])}); await tick(); await tick();
  const e = entry("checkpoints");
  const rows = overviewTables()["overview-views"].rows;
  const row = rows.find(r => r.row === "checkpoints");
  Object.assign(out, {{state: e.state, detail: e.detail, kind: e.kind, attention: row.attention, ok: row.ok, issues: overviewIssues(rows)}});
  checkRoute("checkpoints");
  pending.shift().resolve({json.dumps(served["absent"]["/api/checkpoints"])}); await tick(); await tick();
  out.absent = entry("checkpoints").state;
""")
    assert (got["state"], got["detail"], got["kind"]) == ("error", served["detail"], "input")
    assert got["attention"] is None and got["ok"] is None
    assert "policy.json" in json.dumps(got["issues"])
    assert got["absent"] == "counted"
