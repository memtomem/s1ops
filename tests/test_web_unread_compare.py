"""Shadow records or judge grades that are there but cannot be read do not take down the Compare view:
each feeds one of its two reports, which is answered as without the file and says which file was not
read and why, while the other report stays as it is."""

from __future__ import annotations

import html as html_lib
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops import registry
from s1ops.demo import generate_workspace
from s1ops.web import app as web_app
from s1ops.web.app import create_app
from s1ops.web.projects import create_projects_app
from tests.test_web_overview import _check_run
from tests.test_web_render import _all_functions, _node
from tests.test_web_sheet import LOOPBACK
from tests.test_web_unread_policy import BREAKS, HOSTILE, _dangling, _get, _not_json, needs_node

URL = "/api/compare"
SHADOW, JUDGE = ("compare_records", "records_kev.jsonl"), ("judge_grades", "judge_grades.jsonl")
ZEROS = "every grade is 0; agreement needs grades on at least two levels"


@pytest.fixture(scope="module")
def demo(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("ws") / "w"
    generate_workspace(root)
    return root


@pytest.fixture
def root(demo: Path, tmp_path: Path) -> Path:
    shutil.copytree(demo, tmp_path / "w")
    return tmp_path / "w"


def _client(root: Path, **paths) -> TestClient:
    return TestClient(create_app(workspace_dir=root, **paths), raise_server_exceptions=False)


def _roles(d: dict) -> list[str]:
    return [u["role"] for u in d.get("unread_files", [])]


# --- the response ----------------------------------------------------------------------------


@pytest.mark.parametrize("role, name", [SHADOW, JUDGE])
@pytest.mark.parametrize("break_it", BREAKS)
def test_the_answer_is_the_one_without_the_file_and_names_it(root: Path, break_it, role: str, name: str) -> None:
    path = root / name
    client = _client(root)
    path.unlink()
    absent = client.get(URL).json()
    break_it(path)
    r = _get(client, URL, path)
    assert r.status_code == 200, r.text
    got = r.json()
    (entry,) = got.pop("unread_files")
    assert entry.keys() == {"role", "file", "detail"}
    assert (entry["role"], entry["file"]) == (role, str(path)) and entry["detail"].startswith(f"{path}: ")
    assert got == absent
    # The report over the other file is there.
    assert (got["judge"] is not None) if role == SHADOW[0] else got["shadow"]["questions"]


def test_both_files_are_named_the_shadow_first(root: Path) -> None:
    for _, name in (JUDGE, SHADOW):
        _not_json(root / name)
    d = _client(root).get(URL).json()
    assert _roles(d) == [SHADOW[0], JUDGE[0]]
    assert d["shadow"] == {"questions": []} and d["judge"] is None


@pytest.mark.parametrize("role, name", [SHADOW, JUDGE])
def test_a_workspace_whose_files_are_read_has_no_such_key(root: Path, role: str, name: str) -> None:
    client = _client(root)
    d = client.get(URL).json()
    assert d.keys() == {"shadow", "judge"} and d["shadow"]["questions"] and d["judge"]["overall"]
    for state in ("empty", "absent"):
        (root / name).write_text("", encoding="utf-8") if state == "empty" else (root / name).unlink()
        r = client.get(URL)
        assert r.status_code == 200 and r.json().keys() == {"shadow", "judge"}, state
        if role == JUDGE[0]:
            assert r.json()["judge"] is None
        elif state == "empty":  # read, with nothing to pair: not the answer of no file
            assert r.json()["shadow"]["shared_pairs"] == 0
        else:
            assert r.json()["shadow"] == {"questions": []}


@pytest.mark.parametrize("text, reason", [
    ('{"judge": 0, "human": 0}\n' * 2, ZEROS),
    ('{"judge": 2, "human": 1}\n{"judge": 2}\n', "row 2: 'judge' and 'human' must be non-negative integers"),
    ("[]", None),
    ('{"judge": 2, "human": 2}\n' * 2, None),
], ids=["zeros", "bad-row", "empty-array", "one-positive-grade"])
def test_grades_that_cannot_be_scored_are_an_unread_file(root: Path, text: str, reason: str | None) -> None:
    path = root / JUDGE[1]
    path.write_text(text, encoding="utf-8")
    d = _client(root).get(URL).json()
    expected = [] if reason is None else [{"role": JUDGE[0], "file": str(path), "detail": f"{path}: {reason}"}]
    assert d.get("unread_files", []) == expected and d["shadow"]["questions"]
    if text.startswith("{") and reason is None:
        assert d["judge"]["overall"]["weighted_kappa"] is None


@pytest.mark.parametrize("break_shadow", [_not_json, lambda path: (path.unlink(), _dangling(path)), lambda path: None], ids=["malformed", "dangling", "read"])
def test_a_broken_records_file_is_refused_whatever_the_shadow_is(root: Path, break_shadow) -> None:
    records = root / "records.jsonl"
    _not_json(records)
    break_shadow(root / SHADOW[1])
    r = _client(root).get(URL)
    assert r.status_code == 400 and r.json()["detail"].startswith(f"{records}: "), r.text


def test_the_records_are_read_only_beside_a_shadow_file(root: Path) -> None:
    _not_json(root / "records.jsonl")
    (root / SHADOW[1]).unlink()
    r = _client(root).get(URL)
    assert r.status_code == 200 and "unread_files" not in r.json() and r.json()["judge"]


def test_records_that_cannot_be_inspected_are_refused_without_a_shadow_too(root: Path) -> None:
    for name in ("records.jsonl", SHADOW[1]):
        (root / name).unlink()
    _dangling(root / "records.jsonl")
    r = _client(root).get(URL)
    assert r.status_code == 400 and r.json()["detail"] == f"{root / 'records.jsonl'}: cannot read: dangling symbolic link"


@pytest.mark.parametrize("break_shadow", [_not_json, _dangling])
def test_the_shadow_is_not_read_without_records(root: Path, break_shadow) -> None:
    (root / "records.jsonl").unlink()
    (root / SHADOW[1]).unlink()
    break_shadow(root / SHADOW[1])
    r = _client(root).get(URL)
    assert r.status_code == 200 and "unread_files" not in r.json() and r.json()["judge"]


def test_one_broken_file_as_both_records_and_shadow_is_refused(root: Path) -> None:
    records = root / "records.jsonl"
    _not_json(records)
    r = _client(root, compare_records_path=records).get(URL)
    assert r.status_code == 400 and r.json()["detail"].startswith(f"{records}: ")


def test_one_broken_file_as_shadow_and_grades_is_named_for_each(root: Path) -> None:
    path = root / JUDGE[1]
    d = _client(root, compare_records_path=path).get(URL).json()  # grades read, but no records
    assert _roles(d) == [SHADOW[0]] and d["judge"]
    _not_json(path)
    d = _client(root, compare_records_path=path).get(URL).json()
    assert _roles(d) == [SHADOW[0], JUDGE[0]] and {u["file"] for u in d["unread_files"]} == {str(path)}


@pytest.mark.parametrize("change", ["repeated", "two-models"])
def test_a_pair_that_cannot_be_compared_is_still_refused(root: Path, change: str) -> None:
    path = root / SHADOW[1]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows = [*rows, rows[0]] if change == "repeated" else [{**rows[0], "model_served": "other"}, *rows[1:]]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    r = _client(root).get(URL)
    assert r.status_code == 400 and r.json()["detail"].startswith("records.jsonl vs records_kev.jsonl: ")


@pytest.mark.parametrize("exc", [ValueError, OSError])
@pytest.mark.parametrize("target", ["compare_records", "grade_row_problem", "judge_agreement", "judge_by_criterion"])
def test_a_bug_in_a_check_or_a_computation_is_not_an_unread_file(root: Path, monkeypatch, target: str, exc) -> None:
    def bug(*args, **kwargs):
        raise exc("a bug")

    monkeypatch.setattr(web_app, target, bug)
    assert _client(root).get(URL).status_code == 500


def test_a_project_of_a_registry_answers_the_same(root: Path, tmp_path: Path) -> None:
    for _, name in (SHADOW, JUDGE):
        _not_json(root / name)
    db = tmp_path / "projects.db"
    registry.init_registry(db)
    project = registry.add_project(db, "alpha", str(root))
    r = TestClient(create_projects_app(db), **LOOPBACK).get(f"/p/{project.id}{URL}")
    assert r.status_code == 200 and r.json() == _client(root).get(URL).json() and len(_roles(r.json())) == 2


# --- the page --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def served(demo: Path, tmp_path_factory) -> dict[str, dict]:
    def answer(tag: str, *broken: str, absent: str = "") -> dict:
        root = tmp_path_factory.mktemp(tag) / "w"
        shutil.copytree(demo, root)
        for name in broken:
            _not_json(root / name)
        if absent:
            (root / absent).unlink()
        return _client(root).get(URL).json()

    return {
        "read": answer("read"), "shadow": answer("shadow", SHADOW[1]), "judge": answer("judge", JUDGE[1]),
        "both": answer("both", SHADOW[1], JUDGE[1]), "shadow_no_judge": answer("sj", SHADOW[1], absent=JUDGE[1]),
        "judge_no_shadow": answer("js", JUDGE[1], absent=SHADOW[1]),
    }


BADGE = {"en": "FILE NOT READ", "ko": "파일을 읽지 못함"}
WITHOUT = {
    "en": {"shadow": "The two models are not compared.", "judge": "The judge audit is not shown."},
    "ko": {"shadow": "두 모델을 비교하지 못했습니다.", "judge": "평가자 감사를 표시하지 못했습니다."},
}
FILTER_NOTE = "the question filter does not apply to it"


def _load(d: dict, language: str = "en", cq: str = "") -> dict:
    return _node(f"""
const els = {{}};
const document = {{getElementById: id => (els[id] ??= {{innerHTML: ""}})}};
const fetchJson = async () => ({json.dumps(d)});
{_all_functions()}
uiText.language = {json.dumps(language)};
loadCompare({{cq: () => {json.dumps(cq)}}}).then(outcome => process.stdout.write(JSON.stringify({{
  outcome: outcome ?? null, html: els["compare-container"].innerHTML}})));
""")


@needs_node
@pytest.mark.parametrize("language", ["en", "ko"])
@pytest.mark.parametrize("case, cards, tables", [
    ("read", [], ["compare-questions-table", "compare-judge-table"]),
    ("shadow", ["shadow"], ["compare-judge-table"]),
    ("judge", ["judge"], ["compare-questions-table"]),
    ("both", ["shadow", "judge"], []),
    ("shadow_no_judge", ["shadow"], []),
    ("judge_no_shadow", ["judge"], []),
])
def test_a_card_stands_where_the_report_would(served, language: str, case: str, cards: list[str], tables: list[str]) -> None:
    got = _load(served[case], language)
    html, words = got["html"], WITHOUT[language]
    assert html.count(BADGE[language]) == len(cards)
    assert [k for k in ("shadow", "judge") if words[k] in html] == cards
    assert [t for t in ("compare-questions-table", "compare-judge-table") if t in html] == tables
    # In the order of the reports, and never the words for no file at all.
    order = [html.index(words["shadow"] if "shadow" in cards else "compare-questions-table"),
             html.index(words["judge"] if "judge" in cards else "compare-judge-table")] if len(cards) + len(tables) == 2 else [0, 1]
    assert order == sorted(order)
    assert ("No shadow comparison records" if language == "en" else "섀도 비교 기록이나") not in html
    if cards:
        names = ", ".join({"shadow": SHADOW, "judge": JUDGE}[c][1] for c in cards)
        assert got["outcome"]["partial"].endswith(names)
    else:
        assert got["outcome"] is None


@needs_node
def test_a_chosen_question_is_missing_only_from_a_comparison_that_was_made(served) -> None:
    html = {k: _load(served[k], cq="q-another")["html"] for k in ("read", "shadow", "judge", "both")}
    assert {k: "No question q-another" in h for k, h in html.items()} == {"read": True, "shadow": False, "judge": True, "both": False}
    # The note is about an audit that is shown, not about its card.
    assert {k: FILTER_NOTE in h for k, h in html.items()} == {"read": True, "shadow": True, "judge": False, "both": False}


@needs_node
@pytest.mark.parametrize("language, words", [("en", "This view may be incomplete without it."), ("ko", "이 파일이 없어 화면이 불완전할 수 있습니다.")])
def test_a_file_the_page_does_not_know_is_a_card_and_not_an_empty_view(language: str, words: str) -> None:
    d = {"shadow": {"questions": []}, "judge": None, "unread_files": [{"role": "another", "file": "/w/x", "detail": f"/w/x: {HOSTILE}"}]}
    html = _load(d, language)["html"]
    assert html.count(BADGE[language]) == 1 and words in html and "<img" not in html and "next-steps" not in html


@needs_node
def test_no_table_is_registered_for_an_unread_file(served) -> None:
    def ids(d: dict) -> list[str]:
        return _node(f"const d = {json.dumps(d)};\n{_all_functions()}\nprocess.stdout.write(JSON.stringify(Object.keys(compareTables(d))));")

    read, shadow, judge = (ids(served[k]) for k in ("read", "shadow", "judge"))
    assert shadow == ["compare:judge"] and judge == [i for i in read if i != "compare:judge"] and ids(served["both"]) == []


@needs_node
def test_the_servers_sentences_are_shown_as_text_each_in_its_card(served) -> None:
    d = json.loads(json.dumps(served["both"]))
    for i, u in enumerate(d["unread_files"]):
        u.update(detail=f"{i}{HOSTILE}", file=f"/w/{i}{HOSTILE}")
    html = _load(d)["html"]
    assert "<img" not in html
    for i, key in enumerate(("shadow", "judge")):
        text = html_lib.escape(f"{i}{HOSTILE}", quote=True).replace("&#x27;", "&#39;")
        assert f'</span> {text}</div><div class="sub">{WITHOUT["en"][key]}' in html


# --- the overview ----------------------------------------------------------------------------

LABELS = {
    language: _node(f'{_all_functions()}\nuiText.language = "{language}"; process.stdout.write(JSON.stringify(Object.fromEntries('
                    'overviewRows().map(r => [r.row, uiText(r.name, overviewViewLabels()[r.name])]))));') if shutil.which("node") else {}
    for language in ("en", "ko")
}
NUMBERS = ["attention", "warnings", "ok", "other", "n_items"]
STATUS = f"""
  const status = () => {{
    const rows = overviewTables()["overview-views"].rows;
    return Object.fromEntries(["compare", "judge"].map(k => {{
      const r = rows.find(x => x.row === k);
      return [k, {{state: r.state, detail: r.detail, retrying: r.retrying, numbers: {json.dumps(NUMBERS)}.map(n => r[n])}}];
    }}));
  }};
  const answer = async d => {{ checkRoute("compare"); out.during = status(); pending.shift().resolve(d); await tick(); await tick(); }};
"""


def _overview(d: dict[str, dict], steps: str) -> dict:
    return _check_run(f"const d = {json.dumps(d)};\n{STATUS}\n{steps}")


def _reason(d: dict, role: str) -> str:
    return next(u["detail"] for u in d["unread_files"] if u["role"] == role)


@needs_node
@pytest.mark.parametrize("case, compare, judge", [
    ("read", "counted", "counted"), ("shadow", "error", "counted"), ("judge", "counted", "error"),
    ("both", "error", "error"), ("shadow_no_judge", "error", "nodata"), ("judge_no_shadow", "nodata", "error"),
])
def test_only_the_row_of_the_unread_file_is_an_error(served, case: str, compare: str, judge: str) -> None:
    got = _overview(served, f"""
  await answer(d.read); out.read = status();
  await answer(d.{case}); out.en = status(); out.said = el("check-announcement").textContent;
  uiText.language = "ko"; out.ko = status(); el("check-announcement").textContent = "";
  await answer(d.{case}); out.koSaid = el("check-announcement").textContent;
""")
    states = {"compare": compare, "judge": judge}
    assert {k: v["state"] for k, v in got["en"].items()} == states
    for row, role in (("compare", SHADOW[0]), ("judge", JUDGE[0])):
        if states[row] == "error":
            why = _reason(served[case], role)
            # The server's sentence in either language, and nothing of the answer without the file.
            assert got["en"][row]["detail"] == got["ko"][row]["detail"] == why
            assert got["en"][row]["numbers"] == [None] * len(NUMBERS)
            assert f"{LABELS['en'][row]}: Error. {why}" in got["said"] and f"{LABELS['ko'][row]}: 오류. {why}" in got["koSaid"]
        elif states[row] == "counted":
            assert got["en"][row] == got["read"][row]
    assert "No judge grades" not in got["said"] or judge == "nodata"


@needs_node
def test_a_file_that_is_read_again_clears_only_its_row(served) -> None:
    got = _overview(served, """
  await answer(d.shadow); await answer(d.judge); out.swapped = status(); out.swappedDuring = out.during;
  await answer(d.read); out.read = status(); out.readDuring = out.during;
""")
    assert [got["swapped"][r]["state"] for r in ("compare", "judge")] == ["counted", "error"]
    assert [got["swappedDuring"][r]["retrying"] for r in ("compare", "judge")] == [True, False]
    assert [got["readDuring"][r]["retrying"] for r in ("compare", "judge")] == [False, True]
    assert [got["read"][r]["state"] for r in ("compare", "judge")] == ["counted", "counted"]


@needs_node
@pytest.mark.parametrize("role", ["another", "toString"])
@pytest.mark.parametrize("beside", [False, True])
def test_a_file_the_page_does_not_know_is_an_error_of_both_rows(served, role: str, beside: bool) -> None:
    d = json.loads(json.dumps(served["judge"] if beside else served["read"]))
    d.setdefault("unread_files", []).append({"role": role, "file": "/w/x", "detail": "/w/x: bad"})
    got = _overview({"d": d}, "  await answer(d.d); out.s = status();")
    assert {k: (v["state"], v["detail"]) for k, v in got["s"].items()} == dict.fromkeys(("compare", "judge"), ("error", "/w/x: bad"))
