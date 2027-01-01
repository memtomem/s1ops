"""Web workbench robustness: a malformed workspace file is HTTP 400 naming the file, or, for a file the
view works without, is named under `unread_files` (a questions file: a JL000 finding); optional files
stay optional."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops.cli import main as cli_main
from s1ops.demo import generate_workspace
from s1ops.web.app import STATIC_DIR, create_app

HOSTILE = "<img src=x onerror=alert(1)>"

# Server fields that carry identifiers or free text from workspace files.
_TEXT_FIELDS = (
    "question_id", "model_served", "primitive", "item_id", "dataset", "label", "predicted",
    "slice", "feature", "message", "fix", "rule", "question", "probe_question", "band",
    "primary_model", "shadow_model", "status", "method", "direction", "null_kind",
    "inverse_source", "direction_after", "metric", "series", "lane", "caption",
    "title", "evidence", "criterion", "primary_pred", "shadow_pred",
    "checkpoint", "trainrun_id", "path", "file", "split", "created_at", "sha256", "first_trained_hit",
    "state", "header", "answer", "file_name", "slug", "workspace_path", "tune_command", "container_command", "tune_python",
)
_SAFE_INTERPOLATIONS = {
    "res.status",  # numeric HTTP status, only ever reaches the page via showError's esc()
}


def _statement_before(script: str, pos: int) -> str:
    """The statement an interpolation at `pos` belongs to, up to it."""
    start = max(script.rfind(";", 0, pos), script.rfind("{\n", 0, pos), script.rfind("}\n", 0, pos))
    return script[start + 1:pos]


def _leaks(script: str) -> list[str]:
    """Interpolations naming a server text field without esc() or escAttr(). One in a `.textContent =`
    assignment is text, never markup, so it is exempt there and nowhere else."""
    leaks = []
    for m in re.finditer(r"\$\{([^{}]*)\}", script):
        e = m.group(1)
        if "esc(" in e or "escAttr(" in e or e.strip() in _SAFE_INTERPOLATIONS or ".textContent =" in _statement_before(script, m.start()):
            continue
        if any(re.search(rf"\.{f}\b", e) for f in _TEXT_FIELDS):
            leaks.append(e)
    return leaks


@pytest.fixture
def ws(tmp_path: Path) -> dict[str, str]:
    return generate_workspace(tmp_path / "ws")


def _client(ws: dict[str, str]) -> TestClient:
    return TestClient(create_app(workspace_dir=Path(ws["records"]).parent))


def _break_line(path: str, line_no: int, text: str = "{not json") -> None:
    lines = Path(path).read_text().splitlines()
    lines[line_no - 1] = text
    Path(path).write_text("\n".join(lines) + "\n")


def test_web_malformed_records_returns_400(ws) -> None:
    _break_line(ws["records"], 3)
    r = _client(ws).get("/api/audit?n_boot=20")
    assert r.status_code == 400
    assert "records.jsonl" in r.json()["detail"]
    assert "line 3" in r.json()["detail"]


def test_web_duplicate_record_returns_400(ws) -> None:
    lines = Path(ws["records"]).read_text().splitlines()
    Path(ws["records"]).write_text("\n".join(lines + [lines[0]]) + "\n")
    client = _client(ws)
    for url in ("/api/audit?n_boot=20", "/api/simulate-policy"):
        r = client.get(url)
        assert r.status_code == 400, url
        assert "appears twice" in r.json()["detail"]


def test_web_malformed_probe_is_named_and_canary_returns_400(ws) -> None:
    _break_line(ws["probe_records"], 2)
    _break_line(ws["records_canary"], 5)
    client = _client(ws)
    r_lint = client.get("/api/lint")
    assert r_lint.status_code == 200
    assert "probe_records.jsonl: line 2: " in r_lint.json()["unread_files"][0]["detail"]
    r_drift = client.get("/api/drift")
    assert r_drift.status_code == 400
    assert "records_canary.jsonl" in r_drift.json()["detail"]


def test_web_null_feature_row_is_named(ws) -> None:
    _break_line(ws["features"], 1, "null")
    r = _client(ws).get("/api/slices")
    assert r.status_code == 200
    assert "line 1: expected a JSON object" in r.json()["unread_files"][0]["detail"]


DEEP = "[" * 200_000 + "]" * 200_000
LONE = "a string holds a lone surrogate (U+D800), which is not a character"
GRADE = '{"judge": 2, "human": 1}'


def _unread_grades(ws) -> str:
    """Why /api/compare did not read the judge grades; the comparison is there without them."""
    r = _client(ws).get("/api/compare")
    assert r.status_code == 200, r.text
    d = r.json()
    (entry,) = d["unread_files"]
    assert (entry["role"], entry["file"]) == ("judge_grades", ws["judge_grades"])
    assert d["judge"] is None and d["shadow"]["questions"]
    return entry["detail"]


@pytest.mark.parametrize("text, sentence", [
    (GRADE + "\n" + DEEP + "\n", "line 2: not valid JSON: nested too deeply"),
    ("[" * 200_000, "not valid JSON: nested too deeply"),
    (GRADE + '\n{"judge": 2, "human": 1, "criterion": "\\ud800"}\n', f"line 2: {LONE}"),
    ("[" + GRADE + ', {"judge": 2, "human": 1, "criterion": "\\uD800"}]', f"element 1: {LONE}"),
    # A field the route ignores: the rule is the whole row's, as for a record.
    (GRADE + '\n{"judge": 2, "human": 1, "note": "\\ud800"}\n', f"line 2: {LONE}"),
], ids=["deep-line", "deep-array", "surrogate-line", "surrogate-array", "surrogate-ignored-field"])
def test_web_judge_grades_nested_too_deeply_or_with_a_lone_surrogate_are_not_read(ws, text: str, sentence: str) -> None:
    Path(ws["judge_grades"]).write_text(text, encoding="utf-8")
    assert _unread_grades(ws) == f"{ws['judge_grades']}: {sentence}"


INTEGERS = "'judge' and 'human' must be non-negative integers"
AT_MOST = "'judge' and 'human' must be at most 1000"
A_STRING = "'criterion' must be a string"


def _grade(judge: object = 2, human: object = 1, **rest: object) -> str:
    return json.dumps({"judge": judge, "human": human, **rest}) + "\n"


@pytest.mark.parametrize("text, reason", [
    (_grade() + _grade(judge=2**63 - 1), f"row 2: {AT_MOST}"),
    (_grade() + _grade(human=2**80), f"row 2: {AT_MOST}"),
    (_grade(judge=1001), f"row 1: {AT_MOST}"),
    (_grade(human=1001), f"row 1: {AT_MOST}"),
    (_grade(judge=True), f"row 1: {INTEGERS}"),
    (_grade(judge=2.0), f"row 1: {INTEGERS}"),
    (_grade(human=1.5), f"row 1: {INTEGERS}"),
    (_grade(criterion=None), f"row 1: {A_STRING}"),
    (_grade(criterion=1), f"row 1: {A_STRING}"),
    (_grade(criterion=False), f"row 1: {A_STRING}"),
    (_grade(criterion=["tone"]), f"row 1: {A_STRING}"),
    (_grade(criterion={}), f"row 1: {A_STRING}"),
    ('{"judge": 2, "human": 1, "criterion": ' + "[" * 100 + "]" * 100 + "}\n", f"row 1: {A_STRING}"),
    # One row with several problems: integers, then the limit, then the criterion.
    (_grade(judge=1001, human=False, criterion=[]), f"row 1: {INTEGERS}"),
    (_grade(judge=1001, human=0, criterion=[]), f"row 1: {AT_MOST}"),
    # The first bad row is the one named.
    (_grade(criterion=1) + _grade(judge=-1), f"row 1: {A_STRING}"),
])
def test_the_web_and_the_command_refuse_the_same_grade_rows(ws, capsys, text: str, reason: str) -> None:
    path = ws["judge_grades"]
    Path(path).write_text(text, encoding="utf-8")
    assert _unread_grades(ws) == f"{path}: {reason}"
    assert cli_main(["judge", "audit", path]) == 1
    assert capsys.readouterr() == ("", f"s1: {path}: {reason}\n")


@pytest.mark.parametrize("depth", [5_000, 70_000])
def test_a_deeply_nested_criterion_is_refused_whichever_reader_meets_it(ws, capsys, depth: int) -> None:
    # Where the decoder gives up depends on the Python version, so either sentence is right.
    path = ws["judge_grades"]
    Path(path).write_text('{"judge": 2, "human": 1, "criterion": ' + "[" * depth + "]" * depth + "}\n", encoding="utf-8")
    either = [f"{path}: row 1: {A_STRING}", f"{path}: line 1: not valid JSON: nested too deeply"]
    assert _unread_grades(ws) in either
    assert cli_main(["judge", "audit", path]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err in [f"s1: {e}\n" for e in either]


def test_the_largest_grade_and_a_missing_or_empty_criterion_are_taken(ws, capsys) -> None:
    path = ws["judge_grades"]
    Path(path).write_text(_grade(judge=1000) + _grade(human=1000) + _grade(criterion=""), encoding="utf-8")
    r = _client(ws).get("/api/compare")
    assert r.status_code == 200
    assert {k: v["n"] for k, v in r.json()["judge"]["by_criterion"].items()} == {"default": 2, "": 1}
    assert cli_main(["judge", "audit", path]) == 0
    assert json.loads(capsys.readouterr().out) == r.json()["judge"]


def test_web_judge_missing_keys_are_named(ws) -> None:
    Path(ws["judge_grades"]).write_text('{"criterion": "tone", "judge": 2}\n')
    assert "must be non-negative integers" in _unread_grades(ws)


def test_web_compare_without_judge_file_returns_null_judge(ws) -> None:
    Path(ws["judge_grades"]).unlink()
    r = _client(ws).get("/api/compare")
    assert r.status_code == 200
    assert r.json()["judge"] is None
    assert len(r.json()["shadow"]["questions"]) >= 1


def test_web_overview_lists_missing_files(ws) -> None:
    Path(ws["records_canary"]).unlink()
    r = _client(ws).get("/api/overview")
    assert r.status_code == 200
    body = r.json()
    assert body["missing_files"] == ["records_canary.jsonl"]
    assert body["files"]["records_canary"] is None


def test_create_app_rejects_missing_workspace(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        create_app(workspace_dir=tmp_path / "missing")


def test_web_escapes_hostile_identifiers(ws) -> None:
    client = _client(ws)
    top = client.get("/api/labelaudit?top_k=15").json()["top_flags"][0]["item_id"]
    old, new = json.dumps({"item_id": top})[1:-1], json.dumps({"item_id": HOSTILE})[1:-1]
    for name in ("records", "features"):
        text = Path(ws[name]).read_text()
        assert old in text, name
        Path(ws[name]).write_text(text.replace(old, new))

    flags = client.get("/api/labelaudit?top_k=15").json()["top_flags"]
    assert HOSTILE in [f["item_id"] for f in flags]

    html = (STATIC_DIR / "index.html").read_text()
    script = html[html.index("<script>"):]
    assert "function esc(" in script
    assert _leaks(script) == []


def test_the_scan_exempts_an_error_message_only_where_it_is_text() -> None:
    html = (STATIC_DIR / "index.html").read_text()
    script = html[html.index("<script>"):]
    old = 'getElementById("overview-meta").textContent = `${uiText("Workspace error: ", "작업 공간 오류 ")}${err.message}`'
    assert script.count(old) == 1
    as_markup = script.replace(old, 'getElementById("overview-meta").innerHTML = `${uiText("Workspace error: ", "작업 공간 오류 ")}${err.message}`')
    assert _leaks(as_markup) == ["err.message"]


def test_index_html_has_no_external_refs() -> None:
    html = (STATIC_DIR / "index.html").read_text()
    assert "http://" not in html
    assert "https://" not in html
    assert "<script src" not in html
    # One link: the page's own icon, as data, so nothing is fetched for it.
    links = re.findall(r"<link\b[^>]*>", html)
    assert len(links) == 1 and re.fullmatch(r'<link rel="icon" type="image/svg\+xml" href="data:image/svg\+xml;base64,[A-Za-z0-9+/=]+" />', links[0])


@pytest.mark.parametrize("row", ['{"judge": -1, "human": 2}', '{"judge": 0, "human": 0}'])
def test_web_unscorable_judge_grades_are_named(ws, row) -> None:
    Path(ws["judge_grades"]).write_text(row + "\n")
    assert _unread_grades(ws).startswith(f"{ws['judge_grades']}: ")


def test_web_errors_name_the_file_that_is_broken(ws) -> None:
    _break_line(ws["records"], 3)
    client = _client(ws)
    for url in ("/api/compare", "/api/drift"):
        detail = client.get(url).json()["detail"]
        assert detail.startswith(str(Path(ws["records"]))), (url, detail)
        assert "line 3" in detail


@pytest.mark.parametrize(
    "target, exc",
    [("compare_records", KeyError), ("compare_records", ValueError), ("judge_agreement", ValueError)],
)
def test_web_server_bug_stays_500(ws, monkeypatch, target, exc) -> None:
    import s1ops.web.app as web_app

    def broken(*args, **kwargs):
        raise exc(f"bug in {target}")

    monkeypatch.setattr(web_app, target, broken)
    client = TestClient(create_app(workspace_dir=Path(ws["records"]).parent), raise_server_exceptions=False)
    assert client.get("/api/compare").status_code == 500


@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to execute the page's esc()")
def test_esc_neutralizes_markup() -> None:
    html = (STATIC_DIR / "index.html").read_text()
    script = html[html.index("<script>") + len("<script>"):html.index("</script>")]
    body = "\n".join(re.search(rf"function {name}\(v\) \{{.*?\n    \}}", script, re.S).group(0) for name in ("escAttr", "shownText", "esc"))
    calls = ", ".join(f"{name}({arg})" for name in ("esc", "escAttr") for arg in (json.dumps(HOSTILE), "null", "`a&'b\"`"))
    out = json.loads(subprocess.run(["node", "-e", f"{body}\nprocess.stdout.write(JSON.stringify([{calls}]));"], capture_output=True, text=True, check=True).stdout)
    assert out == ["&lt;img src=x onerror=alert(1)&gt;", "", "a&amp;&#39;b&quot;"] * 2


def test_web_unpairable_shadow_returns_400(ws) -> None:
    lines = Path(ws["records_kev"]).read_text().splitlines()
    Path(ws["records_kev"]).write_text("\n".join(lines + [lines[0]]) + "\n")
    r = _client(ws).get("/api/compare")
    assert r.status_code == 400
    assert r.json()["detail"].startswith("records.jsonl vs records_kev.jsonl: duplicate record key")


def test_web_constant_grades_report_undefined_kappa(ws) -> None:
    Path(ws["judge_grades"]).write_text(
        '{"criterion": "a", "judge": 1, "human": 1}\n{"criterion": "b", "judge": 2, "human": 2}\n'
        '{"criterion": "a", "judge": 1, "human": 1}\n{"criterion": "b", "judge": 2, "human": 2}\n'
    )
    r = _client(ws).get("/api/compare")
    assert r.status_code == 200
    judge = r.json()["judge"]
    assert {k: v["weighted_kappa"] for k, v in judge["by_criterion"].items()} == {"a": None, "b": None}
    assert judge["overall"]["weighted_kappa"] is not None  # defined across criteria
    html = (STATIC_DIR / "index.html").read_text()
    assert "weighted_kappa.toFixed" not in html
