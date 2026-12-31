"""The checkpoint view reads `s1 promote` reports (`s1-promotion/1`): `improve/promotion.py` and
`GET /api/checkpoints`. The view shows the report's verdicts and counts; it decides none."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from s1ops.cli import main as cli_main
from s1ops.improve.checkpoints import checkpoints_report
from s1ops.improve.promotion import PROMOTION_SCHEMA, PromotionError, load_promotion
from s1ops.web.app import create_app
from tests.test_promote import CANDIDATE, CURRENT, _promote, ws  # noqa: F401 (a fixture)


def promotion_doc(checkpoint: str, *, replaceable: bool = True, trainrun_id: str | None = None) -> dict:
    """The fields of a report the view reads, as `s1 promote` writes them, and one step's output it does not."""
    doc = {
        "schema": PROMOTION_SCHEMA,
        "checkpoint": checkpoint,
        "current_models": ["current-1"],
        "replaceable": replaceable,
        "output": {"fits": "promotion/fits.json", "policy": "promotion/policy.json"},
        "compare": {
            "shared_pairs": 60,
            "questions": [
                {"question_id": "q-aaaaaaaaaaaaaaaa", "primitive": "noul", "n": 60, "replaceable": replaceable, "flip_rate": 0.1},
                {"question_id": "q-bbbbbbbbbbbbbbbb", "primitive": "choice", "n": 40, "replaceable": True},
            ],
        },
        "drift": {"summary": {"n_questions": 2, "critical": 1, "warn": 0, "ok": 1}, "questions": []},
        "fit": {"n_fits": 2, "groups": []},
        "apply": {"calibrated": 100},
        "policy": {"n_policies": 2, "policies": []},
    }
    if trainrun_id is not None:
        doc["trainrun_id"] = trainrun_id
    return doc


def _write(path: Path, doc: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    return path


def test_the_reader_takes_what_s1_promote_writes(ws, tmp_path: Path, capsys) -> None:  # noqa: F811
    out = tmp_path / "promotion"
    assert _promote(ws, out) == 0
    capsys.readouterr()
    written = json.loads((out / "promotion.json").read_text(encoding="utf-8"))
    p = load_promotion(out / "promotion.json")
    assert (p.checkpoint, p.current_models, p.replaceable, p.trainrun_id) == (CANDIDATE, (CURRENT,), written["replaceable"], None)
    assert [(q["question_id"], q["replaceable"]) for q in p.questions] == [(q["question_id"], q["replaceable"]) for q in written["compare"]["questions"]]
    assert p.drift == written["drift"]["summary"]
    assert (p.n_fits, p.n_policies, p.shared_pairs) == (written["fit"]["n_fits"], written["policy"]["n_policies"], written["compare"]["shared_pairs"])
    assert p.output == written["output"]


def test_the_checkpoint_view_lists_the_report_under_its_checkpoint(ws, capsys) -> None:  # noqa: F811
    # README's example: `-o promotion/` in the workspace folder.
    root = Path(ws["dir"])
    assert _promote(ws, root / "promotion") == 0
    capsys.readouterr()
    d = TestClient(create_app(root)).get("/api/checkpoints").json()
    assert d["summary"]["n_promotions"] == 1
    assert d["display"]["files"]["promotions"] == [str(root / "promotion" / "promotion.json")]
    by_name = {c["checkpoint"]: c for c in d["checkpoints"]}
    (row,) = by_name[CANDIDATE]["promotions"]
    assert row["path"] == str(root / "promotion" / "promotion.json")
    assert (row["current_models"], row["trainrun_id"], row["run_matches"]) == ([CURRENT], None, None)


def test_files_and_folders_named_like_a_report_are_found_and_others_are_not(tmp_path: Path) -> None:
    _write(tmp_path / "promotion-r1.json", promotion_doc("tickets-r1"))
    _write(tmp_path / "promotion-r2" / "promotion.json", promotion_doc("tickets-r2", replaceable=False))
    _write(tmp_path / "promotion-r3" / "other.json", promotion_doc("tickets-r3"))  # not the name s1 promote writes
    _write(tmp_path / "promotion-notes.txt", "not a report")
    _write(tmp_path / "old" / "promotion.json", promotion_doc("tickets-r0"))  # not a folder named like one
    d = TestClient(create_app(tmp_path)).get("/api/checkpoints").json()
    assert d["display"]["files"]["promotions"] == [str(tmp_path / "promotion-r1.json"), str(tmp_path / "promotion-r2" / "promotion.json")]
    names = {c["checkpoint"]: c for c in d["checkpoints"]}
    # A checkpoint named only by a report is listed.
    assert sorted(names) == ["tickets-r1", "tickets-r2"]
    assert [p["replaceable"] for p in names["tickets-r2"]["promotions"]] == [False]


def test_paths_given_to_create_app_replace_the_search(tmp_path: Path) -> None:
    _write(tmp_path / "promotion.json", promotion_doc("tickets-r1"))
    elsewhere = _write(tmp_path / "x" / "report.json", promotion_doc("tickets-r9"))
    d = TestClient(create_app(tmp_path, promotion_paths=[elsewhere])).get("/api/checkpoints").json()
    assert [c["checkpoint"] for c in d["checkpoints"]] == ["tickets-r9"]


@pytest.mark.parametrize(
    "content, said",
    [
        ({**promotion_doc("r1"), "schema": "s1-promotion/2"}, "not a s1-promotion/1 file"),
        ({k: v for k, v in promotion_doc("r1").items() if k != "replaceable"}, "replaceable"),
        ({**promotion_doc("r1"), "replaceable": "yes"}, "replaceable"),
        ({**promotion_doc("r1"), "drift": {"summary": {"n_questions": 1}}}, "drift.summary.critical"),
        ({**promotion_doc("r1"), "checkpoint": "has space"}, "is not a model name"),
        (json.dumps(promotion_doc("r1")).replace('"current-1"', '"\\ud800"'), "lone surrogate (U+D800)"),
        (json.dumps(promotion_doc("r1")).replace("60", "NaN", 1), "NaN"),
    ],
)
def test_a_malformed_report_is_refused_and_named_by_the_view(tmp_path: Path, content, said) -> None:
    path = _write(tmp_path / "promotion.json", content)
    with pytest.raises(PromotionError, match="^" + str(path).replace("\\", "\\\\")):
        load_promotion(path)
    r = TestClient(create_app(tmp_path)).get("/api/checkpoints")
    assert r.status_code == 200, r.text
    (entry,) = r.json()["unread_files"]
    assert entry["role"] == "promotion" and entry["detail"].startswith(str(path)) and said in entry["detail"]


def test_run_matches_is_whether_the_report_names_the_recorded_run(tmp_path: Path) -> None:
    run = SimpleNamespace(trainrun_id="tr-1", doc={"parent": None, "manifest": {"sha256": "0" * 64}}, path="trainrun.json", checkpoint="r1")
    reports = []
    for name, trainrun_id in (("a", "tr-1"), ("b", "tr-2"), ("c", None)):
        reports.append(load_promotion(_write(tmp_path / f"promotion-{name}.json", promotion_doc("r1", trainrun_id=trainrun_id))))
    (c,) = checkpoints_report([], {"r1": run}, {}, (), reports)["checkpoints"]
    assert [p["run_matches"] for p in c["promotions"]] == [True, False, None]
    (c,) = checkpoints_report([], {}, {}, (), reports[:1])["checkpoints"]
    assert c["promotions"][0]["run_matches"] is None


def test_without_a_report_the_view_is_what_it_was(tmp_path: Path) -> None:
    d = TestClient(create_app(tmp_path)).get("/api/checkpoints").json()
    assert d["summary"]["n_promotions"] == 0 and d["display"]["files"]["promotions"] == []


def test_a_report_holds_no_state_text(ws, tmp_path: Path, capsys) -> None:  # noqa: F811
    out = tmp_path / "promotion"
    assert _promote(ws, out) == 0
    capsys.readouterr()
    shutil.copy(out / "promotion.json", tmp_path / "promotion.json")
    text = json.dumps(TestClient(create_app(tmp_path)).get("/api/checkpoints").json())
    assert "body 1" not in text  # the states' text (`"state": "body N"`)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the page's functions")


@needs_node
def test_the_page_shows_the_reports_verdicts_and_decides_none(tmp_path: Path) -> None:
    from tests.test_web_render import _all_functions, _node

    # A report whose verdict disagrees with its questions (hand-edited): the page shows the served
    # verdict and counts the served per-question booleans, and recomputes neither.
    contradicting = load_promotion(_write(tmp_path / "a.json", {**promotion_doc("r1", replaceable=True, trainrun_id="tr-2"),
                                                               "compare": {**promotion_doc("r1", replaceable=False)["compare"]}}))
    run = SimpleNamespace(trainrun_id="tr-1", doc={"parent": None, "manifest": {"sha256": "0" * 64}}, path="trainrun.json", checkpoint="r1")
    not_replaceable = load_promotion(_write(tmp_path / "promotion" / "promotion.json", promotion_doc("r1", replaceable=False)))
    (c,) = checkpoints_report([], {"r1": run}, {}, (), [contradicting, not_replaceable])["checkpoints"]
    js = f"""
{_all_functions()}
const c = {json.dumps(c)};
const t = checkpointPromotionsTable(c);
process.stdout.write(JSON.stringify({{
  rows: t.rows.map(r => [r.file, r.verdict, r.n_replaceable, r.n_questions, r.drift_critical, r.names]),
  notes: checkpointNotes(c).map(n => [n.cls, n.name]),
  words: checkpointNotes(c).map(n => n.html).join(" "),
  korean: (uiText.language = "ko", checkpointNotes(c).map(n => n.html).join(" ")),
}}));
"""
    out = _node(js)
    assert out["rows"] == [
        ["a.json", "Replaceable", 1, 2, 1, "another run"],
        ["promotion.json", "Not replaceable", 1, 2, 1, None],
    ]
    assert ["badge-err", "PROMOTION NAMES ANOTHER RUN"] in out["notes"]
    assert "another run, so the weights may differ." in out["words"]  # only the ids are compared
    assert "서로 다른 실행이므로 가중치가 다를 수 있습니다." in out["korean"] and "다른 가중치를 검사" not in out["korean"]
    assert out["notes"].count(["badge-warn", "NOT REPLACEABLE"]) == 1
