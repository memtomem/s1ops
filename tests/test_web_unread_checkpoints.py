"""A training manifest, run record or promotion report that is there but cannot be read does not take
down the Checkpoints view. It may be about any checkpoint, so what it could overturn (a count of 0,
a digest that matches nothing, "none here") is unknown, and what is established without it stays."""

from __future__ import annotations

import html as html_lib
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops import registry
from s1ops.contracts.schemas import save_policies
from s1ops.web import app as web_app
from s1ops.web.app import create_app
from s1ops.web.projects import create_projects_app
from tests.test_checkpoints import _record, _with_surrogate, build_workspace, policy_entry
from tests.test_promotion import promotion_doc
from tests.test_trainrun_shown import BASELINE, R1, R2
from tests.test_web_overview import _check_run
from tests.test_web_render import _all_functions, _node
from tests.test_web_sheet import LOOPBACK
from tests.test_web_unread_policy import BREAKS, HOSTILE, _dangling, _get, _loop, _not_json, needs_node

URL = "/api/checkpoints"
# Each kind of file, by role: a name the view reads and what `display.files` calls the kind.
KINDS = {
    "training_manifest": ("training_manifest-x.json", "training_manifests"),
    "training_run": ("trainrun-x.json", "training_runs"),
    "promotion": ("promotion-x.json", "promotions"),
}


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    """Two trained checkpoints and a baseline (`build_workspace`), a promotion report for the second,
    and `idle`, which has a manifest and answered nothing."""
    root = build_workspace(tmp_path_factory.mktemp("built"))
    doc = json.loads((root / "training_manifest.json").read_text(encoding="utf-8"))
    (root / "training_manifest-idle.json").write_text(json.dumps({**doc, "checkpoint": "idle"}), encoding="utf-8")
    (root / "promotion.json").write_text(json.dumps(promotion_doc(R2)), encoding="utf-8")
    run = json.loads((root / "trainrun.json").read_text(encoding="utf-8"))["trainrun_id"]
    save_policies([policy_entry(R1, run)], root / "policy.json")
    return root


@pytest.fixture
def ws(built: Path, tmp_path: Path) -> Path:
    shutil.copytree(built, tmp_path / "w")
    return tmp_path / "w"


def _client(root: Path, **paths) -> TestClient:
    return TestClient(create_app(workspace_dir=root, **paths), raise_server_exceptions=False)


def _ok(root: Path, **paths) -> dict:
    r = _client(root, **paths).get(URL)
    assert r.status_code == 200, r.text
    return r.json()


def _names(d: dict) -> dict[str, dict]:
    return {c["checkpoint"]: c for c in d["checkpoints"]}


def _unread(d: dict) -> list[tuple[str, str]]:
    return [(u["role"], Path(u["file"]).name) for u in d.get("unread_files", [])]


# --- the response ----------------------------------------------------------------------------


def _named(d: dict, role: str, path: Path) -> dict:
    """The entry of `path`. A loop is made of two links, and a promotion's other one is a name under
    `promotion*` too, so it is listed beside it."""
    others = [u for u in d["unread_files"] if u["file"] != str(path)]
    assert [u["file"] for u in others] in ([], [f"{path}.other"] if role == "promotion" else [])
    (entry,) = [u for u in d["unread_files"] if u["file"] == str(path)]
    assert entry["role"] == role
    return entry


# A folder under a promotion's name is searched for a report, and this one is empty (below).
@pytest.mark.parametrize("break_it, role", [(b, r) for b in BREAKS for r in KINDS if (b.__name__, r) != ("_directory", "promotion")])
def test_each_file_is_named_and_not_among_the_ones_read(ws: Path, break_it, role: str) -> None:
    name, kind = KINDS[role]
    path = ws / name
    client = _client(ws)
    before = client.get(URL).json()
    assert "unread_files" not in before
    break_it(path)
    r = _get(client, URL, path)
    assert r.status_code == 200, r.text
    d = r.json()
    assert _named(d, role, path)["detail"].startswith(f"{path}: ")
    assert d["display"] == before["display"] and d["display"]["files"][kind] and d["summary"] == before["summary"]
    assert list(_names(d)) == list(_names(before))
    if role == "promotion":  # nothing served rests on there being no other report
        assert d["checkpoints"] == before["checkpoints"]


def _nulls(before: object, after: object, at: str = "") -> set[str]:
    """Where `after` holds null and `before` did not; any other difference fails."""
    if isinstance(before, dict) and isinstance(after, dict):
        assert before.keys() == after.keys(), at
        return set().union(*(_nulls(before[k], after[k], f"{at}.{k}") for k in before)) if before else set()
    if isinstance(before, list) and isinstance(after, list):
        assert len(before) == len(after), at
        return set().union(*(_nulls(b, a, at) for b, a in zip(before, after))) if before else set()
    if before != after:
        assert after is None, (at, before, after)
        return {at}
    return set()


def test_an_unread_manifest_leaves_no_zero_that_it_could_change(ws: Path) -> None:
    before = _names(_ok(ws))
    _not_json(ws / "training_manifest-x.json")
    after = _names(_ok(ws))
    assert {n: _nulls(before[n], after[n]) for n in before} == {
        R1: {".n_trained", ".groups.n_trained_hits"}, R2: {".n_trained", ".groups.n_trained_hits"}, "idle": {".n_trained"}, BASELINE: set(),
    }
    # What was found stays, per file too, with an item; a zero over answered records does not.
    assert after[R1]["n_trained_hits"] == before[R1]["n_trained_hits"] > 0
    assert sorted((g["n_trained_hits"] is None, g["first_trained_hit"] is None) for g in after[R1]["groups"]) == [(False, False), (True, True)]
    # No record, no trained record: that zero no manifest can change.
    assert (after["idle"]["n_records"], after["idle"]["n_trained_hits"]) == (0, 0)
    assert after[BASELINE]["n_trained_hits"] is None


def test_a_checkpoint_with_its_own_manifest_read_is_not_held_out(ws: Path) -> None:
    (ws / "records_kev.jsonl").unlink()
    assert [_names(_ok(ws))[r]["n_trained_hits"] for r in (R1, R2)] == [0, 0]
    _not_json(ws / "training_manifest-x.json")
    assert [_names(_ok(ws))[r]["n_trained_hits"] for r in (R1, R2)] == [None, None]


def test_the_item_named_is_one_known_not_the_first(ws: Path) -> None:
    # r1 answered t0 and t1; the manifest that is read holds t1 alone, the unread one t0.
    path = ws / "training_manifest.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    for name, item in (("training_manifest.json", "t1"), ("training_manifest-x.json", "t0")):
        (ws / name).write_text(json.dumps({**doc, "items": [i for i in doc["items"] if i["item_id"] == item]}), encoding="utf-8")

    def hit() -> tuple:
        c = _names(_ok(ws))[R1]
        return c["n_trained_hits"], next(g["first_trained_hit"][1] for g in c["groups"] if g["first_trained_hit"])

    assert hit() == (2, "t0")
    _not_json(ws / "training_manifest-x.json")
    assert hit() == (1, "t1")


def test_the_manifest_a_run_was_recorded_against_may_be_the_unread_one(ws: Path) -> None:
    _not_json(ws / "training_manifest-r2.json")
    names = _names(_ok(ws))
    assert names[R1]["run"]["manifest_loaded"] is True and names[R2]["run"]["manifest_loaded"] is None
    (ws / "training_manifest-r2.json").unlink()
    assert _names(_ok(ws))[R2]["run"]["manifest_loaded"] is False


def test_the_record_of_the_parent_may_be_the_unread_one(ws: Path) -> None:
    before = _names(_ok(ws))
    assert (before[R1]["run"]["parent_loaded"], before[R2]["run"]["parent_loaded"]) == (None, True)
    _not_json(ws / "trainrun-x.json")
    assert _names(_ok(ws)) == before  # what was found stays, and the manifests' counts with it
    (ws / "trainrun-x.json").unlink()
    _not_json(ws / "trainrun.json")
    after = _names(_ok(ws))
    assert after[R1]["run"] is None and after[R2]["run"]["parent_loaded"] is None
    (ws / "trainrun.json").unlink()
    assert _names(_ok(ws))[R2]["run"]["parent_loaded"] is False


def test_a_policy_that_names_another_run_still_does(ws: Path) -> None:
    save_policies([policy_entry(R1, "tr-0123456789abcdef")], ws / "policy.json")
    _not_json(ws / "trainrun-x.json")
    assert [p["run_matches"] for p in _names(_ok(ws))[R1]["policies"]] == [False]


def test_two_runs_that_were_read_are_refused_beside_an_unread_one(ws: Path, capsys) -> None:
    _record(ws / "training_manifest.json", ["t0", "t1", "t2"], ws / "trainrun-other.json", weights=b"other weights")
    _not_json(ws / "trainrun-x.json")
    r = _client(ws).get(URL)
    assert r.status_code == 400 and "is a second run for checkpoint 'tickets-r1'" in r.json()["detail"]
    _not_json(ws / "trainrun-other.json")
    assert _unread(_ok(ws)) == [("training_run", "trainrun-other.json"), ("training_run", "trainrun-x.json")]


def test_every_unread_file_is_listed_in_one_order(ws: Path) -> None:
    for name in ("training_manifest-y.json", "training_manifest-x.json", "trainrun-x.json", "policy.json", "promotion-x.json"):
        _not_json(ws / name)
    assert _unread(_ok(ws)) == [
        ("training_manifest", "training_manifest-x.json"), ("training_manifest", "training_manifest-y.json"),
        ("training_run", "trainrun-x.json"), ("policy", "policy.json"), ("promotion", "promotion-x.json"),
    ]


@pytest.mark.parametrize("name", ["records.jsonl", "records_kev.jsonl", "records_canary.jsonl"])
def test_a_records_file_is_still_refused(ws: Path, name: str) -> None:
    _not_json(ws / name)
    r = _client(ws).get(URL)
    assert r.status_code == 400 and r.json()["detail"].startswith(f"{ws / name}: ")


@pytest.mark.parametrize("break_it", [_not_json, _dangling, _loop])
@pytest.mark.parametrize("role", KINDS)
def test_the_examples_do_not_stand_in_for_an_unread_file(ws: Path, role: str, break_it) -> None:
    name, kind = KINDS[role]
    pattern = name.split("-")[0]
    examples = ws / "examples" / "data"
    examples.mkdir(parents=True)
    for path in list(ws.glob(f"{pattern}*.json")):
        shutil.move(path, examples / path.name)
    assert _ok(ws)["display"]["files"][kind]
    path = ws / name
    break_it(path)
    d = _ok(ws)
    assert d["display"]["files"][kind] == [] and _named(d, role, path)


def test_a_promotion_folder(ws: Path) -> None:
    (ws / "promotion.json").unlink()
    # A folder without a report is no report, also one that is itself named like a file.
    for name in ("promotion", "promotion-a.json"):
        (ws / name).mkdir()
    assert "unread_files" not in _ok(ws)
    (ws / "promotion-a.json" / "promotion.json").write_text(json.dumps(promotion_doc(R1)), encoding="utf-8")
    assert _ok(ws)["summary"]["n_promotions"] == 1
    _not_json(ws / "promotion" / "promotion.json")
    (ws / "promotion-b").mkdir()
    (ws / "promotion-b" / "promotion.json").symlink_to(ws / "gone")
    (ws / "promotion-old").symlink_to(ws / "gone")  # what it was, a folder or a report, is not known
    d = _ok(ws)
    assert [u["file"] for u in d["unread_files"]] == [str(ws / p) for p in ("promotion-b/promotion.json", "promotion-old", "promotion/promotion.json")]
    assert d["summary"]["n_promotions"] == 1


def test_a_pipe_under_a_promotions_name_is_named_whatever_its_suffix(ws: Path) -> None:
    examples = ws / "examples" / "data"
    examples.mkdir(parents=True)
    shutil.move(ws / "promotion.json", examples / "promotion.json")
    (ws / "promotion-notes.txt").write_text("a regular file of another kind is no report", encoding="utf-8")
    assert _ok(ws)["display"]["files"]["promotions"] == [str(examples / "promotion.json")]
    web_app.os.mkfifo(ws / "promotion-pipe")
    d = _get(_client(ws), URL, ws / "promotion-pipe").json()
    assert [u["detail"] for u in d["unread_files"]] == [f"{ws / 'promotion-pipe'}: not a regular file"] and d["display"]["files"]["promotions"] == []


@pytest.mark.parametrize("role, param", [("training_manifest", "training_manifest_paths"), ("training_run", "training_run_paths"), ("promotion", "promotion_paths")])
def test_paths_given_by_name(ws: Path, role: str, param: str) -> None:
    broken, link, absent = ws / "a.json", ws / "b.json", ws / "c.json"
    _not_json(broken)
    link.symlink_to(ws / "gone")
    d = _ok(ws, **{param: [link, broken, absent]})
    assert _unread(d) == [(role, "b.json"), (role, "a.json")]


@pytest.mark.parametrize("role", KINDS)
def test_a_file_gone_since_it_was_found_is_not_left_out(ws: Path, monkeypatch, role: str) -> None:
    name = {"training_manifest": "training_manifest.json", "training_run": "trainrun.json", "promotion": "promotion.json"}[role]
    real = web_app._optional

    def gone(path, load, r):
        if Path(path).name == name:
            Path(path).unlink()
        return real(path, load, r)

    monkeypatch.setattr(web_app, "_optional", gone)
    d = _ok(ws)
    assert [(u["role"], u["detail"]) for u in d["unread_files"]] == [(role, f"{ws / name}: cannot read: No such file or directory")]


@pytest.mark.parametrize("examples", [False, True])
@pytest.mark.parametrize("name", ["training_manifest-r2.json", "trainrun-r2.json", "promotion-b.json", "promotion-folder"])
def test_a_name_gone_since_its_folder_was_listed_is_not_left_out(ws: Path, monkeypatch, name: str, examples: bool) -> None:
    pattern = name.split("-")[0]
    if examples:  # then it is the only one of its kind, and the examples hold another
        folder = ws / "examples" / "data"
        folder.mkdir(parents=True)
        for path in list(ws.glob(f"{pattern}*.json")):
            shutil.move(path, folder / path.name)
    (ws / name).unlink(missing_ok=True)
    real = web_app.os.listdir
    monkeypatch.setattr(web_app.os, "listdir", lambda folder: [*real(folder), *([name] if Path(folder) == ws else [])])
    d = _ok(ws)
    assert [(u["file"], u["detail"]) for u in d["unread_files"]] == [(str(ws / name), f"{ws / name}: cannot read: No such file or directory")]
    if name.startswith("training_manifest"):
        assert all(c["n_trained"] is None for c in d["checkpoints"])


@pytest.mark.parametrize("target", ["checkpoints_report", "runs_by_checkpoint"])
@pytest.mark.parametrize("exc", [ValueError, OSError])
def test_a_bug_in_the_computation_is_not_an_unread_file(ws: Path, monkeypatch, target: str, exc) -> None:
    def bug(*args, **kwargs):
        raise exc("a bug")

    monkeypatch.setattr(web_app, target, bug)
    assert _client(ws).get(URL).status_code == 500


def test_a_lone_surrogate_in_a_manifest_does_not_reach_the_response(ws: Path) -> None:
    path = ws / "training_manifest-r2.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    _with_surrogate(doc, "created_at")
    path.write_text(json.dumps(doc), encoding="ascii")
    assert [u["detail"] for u in _ok(ws)["unread_files"]] == [f"{path}: a string holds a lone surrogate (U+D800), which is not a character"]


def test_a_project_of_a_registry_answers_the_same(ws: Path, tmp_path: Path) -> None:
    for name, _ in KINDS.values():
        _not_json(ws / name)
    db = tmp_path / "projects.db"
    registry.init_registry(db)
    project = registry.add_project(db, "alpha", str(ws))
    r = TestClient(create_projects_app(db), **LOOPBACK).get(f"/p/{project.id}{URL}")
    assert r.status_code == 200 and r.json() == _ok(ws) and len(r.json()["unread_files"]) == 3


# --- the page --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def served(built: Path, tmp_path_factory) -> dict[str, dict]:
    def answer(tag: str, *broken: str, gone: tuple[str, ...] = ()) -> dict:
        root = tmp_path_factory.mktemp("page") / tag
        shutil.copytree(built, root)
        for name in gone:
            (root / name).unlink()
        for name in broken:
            _not_json(root / name)
        return _ok(root)

    everything = tuple(p.name for p in built.iterdir() if p.is_file())
    out = {"read": answer("read"), "clean": answer("clean", gone=("records_kev.jsonl",))}
    for role, (name, _) in KINDS.items():
        out[role] = answer(role, name)
        out[role + "_alone"] = answer(role + "-alone", name, gone=everything)
    out["clean_manifest"] = answer("clean-manifest", KINDS["training_manifest"][0], gone=("records_kev.jsonl",))
    out["clean_run"] = answer("clean-run", KINDS["training_run"][0], gone=("records_kev.jsonl",))
    out["every_kind"] = answer("every-kind", *(name for name, _ in KINDS.values()), "policy.json")
    out["policy"] = answer("policy", "policy.json")
    out["r2_manifest"] = answer("r2-manifest", "training_manifest-r2.json")
    out["r1_run"] = answer("r1-run", "trainrun.json")
    out["records_only"] = answer("records-only", KINDS["promotion"][0], gone=tuple(n for n in everything if not n.startswith("records")))
    return out


BADGE = {"en": "FILE NOT READ", "ko": "파일을 읽지 못함"}
HELD_OUT = {"en": "HELD OUT", "ko": "학습과 분리됨"}
UNKNOWN = {"en": "TRAINING SET UNKNOWN", "ko": "학습 데이터 미확인"}


def _render(d: dict, language: str = "en", ck: str = "") -> dict:
    return _node(f"""
const els = {{}};
const document = {{getElementById: id => (els[id] ??= {{innerHTML: ""}})}};
const fetchJson = async () => ({json.dumps(d)});
{_all_functions()}
uiText.language = {json.dumps(language)};
loadCheckpoints({{ck: () => {json.dumps(ck)}}}).then(outcome => process.stdout.write(JSON.stringify({{
  outcome: outcome ?? null, html: els["checkpoints-container"].innerHTML}})));
""")


def _html(d: dict, language: str = "en", ck: str = "") -> str:
    return _render(d, language, ck)["html"]


def _js(d: dict, code: str):
    return _node(f"const d = {json.dumps(d)};\n{_all_functions()}\nprocess.stdout.write(JSON.stringify({code}));")


@needs_node
@pytest.mark.parametrize("language", ["en", "ko"])
def test_no_checkpoint_reads_held_out_beside_an_unread_manifest(served, language: str) -> None:
    assert _html(served["clean"], language).count(HELD_OUT[language]) >= 4  # both, in the table and on their cards
    html = _html(served["clean_manifest"], language)
    assert HELD_OUT[language] not in html and UNKNOWN[language] in html
    assert {"en": "none on a trained item", "ko": "학습 항목 없음"}[language] not in _html(served["clean_manifest"], language, R1)
    status = "Object.fromEntries(d.checkpoints.map(c => [c.checkpoint, checkpointStatus(c).text]))"
    assert _js(served["clean_manifest"], status) == {R1: UNKNOWN["en"], R2: UNKNOWN["en"], BASELINE: UNKNOWN["en"], "idle": "NO RECORDS"}
    assert _js(served["training_manifest"], status) == {R1: "ON TRAINED ITEMS", R2: "ON TRAINED ITEMS", BASELINE: UNKNOWN["en"], "idle": "NO RECORDS"}


@needs_node
def test_the_cards_beside_an_unread_manifest(served) -> None:
    d = served["training_manifest"]
    trained, idle, base = (_html(d, ck=name) for name in (R1, "idle", BASELINE))
    # A confirmed hit is a lower bound, by an item that need not be the first, and is not also "unknown".
    assert "At least 2 item(s)" in trained and ", such as " in trained and ", first " not in trained and "at least 2 of their items trained on" in trained
    card = trained[trained.index("<h3"):]
    assert UNKNOWN["en"] not in card and "Of the manifests read: 1 manifest(s)" in card and "Items trained on, at least" in card
    assert "A trained item" in card and "First trained item" not in card
    # Without a record the zero stands.
    assert "NO RECORDS" in idle and "none on a trained item" in idle and "none of its records can be called held out" not in idle
    # Without a manifest that was read: unknown whether there is one, and no empty table that says none.
    assert "unknown whether one names this model" in base and "unknown whether there is a manifest" in base
    assert "No training manifest names this model" not in base and "no manifest in this workspace" not in base
    assert "checkpoints:manifests:" + BASELINE not in base and "checkpoints:manifests:" + R1 in trained
    healthy = _html(served["read"], ck=R1)
    assert "2 item(s) among" in healthy and "t least" not in healthy and ", first " in healthy and "First trained item" in healthy
    assert "checkpoints:manifests:" + BASELINE in _html(served["read"], ck=BASELINE)


@needs_node
def test_a_run_whose_manifest_or_parent_may_be_the_unread_file(served) -> None:
    html = _html(served["r2_manifest"], ck=R2)
    assert "MANIFEST UNKNOWN" in html and "MANIFEST DIFFERS" not in html
    html = _html(served["r1_run"], ck=R2)
    assert "PARENT UNKNOWN" in html and "PARENT NOT HERE" not in html
    for case in ("read", "training_run", "promotion"):
        assert "MANIFEST UNKNOWN" not in _html(served[case]) and "PARENT UNKNOWN" not in _html(served[case])


@needs_node
def test_the_cards_beside_an_unread_run_record(served) -> None:
    d = served["training_run"]
    with_run, without = _html(d, ck=R1), _html(d, ck=BASELINE)
    assert "It may be a second run for this name" in with_run and "unknown whether there is one for this model" not in with_run
    assert "unknown whether there is one for this model" in without and "no record" not in without and "none in this workspace" not in without
    assert "no record" in _html(served["read"], ck=BASELINE)
    # A run record changes no count of trained items: what is held out stays so.
    assert _html(served["clean_run"]).count(HELD_OUT["en"]) == _html(served["clean"]).count(HELD_OUT["en"]) > 0
    assert "Items trained on, at least" not in with_run


@needs_node
def test_the_cards_beside_an_unread_promotion_report(served) -> None:
    for name in (R2, BASELINE):
        assert "may say that it is not replaceable" in _html(served["promotion"], ck=name)
    assert "may say that it is not replaceable" not in _html(served["read"])


@needs_node
@pytest.mark.parametrize("language", ["en", "ko"])
@pytest.mark.parametrize("role", KINDS)
def test_a_workspace_of_an_unread_file_is_not_called_empty(served, role: str, language: str) -> None:
    got = _render(served[role + "_alone"], language)
    words = {"en": ("No checkpoint in the files that were read.", "No checkpoint in this workspace."), "ko": ("읽은 파일에는 체크포인트가 없습니다.", "폴더에")}[language]
    assert words[0] in got["html"] and words[1] not in got["html"] and got["html"].count(BADGE[language]) == 1
    assert got["outcome"]["partial"].endswith(KINDS[role][0])


@needs_node
@pytest.mark.parametrize("language, unknown, missing", [
    ("en", ("Not in the files read: other", "No checkpoint other in the files that were read.", "The counts are of the files read.", "All checkpoints in the files read ("), ("Not found: other", "All checkpoints (", "No checkpoint other in this workspace.")),
    ("ko", ("읽은 파일에 없음 other", "읽은 파일에는 체크포인트 other이 없습니다.", "읽은 파일 기준입니다.", "읽은 파일의 모든 체크포인트 ("), ("찾을 수 없음 other", ">모든 체크포인트 (", ">체크포인트 other이 없습니다.")),
])
def test_a_chosen_name_may_be_in_the_unread_file(served, language: str, unknown: tuple, missing: tuple) -> None:
    for role in KINDS:
        html = _html(served[role], language, "other")
        assert all(w in html for w in unknown) and not any(w in html for w in missing), role
    html = _html(served["read"], language, "other")
    assert all(w in html for w in missing) and not any(w in html for w in unknown)


@needs_node
def test_no_training_file_is_said_only_where_it_is_known(served) -> None:
    words = "No training manifest or training-run record found."
    assert words in _html(served["records_only"])  # an unread promotion report does not change it
    d = json.loads(json.dumps(served["records_only"]))
    for role in ("training_manifest", "training_run"):
        d["unread_files"][0]["role"] = role
        assert words not in _html(d), role


@needs_node
def test_the_exports_name_the_kinds_that_were_not_read(served) -> None:
    code = """Object.fromEntries(Object.entries(checkpointTables(d)).map(([id, t]) => [id.replace("checkpoints:", ""), {
      marked: t.spec.columns.some(c => c.key === "files_not_read"),
      csv: !t.rows.length || toCsv(t.spec, t.rows).split("\\r\\n")[0].split(",").includes("files_not_read"),
      json: [...new Set(JSON.parse(toJsonRows(t.spec, t.rows)).map(r => r.files_not_read ?? null))],
      hidden: t.spec.columns.filter(c => c.key === "files_not_read").every(c => c.exportOnly === true)}]))"""
    marked = {}
    for case in ("read", *KINDS):
        tables = _js(served[case], code)
        assert all(t["hidden"] and (t["csv"] or not t["marked"]) for t in tables.values())
        marked[case] = {i for i, t in tables.items() if t["marked"]}
        assert all(t["json"] in ([], [{"training_manifest": "manifest", "training_run": "run", "promotion": "promotion"}[case]]) for t in tables.values() if t["marked"])
        assert ("manifests:" + BASELINE in tables) is (case != "training_manifest")
    names = (R1, R2, BASELINE, "idle")
    assert marked["read"] == set()
    assert marked["training_manifest"] == {"all", *(f"groups:{n}" for n in names), *(f"manifests:{n}" for n in names if n != BASELINE)}
    assert marked["training_run"] == {"all", *(f"policies:{n}" for n in names), *(f"promotions:{n}" for n in names)}
    assert marked["promotion"] == {"all", *(f"promotions:{n}" for n in names)}


@needs_node
def test_the_exports_name_every_kind_that_was_not_read(served) -> None:
    code = """Object.fromEntries(Object.entries(checkpointTables(d)).filter(([, t]) => t.rows.length).map(([id, t]) => {
      const [header, ...lines] = toCsv(t.spec, t.rows).trim().split("\\r\\n"), names = header.split(",").includes("files_not_read");
      return [id.replace("checkpoints:", ""), {json: [...new Set(JSON.parse(toJsonRows(t.spec, t.rows)).map(r => r.files_not_read ?? null))], csv: names, lines: lines.length}];
    }))"""
    said = {i: t["json"] for i, t in _js(served["every_kind"], code).items() if t["csv"]}
    assert said["all"] == ["manifest, run, policy, promotion"] and said["promotions:" + R2] == ["run, promotion"]
    assert said["groups:" + R1] == said["manifests:" + R1] == ["manifest"]
    assert {i: t["json"] for i, t in _js(served["policy"], code).items() if t["csv"]} == {"all": ["policy"]}


@needs_node
def test_a_policy_whose_run_may_be_the_unread_one_is_marked_in_its_export(served) -> None:
    code = f"(t => [toCsv(t.spec, t.rows), JSON.parse(toJsonRows(t.spec, t.rows))])(checkpointTables(d)['checkpoints:policies:{R1}'])"
    (_, plain), (csv, rows) = _js(served["read"], code), _js(served["r1_run"], code)
    assert [(r["run_matches"], "files_not_read" in r) for r in plain] == [(True, False)]
    assert [(r["run_matches"], r["files_not_read"]) for r in rows] == [(None, "run")]
    header, row = (line.split(",") for line in csv.split("\r\n")[:2])
    assert row[header.index("files_not_read")] == "run"


@needs_node
def test_the_counts_of_files_are_unknown_in_the_table(served) -> None:
    code = "checkpointsTable(d).rows.map(r => [r.manifests, r.promotions, r.policies])"
    rows = {case: _js(served[case], code) for case in ("read", *KINDS)}
    assert all(None not in r for r in rows["read"]) and rows["training_run"] == rows["read"]
    assert rows["training_manifest"] == [[None, p, q] for _, p, q in rows["read"]]
    assert rows["promotion"] == [[m, None, q] for m, _, q in rows["read"]]


@needs_node
def test_the_servers_sentences_are_shown_as_text(served) -> None:
    d = json.loads(json.dumps(served["read"]))
    d["unread_files"] = [{"role": role, "file": f"/w/{HOSTILE}", "detail": f"{i}{HOSTILE}"} for i, role in enumerate(KINDS)]
    html = _html(d)
    assert "<img" not in html
    for i in range(len(KINDS)):
        assert html_lib.escape(f"{i}{HOSTILE}", quote=True).replace("&#x27;", "&#39;") + "</div>" in html


@needs_node
@pytest.mark.parametrize("role", KINDS)
def test_the_overviews_row_is_an_error_until_the_file_is_read(served, role: str) -> None:
    got = _check_run(f"""
  checkRoute("checkpoints"); pending.shift().resolve({json.dumps(served[role])}); await tick(); await tick();
  const e = entry("checkpoints"); Object.assign(out, {{state: e.state, detail: e.detail, ok: e.ok ?? null}});
  checkRoute("checkpoints"); pending.shift().resolve({json.dumps(served["read"])}); await tick(); await tick();
  out.after = entry("checkpoints").state;
""")
    assert got == {"state": "error", "detail": served[role]["unread_files"][0]["detail"], "ok": None, "after": "counted"}
