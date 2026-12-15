"""`s1 web --records / --fit / --policy / --canary`: a workspace served under other file names than its
defaults, such as the demo's choice and score files."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops.cli import WEB_FILE_FLAGS
from s1ops.cli import main as cli_main
from s1ops.contracts.records import read_records
from s1ops.contracts.schemas import load_policies
from s1ops.demo import generate_workspace
from s1ops.monitor.drift import audit_drift, score_histograms
from s1ops.web.app import create_app

LOOPBACK = {"client": ("127.0.0.1", 50000), "base_url": "http://127.0.0.1:8765"}


@pytest.fixture(scope="module")
def ws(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("demo") / "w"
    paths = generate_workspace(root)
    # A current side under a name of its own, sharing the categorical questions (the demo has none): every
    # other row, so each side's counts show which file a report read.
    canary = root / "canary_categorical.jsonl"
    lines = Path(paths["records_categorical"]).read_text(encoding="utf-8").splitlines(keepends=True)
    canary.write_text("".join(lines[::2]), encoding="utf-8")
    return {**paths, "root": root, "canary_categorical": str(canary)}


@pytest.fixture
def served(monkeypatch) -> list:
    import uvicorn

    calls: list = []
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: calls.append((app, host, port)))
    return calls


def _flags(ws: dict) -> list[str]:
    return [
        "--records", ws["records_categorical"],
        "--fit", ws["fits_categorical"],
        "--policy", ws["policy_categorical"],
        "--canary", ws["canary_categorical"],
    ]  # fmt: skip


def _client(served: list) -> TestClient:
    (app, _, _), = served
    return TestClient(app, **LOOPBACK)


def _refused(capsys, argv: list[str]) -> str:
    capsys.readouterr()
    assert cli_main(argv) == 1
    err = capsys.readouterr().err
    assert err.startswith("s1: ") and err.count("\n") == 1
    return err[len("s1: "):-1]


def test_the_four_flags_serve_the_files_they_name(ws, served) -> None:
    assert cli_main(["web", "--workspace", str(ws["root"]), *_flags(ws)]) == 0
    client = _client(served)

    overview = client.get("/api/overview").json()
    files = overview["files"]
    assert files["records"] == ws["records_categorical"]
    assert files["fits"] == ws["fits_categorical"]
    assert files["policy"] == ws["policy_categorical"]
    assert files["records_canary"] == ws["canary_categorical"]
    assert files["compare_records"] == str(ws["root"] / "records_kev.jsonl")  # no flag: the default name
    assert overview["missing_files"] == []

    groups = client.get("/api/groups").json()["groups"]
    assert sorted((g["primitive"], g["n"]) for g in groups) == [("choice", 150), ("score", 150)]
    assert sorted((g["primitive"], g["has_fit"]) for g in overview["groups"]) == [("choice", True), ("score", True)]


def test_drift_reads_the_canary_and_policy_given(ws, served) -> None:
    assert cli_main(["web", "--workspace", str(ws["root"]), *_flags(ws)]) == 0
    client = _client(served)

    refs = read_records(ws["records_categorical"], use_calib=True)
    curs = read_records(ws["canary_categorical"], use_calib=True)
    expected = audit_drift(refs, curs, policies=load_policies(ws["policy_categorical"]))
    drift = client.get("/api/drift").json()
    assert drift == expected
    assert drift["summary"]["n_questions"] == 2
    assert sorted((q["n_ref_answered"], q["n_cur_answered"]) for q in drift["questions"]) == [(150, 75), (150, 75)]
    # The categorical policy routes these groups; the workspace's noul policy.json has none of them.
    rates = [(q["escalation_rate_ref"], q["escalation_rate_cur"]) for q in drift["questions"]]
    assert all(ref is not None and cur is not None for ref, cur in rates), rates
    default_policy = audit_drift(refs, curs, policies=load_policies(ws["policy"]))
    assert all(q["escalation_rate_ref"] is None for q in default_policy["questions"])

    hist = client.get("/api/drift/histograms").json()
    assert hist["report"] == expected
    assert hist["histograms"] == score_histograms(refs, curs)


def test_checkpoints_read_the_files_given(ws, served) -> None:
    assert cli_main(["web", "--workspace", str(ws["root"]), *_flags(ws)]) == 0
    report = _client(served).get("/api/checkpoints").json()
    files = report["display"]["files"]
    assert files["records"] == [ws["records_categorical"], str(ws["root"] / "records_kev.jsonl"), ws["canary_categorical"]]
    assert files["policy"] == ws["policy_categorical"]
    (served_model,) = [c for c in report["checkpoints"] if c["checkpoint"] == "jev-1.13.0"]
    counts = sorted((Path(g["file"]).name, g["primitive"], g["n_records"]) for g in served_model["groups"])
    assert counts == [
        ("canary_categorical.jsonl", "choice", 75),
        ("canary_categorical.jsonl", "score", 75),
        ("records_categorical.jsonl", "choice", 150),
        ("records_categorical.jsonl", "score", 150),
    ]
    assert sorted(p["primitive"] for p in served_model["policies"]) == ["choice", "score"]  # the categorical policy


def test_checkpoints_count_a_file_named_twice_once(ws, served, monkeypatch) -> None:
    # The workspace's own records.jsonl, named again by --canary under another spelling.
    monkeypatch.chdir(ws["root"].parent)
    alias = os.path.join(ws["root"].name, "records.jsonl")
    assert cli_main(["web", "--workspace", str(ws["root"]), "--canary", alias]) == 0
    report = _client(served).get("/api/checkpoints").json()
    assert report["display"]["files"]["records"] == [str(ws["root"] / "records.jsonl"), str(ws["root"] / "records_kev.jsonl")]
    (served_model,) = [c for c in report["checkpoints"] if c["checkpoint"] == "jev-1.13.0"]
    assert served_model["n_records"] == len(read_records(ws["records"]))


def test_without_flags_the_workspace_is_served_as_before(ws, served) -> None:
    assert cli_main(["web", "--workspace", str(ws["root"])]) == 0
    served_overview = _client(served).get("/api/overview").json()
    assert served_overview == TestClient(create_app(ws["root"]), **LOOPBACK).get("/api/overview").json()
    assert served_overview["files"]["records"] == str(ws["root"] / "records.jsonl")
    assert served_overview["files"]["policy"] == str(ws["root"] / "policy.json")


def test_a_flag_path_is_relative_to_the_current_directory(ws, served, capsys, monkeypatch) -> None:
    monkeypatch.chdir(ws["root"].parent)
    rel = os.path.join(ws["root"].name, "records_categorical.jsonl")
    assert cli_main(["web", "--workspace", str(ws["root"]), "--records", rel]) == 0
    assert _client(served).get("/api/overview").json()["files"]["records"] == rel
    served.clear()
    # Not looked for under --workspace.
    assert _refused(capsys, ["web", "--workspace", str(ws["root"]), "--records", "records_categorical.jsonl"]) == (
        "records file not found: records_categorical.jsonl")
    assert served == []


@pytest.mark.parametrize(
    ("flag", "what", "hint"),
    [
        ("records", "records file", ""),
        ("fit", "fits file", " (run `s1 fit` first)"),
        ("policy", "policy file", " (run `s1 policy tune` first)"),
        ("canary", "canary records file", ""),
    ],
)
def test_a_flag_naming_no_usable_file_is_refused_before_serving(ws, served, capsys, tmp_path, flag, what, hint) -> None:
    base = ["web", "--workspace", str(ws["root"])]
    missing = tmp_path / "none"
    assert _refused(capsys, [*base, f"--{flag}", str(missing)]) == f"{what} not found: {missing}{hint}"
    assert _refused(capsys, [*base, f"--{flag}", str(tmp_path)]) == f"{what} is a directory: {tmp_path}"
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    assert _refused(capsys, [*base, f"--{flag}", str(fifo)]) == (
        f"{what} is not a regular file: {fifo} (the workbench reads it again on every request)")
    assert served == []


@pytest.mark.parametrize("flag", WEB_FILE_FLAGS)
@pytest.mark.parametrize("there", [True, False])
def test_db_does_not_take_a_file_flag(ws, served, capsys, tmp_path, flag, there) -> None:
    value = ws["records_categorical"] if there else str(tmp_path / "none.jsonl")
    assert _refused(capsys, ["web", "--db", str(tmp_path / "none.db"), f"--{flag}", value]) == (
        f"--db does not take --{flag}: a file given by name is served with one workspace "
        f"(`s1 web --workspace DIR --{flag} PATH`)")
    assert served == []


@pytest.mark.parametrize("kwarg", ["records_path", "fits_path", "policy_path", "canary_records_path"])
def test_create_app_refuses_a_path_a_response_cannot_hold(tmp_path, kwarg) -> None:
    # A file name that is not UTF-8 reaches Python with surrogate escapes; /api/overview names the file.
    with pytest.raises(ValueError) as e:
        create_app(tmp_path, **{kwarg: str(tmp_path / "bad-\udcff.jsonl")})
    assert str(e.value) == f"{kwarg} holds a lone surrogate (U+DCFF), which is not a character (a file name that is not UTF-8)"
    # No file name holds a NUL, and the first look at one would be a 500.
    with pytest.raises(ValueError) as e:
        create_app(tmp_path, **{kwarg: str(tmp_path / "bad\x00.jsonl")})
    assert str(e.value) == f"{kwarg} holds a NUL character, which no file name can"


def test_create_app_uses_a_given_path_even_when_it_is_missing(tmp_path) -> None:
    # A workspace without policy.json or records_canary.jsonl falls back to examples/data, looked up on every
    # request; a path given is used as it is.
    root = tmp_path / "w"
    generate_workspace(root)
    fallback = root / "examples" / "data"
    fallback.mkdir(parents=True)
    for name in ("policy.json", "records_canary.jsonl"):
        shutil.copyfile(root / name, fallback / name)
        (root / name).rename(root / f"{name}.later")
    default_client = TestClient(create_app(root), **LOOPBACK)
    default = default_client.get("/api/overview").json()
    assert default["files"]["policy"] == str(fallback / "policy.json")
    assert default["files"]["records_canary"] == str(fallback / "records_canary.jsonl")
    for name in ("policy.json", "records_canary.jsonl"):
        (root / f"{name}.later").rename(root / name)
    again = default_client.get("/api/overview").json()
    assert again["files"]["policy"] == str(root / "policy.json")
    assert again["files"]["records_canary"] == str(root / "records_canary.jsonl")

    client = TestClient(
        create_app(root, policy_path=root / "none.json", canary_records_path=root / "none.jsonl"), **LOOPBACK
    )
    overview = client.get("/api/overview").json()
    assert overview["files"]["policy"] is None
    assert overview["files"]["records_canary"] is None
    assert sorted(overview["missing_files"]) == ["none.json", "none.jsonl"]
    assert client.get("/api/drift").json()["summary"]["n_questions"] == 0


@pytest.mark.parametrize("flag", ["workspace", "db", "sheet", *WEB_FILE_FLAGS])
def test_web_demo_rejects_all_external_inputs_before_opening_them(flag, capsys, served):
    reason = _refused(capsys, ["web", "--demo", "--" + flag, "missing"])
    assert "--demo" in reason and "--" + flag in reason
    assert not served


@pytest.mark.parametrize("bad", [["--host", "0.0.0.0"], ["--port", "-1"], ["--port", "65536"]])
def test_web_demo_checks_address_before_generating(bad, capsys, served):
    assert bad[0] in _refused(capsys, ["web", "--demo", *bad])
    assert not served


@pytest.mark.parametrize("args,expected", [([], 0), (["--port", "8787", "--host", "localhost"], 8787)])
def test_web_demo_is_disposable_and_does_not_open_the_working_directory(tmp_path, monkeypatch, args, expected):
    import uvicorn

    monkeypatch.chdir(tmp_path)
    original = tmp_path / "records.jsonl"
    original.write_text("not a record", encoding="utf-8")
    roots = []

    def serve(app, host, port):
        assert (host, port) == ("127.0.0.1", expected)
        with TestClient(app, **LOOPBACK) as client:
            overview = client.get("/api/overview").json()
            assert overview["temporary_demo"] is True and overview["n_records"] > 0
            root = Path(overview["workspace"])
            roots.append(root)
            assert root != tmp_path and root.is_dir()
            assert not list(root.glob("*key*"))
            sheet = client.get("/api/sheet")
            assert "no-store" in sheet.headers["cache-control"]
            form = sheet.json()["sheet"]
            assert form["temporary_demo"] and len(form["items"]) == 12
            assert "key" not in form
            assert client.get("/api/sheet", headers={"Host": "example.org"}).status_code == 403
            assert "script-src" in client.get("/").headers["content-security-policy"]

    monkeypatch.setattr(uvicorn, "run", serve)
    assert cli_main(["web", "--demo", *args]) == 0
    assert len(roots) == 1 and not roots[0].exists()
    assert list(tmp_path.iterdir()) == [original] and original.read_text() == "not a record"


def test_web_demo_cleans_up_on_startup_failure(monkeypatch):
    import uvicorn

    roots = []

    def fail(app, host, port):
        with TestClient(app, **LOOPBACK) as client:
            roots.append(Path(client.get("/api/overview").json()["workspace"]))
        raise SystemExit(1)

    monkeypatch.setattr(uvicorn, "run", fail)
    with pytest.raises(SystemExit):
        cli_main(["web", "--demo"])
    assert len(roots) == 1 and not roots[0].exists()


def test_web_normal_workspace_preserves_default_port_and_has_no_demo_marker(tmp_path, served):
    assert cli_main(["web", "--workspace", str(tmp_path)]) == 0
    assert served[0][1:] == ("127.0.0.1", 8765)
    assert "temporary_demo" not in _client(served).get("/api/overview").json()


def test_container_demo_uses_only_a_synthetic_snapshot_across_the_bridge(tmp_path):
    from s1ops.cli import _demo_sheet

    sheet = _demo_sheet(tmp_path)
    bridge = dict(base_url="http://127.0.0.1:8765", client=("172.17.0.1", 50000))
    raw = sheet.read_bytes()
    with pytest.raises(ValueError):
        create_app(tmp_path, synthetic_review=raw)
    with pytest.raises(ValueError):
        create_app(tmp_path, sheet_path=sheet, temporary_demo=True, synthetic_review=raw)
    with TestClient(create_app(tmp_path, sheet_path=sheet, temporary_demo=True), **bridge) as client:
        assert client.get("/api/sheet").status_code == 403
    sheet.write_text("replaced")
    with TestClient(create_app(tmp_path, temporary_demo=True, synthetic_review=raw), **bridge) as client:
        form = client.get("/api/sheet").json()["sheet"]
        assert form["temporary_demo"] and len(form["items"]) == 12
        for headers in ({"Host": "example.org"}, {"X-Forwarded-For": "127.0.0.1"}):
            assert client.get("/api/sheet", headers=headers).status_code == 403
