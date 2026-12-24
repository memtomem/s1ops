"""The simulator's copyable Python code (`display.tune_python`): the policy `display.tune_command` writes,
for the pip package, which has no CLI. Each test that runs both removes the command's file before the code runs."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops.web import app
from s1ops.web.app import create_app, tune_command, tune_python
from tests.test_web_policy import _view, needs_node
from tests.test_web_tune_command import _copy, _get, _output, _run, _split, _symlink, shared, ws  # noqa: F401

KW = dict(band=(0.25, 0.75), use_calib=False, error_budget=0.2, cost_s1=0.0, cost_sys2=1.0)


def _policies(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    for row in doc["policies"]:
        row.pop("created_at")
    return doc


def _same_file(d: dict, root: Path, monkeypatch, cwd: Path) -> dict:
    """Runs the command, then the code in a new process, and returns the policy both wrote."""
    out = _output(str(root), _run(d["display"]["tune_command"], monkeypatch))
    want = _policies(out)
    out.unlink()
    done = subprocess.run([sys.executable, "-c", d["display"]["tune_python"]], cwd=cwd, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert _policies(out) == want
    (row,) = want["policies"]
    return row


def _literals(code: str) -> list:
    """The file read, the group's key and the file written, as Python reads them."""
    found = {}
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "key":
            found["key"] = ast.literal_eval(node.value)
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "read_records_hashed":
            found["read"] = ast.literal_eval(node.args[0])
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "save_policies":
            found["write"] = ast.literal_eval(node.args[1])
    return [found["read"], found["key"], found["write"]]


@pytest.mark.parametrize("use_calib", [True, False])
@pytest.mark.parametrize("budget", [0.1, 0.05])
@pytest.mark.parametrize("primitive", ["noul", "choice", "score"])
def test_the_code_writes_the_file_the_command_writes(ws, tmp_path, monkeypatch, primitive, budget, use_calib) -> None:  # noqa: F811
    root = tmp_path / "it's a \"work\" space"
    shutil.copytree(Path(ws["records"]).parent, root)
    records = root / ("records.jsonl" if primitive == "noul" else "records_categorical.jsonl")
    d = _get(TestClient(create_app(root, records_path=records)), primitive=primitive, error_budget=budget,
             use_calib=use_calib, tau_low=0.6, tau_high=0.35, cost_s1=0.001, cost_sys2=0.02)
    # No policy file shows the costs, which price only the F1 band's sweep.
    (call,) = [n for n in ast.walk(ast.parse(d["display"]["tune_python"])) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "tune_policy"]
    assert {k.arg: k.value.value for k in call.keywords if k.arg.startswith("cost_")} == {"cost_s1": 0.001, "cost_sys2": 0.02}
    row = _same_file(d, root, monkeypatch, tmp_path)  # from another folder: the paths are absolute
    assert (row["primitive"], row["calibrated"], row["fit_sha256"] is not None) == (primitive, use_calib, use_calib)
    assert (row["band_lo"], row["band_hi"]) == ((0.35, 0.6) if primitive == "noul" else (None, None))
    assert row["error_budget"] == (None if primitive == "noul" and budget == 0.1 else budget)
    assert row["source_sha256"]


@pytest.mark.parametrize("primitive", ["noul", "choice"])
def test_a_group_that_shares_its_names_is_the_one_tuned(shared, tmp_path, monkeypatch, primitive) -> None:  # noqa: F811
    root = tmp_path / "w"
    shutil.copytree(shared, root)
    d = _get(TestClient(create_app(root)), question_id="refund", model_served="m", primitive=primitive)
    assert _same_file(d, root, monkeypatch, tmp_path)["primitive"] == primitive


@pytest.mark.parametrize("model", ["m 1", "a'b\"c", "-m", "m\\n", '"""', "'); import os  #", "모델 ✓"])
def test_every_name_stays_one_string(tmp_path, model) -> None:
    folder = tmp_path / "it's"
    records = folder / "-r \\x 'y'.jsonl"
    code = tune_python(folder, records, ("q-1", model, "noul"), **KW)
    out = _split(tune_command(folder, records, ("q-1", model, "noul"), **KW))[1][-1]
    assert _literals(code) == [str(records), ("q-1", model, "noul"), str(folder / out)]


@pytest.mark.parametrize("ch", ["\n", chr(0x202E)])
def test_no_code_is_served_where_no_command_is(tmp_path, ch) -> None:
    row = {"schema": "s1-record/1", "dataset": "d", "question_id": "q-1", "primitive": "noul", "model_requested": f"a{ch}b", "model_served": f"a{ch}b"}
    (tmp_path / "records.jsonl").write_text(
        "".join(json.dumps({**row, "item_id": f"i{i}", "p": 0.9 if i % 2 else 0.1, "label": bool(i % 2)}) + "\n" for i in range(20)), encoding="utf-8"
    )
    display = _get(TestClient(create_app(tmp_path)))["display"]
    assert (display["tune_command"], display["tune_python"]) == (None, None)


# ---- a server in a container ----


@pytest.fixture
def mount(tmp_path, monkeypatch) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(app, "_in_container", lambda: True)
    monkeypatch.setattr(app, "CONTAINER_MOUNT", str(data))
    return data


@pytest.mark.parametrize("below", ["", "team/refunds"])
def test_in_a_container_the_code_runs_from_the_mounted_folder(ws, mount, tmp_path, monkeypatch, below) -> None:  # noqa: F811
    root = mount / below
    shutil.copytree(Path(ws["records"]).parent, root, dirs_exist_ok=True)
    d = _get(TestClient(create_app(root)), tau_low=0.35, tau_high=0.6)
    assert d["display"]["python_in_mount"] is True and str(mount) not in d["display"]["tune_python"]
    out = _output(str(root), _run(d["display"]["tune_command"], monkeypatch))
    want = _policies(out)
    out.unlink()
    # The host's folder has another name than the container's.
    host = tmp_path / "somewhere"
    mount.rename(host)
    subprocess.run([sys.executable, "-c", d["display"]["tune_python"]], cwd=host, check=True, capture_output=True)
    assert _policies(host / below / out.name) == want


def test_in_a_container_links_are_followed_and_both_paths_must_be_mounted(mount, tmp_path) -> None:
    (mount / "real").mkdir()
    (mount / "real" / "r.jsonl").write_text("", encoding="utf-8")
    _symlink(mount / "link", mount / "real")
    key = ("q-1", "m", "noul")
    for folder in (mount / "real", mount / "link"):
        assert _literals(tune_python(folder, folder / "r.jsonl", key, **KW)) == ["real/r.jsonl", key, "real/policy.q-1.m.json"]
    other = tmp_path / "other"
    other.mkdir()
    # Out of the mount and back into it, which the host may not repeat.
    _symlink(other / "back", mount / "real")
    _symlink(mount / "round", other / "back")
    assert _literals(tune_python(mount / "round", mount / "round" / "r.jsonl", key, **KW)) == ["real/r.jsonl", key, "real/policy.q-1.m.json"]
    assert tune_python(other, other / "r.jsonl", key, **KW) is None
    assert tune_python(mount, other / "r.jsonl", key, **KW) is None
    _symlink(mount / "out", other)
    assert tune_python(mount / "out", mount / "real" / "r.jsonl", key, **KW) is None


@pytest.mark.parametrize("target", ["current.json", "/data/current.json", "missing/../r.jsonl", "../outside.json"])
def test_in_a_container_a_link_at_the_written_file_gets_no_code(mount, monkeypatch, target) -> None:
    """An absolute link would open the host's own file of that path."""
    (mount / "r.jsonl").write_text("", encoding="utf-8")
    key, out = ("q-1", "m", "noul"), mount / "policy.q-1.m.json"
    _symlink(out, Path(target))
    assert tune_python(mount, mount / "r.jsonl", key, **KW) is None
    out.unlink()
    out.write_text("{}", encoding="utf-8")  # a file already there is replaced, as by the command
    assert _literals(tune_python(mount, mount / "r.jsonl", key, **KW)) == ["r.jsonl", key, "policy.q-1.m.json"]
    # Outside a container the paths are the command's, and so is what a link leads to.
    out.unlink()
    _symlink(out, Path(target))
    monkeypatch.setattr(app, "_in_container", lambda: False)
    assert _literals(tune_python(mount, mount / "r.jsonl", key, **KW))[2] == str(out)


# ---- the page ----


@needs_node
def test_the_page_shows_the_code_escaped_and_only_when_it_is_served(ws) -> None:  # noqa: F811
    d = _get(TestClient(create_app(Path(ws["records"]).parent)))
    html = _view(d)["html"]
    assert "Reproduce in Python" in html and 'data-act="policy-copy-python">Copy code</button>' in html
    assert 'id="policy-python-status" class="sub" role="status"' in html and "runs in a container" not in html
    hostile = _view({**d, "display": {**d["display"], "tune_python": "import s1\n<img src=x>&\n", "python_in_mount": True}})["html"]
    assert '<code id="policy-python">import s1\n&lt;img src=x&gt;&amp;\n</code>' in hostile and "<img" not in hostile
    assert "from the folder you mounted at /data" in hostile
    gone = _view({**d, "display": {**d["display"], "tune_python": None}})["html"]
    assert "Reproduce with the CLI" in gone and "policy-python" not in gone and "Reproduce in Python" not in gone


@needs_node
def test_the_code_button_copies_the_code_and_not_the_command() -> None:
    call = 'copyPolicyCommand("policy-python")'
    out = _copy("{clipboard: {writeText: async text => { written.push(text); }}}", call, "policy-python")
    assert out == {"ok": True, "written": ["import s1\n"], "selected": [], "status": "Copied."}
    out = _copy("{}", call, "policy-python")
    assert (out["ok"], out["selected"], out["status"]) == (False, ["import s1\n"], "Could not copy: the code is selected instead.")
