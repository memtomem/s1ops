"""The simulator's copyable `s1 policy tune` command (`display.tune_command`): quoted for a POSIX
shell, run from the workspace, and writing the policy the simulator shows, which the workbench then
counts as the active band (noul) or tunes to the simulator's threshold (choice, score)."""

from __future__ import annotations

import contextlib
import io
import json
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops.cli import build_parser
from s1ops.cli import main as cli_main
from s1ops.contracts.schemas import load_policies
from s1ops.demo import generate_workspace
from s1ops.web.app import create_app, tune_command
from tests.test_web_policy import _view, needs_node
from tests.test_web_render import _all_functions, _node


@pytest.fixture(scope="module")
def ws(tmp_path_factory) -> dict:
    return generate_workspace(tmp_path_factory.mktemp("ws") / "w")


def _get(client: TestClient, **params) -> dict:
    r = client.get("/api/simulate-policy", params=params)
    assert r.status_code == 200, r.text
    return r.json()


def _split(command: str) -> tuple[str, list[str]]:
    """The directory the command changes into and the `s1` arguments, as a POSIX shell reads them."""
    words = shlex.split(command)
    assert words[0] == "cd" and words[2] == "&&" and words[3] == "s1", words
    return words[1], words[4:]


def _run(command: str, monkeypatch) -> list[str]:
    where, argv = _split(command)
    monkeypatch.chdir(where)
    with contextlib.redirect_stdout(io.StringIO()):
        assert cli_main(argv) == 0
    return argv


def _output(where: str, argv: list[str]) -> Path:
    return Path(where) / argv[argv.index("-o") + 1]


# ---- the command ----


def test_the_noul_command_names_the_simulation(ws) -> None:
    d = _get(TestClient(create_app(Path(ws["records"]).parent)), tau_low=0.6, tau_high=0.3, cost_s1=0.001, cost_sys2=0.02, error_budget=0.05)
    where, argv = _split(d["display"]["tune_command"])
    assert where == str(Path(ws["records"]).parent.resolve())
    g = d["group"]
    assert argv == ["policy", "tune", "records.jsonl", f"--question={g['question_id']}", f"--model={g['model_served']}",
                    "--band", "0.3", "0.6", "--use-calib", "--error-budget", "0.05", "--cost-s1", "0.001", "--cost-sys2", "0.02",
                    "-o", f"policy.{g['question_id']}.{g['model_served']}.json"]


def test_a_band_at_the_starting_budget_names_none(ws, tmp_path, monkeypatch) -> None:
    """The simulator's starting budget is nobody's choice, so the band's policy is not held to it (#341)."""
    root = tmp_path / "w"
    shutil.copytree(Path(ws["records"]).parent, root)
    client = TestClient(create_app(root))
    for asked, recorded in ((None, None), (0.1, None), (0.2, 0.2)):
        d = _get(client, tau_low=0.3, tau_high=0.6, **({} if asked is None else {"error_budget": asked}))
        argv = _run(d["display"]["tune_command"], monkeypatch)
        assert ("--error-budget" in argv) == (recorded is not None) and d["display"]["policy_budget"] == recorded
        (policy,) = load_policies(_output(str(root), argv))
        assert (policy.band_lo, policy.band_hi, policy.error_budget) == (0.3, 0.6, recorded)


@needs_node
def test_the_caption_says_whether_the_command_names_the_budget(ws) -> None:
    root = Path(ws["records"]).parent
    noul = TestClient(create_app(root))
    choice = TestClient(create_app(root, records_path=ws["records_categorical"]))
    for d, named in ((_get(noul), False), (_get(noul, error_budget=0.2), True), (_get(choice, primitive="choice"), True)):
        html = _view(d)["html"]
        assert ("at the costs and budget set above." in html, "at the costs set above, with no error budget." in html) == (named, not named)


def test_raw_probabilities_leave_out_use_calib(ws) -> None:
    d = _get(TestClient(create_app(Path(ws["records"]).parent)), use_calib=False)
    assert d["distribution"] == "raw" and "--use-calib" not in _split(d["display"]["tune_command"])[1]


@pytest.mark.parametrize("primitive", ["choice", "score"])
def test_a_choice_or_score_command_has_no_band(ws, primitive) -> None:
    client = TestClient(create_app(Path(ws["records"]).parent, records_path=ws["records_categorical"]))
    argv = _split(_get(client, primitive=primitive)["display"]["tune_command"])[1]
    assert "--band" not in argv and argv[2] == "records_categorical.jsonl"
    assert argv[argv.index("--error-budget") + 1] == "0.1"  # it routes these, so it is always named


@pytest.mark.parametrize(
    "model",
    ["m 1", "m;rm -rf x", "$(touch pwned)", "`id`", "a'b\"c", "-m", "--band", "m\\n", "모델 ✓"],
)
def test_every_value_stays_one_argument_and_none_is_an_option(tmp_path, model) -> None:
    ws = tmp_path / "work space; $(x)"
    ws.mkdir()
    rec = ws / "-records 'x'.jsonl"
    command = tune_command(ws, rec, ("q-1", model, "noul"), band=(0.25, 0.75), use_calib=False, error_budget=0.2, cost_s1=0.0, cost_sys2=1.0)
    where, argv = _split(command)
    assert where == str(ws)
    args = build_parser().parse_args(argv)
    assert (args.records, args.question, args.model, args.band) == ("./-records 'x'.jsonl", "q-1", model, [0.25, 0.75])
    assert (args.use_calib, args.error_budget, args.cost_s1, args.cost_sys2) == (False, 0.2, 0.0, 1.0)
    assert "/" not in args.output and args.output.startswith("policy.q-1.") and args.output.endswith(".json")


def test_a_records_file_outside_the_workspace_is_absolute(tmp_path) -> None:
    (tmp_path / "ws").mkdir()
    rec = tmp_path / "elsewhere" / "r.jsonl"
    argv = _split(tune_command(tmp_path / "ws", rec, ("q-1", "m", "noul"), band=None, use_calib=True,
                               error_budget=0.1, cost_s1=0.1, cost_sys2=0.2))[1]
    assert argv[2] == str(rec)


def test_a_relative_workspace_and_records_path_are_made_absolute(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ws").mkdir()
    where, argv = _split(tune_command("ws", "ws/sub/r.jsonl", ("q-1", "m", "noul"), band=None, use_calib=False,
                                      error_budget=0.1, cost_s1=0.1, cost_sys2=0.2))
    assert where == str(tmp_path / "ws") and argv[2] == "sub/r.jsonl"


def _symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("no symbolic links here")


def _shell_folder(where: str) -> str:
    """Where a shell's own `cd`, which drops `..` as text, ends up."""
    return subprocess.run(["sh", "-c", f"cd {shlex.quote(where)} && pwd -P"], check=True, capture_output=True, text=True).stdout.rstrip("\n")


@pytest.mark.parametrize("decoy", [True, False])
def test_the_command_runs_in_the_folder_the_workbench_read(ws, tmp_path, monkeypatch, decoy) -> None:
    """`a/link/..` is `b`, not `a`, when `a/link` points to `b/inner` (#348)."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    (b / "inner").mkdir(parents=True)
    shutil.copy(ws["records"], b / "records.jsonl")
    if decoy:
        shutil.copy(ws["records"], a / "records.jsonl")
    _symlink(a / "link", b / "inner")
    d = _get(TestClient(create_app(a / "link" / "..")), tau_low=0.35, tau_high=0.65)
    command = d["display"]["tune_command"]
    where, argv = _split(command)
    assert _shell_folder(where) == str(b.resolve()) and argv[2] == "records.jsonl"
    _run(command, monkeypatch)
    assert _output(where, argv).resolve().parent == b.resolve() and not list(a.glob("policy.*"))


def test_a_path_is_kept_as_given_where_folding_it_is_right(tmp_path) -> None:
    (tmp_path / "real" / "sub").mkdir(parents=True)
    _symlink(tmp_path / "link", tmp_path / "real")
    kw = dict(band=None, use_calib=False, error_budget=0.1, cost_s1=0.1, cost_sys2=0.2)
    for given in (tmp_path / "link", tmp_path / "link" / "sub" / ".."):
        where, argv = _split(tune_command(given, given / "r.jsonl", ("q-1", "m", "noul"), **kw))
        assert where == str(tmp_path / "link") and _shell_folder(where) == str((tmp_path / "real").resolve())


def test_a_records_file_named_through_a_link_s_parent_is_the_one_read(tmp_path) -> None:
    (tmp_path / "real" / "sub").mkdir(parents=True)
    (tmp_path / "ws").mkdir()
    _symlink(tmp_path / "ws" / "link", tmp_path / "real" / "sub")
    (tmp_path / "real" / "r.jsonl").write_text("read", encoding="utf-8")
    (tmp_path / "ws" / "r.jsonl").write_text("another", encoding="utf-8")
    given = tmp_path / "ws" / "link" / ".." / "r.jsonl"
    assert given.read_text(encoding="utf-8") == "read"
    where, argv = _split(tune_command(tmp_path / "ws", given, ("q-1", "m", "noul"), band=None, use_calib=False,
                                      error_budget=0.1, cost_s1=0.1, cost_sys2=0.2))
    assert (Path(where) / argv[2]).read_text(encoding="utf-8") == "read"


# ---- a question id and model that groups of two primitives share (#349) ----


@pytest.fixture
def shared(tmp_path) -> Path:
    root = tmp_path / "shared"
    root.mkdir()
    rows = []
    for n in range(40):
        base = {"schema": "s1-record/1", "dataset": "d", "question_id": "refund", "model_requested": "m", "model_served": "m"}
        p = (n + 0.5) / 40
        rows.append({**base, "item_id": f"n{n}", "primitive": "noul", "p": p, "label": n % 5 != 0 and p > 0.4})
        rows.append({**base, "item_id": f"c{n}", "primitive": "choice", "choice": "A", "probabilities": {"A": 0.5 + n / 100, "B": 0.5 - n / 100},
                     "confidence": 0.5 + n / 100, "label": "A" if n > 10 else "B"})
    (root / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return root


def test_each_group_s_command_writes_its_own_policy(shared, monkeypatch) -> None:
    client = TestClient(create_app(shared))
    files = {}
    for primitive in ("noul", "choice"):
        d = _get(client, primitive=primitive, tau_low=0.35, tau_high=0.65)
        argv = _run(d["display"]["tune_command"], monkeypatch)
        assert f"--primitive={primitive}" in argv
        files[primitive] = _output(str(shared), argv)
        assert [p.primitive for p in load_policies(files[primitive])] == [primitive]
    assert files["noul"] != files["choice"]
    # After Refresh the simulator reads each group's own file.
    for primitive, path in files.items():
        current = _get(client, primitive=primitive)["current_policy"]
        assert (current["file"], current["policy"]["primitive"]) == (path.name, primitive)


def test_no_two_groups_write_one_file() -> None:
    from s1ops.web.app import tuned_policy_name

    assert tuned_policy_name("q-30076be2728be682", "jev-1.13.0") == "policy.q-30076be2728be682.jev-1.13.0.json"
    hashed = tuned_policy_name("refund", "m", "noul")
    # A model named as the hashed file ends, by either separator.
    tail = hashed.removeprefix("policy.refund.").removesuffix(".json")
    keys = [("refund", "m"), ("refund", "m", "noul"), ("refund", "m", "choice"), ("refund", tail), ("refund", tail.replace("+", ".")),
            ("a.b", "c"), ("a", "b.c"), ("a/b", "c"), ("a:b", "c"), ("a_b", "c")]
    assert len({tuned_policy_name(*key) for key in keys}) == len(keys)


def test_a_group_that_shares_nothing_names_no_primitive(ws) -> None:
    argv = _split(_get(TestClient(create_app(Path(ws["records"]).parent)))["display"]["tune_command"])[1]
    assert not any(a.startswith("--primitive") for a in argv)


def test_the_command_line_selects_by_primitive(shared, tmp_path, capsys) -> None:
    rec, out = str(shared / "records.jsonl"), tmp_path / "p.json"
    band = ["policy", "tune", rec, "-o", str(out), "--question", "refund", "--model", "m", "--band", "0.2", "0.8"]
    assert cli_main(band) == 1 and not out.exists()
    assert capsys.readouterr().err == f"s1: --band applies to one noul group, and refund (m) names 2 groups in {rec}; add --primitive noul\n"
    others = tmp_path / "others.jsonl"  # a choice and a score group, so there is no noul one to name
    rows = [json.loads(line) for line in Path(rec).read_text(encoding="utf-8").splitlines()]
    others.write_text("".join(json.dumps(r if r["primitive"] == "choice" else {**{k: v for k, v in r.items() if k != "p"}, "primitive": "score", "score": 1,
                                         "probabilities": {"0": 0.3, "1": 0.7}, "confidence": 0.7, "label": 1}) + "\n" for r in rows), encoding="utf-8")
    assert cli_main(["policy", "tune", str(others), *band[3:]]) == 1
    assert capsys.readouterr().err == f"s1: --band applies to one noul group, and refund (m) names 2 groups in {others}, none of them noul\n"
    assert cli_main([*band, "--primitive", "choice"]) == 1
    assert capsys.readouterr().err == "s1: --band applies to a noul group, and refund (m) is choice\n"
    assert cli_main(["policy", "tune", rec, "-o", str(out), "--primitive", "score"]) == 1
    assert capsys.readouterr().err.startswith(f"s1: no labeled groups matching --primitive score in {rec} ")
    assert cli_main([*band, "--primitive", "noul"]) == 0
    assert [(p.primitive, p.band_lo, p.band_hi) for p in load_policies(out)] == [("noul", 0.2, 0.8)]


# ---- running it ----


@pytest.mark.parametrize("use_calib", [True, False])
def test_the_noul_command_writes_the_active_band(ws, tmp_path, monkeypatch, use_calib) -> None:
    root = tmp_path / "w"
    shutil.copytree(Path(ws["records"]).parent, root)
    d = _get(TestClient(create_app(root)), tau_low=0.35, tau_high=0.65, use_calib=use_calib)
    argv = _run(d["display"]["tune_command"], monkeypatch)
    out = _output(str(root), argv)
    (policy,) = load_policies(out)
    assert (policy.band_lo, policy.band_hi, policy.calibrated) == (0.35, 0.65, use_calib)
    assert (policy.question_id, policy.model_served, policy.primitive) == tuple(d["group"][k] for k in ("question_id", "model_served", "primitive"))
    # The workbench reading that file counts its band as the simulator's active band.
    again = _get(TestClient(create_app(root, policy_path=out)), tau_low=0.35, tau_high=0.65, use_calib=use_calib)
    assert again["current_policy"]["same_distribution"] is True and again["current_policy"]["band"] == again["active_band"]
    # policy.json is left as it was.
    assert (root / "policy.json").read_bytes() == Path(ws["policy"]).read_bytes()


@pytest.mark.parametrize("primitive", ["choice", "score"])
def test_the_choice_or_score_command_writes_the_simulators_threshold(ws, tmp_path, monkeypatch, primitive) -> None:
    root = tmp_path / "w"
    shutil.copytree(Path(ws["records"]).parent, root)
    client = TestClient(create_app(root, records_path=root / "records_categorical.jsonl"))
    d = _get(client, primitive=primitive, error_budget=0.2)
    argv = _run(d["display"]["tune_command"], monkeypatch)
    (policy,) = load_policies(_output(str(root), argv))
    assert policy.mode == "error_budget" and policy.threshold == d["tuned_threshold"]["threshold"] and policy.error_budget == 0.2
    assert policy.primitive == primitive and policy.calibrated is (d["distribution"] == "calibrated")


def test_the_same_command_writes_the_same_policy(ws, tmp_path, monkeypatch) -> None:
    root = tmp_path / "w"
    shutil.copytree(Path(ws["records"]).parent, root)
    command = _get(TestClient(create_app(root)), tau_low=0.2, tau_high=0.8)["display"]["tune_command"]
    argv = _run(command, monkeypatch)
    first = json.loads(_output(str(root), argv).read_text(encoding="utf-8"))["policies"][0]["policy_sha256"]
    _run(command, monkeypatch)
    assert json.loads(_output(str(root), argv).read_text(encoding="utf-8"))["policies"][0]["policy_sha256"] == first


# ---- the page ----


@needs_node
def test_the_page_shows_the_command_escaped_with_a_copy_button(ws) -> None:
    d = _get(TestClient(create_app(Path(ws["records"]).parent)))
    hostile = {**d, "display": {**d["display"], "tune_command": "cd '/w' && s1 policy tune '<img src=x>' -o a&b"}}
    html = _view(hostile)["html"]
    assert '<code id="policy-command">cd &#39;/w&#39; &amp;&amp; s1 policy tune &#39;&lt;img src=x&gt;&#39; -o a&amp;b</code>' in html \
        or '<code id="policy-command">cd \'/w\' &amp;&amp; s1 policy tune \'&lt;img src=x&gt;\' -o a&amp;b</code>' in html
    assert 'data-act="policy-copy-command">Copy command</button>' in html and 'id="policy-command-status" class="sub" role="status"' in html
    assert "<img" not in html


@needs_node
def test_no_command_draws_no_section(ws) -> None:
    d = _get(TestClient(create_app(Path(ws["records"]).parent)))
    html = _view({**d, "display": {**d["display"], "tune_command": None}})["html"]
    assert "Reproduce with the CLI" not in html and "policy-command" not in html


def _copy(clipboard: str, call: str = "copyPolicyCommand()", shown: str = "policy-command") -> dict:
    return _node(f"""
const els = {{"policy-command": {{textContent: "cd /w && s1 policy tune r.jsonl"}}, "policy-command-status": {{textContent: ""}},
             "policy-python": {{textContent: "import s1\\n"}}, "policy-python-status": {{textContent: ""}}}};
const document = {{getElementById: id => els[id] || null, createRange: () => ({{selectNodeContents: n => {{ selected.push(n.textContent); }}}})}};
const selected = [];
const window = {{getSelection: () => ({{removeAllRanges: () => {{}}, addRange: () => {{}}}})}};
const written = [];
const navigator = {clipboard};
{_all_functions()}
{call}.then(ok => process.stdout.write(JSON.stringify({{ok, written, selected, status: els["{shown}-status"].textContent}})));
""")


@needs_node
def test_copy_writes_the_command_shown() -> None:
    out = _copy("{clipboard: {writeText: async text => { written.push(text); }}}")
    assert out == {"ok": True, "written": ["cd /w && s1 policy tune r.jsonl"], "selected": [], "status": "Copied."}


@needs_node
@pytest.mark.parametrize("clipboard", ["{clipboard: {writeText: async () => { throw new Error('denied'); }}}", "{}"])
def test_a_refused_clipboard_selects_the_command(clipboard) -> None:
    out = _copy(clipboard)
    assert out["ok"] is False and out["selected"] == ["cd /w && s1 policy tune r.jsonl"]
    assert out["status"] == "Could not copy: the command is selected instead."


# ---- the command for a server in a container ----


def test_outside_a_container_there_is_no_container_command(ws) -> None:
    assert _get(TestClient(create_app(Path(ws["records"]).parent)))["display"]["container_command"] is None


def test_a_container_command_wraps_the_served_command_whole(monkeypatch) -> None:
    from s1ops import __version__
    from s1ops.web import app

    monkeypatch.setattr(app, "_in_container", lambda: True)
    inner = "cd /data && s1 policy tune records.jsonl '--model=it'\"'\"'s $HOME' -o policy.q.m.json"
    line = app.container_tune_command(inner, "/data")
    words = shlex.split(line)
    # The inner command is one argument of `sh -c`, byte for byte, so the image's shell parses what
    # the plain command's shell would.
    assert words[-3:] == ["sh", "-c", inner]
    assert words[:2] == ["docker", "run"] and f"ghcr.io/memtomem/s1ops-community:{__version__}" in words
    assert "$PWD:/data" in words and "$(id -u):$(id -g)" in words and "none" in words
    assert not any(word.endswith(":ro") for word in words)
    assert app.container_tune_command(inner, "/data/s1-demo") is not None


def test_a_workspace_outside_the_guides_mount_point_gets_no_container_command(monkeypatch) -> None:
    from s1ops.web import app

    monkeypatch.setattr(app, "_in_container", lambda: True)
    assert app.container_tune_command("cd /srv && s1 policy tune r -o p", "/srv") is None
    assert app.container_tune_command("cd /database && s1 policy tune r -o p", "/database") is None


def test_no_container_command_outside_a_container_even_at_the_mount_point(monkeypatch) -> None:
    from s1ops.web import app

    monkeypatch.setattr(app, "_in_container", lambda: False)
    assert app.container_tune_command("cd /data && s1 policy tune r -o p", "/data") is None


def test_a_records_file_outside_the_mount_point_gets_no_container_command(monkeypatch) -> None:
    from s1ops.web import app

    monkeypatch.setattr(app, "_in_container", lambda: True)
    inner = "cd /data && s1 policy tune /inputs/r.jsonl -o p"
    assert app.container_tune_command(inner, "/data", "/inputs/r.jsonl") is None
    assert app.container_tune_command("cd /data && s1 policy tune r.jsonl -o p", "/data", "/data/r.jsonl") is not None


@pytest.mark.parametrize("ch", ["\n", "\r", "\x1b", "\x03", "\x7f", "\x9b", "\u202e"])
def test_a_command_with_a_control_character_gets_no_container_command(monkeypatch, ch) -> None:
    # Quoting keeps the character from the shell, not from the terminal the line is pasted into.
    from s1ops.web import app

    monkeypatch.setattr(app, "_in_container", lambda: True)
    assert app.container_tune_command(f"cd /data && s1 policy tune r '--model=a{ch}b' -o p", "/data") is None


@needs_node
def test_the_page_shows_the_container_command_when_one_is_served(ws) -> None:
    d = _get(TestClient(create_app(Path(ws["records"]).parent)))
    wrapped = {**d, "display": {**d["display"], "container_command": "docker run <img src=x> sh -c 'cd /data && s1'"}}
    html = _view(wrapped)["html"]
    assert '<code id="policy-command">docker run &lt;img src=x&gt; sh -c' in html and "runs in a container" in html
    assert "<img" not in html and html.count('id="policy-command"') == 1
    assert "runs in a container" not in _view(d)["html"]


@pytest.mark.parametrize("ch", ["\n", "\r", "\x1b", "\x03", "\x7f", "\x9b", "\u202e"])
def test_no_command_is_served_when_it_would_hold_a_control_character(ch) -> None:
    from s1ops.web import app

    kw = dict(band=(0.2, 0.8), use_calib=False, error_budget=0.05, cost_s1=1.0, cost_sys2=10.0)
    assert app.tune_command("/w", "/w/r.jsonl", ("q-1", f"a{ch}b", "noul"), **kw) is None
    assert app.tune_command(f"/w{ch}", f"/w{ch}/r.jsonl", ("q-1", "m", "noul"), **kw) is None
    assert app.tune_command("/w", "/w/r.jsonl", ("q-1", "모델 v1", "noul"), **kw) is not None


def test_a_container_command_follows_the_folder_read_too(tmp_path, monkeypatch) -> None:
    from s1ops.web import app

    data, other = tmp_path / "data", tmp_path / "other"
    (data / "b" / "inner").mkdir(parents=True)
    (data / "a").mkdir()
    (other / "inner").mkdir(parents=True)
    _symlink(data / "a" / "link", data / "b" / "inner")
    _symlink(data / "a" / "out", other / "inner")
    monkeypatch.setattr(app, "_in_container", lambda: True)
    monkeypatch.setattr(app, "CONTAINER_MOUNT", str(data.resolve()))
    words = shlex.split(app.container_shell_command(data / "a" / "link" / ".."))
    assert words[words.index("-w") + 1] == str((data / "b").resolve())
    assert app.container_shell_command(data / "a" / "out" / "..") is None  # `other`, which is not mounted
    assert app.container_tune_command("cd x && s1", data / "a" / "out" / "..") is None


def test_a_link_out_of_the_mount_gets_no_container_command(tmp_path, monkeypatch) -> None:
    from s1ops.web import app

    data, inputs = tmp_path / "data", tmp_path / "inputs"
    (data / "work").mkdir(parents=True)
    (inputs / "work").mkdir(parents=True)
    (inputs / "records.jsonl").write_text("", encoding="utf-8")
    _symlink(data / "linked", inputs / "work")
    _symlink(data / "inside", data / "work")
    (data / "work" / "records.jsonl").symlink_to(inputs / "records.jsonl")
    monkeypatch.setattr(app, "_in_container", lambda: True)
    monkeypatch.setattr(app, "CONTAINER_MOUNT", str(data))
    assert app.container_shell_command(data / "linked") is None
    assert app.container_tune_command("cd x && s1", data / "linked") is None
    assert app.container_tune_command("cd x && s1", data / "work", data / "work" / "records.jsonl") is None
    # A link that stays in the mount opens in the new container too.
    assert app.container_shell_command(data / "inside") is not None
    assert app.container_tune_command("cd x && s1", data / "inside", data / "inside" / "other.jsonl") is not None
