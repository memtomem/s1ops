"""`s1 compile` and `s1 probe --backend compiled`: the files they write, and one line for each refusal."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from s1ops.cli import main as cli_main
from s1ops.contracts.records import read_records
from s1ops.contracts.schemas import load_policies
from s1ops.improve.trainset import load_manifest
from s1ops.runtime.compiled import load_compiled
from tests.test_compiler import QUESTIONS, compile_question, fixed_draws, rows  # noqa: F401


def _jsonl(path: Path, given: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in given), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def ws(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("compile")
    (root / "q.json").write_text(json.dumps({"refund": QUESTIONS["noul"]}), encoding="utf-8")
    (root / "two.json").write_text(json.dumps({"refund": QUESTIONS["noul"], "team": QUESTIONS["choice"]}, ensure_ascii=False), encoding="utf-8")
    _jsonl(root / "states.jsonl", rows())
    _jsonl(root / "fresh.jsonl", [*rows(n=150, start=5000), {"item_id": "odd", "state": "Der schnelle braune Fuchs", "label": False}])
    assert cli_main([
        "compile", str(root / "q.json"), "--states", str(root / "states.jsonl"), "--error-budget", "0.1", "--seed", "0", "-o", str(root / "m.s1c"),
        "--policy-output", str(root / "policy.json"), "--manifest-output", str(root / "manifest.json"), "--records-output", str(root / "kept.jsonl"),
    ]) == 0
    return root


def _run(capsys, *argv) -> tuple[int, str, str]:
    code = cli_main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def _refused(capsys, *argv) -> str:
    code, out, err = _run(capsys, *argv)
    assert code == 1 and out == "" and err.startswith("s1: ") and err.count("\n") == 1
    return err[4:-1]


def _probe(ws: Path, tmp_path: Path, *extra, states: str = "fresh.jsonl", questions: str = "q.json") -> list:
    return [
        "probe", ws / questions, "--states", ws / states, "-o", tmp_path / "probe.jsonl", "--ledger", tmp_path / "ledger.jsonl",
        "--backend", "compiled", *extra,
    ]


def test_the_command_writes_what_the_function_gives(ws, tmp_path, capsys) -> None:
    code, out, _ = _run(capsys, "compile", ws / "q.json", "--states", ws / "states.jsonl", "--error-budget", "0.1", "--seed", "0", "-o", tmp_path / "again.s1c")
    made = compile_question(QUESTIONS["noul"], rows(), error_budget=0.1)
    shown = json.loads(out)
    assert code == 0 and (tmp_path / "again.s1c").read_bytes() == (ws / "m.s1c").read_bytes() == made.data
    assert {k: shown[k] for k in made.summary} == made.summary
    assert shown["question"] == "refund" and shown["written"] == {"output": str(tmp_path / "again.s1c")}


def test_without_a_seed_the_summary_shows_the_one_that_repeats_the_file(ws, tmp_path, capsys) -> None:
    base = ["compile", ws / "q.json", "--states", ws / "states.jsonl", "--error-budget", "0.1", "-o"]
    seed = json.loads(_run(capsys, *base, tmp_path / "a.s1c")[1])["seed"]
    assert _run(capsys, *base, tmp_path / "b.s1c", "--seed", seed)[0] == 0
    assert (tmp_path / "a.s1c").read_bytes() == (tmp_path / "b.s1c").read_bytes() != (ws / "m.s1c").read_bytes()


@pytest.mark.parametrize("flag", ["--policy-output", "--manifest-output", "--records-output"])
def test_an_output_that_cannot_be_written_is_refused_before_the_model_is_replaced(ws, tmp_path, capsys, monkeypatch, flag) -> None:
    (tmp_path / "m.s1c").write_text("the old model")
    (tmp_path / "folder").mkdir()
    base = ["compile", ws / "q.json", "--states", ws / "states.jsonl", "-o", tmp_path / "m.s1c", flag]
    with monkeypatch.context() as m:
        m.setattr("s1ops.cli.compile_question", lambda *a, **k: pytest.fail("compiled first"))
        assert _refused(capsys, *base, tmp_path / "folder") == f"{flag} {tmp_path / 'folder'} is a directory"
        assert "does not exist" in _refused(capsys, *base, tmp_path / "none" / "x.json")
        assert "does not exist" in _refused(capsys, *base, f"{tmp_path}/none/../x.json")
        assert "does not exist" in _refused(capsys, *base, f"{tmp_path}/new.json/")
    monkeypatch.setattr("s1ops.cli._check_output", lambda *a: None)  # it became a folder meanwhile
    assert str(tmp_path / "folder") in _refused(capsys, *base, tmp_path / "folder")
    assert (tmp_path / "m.s1c").read_text() == "the old model"


@pytest.mark.skipif(os.name == "nt", reason="needs /dev/stdout")
@pytest.mark.parametrize("flag", ["-o", "--records-output"])
def test_the_summary_is_not_printed_into_an_output(ws, tmp_path, flag) -> None:
    outputs = ["-o", "/dev/stdout"] if flag == "-o" else ["-o", str(tmp_path / "m.s1c"), flag, "/dev/stdout"]
    command = [sys.executable, "-m", "s1ops.cli", "compile", str(ws / "q.json"), "--states", str(ws / "states.jsonl"), *outputs]
    done = subprocess.run(command, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert done.returncode == 1 and done.stdout == "" and "is the standard output" in done.stderr


def test_a_link_to_a_new_file_is_an_output(ws, tmp_path, capsys) -> None:
    (tmp_path / "link").symlink_to(tmp_path / "new.s1c")
    assert _run(capsys, "compile", ws / "q.json", "--states", ws / "states.jsonl", "-o", tmp_path / "link")[0] == 0
    assert (tmp_path / "link").is_symlink() and load_compiled(tmp_path / "new.s1c").primitive == "noul"


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes through any mode")
@pytest.mark.parametrize("blocked", ["m.s1c", "policy.json", "manifest.json", "kept.jsonl"])
def test_a_compile_rerun_that_cannot_write_one_file_keeps_the_earlier_set(ws, tmp_path, capsys, blocked) -> None:
    argv = [
        "compile", ws / "q.json", "--states", ws / "states.jsonl", "--error-budget", "0.1",
        "-o", tmp_path / "m.s1c", "--policy-output", tmp_path / "policy.json",
        "--manifest-output", tmp_path / "manifest.json", "--records-output", tmp_path / "kept.jsonl",
    ]
    assert _run(capsys, *argv, "--seed", "0")[0] == 0
    before = {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())}
    target = tmp_path / blocked
    target.chmod(0o444)
    try:
        assert _refused(capsys, *argv, "--seed", "1").startswith(f"{target}: ")
    finally:
        target.chmod(0o644)
    assert {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())} == before


@pytest.mark.parametrize("fail_at", [1, 2, 3, 4])
def test_a_compile_write_that_fails_part_way_leaves_the_earlier_set_intact(ws, tmp_path, capsys, monkeypatch, fail_at) -> None:
    real_fsync = os.fsync
    argv = [
        "compile", ws / "q.json", "--states", ws / "states.jsonl", "--error-budget", "0.1",
        "-o", tmp_path / "m.s1c", "--policy-output", tmp_path / "policy.json",
        "--manifest-output", tmp_path / "manifest.json", "--records-output", tmp_path / "kept.jsonl",
    ]
    assert _run(capsys, *argv, "--seed", "0")[0] == 0
    before = {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())}
    calls = 0

    def fsync(fd: int) -> None:
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        real_fsync(fd)

    monkeypatch.setattr("s1ops.cli.os.fsync", fsync)
    line = _refused(capsys, *argv, "--seed", "1")
    assert os.strerror(errno.ENOSPC) in line and ".s1-" not in line
    assert {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())} == before


@pytest.mark.parametrize("fail_at", [1, 2, 3, 4])
def test_a_compile_replace_that_fails_part_way_rolls_back_the_earlier_set(ws, tmp_path, capsys, monkeypatch, fail_at) -> None:
    real_replace = os.replace
    argv = [
        "compile", ws / "q.json", "--states", ws / "states.jsonl", "--error-budget", "0.1",
        "-o", tmp_path / "m.s1c", "--policy-output", tmp_path / "policy.json",
        "--manifest-output", tmp_path / "manifest.json", "--records-output", tmp_path / "kept.jsonl",
    ]
    assert _run(capsys, *argv, "--seed", "0")[0] == 0
    before = {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())}
    calls = 0

    def replace(src, dst, **kw) -> None:
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise OSError(errno.EACCES, os.strerror(errno.EACCES), src, dst)
        real_replace(src, dst, **kw)

    monkeypatch.setattr("s1ops.cli.os.replace", replace)
    line = _refused(capsys, *argv, "--seed", "1")
    assert os.strerror(errno.EACCES) in line and ".s1-" not in line
    assert {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())} == before


def test_a_dangling_compile_output_redirected_to_an_input_during_training_is_refused(ws, tmp_path, capsys, monkeypatch) -> None:
    from s1ops.improve import compiler as compiler_mod

    states = tmp_path / "states.jsonl"
    states.write_bytes((ws / "states.jsonl").read_bytes())
    before = states.read_bytes()
    link = tmp_path / "link-policy.json"
    link.symlink_to("initial-policy.json")
    real_compile = compiler_mod.compile_question

    def redirect_to_states(*args, **kwargs):
        res = real_compile(*args, **kwargs)
        link.unlink()
        link.symlink_to(states)
        return res

    monkeypatch.setattr("s1ops.cli.compile_question", redirect_to_states)
    line = _refused(capsys, "compile", ws / "q.json", "--states", states, "-o", tmp_path / "m.s1c", "--policy-output", link, "--seed", "0")
    assert f"is the same file as {states}" in line
    assert states.read_bytes() == before and not (tmp_path / "m.s1c").exists()


def test_the_files_beside_it_agree_with_it(ws) -> None:
    model = load_compiled(ws / "m.s1c")
    (policy,) = load_policies(ws / "policy.json")
    manifest = load_manifest(ws / "manifest.json")
    kept = read_records(ws / "kept.jsonl")
    assert policy.policy_sha256 == model.policy.policy_sha256 and policy.model_served == manifest.checkpoint == model.name
    assert policy.source_sha256 == hashlib.sha256((ws / "kept.jsonl").read_bytes()).hexdigest() and policy.created_at
    assert manifest.source_sha256 == hashlib.sha256((ws / "states.jsonl").read_bytes()).hexdigest()
    assert len(kept) == model.training["certified_on"] and len(manifest.items) == 320
    for name in ("m.s1c", "policy.json", "manifest.json", "kept.jsonl"):
        assert b"kabel" not in (ws / name).read_bytes(), name


def test_probe_then_check_then_gate(ws, tmp_path, capsys) -> None:
    code, out, _ = _run(capsys, *_probe(ws, tmp_path, "--compiled-model", ws / "m.s1c", "--no-expand-probes"))
    summary = json.loads(out)
    assert code == 0 and summary["spent_usd"] == 0 and summary["n_records"] == 151 and summary["n_failed"] >= 1
    assert isinstance(summary["traffic"].pop("seed"), int) and summary["traffic"] == {"alarm": False, "texts": 151, "alpha": 0.01}
    records = read_records(tmp_path / "probe.jsonl")
    model = load_compiled(ws / "m.s1c")
    assert {r.model_served for r in records} == {model.name, None} and records[-1].raw["error_code"] == "unfamiliar_input"
    assert {r.raw["model_requested"] for r in records} == {model.name}

    check = ["policy", "check", tmp_path / "probe.jsonl", "--policy", ws / "policy.json", "--tuned-on", ws / "kept.jsonl", "--training-manifest", ws / "manifest.json"]
    code, out, _ = _run(capsys, *check)
    (row,) = json.loads(out)["policies"]
    assert code == 0 and row["accepted"] > 100 and row["accepted_error"] <= 0.1

    p = records[0].raw["p"]
    code, out, _ = _run(capsys, "gate", ws / "policy.json", "--question", model.question_id, "--model", model.name, "--p", p)
    assert code == 0 and json.loads(out)["action"] == model.decide(rows(n=1, start=5000)[0]["state"]).action


@pytest.mark.parametrize("command", [["audit"], ["fit", "-o", "x.json", "--split", "cal"], ["policy", "tune", "-o", "x.json"]])
def test_its_own_items_are_refused_with_its_manifest(ws, tmp_path, capsys, monkeypatch, command) -> None:
    monkeypatch.chdir(tmp_path)
    records = ws / "kept.jsonl"
    if command[0] == "fit":
        records = _jsonl(tmp_path / "cal.jsonl", [{**json.loads(line), "split": "cal"} for line in records.read_text().splitlines()])
    words = 2 if command[0] == "policy" else 1
    code, out, err = _run(capsys, *command[:words], records, *command[words:], "--training-manifest", ws / "manifest.json")
    assert code == 2 and out == "" and "training set" in err and not (tmp_path / "x.json").exists()


def test_one_question_of_several(ws, tmp_path, capsys) -> None:
    states = _jsonl(tmp_path / "s.jsonl", [
        *({"item_id": r["item_id"], "state": r["state"], "labels": {"refund": r["label"]}} for r in rows()),
        {"item_id": "only-team", "state": "x y z", "questions": ["team"], "labels": {"team": "pay"}},
    ])
    base = ["compile", ws / "two.json", "--states", states, "--error-budget", "0.1", "--seed", "0", "-o", tmp_path / "m.s1c"]
    assert _refused(capsys, *base) == f"{ws / 'two.json'} holds 2 questions, and a model answers one: pass --question with one of refund, team"
    assert "no question has the name or question_id 'nope'" in _refused(capsys, *base, "--question", "nope")
    model = load_compiled(ws / "m.s1c")
    for named in ("refund", model.question_id):
        assert _run(capsys, *base, "--question", named)[0] == 0
        assert (tmp_path / "m.s1c").read_bytes() == (ws / "m.s1c").read_bytes()


def test_split_and_unlabeled(ws, tmp_path, capsys) -> None:
    states = _jsonl(tmp_path / "s.jsonl", [{**r, "split": "train"} for r in rows()] + [{**r, "split": "test"} for r in rows(n=30, start=900)])
    more = _jsonl(tmp_path / "more.jsonl", [{**r, "label": "anything"} for r in rows(n=40, start=2000)])
    code, out, _ = _run(capsys, "compile", ws / "q.json", "--states", states, "--split", "train", "--unlabeled", more, "-o", tmp_path / "m.s1c", "--manifest-output", tmp_path / "man.json")
    shown = json.loads(out)
    assert code == 0 and shown["labeled"] == 320 and shown["unlabeled"] == 40
    assert len(load_manifest(tmp_path / "man.json").inherited_items) == 40
    assert _refused(capsys, "compile", ws / "q.json", "--states", states, "--split", "dev", "-o", tmp_path / "m.s1c") == f"{states}: no row has split 'dev'"


def test_a_model_that_cannot_be_certified_is_written_and_says_so(ws, tmp_path, capsys) -> None:
    states = _jsonl(tmp_path / "s.jsonl", rows(n=60))
    code, out, _ = _run(capsys, "compile", ws / "q.json", "--states", states, "--error-budget", "0.01", "-o", tmp_path / "m.s1c")
    shown = json.loads(out)
    assert code == 0 and shown["certified"] is False and shown["threshold"] is None and "labels_needed" in shown
    assert load_compiled(tmp_path / "m.s1c").decide(rows(n=1)[0]["state"]).escalated


@pytest.mark.parametrize(
    ("option", "value"),
    [("--error-budget", "0"), ("--error-budget", "nan"), ("--certify", "1"), ("--certify-share", "0.99"), ("--refuse-share", "0.5"), ("--seed", "-1")],
)
def test_an_option_is_refused_by_its_name_before_a_file_is_read(ws, tmp_path, capsys, option, value) -> None:
    broken = tmp_path / "broken.jsonl"
    broken.write_text("{", encoding="utf-8")
    assert _refused(capsys, "compile", broken, "--states", broken, "-o", tmp_path / "m.s1c", option, value).startswith(f"{option} must be ")
    assert not (tmp_path / "m.s1c").exists()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "at least 20 labeled rows"),
        ("{", "line 1: not valid JSON"),
        ('{"item_id": 1, "state": "a", "state": "b"}', "line 1: duplicate object key"),
        ('{"item_id": 1}', "row 1 is missing"),
        ('{"item_id": 1, "state": "a", "label": "yes"}', "row 1: question 'refund'"),
        ('{"item_id": 1, "state": "secret \\ud800", "label": true}', "row 1: "),
    ],
)
def test_states_it_cannot_use_are_named(ws, tmp_path, capsys, text, message) -> None:
    states = tmp_path / "s.jsonl"
    states.write_text(text, encoding="utf-8")
    said = _refused(capsys, "compile", ws / "q.json", "--states", states, "-o", tmp_path / "m.s1c")
    assert said.startswith(f"{states}: ") and message in said and "secret" not in said
    assert not (tmp_path / "m.s1c").exists()


@pytest.mark.parametrize("flag", ["--policy-output", "--manifest-output", "--records-output"])
def test_no_output_is_an_input_or_another_output(ws, tmp_path, capsys, flag) -> None:
    states = _jsonl(tmp_path / "s.jsonl", rows(n=40))
    before = states.read_bytes()
    base = ["compile", ws / "q.json", "--states", states, "-o", tmp_path / "m.s1c"]
    assert _refused(capsys, *base, flag, states) == f"{flag} {states} is the same file as {states}"
    os.link(states, tmp_path / "linked")
    assert "is the same file as" in _refused(capsys, *base, flag, tmp_path / "linked")
    assert _refused(capsys, *base, flag, tmp_path / "." / "m.s1c") == f"{flag} {tmp_path / 'm.s1c'} is the same file as --output"
    assert "differ only in letter case" in _refused(capsys, *base, flag, tmp_path / "M.s1c")
    dotted = [str(a) for a in base]
    dotted[3] += "/."  # `Path`, which opens it, drops this
    assert _refused(capsys, *dotted, flag, states) == f"{flag} {states} is the same file as {states}/."
    assert states.read_bytes() == before and not (tmp_path / "m.s1c").exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
@pytest.mark.parametrize("flag", ["--policy-output", "--manifest-output", "--records-output"])
def test_one_pipe_is_not_an_output_and_something_else(ws, tmp_path, capsys, flag) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    assert _refused(capsys, "compile", ws / "q.json", "--states", fifo, "-o", tmp_path / "m.s1c", flag, fifo) == f"{flag} {fifo} is the same file as {fifo}"
    assert _refused(capsys, "compile", ws / "q.json", "--states", ws / "states.jsonl", "-o", fifo, flag, fifo) == f"{flag} {fifo} is the same file as --output"


def test_a_probe_asks_only_its_question_as_written(ws, tmp_path, capsys) -> None:
    said = _refused(capsys, *_probe(ws, tmp_path, "--compiled-model", ws / "m.s1c"))
    assert "(twin probe)" in said and said.endswith("add --no-expand-probes, since a compiled model answers no twin or inverse")
    _jsonl(tmp_path / "s.jsonl", [{"item_id": 1, "state": "refund money", "questions": ["refund"]}])
    argv = _probe(ws, tmp_path, "--compiled-model", ws / "m.s1c", "--no-expand-probes", questions="two.json", states=str(tmp_path / "s.jsonl"))
    said = _refused(capsys, *argv)  # a questions file is checked whole, as for any backend
    assert said.startswith(f"{ws / 'two.json'}: question 'team': the compiled model answers only the question q-")
    assert not (tmp_path / "ledger.jsonl").exists() and not (tmp_path / "probe.jsonl").exists()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ([], "needs --compiled-model"),
        (["--compiled-model", "MODEL", "--model", "other"], "--model other is not the model in"),
        (["--compiled-model", "MODEL", "--served-model", "x"], "--served-model applies only to --backend mock"),
        (["--compiled-model", "MODEL", "--usd-per-input-token", "0"], "--usd-per-input-token is for a live backend"),
        (["--compiled-model", "MODEL", "--base-url", "http://127.0.0.1"], "--base-url is for a live backend"),
        (["--compiled-model", "MODEL", "--timeout", "3"], "--timeout is for a live backend"),
        (["--compiled-model", "MODEL", "--fan-out"], "--fan-out asks several questions"),
        (["--compiled-model", "MODEL", "--backend", "mock"], "--compiled-model needs --backend compiled"),
        (["--compiled-model", "none.s1c"], "compiled model not found: none.s1c (run `s1 compile` first)"),
        (["--compiled-model", "STATES"], "not a s1-compiled/1 file"),
        (["--compiled-model", "MODEL", "-o", "MODEL"], "is the same file as"),
    ],
)
def test_probe_options_that_do_not_go_together(ws, tmp_path, capsys, extra, message) -> None:
    before = (ws / "m.s1c").read_bytes()
    extra = [{"MODEL": str(ws / "m.s1c"), "STATES": str(ws / "states.jsonl")}.get(a, a) for a in extra]
    assert message in _refused(capsys, *_probe(ws, tmp_path, "--no-expand-probes", *extra))
    assert (ws / "m.s1c").read_bytes() == before and not (tmp_path / "ledger.jsonl").exists()


def test_its_own_name_may_be_given_as_the_model(ws, tmp_path, capsys) -> None:
    name = load_compiled(ws / "m.s1c").name
    assert _run(capsys, *_probe(ws, tmp_path, "--compiled-model", ws / "m.s1c", "--no-expand-probes", "--model", name))[0] == 0


def test_a_batch_unlike_the_certified_texts_is_said(ws, tmp_path, capsys) -> None:
    states = _jsonl(tmp_path / "s.jsonl", [{"item_id": i, "state": f"Der schnelle braune Fuchs {i}"} for i in range(60)])
    code, out, _ = _run(capsys, *_probe(ws, tmp_path, "--compiled-model", ws / "m.s1c", "--no-expand-probes", states=str(states)))
    traffic = json.loads(out)["traffic"]
    assert code == 0 and traffic["alarm"] is True and "compile again" in traffic["note"]


def test_a_teachers_records(ws, tmp_path, capsys) -> None:
    more = _jsonl(tmp_path / "more.jsonl", [{k: r[k] for k in ("item_id", "state")} for r in rows(n=40, start=2000)])
    assert _run(capsys, "probe", ws / "two.json", "--states", more, "-o", tmp_path / "t.jsonl", "--ledger", tmp_path / "t.ledger", "--model", "open-1", "--no-expand-probes")[0] == 0
    base = ["compile", ws / "q.json", "--states", ws / "states.jsonl", "-o", tmp_path / "m.s1c", "--teacher", tmp_path / "t.jsonl"]
    code, out, _ = _run(capsys, *base, "--unlabeled", more)
    assert code == 0 and json.loads(out)["teacher"] == {"model": "open-1", "rows": 40}
    assert "which no row holds" in _refused(capsys, *base)
    other = _jsonl(tmp_path / "other.jsonl", [r for r in map(json.loads, (tmp_path / "t.jsonl").read_text().splitlines()) if r["primitive"] == "choice"])
    assert _refused(capsys, *base[:-1], other) == f"{other}: no record is of the question 'refund'"


def test_certified_on_live_states(ws, tmp_path, capsys) -> None:
    live = _jsonl(tmp_path / "live.jsonl", [*rows(n=160, start=8000), {"item_id": "other", "state": "x", "questions": ["team"], "label": "pay"}])
    base = ["compile", ws / "two.json", "--question", "refund", "--states", ws / "states.jsonl", "-o", tmp_path / "m.s1c", "--error-budget", "0.1"]
    code, out, err = _run(capsys, *base, "--certify-states", live)
    assert code == 1 and "row 1" in err  # the states file labels both questions with one answer
    live = _jsonl(tmp_path / "live.jsonl", rows(n=160, start=8000))
    base[1] = ws / "q.json"
    code, out, _ = _run(capsys, *base, "--certify-states", live)
    shown = json.loads(out)
    assert code == 0 and shown["trained_on"] == 320 and shown["certify_rows"] == 160 and shown["certified"]
    unlabeled = _jsonl(tmp_path / "u.jsonl", [{k: r[k] for k in ("item_id", "state")} for r in rows(n=3, start=8000)])
    assert _refused(capsys, *base, "--certify-states", unlabeled).startswith(f"{unlabeled}: row 1 has no label")
    assert _refused(capsys, *base, "--certify-states", ws / "states.jsonl") == f"{ws / 'states.jsonl'}: row 1 is the same item as one of the other rows"
    other = {"item_id": "other", "state": "x", "questions": ["team"], "label": "pay"}
    blank = _jsonl(tmp_path / "blank.jsonl", [other, {"item_id": "b", "state": "x", "questions": ["refund"]}])
    team = _jsonl(tmp_path / "team.jsonl", [{**r, "questions": ["refund"]} for r in rows()])
    several = ["compile", ws / "two.json", "--question", "refund", "--states", team, "-o", tmp_path / "m.s1c"]
    assert _refused(capsys, *several, "--certify-states", blank).startswith(f"{blank}: row 2 has no label")
    unasked = _jsonl(tmp_path / "unasked.jsonl", [other])
    assert _refused(capsys, *several, "--certify-states", unasked) == f"{unasked}: no row asks the question 'refund'"
    empty = _jsonl(tmp_path / "empty.jsonl", [])
    assert _refused(capsys, *base, "--certify-states", empty) == f"{empty}: holds no state rows to certify on"
