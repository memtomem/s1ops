"""An `--output` that is one of the command's own inputs is refused before anything is read (#364).

The commands and their inputs come from the parser. A new input is tried without a line here, but has to be
added to `test_the_pairs_are_every_file_each_command_reads`, and a new command with `--output` to one of the lists."""

from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops import cli as cli_mod
from s1ops.cli import _INPUTS, CliError, _check_inputs, _refuse_shared_outputs, _resolve_output, _same_file, _stat_path, build_parser
from s1ops.cli import main as cli_main
from s1ops.demo import generate_workspace
from s1ops.web import app
from s1ops.web.app import create_app, tune_python, tuned_policy_name

SHARED_CHECK = {
    "fit", "apply", "policy tune", "export langfuse", "export phoenix",
    "labelaudit patch", "labelaudit pull", "trainset export", "trainset record", "compile", "combine fit", "combine apply",
}  # fmt: skip
OPEN_FILE_TOO = {"probe"}  # `_open_output_apart` also compares the ledger and its lock
NEW_FILES_ONLY = {"labelaudit sheet", "policy sample", "ledger migrate", "ledger recover"}
A_DIRECTORY = {"promote"}


def _commands(parser: argparse.ArgumentParser, name: str = "") -> dict[str, argparse.ArgumentParser]:
    subs = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not subs:
        return {name: parser}
    return {k: v for sub in subs for word, p in sub.choices.items() for k, v in _commands(p, f"{name} {word}".strip()).items()}


WRITERS = {name: p for name, p in _commands(build_parser()).items() if any("--output" in a.option_strings for a in p._actions)}


def _is_input(action: argparse.Action, name: str) -> bool:
    return action.dest in _INPUTS or (action.dest == "key" and name == "labelaudit patch")


PAIRS = [(name, a.dest) for name in sorted(SHARED_CHECK | OPEN_FILE_TOO) for a in WRITERS[name]._actions if _is_input(a, name)]


def _argv(name: str, folder: Path, target: str, output: str) -> tuple[list[str], str]:
    """The command with a file for every input it needs and for `target`, and `target`'s argument. A
    repeatable option gets two files, the second as the target."""
    argv, named = [], ""
    for a in WRITERS[name]._actions:
        if a.dest in ("help", "output") or not (a.required or not a.option_strings or a.dest == target):
            continue
        if _is_input(a, name) or a.dest == "ledger":
            values = [str(folder / a.dest)]
            if isinstance(a, argparse._AppendAction):
                values.append(str(folder / f"{a.dest}-2"))
            for v in values:
                Path(v).write_text(f"{a.dest}, as it was\n", encoding="utf-8")
            if a.dest == target:
                named = values[-1]
        else:
            values = [str(a.choices[0]) if a.choices else "1"]
        for v in values:
            argv += [a.option_strings[-1], v] if a.option_strings else [v]
    return [*name.split(), *argv, "--output", output], named


def _bytes(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def test_every_command_with_an_output_is_placed() -> None:
    lists = [SHARED_CHECK, OPEN_FILE_TOO, NEW_FILES_ONLY, A_DIRECTORY]
    assert set().union(*lists) == set(WRITERS) and sum(map(len, lists)) == len(WRITERS)
    # The check reads `args.output`.
    assert {a.dest for p in WRITERS.values() for a in p._actions if "--output" in a.option_strings} == {"output"}


def test_the_pairs_are_every_file_each_command_reads() -> None:
    """Written out: `PAIRS` reads the same `_INPUTS` as the check, and would lose a pair with it."""
    export = {"records", "fit", "policy"}
    reads = {
        "fit": {"records", "training_manifest"},
        "apply": {"records", "fit"},
        "policy tune": {"records", "training_manifest", "training_run"},
        "export langfuse": export | {"training_run"},
        "export phoenix": export,
        "labelaudit patch": {"records", "sheet", "key"},
        "labelaudit pull": {"records", "export", "scores"},
        "trainset export": {"records", "parent"},
        "trainset record": {"manifest", "data", "weights", "trainer", "summary", "steps", "parent_run"},
        "compile": {"questions", "states", "unlabeled", "teacher", "certify_states"},
        "combine fit": {"records", "training_manifest"},
        "combine apply": {"records", "combined"},
        "probe": {"questions", "states", "compiled_model"},
    }
    assert {(name, dest) for name, dests in reads.items() for dest in dests} == set(PAIRS)


@pytest.mark.parametrize("how", ["name", "hard link", "symbolic link"])
@pytest.mark.parametrize(("name", "dest"), PAIRS)
def test_an_input_is_never_the_output(tmp_path, capsys, name, dest, how) -> None:
    (tmp_path / "in").mkdir()
    out = tmp_path / "out"
    _, target = _argv(name, tmp_path / "in", dest, "-")
    if how == "hard link":
        os.link(target, out)
    elif how == "symbolic link":
        out.symlink_to(target)
    else:
        out = Path(target)
    argv, _ = _argv(name, tmp_path / "in", dest, str(out))
    before = _bytes(tmp_path / "in")
    assert cli_main(argv) == 1
    assert capsys.readouterr() == ("", f"s1: --output {out} is the same file as {target}\n")
    assert _bytes(tmp_path / "in") == before


@pytest.fixture(scope="module")
def ws(tmp_path_factory) -> dict:
    return generate_workspace(tmp_path_factory.mktemp("ws") / "w")


def test_a_file_that_is_no_input_is_still_replaced(ws, tmp_path, capsys) -> None:
    out = tmp_path / "policy.json"
    out.write_text("an earlier policy", encoding="utf-8")
    assert cli_main(["policy", "tune", ws["records"], "-o", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == "s1-policy/1"


def _cli(argv: list[str], **kw) -> subprocess.CompletedProcess:
    """In a process of its own with a time limit: a check that opened the pipe would wait forever."""
    return subprocess.run([sys.executable, "-P", "-m", "s1ops.cli", *argv], capture_output=True, timeout=60, **kw)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_one_pipe_is_not_both_ends(tmp_path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    done = _cli(["fit", str(fifo), "-o", str(fifo)])
    assert (done.returncode, done.stderr.decode()) == (1, f"s1: --output {fifo} is the same file as {fifo}\n")


@pytest.mark.skipif(not os.path.exists("/dev/fd/0"), reason="no /dev/fd here")
def test_one_inherited_pipe_is_not_both_ends() -> None:
    read, write = os.pipe()
    try:
        done = _cli(["fit", f"/dev/fd/{read}", "-o", f"/dev/fd/{read}"], pass_fds=[read])
    finally:
        os.close(read)
        os.close(write)
    assert done.returncode == 1 and b"is the same file as" in done.stderr


@pytest.mark.skipif(not os.path.exists("/dev/stdin"), reason="no /dev/stdin here")
def test_a_pipeline_still_works(ws) -> None:
    done = _cli(["policy", "tune", "/dev/stdin", "-o", "/dev/stdout"], input=Path(ws["records"]).read_bytes())
    assert done.returncode == 0 and b"s1-policy/1" in done.stdout


def test_one_terminal_can_be_both_ends() -> None:
    pty = pytest.importorskip("pty")
    ours, theirs = pty.openpty()
    try:
        _check_inputs(argparse.Namespace(records=os.ttyname(theirs), output=os.ttyname(theirs)))
    finally:
        os.close(ours)
        os.close(theirs)


@pytest.mark.parametrize("in_container", [False, True])
@pytest.mark.parametrize("how", ["name", "hard link", "symbolic link"])
def test_the_simulator_offers_no_code_that_replaces_the_records(ws, tmp_path, monkeypatch, how, in_container) -> None:
    root = tmp_path / "w"
    shutil.copytree(Path(ws["records"]).parent, root)
    monkeypatch.setattr(app, "_in_container", lambda: in_container)
    monkeypatch.setattr(app, "CONTAINER_MOUNT", str(tmp_path))
    records = root / "records.jsonl"
    client = TestClient(create_app(root))
    display = client.get("/api/simulate-policy").json()["display"]
    assert "save_policies" in display["tune_python"]
    group = client.get("/api/simulate-policy").json()["group"]
    out = root / tuned_policy_name(group["question_id"], group["model_served"])
    if how == "name":
        records.rename(out)
        records = out
    elif how == "hard link":
        os.link(records, out)
    else:
        out.symlink_to(records)
    got = TestClient(create_app(root, records_path=records, policy_path=root / "policy.json")).get("/api/simulate-policy")
    assert got.status_code == 200 and got.json()["display"]["tune_python"] is None
    # With no policy of the group elsewhere, that file is read as its policy first.
    (root / "policy.json").unlink()
    got = TestClient(create_app(root, records_path=records)).get("/api/simulate-policy")
    assert got.status_code == 400 and got.json()["detail"].startswith(f"{out}: ")


def test_an_absent_records_file_does_not_break_the_code(tmp_path) -> None:
    kw = dict(band=(0.2, 0.8), use_calib=False, error_budget=None, cost_s1=0.0, cost_sys2=1.0)
    assert tune_python(tmp_path, tmp_path / "r.jsonl", ("q-1", "m", "noul"), **kw) is not None


@pytest.mark.skipif(os.name == "nt", reason="POSIX file descriptors only")
def test_darwin_fd_paths_use_fstat_and_match_backing_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(cli_mod.sys, "platform", "darwin")
    records = tmp_path / "records.jsonl"
    records.write_text("{}", encoding="utf-8")
    deep = tmp_path / "a" / "b"
    deep.mkdir(parents=True)
    sym_dir = tmp_path / "jump"
    sym_dir.symlink_to(deep)
    link_to_fd = tmp_path / "a" / "via-fd.jsonl"
    link_trailing_slash = tmp_path / "via-fd-slash"
    link_trailing_dot = tmp_path / "via-fd-dot"

    r_in, w_in = os.pipe()
    r_out, w_out = os.pipe()
    reg_fd = os.open(records, os.O_RDONLY)
    try:
        link_to_fd.symlink_to(f"/dev/fd/{reg_fd}")
        link_trailing_slash.symlink_to(f"/dev/fd/{reg_fd}/")
        link_trailing_dot.symlink_to(f"/dev/fd/{reg_fd}/.")
        via_dotdot = str(sym_dir / ".." / "via-fd.jsonl")
        real_stat = os.stat
        real_lstat = os.lstat
        # Include `/dev/fd` itself so symlink resolution never `lstat`s it (on Linux `/dev/fd` is a
        # symlink to `/proc/self/fd`, whereas on macOS it is a `devfs` directory).
        forbidden_fd = {"/dev/fd", f"/dev/fd/{r_in}", f"/dev/fd/{w_out}", f"/dev/fd/{reg_fd}"}
        forbidden = forbidden_fd | {
            str(link_to_fd),
            via_dotdot,
            str(link_trailing_slash),
            str(link_trailing_dot),
        }

        def guarded_stat(p, *args, **kwargs):
            if os.fspath(p) in forbidden:
                raise OSError(errno.EBADF, "Bad file descriptor", os.fspath(p))
            return real_stat(p, *args, **kwargs)

        def guarded_lstat(p, *args, **kwargs):
            if os.fspath(p) in forbidden_fd:
                raise OSError(errno.EBADF, "Bad file descriptor", os.fspath(p))
            return real_lstat(p, *args, **kwargs)

        monkeypatch.setattr(cli_mod.os, "stat", guarded_stat)
        monkeypatch.setattr(cli_mod.os, "lstat", guarded_lstat)

        # Distinct pipes succeed without touching os.stat(/dev/fd/N).
        _check_inputs(argparse.Namespace(records=f"/dev/fd/{r_in}", output=f"/dev/fd/{w_out}"))
        assert _resolve_output(f"/dev/fd/{w_out}")[0] is None

        # A descriptor open on a regular file compares equal to that file's path (even through sym_dir/..).
        with pytest.raises(CliError, match="is the same file as"):
            _check_inputs(argparse.Namespace(records=f"/dev/fd/{reg_fd}", output=str(records)))
        with pytest.raises(CliError, match="is the same file as"):
            _check_inputs(argparse.Namespace(records=via_dotdot, output=str(records)))
        with pytest.raises(CliError, match="is the same file as"):
            _refuse_shared_outputs({"--output": str(records)}, [f"/dev/fd/{reg_fd}"])
        assert _same_file(via_dotdot, str(records)) is True

        # Missing or non-directory intermediate components before `..` are rejected rather than collapsed.
        with pytest.raises(FileNotFoundError):
            _stat_path(f"{tmp_path}/missing-parent/../records.jsonl")
        with pytest.raises(FileNotFoundError):
            _stat_path(f"/dev/nonexistent-s1ops-dir/../fd/{reg_fd}")
        with pytest.raises(NotADirectoryError):
            _stat_path(f"{records}/../via-fd.jsonl")
        with pytest.raises(NotADirectoryError):
            _stat_path(f"/dev/null/../fd/{reg_fd}")

        # Trailing directory requirements (direct or inside symlink targets) raise ENOTDIR.
        with pytest.raises(NotADirectoryError):
            _stat_path(f"/dev/fd/{r_in}/")
        with pytest.raises(NotADirectoryError):
            _stat_path(link_trailing_slash)
        with pytest.raises(NotADirectoryError):
            _stat_path(link_trailing_dot)
    finally:
        os.close(r_in)
        os.close(w_in)
        os.close(r_out)
        os.close(w_out)
        os.close(reg_fd)

    # Once closed, _stat_path surfaces EBADF naming the path, as macOS stat(/dev/fd/N) does.
    with pytest.raises(OSError) as exc_info:
        _stat_path(f"/dev/fd/{reg_fd}")
    assert exc_info.value.errno == errno.EBADF and exc_info.value.filename == f"/dev/fd/{reg_fd}"


@pytest.mark.skipif(sys.platform != "darwin", reason="XNU global /dev/fd/0 vnode race is macOS-specific")
def test_pipeline_survives_concurrent_macos_dev_stdin_contention(ws) -> None:
    contend = """
import os, time
end = time.monotonic() + 10.0
while time.monotonic() < end:
    try:
        os.stat("/dev/stdin")
        fd = os.open("/dev/stdin", os.O_RDONLY)
        os.close(fd)
    except OSError:
        pass
"""
    payload = Path(ws["records"]).read_bytes()
    workers: list[subprocess.Popen[bytes]] = []
    try:
        for _ in range(3):
            workers.append(subprocess.Popen([sys.executable, "-P", "-c", contend], stdin=subprocess.DEVNULL))
        for _ in range(12):
            done = _cli(["policy", "tune", "/dev/stdin", "-o", "/dev/stdout"], input=payload)
            assert done.returncode == 0 and b"s1-policy/1" in done.stdout, done.stderr.decode()
    finally:
        for w in workers:
            w.terminate()
        for w in workers:
            w.wait()
