"""`s1 combine fit` and `s1 combine apply`: the files they write, what reads them, and one line for each refusal."""

from __future__ import annotations

import errno
import getpass
import hashlib
import json
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from s1ops import combine_records, load_combined, load_policies, read_records, save_manifest
from s1ops.cli import main as cli_main
from s1ops.improve.trainset import build_manifest
from tests.test_combine import QID, SKILLS, labeled


def _files(folder: Path, name: str, rows: list[dict]) -> list[Path]:
    """One records file for each source, as each model's own `s1 probe` writes one."""
    out = []
    for m in SKILLS:
        out.append(folder / f"{name}-{m}.jsonl")
        out[-1].write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r["model_served"] == m), encoding="utf-8")
    return out


@pytest.fixture(scope="module", params=["noul", "choice", "score"])
def ws(request, tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("combine")
    ws = {"root": root, "kind": request.param, "labeled": _files(root, "labeled", labeled(kind=request.param))}
    ws["fresh"] = _files(root, "fresh", labeled(200, request.param, seed=8, start=5000))
    code = cli_main([str(a) for a in (
        "combine", "fit", *ws["labeled"], "-o", root / "combined.json", "--policy-output", root / "policy.json", "--records-output", root / "kept.jsonl",
        "--error-budget", "0.1", "--seed", "3",
    )])  # fmt: skip
    assert code == 0
    assert cli_main([str(a) for a in ("combine", "apply", *ws["fresh"], "--combined", root / "combined.json", "-o", root / "merged.jsonl")]) == 0
    return ws


def _run(capsys, *argv) -> tuple[int, str, str]:
    capsys.readouterr()
    code = cli_main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def _refused(capsys, *argv, code: int = 1) -> str:
    got, out, err = _run(capsys, *argv)
    assert got == code and out == "" and err.startswith("s1: ") and err.count("\n") == 1, (got, out, err)
    return err[4:-1]


def _fit(ws: dict, out: Path, *extra) -> list:
    return ["combine", "fit", *ws["labeled"], "-o", out / "c.json", "--policy-output", out / "p.json", *extra]


def test_the_command_writes_what_the_function_gives(ws, tmp_path, capsys) -> None:
    code, out, _ = _run(capsys, *_fit(ws, tmp_path, "--error-budget", "0.1", "--seed", "3"))
    made = combine_records(labeled(kind=ws["kind"]), error_budget=0.1, seed=3)
    shown = json.loads(out)
    assert code == 0 and shown.pop("written") == {"output": str(tmp_path / "c.json"), "policy-output": str(tmp_path / "p.json")}
    assert shown == json.loads(json.dumps(made.summary))
    assert load_combined(tmp_path / "c.json").doc == made.model.doc == load_combined(ws["root"] / "combined.json").doc
    (policy,) = load_policies(tmp_path / "p.json")
    assert policy.policy_sha256 == made.policy.policy_sha256 and (ws["root"] / "kept.jsonl").read_text(encoding="utf-8") == made.records_jsonl
    assert policy.source_sha256 == hashlib.sha256((ws["root"] / "kept.jsonl").read_bytes()).hexdigest()


def test_every_other_command_reads_the_merged_records(ws, tmp_path, capsys) -> None:
    root, name = ws["root"], load_combined(ws["root"] / "combined.json").name
    assert {r.model_served for r in read_records(root / "merged.jsonl")} == {name}
    code, out, _ = _run(capsys, "policy", "check", root / "merged.jsonl", "--policy", root / "policy.json", "--tuned-on", root / "kept.jsonl")
    (row,) = json.loads(out)["policies"]
    assert code == 0 and row["n"] == 200 and row["model_served"] == name and row["accepted"] > 0
    code, out, _ = _run(capsys, "drift", root / "kept.jsonl", root / "merged.jsonl", "--policy", root / "policy.json")
    assert code == 0 and json.loads(out)["questions"][0]["n_cur_answered"] == 200
    code, out, _ = _run(capsys, "audit", root / "merged.jsonl")
    assert code == 0 and json.loads(out)["groups"][0]["n"] == 200
    for target in ("langfuse", "phoenix"):
        code, out, _ = _run(capsys, "export", target, root / "merged.jsonl", "--policy", root / "policy.json", "-o", tmp_path / f"{target}.json")
        assert code == 0 and name in (tmp_path / f"{target}.json").read_text(encoding="utf-8")


def test_the_policy_check_refuses_the_items_it_was_certified_on(ws, capsys) -> None:
    root = ws["root"]
    again = root / "kept-again.jsonl"
    again.write_bytes((root / "kept.jsonl").read_bytes())
    line = _refused(capsys, "policy", "check", again, "--policy", root / "policy.json", "--tuned-on", root / "kept.jsonl", code=2)
    assert "was tuned on" in line


def test_the_same_records_in_one_file_give_the_same_model(ws, tmp_path, capsys) -> None:
    one = tmp_path / "all.jsonl"
    one.write_bytes(b"".join(p.read_bytes() for p in reversed(ws["labeled"])))
    assert _run(capsys, "combine", "fit", one, "-o", tmp_path / "c.json", "--policy-output", tmp_path / "p.json", "--seed", "3")[0] == 0
    assert (tmp_path / "c.json").read_bytes() == (ws["root"] / "combined.json").read_bytes()


def test_the_labeled_items_are_refused_when_merging(ws, tmp_path, capsys) -> None:
    line = _refused(capsys, "combine", "apply", *ws["labeled"], "--combined", ws["root"] / "combined.json", "-o", tmp_path / "m.jsonl", code=2)
    assert line.startswith(f"{ws['labeled'][0]}: line ") and "was fitted on" in line
    assert not (tmp_path / "m.jsonl").exists()


def test_another_model_is_refused_when_merging(ws, tmp_path, capsys) -> None:
    other = tmp_path / "other.jsonl"
    other.write_text(ws["fresh"][1].read_text(encoding="utf-8").replace('"model_served": "m-b"', '"model_served": "m-b2"'), encoding="utf-8")
    line = _refused(capsys, "combine", "apply", ws["fresh"][0], other, "--combined", ws["root"] / "combined.json", "-o", tmp_path / "m.jsonl", code=3)
    assert line.startswith(f"{other}: line 1: m-b2 is not one of the models") and not (tmp_path / "m.jsonl").exists()


def test_a_source_left_out_makes_failed_records(ws, tmp_path, capsys) -> None:
    code, out, _ = _run(capsys, "combine", "apply", *ws["fresh"][:2], "--combined", ws["root"] / "combined.json", "-o", tmp_path / "m.jsonl")
    shown = json.loads(out)
    assert code == 0 and shown["unanswered"] == {"source_missing": 200} and (shown["items"], shown["merged"]) == (200, 0)
    assert all(r.model_served is None and r.raw["error_code"] == "source_missing" for r in read_records(tmp_path / "m.jsonl"))


@pytest.mark.parametrize(
    "extra, message",
    [
        (("--error-budget", "0"), "--error-budget must be in"), (("--certify", "1"), "--certify must be"), (("--fit-share", "1"), "--fit-share must be"),
        (("--seed", "-1"), "--seed must be"), (("--question", "q-9"), "no record is of question 'q-9'"),
    ],
)  # fmt: skip
def test_an_option_out_of_range_is_one_line(ws, tmp_path, capsys, extra, message) -> None:
    assert _refused(capsys, *_fit(ws, tmp_path, *extra)).startswith(message) and not list(tmp_path.iterdir())


def test_outputs_are_checked_before_anything_is_read(ws, tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.setattr("s1ops.cli.read_records", lambda *a, **k: pytest.fail("read first"))
    assert "is the same file as" in _refused(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "c.json"))
    assert "is the same file as" in _refused(capsys, *_fit(ws, tmp_path, "--records-output", ws["labeled"][1]))
    assert "does not exist" in _refused(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "none" / "k.jsonl"))
    assert "is a directory" in _refused(capsys, "combine", "apply", *ws["fresh"], "--combined", ws["root"] / "combined.json", "-o", tmp_path)


def test_a_file_of_two_sources_with_another_label_names_both_lines(ws, tmp_path, capsys) -> None:
    rows = [json.loads(line) for line in ws["labeled"][1].read_text(encoding="utf-8").splitlines()]
    others = {"noul": (True, False), "choice": ("app", "other"), "score": (0, 1)}[ws["kind"]]
    rows[2]["label"] = next(v for v in others if v != rows[2]["label"])
    bad = tmp_path / "bad.jsonl"
    bad.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    line = _refused(capsys, "combine", "fit", ws["labeled"][0], bad, "-o", tmp_path / "c.json", "--policy-output", tmp_path / "p.json")
    assert line.startswith(f"{bad}: line 3: item ") and line.endswith(f"on line 3 of {ws['labeled'][0]}")


def test_a_source_trained_on_an_item_exits_2(ws, tmp_path, capsys) -> None:
    trained = [r | {"split": "train"} for r in labeled(kind=ws["kind"]) if r["model_served"] == "m-b" and r["item_id"] == "i3"]
    save_manifest(build_manifest(trained, split="train", checkpoint="m-b", source_sha256="0" * 64).manifest, tmp_path / "manifest.json")
    line = _refused(capsys, *_fit(ws, tmp_path, "--training-manifest", tmp_path / "manifest.json"), code=2)
    assert "are in the training set of 'm-b'" in line and not (tmp_path / "c.json").exists()


def test_a_manifest_checkpoint_that_answered_only_another_question_is_accepted(ws, tmp_path, capsys) -> None:
    rows_q1 = [r for r in labeled(kind=ws["kind"]) if r["model_served"] in ("m-a", "m-b")]
    rows_q2 = [r | {"question_id": "q-2"} for r in labeled(50, ws["kind"], seed=6, start=8000) if r["model_served"] == "m-c"]
    two = tmp_path / "two.jsonl"
    two.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in (*rows_q1, *rows_q2)), encoding="utf-8")
    man_c = tmp_path / "man2.json"
    save_manifest(build_manifest([rows_q2[0] | {"split": "train"}], split="train", checkpoint="m-c", source_sha256="0" * 64).manifest, man_c)
    code, out, err = _run(
        capsys, "combine", "fit", two, "--question", QID, "--training-manifest", man_c,
        "-o", tmp_path / "c.json", "--policy-output", tmp_path / "p.json", "--seed", "3",
    )
    assert code == 0, err
    assert json.loads(out)["other_questions"] == 50

    man_none = tmp_path / "man-none.json"
    save_manifest(
        build_manifest([rows_q2[0] | {"model_served": "m-d", "split": "train"}], split="train", checkpoint="m-d", source_sha256="0" * 64).manifest,
        man_none,
    )
    line = _refused(
        capsys, "combine", "fit", two, "--question", QID, "--training-manifest", man_none,
        "-o", tmp_path / "c2.json", "--policy-output", tmp_path / "p2.json", "--seed", "3",
    )
    assert line == f"{man_none}: checkpoint 'm-d' answered no record in {two}; its answered models are ['m-a', 'm-b', 'm-c']"
    assert not (tmp_path / "c2.json").exists()


def test_impractical_labels_plan_prints_its_warning_note_in_the_cli_summary(tmp_path, capsys) -> None:
    from s1ops.improve.tune import _IMPRACTICAL
    from tests.test_combine import row

    rows = [row("noul", m, f"i{i:04d}", [0.05, 0.95], i % 13 != 0) for i in range(500) for m in ("m-a", "m-b")]
    src = tmp_path / "in.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    code, out, err = _run(
        capsys, "combine", "fit", src, "-o", tmp_path / "c.json", "--policy-output", tmp_path / "p.json",
        "--error-budget", "0.0785", "--seed", "0",
    )
    assert code == 0, err
    shown = json.loads(out)
    assert shown["certified"] is False and shown["labels_needed"] > 10_000 and shown["note"] == _IMPRACTICAL


def test_an_edited_model_is_refused(ws, tmp_path, capsys) -> None:
    doc = json.loads((ws["root"] / "combined.json").read_text(encoding="utf-8"))
    doc["fit_items"].pop()
    (tmp_path / "c.json").write_text(json.dumps(doc), encoding="utf-8")
    line = _refused(capsys, "combine", "apply", *ws["fresh"], "--combined", tmp_path / "c.json", "-o", tmp_path / "m.jsonl")
    assert line.startswith(f"{tmp_path / 'c.json'}: combined_sha256 does not match")


def test_the_gate_takes_the_merged_answer(ws, capsys) -> None:
    row = json.loads((ws["root"] / "merged.jsonl").read_text(encoding="utf-8").splitlines()[0])
    given = ["--p", row["p"]] if ws["kind"] == "noul" else ["--probs", json.dumps(row["probabilities"])]
    code, out, _ = _run(capsys, "gate", ws["root"] / "policy.json", "--question", QID, "--model", row["model_served"], *given)
    assert code == 0 and json.loads(out)["model_served"] == row["model_served"]


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes through any mode")
@pytest.mark.parametrize("blocked", ["c.json", "p.json", "k.jsonl"])
def test_a_rerun_blocked_by_a_read_only_file_keeps_the_earlier_files_together(ws, tmp_path, capsys, blocked) -> None:
    paths = [tmp_path / "c.json", tmp_path / "p.json", tmp_path / "k.jsonl"]
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", paths[2], "--error-budget", "0.1", "--seed", "3"))[0] == 0
    before = {p.name: p.read_bytes() for p in paths}
    target = tmp_path / blocked
    target.chmod(0o444)
    try:
        line = _refused(capsys, *_fit(ws, tmp_path, "--records-output", paths[2], "--error-budget", "0.1", "--seed", "9"))
        assert line.startswith(f"{target}: ")
    finally:
        target.chmod(0o644)
    assert {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())} == before


@pytest.mark.parametrize("fail_at", [1, 2, 3])
def test_a_write_that_fails_part_way_leaves_earlier_files_intact_and_a_first_run_clean(ws, tmp_path, capsys, monkeypatch, fail_at) -> None:
    real_fsync = os.fsync

    def full_disk_at(limit: int):
        calls = 0

        def fsync(fd: int) -> None:
            nonlocal calls
            calls += 1
            if calls == limit:
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            real_fsync(fd)

        return fsync

    first = tmp_path / "first"
    first.mkdir()
    with monkeypatch.context() as m:
        m.setattr("s1ops.cli.os.fsync", full_disk_at(fail_at))
        line = _refused(capsys, *_fit(ws, first, "--records-output", first / "k.jsonl", "--seed", "3"))
    assert os.strerror(errno.ENOSPC) in line and ".s1-" not in line and list(first.iterdir()) == []

    again = tmp_path / "again"
    again.mkdir()
    assert _run(capsys, *_fit(ws, again, "--records-output", again / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    before = {p.name: p.read_bytes() for p in sorted(again.iterdir())}
    with monkeypatch.context() as m:
        m.setattr("s1ops.cli.os.fsync", full_disk_at(fail_at))
        line = _refused(capsys, *_fit(ws, again, "--records-output", again / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))
    assert os.strerror(errno.ENOSPC) in line and ".s1-" not in line
    assert {p.name: p.read_bytes() for p in sorted(again.iterdir())} == before
    assert _run(capsys, "policy", "check", ws["root"] / "merged.jsonl", "--policy", again / "p.json", "--tuned-on", again / "k.jsonl")[0] == 0


def test_a_link_to_an_existing_output_stays_a_link(ws, tmp_path, capsys) -> None:
    real = tmp_path / "sub"
    real.mkdir()
    (real / "p.json").write_text("earlier", encoding="utf-8")
    link = tmp_path / "p-link.json"
    link.symlink_to("sub/p.json")
    assert _run(capsys, "combine", "fit", *ws["labeled"], "-o", tmp_path / "c.json", "--policy-output", link, "--seed", "3")[0] == 0
    assert link.is_symlink() and os.readlink(link) == "sub/p.json"
    assert load_policies(real / "p.json")[0].model_served == load_combined(tmp_path / "c.json").name


@pytest.mark.parametrize("fail_at", [1, 2, 3])
@pytest.mark.parametrize("no_hardlink", [False, True])
def test_a_failed_replace_rolls_back_earlier_files_and_removes_new_ones(ws, tmp_path, capsys, monkeypatch, fail_at, no_hardlink) -> None:
    real_replace = os.replace

    def fail_replace_at(limit: int):
        calls = 0

        def replace(src, dst, **kw) -> None:
            nonlocal calls
            calls += 1
            if calls == limit:
                raise OSError(errno.EACCES, os.strerror(errno.EACCES), src, dst)
            real_replace(src, dst, **kw)

        return replace

    if no_hardlink:
        monkeypatch.setattr("s1ops.cli.os.link", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "no hard links")))

    first = tmp_path / "first"
    first.mkdir()
    with monkeypatch.context() as m:
        m.setattr("s1ops.cli.os.replace", fail_replace_at(fail_at))
        line = _refused(capsys, *_fit(ws, first, "--records-output", first / "k.jsonl", "--seed", "3"))
    assert os.strerror(errno.EACCES) in line and ".s1-" not in line and list(first.iterdir()) == []

    again = tmp_path / "again"
    again.mkdir()
    assert _run(capsys, *_fit(ws, again, "--error-budget", "0.1", "--seed", "3"))[0] == 0
    before = {p.name: p.read_bytes() for p in sorted(again.iterdir())}
    with monkeypatch.context() as m:
        m.setattr("s1ops.cli.os.replace", fail_replace_at(fail_at))
        line = _refused(capsys, *_fit(ws, again, "--records-output", again / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))
    assert os.strerror(errno.EACCES) in line and ".s1-" not in line
    assert {p.name: p.read_bytes() for p in sorted(again.iterdir())} == before


def test_a_failed_rollback_preserves_the_backup_and_names_it(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    original_policy = (tmp_path / "p.json").read_bytes()
    real_replace = os.replace
    calls = 0

    def broken_after_first(src, dst, **kw) -> None:
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise OSError(errno.EIO, os.strerror(errno.EIO), src, dst)
        real_replace(src, dst, **kw)

    monkeypatch.setattr("s1ops.cli.os.replace", broken_after_first)
    line = _refused(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))
    backups = list(tmp_path.glob(".s1-stage-*/.s1-bak-*"))
    assert len(backups) == 1 and str(backups[0]) in line and "rollback failed" in line
    assert (backups[0].parent.stat().st_mode & 0o777) == 0o700
    assert backups[0].read_bytes() == original_policy
    assert list(tmp_path.glob(".s1-stage-*/.s1-tmp-*")) == []


def test_group_restricted_output_is_refused_when_group_cannot_be_preserved(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    (tmp_path / "p.json").chmod(0o640)
    before = {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())}
    real_fstat = os.fstat

    class _OtherGroup:
        def __init__(self, st: os.stat_result) -> None:
            self.st_uid = st.st_uid
            self.st_gid = st.st_gid + 1
            self.st_mode = st.st_mode
            self.st_dev = st.st_dev
            self.st_ino = st.st_ino

    def fake_fstat(fd: int):
        st = real_fstat(fd)
        return st if stat.S_ISDIR(st.st_mode) else _OtherGroup(st)

    monkeypatch.setattr("s1ops.cli.os.fchown", lambda *a: (_ for _ in ()).throw(PermissionError(errno.EPERM, "not in group")))
    monkeypatch.setattr("s1ops.cli.os.fstat", fake_fstat)
    line = _refused(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))
    assert line.startswith(f"{tmp_path / 'p.json'}: ")
    assert {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())} == before
    assert ((tmp_path / "p.json").stat().st_mode & 0o777) == 0o640


def test_unresolved_regular_file_does_not_fall_back_to_direct_truncation(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    link = tmp_path / "p-link.json"
    link.symlink_to("p.json")
    before = {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir()) if not p.is_symlink()}
    real_readlink = os.readlink
    real_replace = os.replace

    monkeypatch.setattr("s1ops.cli.os.readlink", lambda p: (_ for _ in ()).throw(OSError(errno.EINVAL, "bad link")) if str(p) == str(link) else real_readlink(p))
    monkeypatch.setattr("s1ops.cli.os.replace", lambda src, dst, **kw: (_ for _ in ()).throw(OSError(errno.EIO, "disk failure", src, dst)) if str(dst).endswith("k.jsonl") else real_replace(src, dst, **kw))
    line = _refused(capsys, "combine", "fit", *ws["labeled"], "-o", tmp_path / "c.json", "--policy-output", link, "--records-output", tmp_path / "k.jsonl", "--seed", "9")
    assert line.startswith(f"{link}: ")
    assert {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir()) if not p.is_symlink()} == before


def test_output_directories_are_locked_and_rollback_checks_file_identity(ws, tmp_path, capsys, monkeypatch) -> None:
    fcntl = pytest.importorskip("fcntl")
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    argv = ["combine", "fit", *ws["labeled"], "-o", dir_b / "c.json", "--policy-output", dir_a / "p.json", "--records-output", dir_b / "k.jsonl", "--error-budget", "0.1"]
    assert _run(capsys, *argv, "--seed", "3")[0] == 0
    original_policy = (dir_a / "p.json").read_bytes()
    real_replace = os.replace
    calls = 0

    def concurrent_intruder(src, dst, **kw) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            # Both output directories hold exclusive flock during commit.
            for folder in (dir_a, dir_b):
                probe = os.open(folder, os.O_RDONLY)
                try:
                    with pytest.raises(BlockingIOError):
                        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(probe)
            real_replace(src, dst, **kw)
            return
        # Simulate an uncooperative process replacing p.json with another inode before rollback.
        other = dir_a / "external.json"
        other.write_bytes(b"external writer\n")
        real_replace(other, dir_a / "p.json")
        raise OSError(errno.EIO, os.strerror(errno.EIO), src, dst)

    monkeypatch.setattr("s1ops.cli.os.replace", concurrent_intruder)
    line = _refused(capsys, *argv, "--seed", "9")
    assert (dir_a / "p.json").read_bytes() == b"external writer\n"
    backups = list(dir_a.glob(".s1-stage-*/.s1-bak-*"))
    assert len(backups) == 1 and str(backups[0]) in line and "changed meanwhile" in line
    assert backups[0].read_bytes() == original_policy


def test_access_acl_is_preserved_or_refused_before_commit(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    before = {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())}
    with monkeypatch.context() as m:
        m.setattr("s1ops.cli._sync_acl", lambda target, fd, mode, path: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "ACL unsupported", path)))
        line = _refused(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))
    assert line.startswith(f"{tmp_path / 'p.json'}: ")
    assert {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())} == before

    # Simulated Linux xattr path: clears inherited access ACLs when the original has none.
    removed: list[str] = []
    with monkeypatch.context() as m:
        m.setattr("s1ops.cli.os.getxattr", lambda target, attr, follow_symlinks=False: (_ for _ in ()).throw(OSError(errno.ENODATA, "no data")), raising=False)
        m.setattr("s1ops.cli.os.setxattr", lambda fd, attr, raw: None, raising=False)
        m.setattr("s1ops.cli.os.removexattr", lambda fd, attr: removed.append(attr), raising=False)
        assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))[0] == 0
    assert "system.posix_acl_access" in removed

    # Restrictive POSIX ACL with a 0640 mask: `fd` stays 0600 (no fchmod to 0640) until setxattr installs the ACL.
    (tmp_path / "p.json").chmod(0o640)
    acl_events: list[tuple[str, int]] = []
    written_acls: set[str] = set()
    real_fchmod = os.fchmod
    with monkeypatch.context() as m:
        m.setattr("s1ops.cli.os.link", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "no hard links")))
        m.setattr(
            "s1ops.cli.os.getxattr",
            lambda target, attr, follow_symlinks=False: (
                b"posix-acl-deny-group"
                if attr == "system.posix_acl_access" and (".s1-tmp-" not in str(target) or str(target) in written_acls)
                else (_ for _ in ()).throw(OSError(errno.ENODATA, "no data"))
            ),
            raising=False,
        )
        m.setattr("s1ops.cli.os.removexattr", lambda fd, attr: None, raising=False)
        def fake_setxattr(fd: int, attr: str, raw: bytes) -> None:
            acl_events.append(("setxattr", os.fstat(fd).st_mode & 0o777))
            for t in tmp_path.glob(".s1-stage-*/.s1-tmp-*"):
                written_acls.add(str(t))

        m.setattr("s1ops.cli.os.setxattr", fake_setxattr, raising=False)
        m.setattr("s1ops.cli.os.fchmod", lambda fd, mode: (acl_events.append(("fchmod", mode)), real_fchmod(fd, mode)))
        assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    # Six files got POSIX ACL sync (3 staged + 3 backup copies): each was still 0600 at setxattr, and fchmod(0640) never ran.
    assert len(acl_events) == 6 and all(ev == ("setxattr", 0o600) for ev in acl_events)

    if sys.platform == "darwin":
        rule = f"user:{getpass.getuser()}:allow read"
        subprocess.run(["chmod", "+a", rule, str(tmp_path / "p.json")], check=True)
        assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
        shown = subprocess.run(["ls", "-le", str(tmp_path / "p.json")], capture_output=True, text=True, check=True).stdout
        assert "allow read" in shown
        # Also verify the backup-copy fallback preserves the ACL across a rolled-back rerun.
        real_replace = os.replace
        calls = 0

        def fail_second(src, dst, **kw) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError(errno.EIO, os.strerror(errno.EIO), src, dst)
            real_replace(src, dst, **kw)

        with monkeypatch.context() as m:
            m.setattr("s1ops.cli.os.link", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "no hard links")))
            m.setattr("s1ops.cli.os.replace", fail_second)
            assert _refused(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))
        shown = subprocess.run(["ls", "-le", str(tmp_path / "p.json")], capture_output=True, text=True, check=True).stdout
        assert "allow read" in shown

        # Inherited directory ACE must be cleared when replacing a 0640 file that had no ACL of its own.
        inh = tmp_path / "inh"
        inh.mkdir()
        assert _run(capsys, *_fit(ws, inh, "--records-output", inh / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
        (inh / "p.json").chmod(0o640)
        subprocess.run(["chmod", "+a", f"user:{getpass.getuser()}:allow read,file_inherit", str(inh)], check=True)
        assert _run(capsys, *_fit(ws, inh, "--records-output", inh / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))[0] == 0
        shown_inh = subprocess.run(["ls", "-le", str(inh / "p.json")], capture_output=True, text=True, check=True).stdout
        assert "allow read" not in shown_inh and ((inh / "p.json").stat().st_mode & 0o777) == 0o640
        calls = 0
        with monkeypatch.context() as m:
            m.setattr("s1ops.cli.os.link", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "no hard links")))
            m.setattr("s1ops.cli.os.replace", fail_second)
            assert _refused(capsys, *_fit(ws, inh, "--records-output", inh / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))
        shown_bak = subprocess.run(["ls", "-le", str(inh / "p.json")], capture_output=True, text=True, check=True).stdout
        assert "allow read" not in shown_bak and ((inh / "p.json").stat().st_mode & 0o777) == 0o640


def test_interrupt_after_rename_still_rolls_back_the_completed_replacement(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    before = {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())}
    real_replace = os.replace
    interrupted = False

    def rename_then_interrupt(src, dst, **kw) -> None:
        nonlocal interrupted
        real_replace(src, dst, **kw)
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt

    monkeypatch.setattr("s1ops.cli.os.replace", rename_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))
    assert {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())} == before


@pytest.mark.skipif(not os.path.exists("/dev/null"), reason="no /dev/null here")
def test_direct_destination_retargeted_to_regular_file_is_not_truncated(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--error-budget", "0.1", "--seed", "3"))[0] == 0
    victim = tmp_path / "victim.jsonl"
    victim.write_bytes(b"precious records\n")
    link = tmp_path / "direct-link"
    link.symlink_to("/dev/null")
    before_c, before_p = (tmp_path / "c.json").read_bytes(), (tmp_path / "p.json").read_bytes()
    real_fsync = os.fsync

    def swap_link_during_stage(fd: int) -> None:
        real_fsync(fd)
        if link.is_symlink() and os.readlink(link) == "/dev/null":
            link.unlink()
            link.symlink_to(victim)

    monkeypatch.setattr("s1ops.cli.os.fsync", swap_link_during_stage)
    line = _refused(capsys, *_fit(ws, tmp_path, "--records-output", link, "--error-budget", "0.1", "--seed", "9"))
    assert line.startswith(f"{link}: ") and victim.read_bytes() == b"precious records\n"
    assert (tmp_path / "c.json").read_bytes() == before_c and (tmp_path / "p.json").read_bytes() == before_p


def test_directory_lock_failure_names_the_output_path(ws, tmp_path, capsys, monkeypatch) -> None:
    fcntl = pytest.importorskip("fcntl")
    monkeypatch.setattr(fcntl, "flock", lambda fd, op: (_ for _ in ()).throw(OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))))
    line = _refused(capsys, *_fit(ws, tmp_path, "--seed", "3"))
    assert line.startswith(f"{tmp_path / 'p.json'}: ") and list(tmp_path.iterdir()) == []


def test_interrupt_during_rollback_preserves_unrestored_backup(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    original_policy = (tmp_path / "p.json").read_bytes()
    real_replace = os.replace
    calls = 0

    def fail_second_then_interrupt_rollback(src, dst, **kw) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            real_replace(src, dst, **kw)
        elif calls == 2:
            raise OSError(errno.EIO, os.strerror(errno.EIO), src, dst)
        else:
            raise KeyboardInterrupt

    monkeypatch.setattr("s1ops.cli.os.replace", fail_second_then_interrupt_rollback)
    capsys.readouterr()
    with pytest.raises(KeyboardInterrupt):
        cli_main([str(a) for a in _fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "9")])
    _, err = capsys.readouterr()
    backups = list(tmp_path.glob(".s1-stage-*/.s1-bak-*"))
    assert len(backups) == 1 and backups[0].read_bytes() == original_policy
    assert err.startswith("s1: interrupted during output update; rollback failed for ") and str(backups[0]) in err
    assert list(tmp_path.glob(".s1-stage-*/.s1-tmp-*")) == []


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_blocking_fifo_output_does_not_hold_directory_lock(ws, tmp_path) -> None:
    fifo = tmp_path / "records.pipe"
    os.mkfifo(fifo)
    fifo_result: list[int] = []
    competing_result: list[int] = []
    piped_chunks: list[bytes] = []

    def run_with_fifo() -> None:
        fifo_result.append(
            cli_main([str(a) for a in ("combine", "fit", *ws["labeled"], "-o", tmp_path / "a-c.json", "--policy-output", tmp_path / "a-p.json", "--records-output", fifo, "--error-budget", "0.1", "--seed", "3")])
        )

    def run_competing() -> None:
        competing_result.append(
            cli_main([str(a) for a in ("combine", "fit", *ws["labeled"], "-o", tmp_path / "b-c.json", "--policy-output", tmp_path / "b-p.json", "--error-budget", "0.1", "--seed", "9")])
        )

    worker = threading.Thread(target=run_with_fifo, daemon=True)
    worker.start()
    drained = False
    try:
        # Wait until the FIFO worker has staged its two regular files in a private 0700 stage directory.
        deadline = time.monotonic() + 30.0
        while sum(1 for d in tmp_path.glob(".s1-stage-*") for _ in d.iterdir()) < 2:
            assert time.monotonic() < deadline and worker.is_alive()
            time.sleep(0.01)
        stage_dirs = list(tmp_path.glob(".s1-stage-*"))
        assert len(stage_dirs) == 1 and (stage_dirs[0].stat().st_mode & 0o777) == 0o700
        # Run a competing writer in the same directory with a bounded timeout so a lock regression never hangs.
        competing = threading.Thread(target=run_competing, daemon=True)
        competing.start()
        competing.join(timeout=15.0)
        assert not competing.is_alive(), "competing writer blocked on directory lock while FIFO waited"
        assert competing_result == [0]
        assert (tmp_path / "b-c.json").exists() and (tmp_path / "b-p.json").exists()
        rfd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        try:
            read_deadline = time.monotonic() + 15.0
            saw_writer = False
            while True:
                assert time.monotonic() < read_deadline, "timed out reading FIFO output"
                try:
                    chunk = os.read(rfd, 65536)
                except BlockingIOError:
                    saw_writer = True
                    if not worker.is_alive():
                        break
                    time.sleep(0.01)
                    continue
                if not chunk:
                    # Before the writer opens the FIFO, O_NONBLOCK read returns b"" immediately; retry until data arrives or worker exits.
                    if not saw_writer and worker.is_alive():
                        time.sleep(0.01)
                        continue
                    break
                saw_writer = True
                piped_chunks.append(chunk)
        finally:
            os.close(rfd)
        drained = True
    finally:
        if not drained:
            cleanup_deadline = time.monotonic() + 5.0
            while worker.is_alive() and time.monotonic() < cleanup_deadline:
                try:
                    rfd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
                    try:
                        while os.read(rfd, 65536):
                            pass
                    except BlockingIOError:
                        pass
                    finally:
                        os.close(rfd)
                except OSError:
                    break
                time.sleep(0.01)
        worker.join(timeout=10.0)
    assert fifo_result == [0]
    (policy_a,) = load_policies(tmp_path / "a-p.json")
    assert hashlib.sha256(b"".join(piped_chunks)).hexdigest() == policy_a.source_sha256


def test_substituted_staged_file_is_refused_before_replace(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    before = {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())}
    real_link = os.link
    calls = 0

    def substitute_tmp_after_all_backups(src, dst, **kw) -> None:
        nonlocal calls
        calls += 1
        real_link(src, dst, **kw)
        if calls == 3:
            for d in tmp_path.glob(".s1-stage-*"):
                for t in d.glob(".s1-tmp-*"):
                    t.unlink()
                    t.write_bytes(b"attacker content\n")

    monkeypatch.setattr("s1ops.cli.os.link", substitute_tmp_after_all_backups)
    line = _refused(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))
    assert line.startswith(f"{tmp_path / 'p.json'}: ")
    assert {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())} == before


def test_interrupt_with_failed_rollback_reports_retained_backup_and_propagates(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    original_policy = (tmp_path / "p.json").read_bytes()
    real_replace = os.replace
    calls = 0

    def rename_interrupt_then_fail_restore(src, dst, **kw) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            real_replace(src, dst, **kw)
            raise KeyboardInterrupt
        raise OSError(errno.EIO, os.strerror(errno.EIO), src, dst)

    monkeypatch.setattr("s1ops.cli.os.replace", rename_interrupt_then_fail_restore)
    capsys.readouterr()
    with pytest.raises(KeyboardInterrupt):
        cli_main([str(a) for a in _fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "9")])
    _, err = capsys.readouterr()
    backups = list(tmp_path.glob(".s1-stage-*/.s1-bak-*"))
    assert len(backups) == 1 and backups[0].read_bytes() == original_policy
    assert err.startswith("s1: interrupted during output update; rollback failed for ") and str(backups[0]) in err


def test_staged_descriptor_close_failure_names_destination_path(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--error-budget", "0.1", "--seed", "3"))[0] == 0
    before = {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())}
    real_open_temp = __import__("s1ops.cli", fromlist=["_open_temp"])._open_temp
    real_close = os.close
    staged_fds: set[int] = set()

    def track_temp(stage, mode: int, path: str, prefix: str = ".s1-tmp-"):
        fd, name = real_open_temp(stage, mode, path, prefix)
        if prefix == ".s1-tmp-" and str(path).endswith("p.json"):
            staged_fds.add(fd)
        return fd, name

    def fail_staged_close(fd: int) -> None:
        real_close(fd)
        if fd in staged_fds:
            staged_fds.discard(fd)
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr("s1ops.cli._open_temp", track_temp)
    monkeypatch.setattr("s1ops.cli.os.close", fail_staged_close)
    line = _refused(capsys, *_fit(ws, tmp_path, "--error-budget", "0.1", "--seed", "9"))
    assert line.startswith(f"{tmp_path / 'p.json'}: ")
    assert {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())} == before


def test_dangling_output_symlink_redirected_to_another_missing_output_during_fit_is_refused(ws, tmp_path, capsys, monkeypatch) -> None:
    link = tmp_path / "link-p.json"
    link.symlink_to("initial-p.json")
    real_combine = combine_records

    def redirect_during_fit(*args, **kwargs):
        res = real_combine(*args, **kwargs)
        link.unlink()
        link.symlink_to("c.json")  # now aliases the still-missing -o target
        return res

    monkeypatch.setattr("s1ops.cli.combine_records", redirect_during_fit)
    line = _refused(capsys, "combine", "fit", *ws["labeled"], "-o", tmp_path / "c.json", "--policy-output", link, "--seed", "3")
    assert "is the same file as --policy-output" in line
    assert [p.name for p in tmp_path.iterdir()] == ["link-p.json"]


def test_substituted_backup_is_not_restored_and_its_location_is_reported(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    real_replace = os.replace
    calls = 0

    def corrupt_backup_before_rollback(src, dst, **kw) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            real_replace(src, dst, **kw)
            for b in tmp_path.glob(".s1-stage-*/.s1-bak-*"):
                b.unlink()
                b.write_bytes(b"attacker backup\n")
            return
        raise OSError(errno.EIO, os.strerror(errno.EIO), src, dst)

    monkeypatch.setattr("s1ops.cli.os.replace", corrupt_backup_before_rollback)
    line = _refused(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))
    backups = list(tmp_path.glob(".s1-stage-*/.s1-bak-*"))
    assert len(backups) == 1 and "backup changed; inspect" in line and str(backups[0]) in line
    assert (tmp_path / "p.json").read_bytes() != b"attacker backup\n"


def test_dangling_output_symlink_redirected_to_input_during_fit_is_refused(ws, tmp_path, capsys, monkeypatch) -> None:
    inputs = _files(tmp_path, "in", labeled(kind=ws["kind"]))
    before = {p.name: p.read_bytes() for p in inputs}
    link = tmp_path / "link-p.json"
    link.symlink_to("initial-p.json")
    real_combine = combine_records

    def redirect_to_input(*args, **kwargs):
        res = real_combine(*args, **kwargs)
        link.unlink()
        link.symlink_to(inputs[0])
        return res

    monkeypatch.setattr("s1ops.cli.combine_records", redirect_to_input)
    line = _refused(capsys, "combine", "fit", *inputs, "-o", tmp_path / "c.json", "--policy-output", link, "--seed", "3")
    assert f"is the same file as {inputs[0]}" in line
    assert {p.name: p.read_bytes() for p in inputs} == before and not (tmp_path / "c.json").exists()


@pytest.mark.skipif(not os.path.exists("/dev/fd/0"), reason="no /dev/fd here")
def test_regular_file_descriptor_output_is_refused_in_fit_and_kept_in_apply(ws, tmp_path, capsys) -> None:
    backing = tmp_path / "backing.jsonl"
    backing.write_bytes(b"original backing\n")
    fd = os.open(backing, os.O_RDWR)
    try:
        line = _refused(capsys, *_fit(ws, tmp_path, "--records-output", f"/dev/fd/{fd}", "--seed", "3"))
        assert "open file descriptor to a regular file" in line
        assert backing.read_bytes() == b"original backing\n" and not (tmp_path / "c.json").exists()

        # `combine apply` writes directly and continues to accept an inherited regular-file descriptor.
        code, _, err = _run(capsys, "combine", "apply", *ws["fresh"], "--combined", ws["root"] / "combined.json", "-o", f"/dev/fd/{fd}")
        assert code == 0, err
        assert len(read_records(backing)) == 200
    finally:
        os.close(fd)


def test_stage_dir_chmod_failure_removes_the_created_stage_directory(ws, tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.setattr("s1ops.cli.os.chmod", lambda p, mode: (_ for _ in ()).throw(OSError(errno.EPERM, os.strerror(errno.EPERM), p)))
    line = _refused(capsys, *_fit(ws, tmp_path, "--seed", "3"))
    assert line.startswith(f"{tmp_path / 'p.json'}: ") and list(tmp_path.iterdir()) == []


def test_intervening_destination_replacement_before_commit_aborts_and_rolls_back(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    before_p, before_c = (tmp_path / "p.json").read_bytes(), (tmp_path / "c.json").read_bytes()
    real_replace = os.replace
    calls = 0

    def intervening_writer_after_first_commit(src, dst, **kw) -> None:
        nonlocal calls
        calls += 1
        real_replace(src, dst, **kw)
        if calls == 1:
            # Another writer replaces k.jsonl after backups were taken and before k.jsonl's commit turn.
            other = tmp_path / "intervening.jsonl"
            other.write_bytes(b"intervening records\n")
            real_replace(other, tmp_path / "k.jsonl")

    monkeypatch.setattr("s1ops.cli.os.replace", intervening_writer_after_first_commit)
    line = _refused(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))
    assert line.startswith(f"{tmp_path / 'k.jsonl'}: ")
    assert (tmp_path / "k.jsonl").read_bytes() == b"intervening records\n"
    assert (tmp_path / "p.json").read_bytes() == before_p
    assert (tmp_path / "c.json").read_bytes() == before_c


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_two_output_symlinks_redirected_to_one_fifo_during_fit_are_refused(ws, tmp_path, capsys, monkeypatch) -> None:
    fifo = tmp_path / "shared.pipe"
    os.mkfifo(fifo)
    link_p = tmp_path / "link-p"
    link_k = tmp_path / "link-k"
    link_p.symlink_to("initial-p.json")
    link_k.symlink_to("initial-k.jsonl")
    real_combine = combine_records

    def redirect_both_to_fifo(*args, **kwargs):
        res = real_combine(*args, **kwargs)
        for link in (link_p, link_k):
            link.unlink()
            link.symlink_to(fifo)
        return res

    monkeypatch.setattr("s1ops.cli.combine_records", redirect_both_to_fifo)
    line = _refused(capsys, "combine", "fit", *ws["labeled"], "-o", tmp_path / "c.json", "--policy-output", link_p, "--records-output", link_k, "--seed", "3")
    assert "is the same file as --policy-output" in line and not (tmp_path / "c.json").exists()


def test_output_symlink_redirected_between_replacements_aborts_and_rolls_back(ws, tmp_path, capsys, monkeypatch) -> None:
    real_k = tmp_path / "real-k.jsonl"
    elsewhere = tmp_path / "elsewhere-k.jsonl"
    link_k = tmp_path / "link-k.jsonl"
    link_k.symlink_to(real_k)
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", link_k, "--error-budget", "0.1", "--seed", "3"))[0] == 0
    before_p, before_k, before_c = (tmp_path / "p.json").read_bytes(), real_k.read_bytes(), (tmp_path / "c.json").read_bytes()
    real_replace = os.replace
    calls = 0

    def redirect_link_after_first_replace(src, dst, **kw) -> None:
        nonlocal calls
        calls += 1
        real_replace(src, dst, **kw)
        if calls == 1:
            link_k.unlink()
            link_k.symlink_to(elsewhere)

    monkeypatch.setattr("s1ops.cli.os.replace", redirect_link_after_first_replace)
    line = _refused(capsys, *_fit(ws, tmp_path, "--records-output", link_k, "--error-budget", "0.1", "--seed", "9"))
    assert line.startswith(f"{link_k}: ") and not elsewhere.exists()
    assert (tmp_path / "p.json").read_bytes() == before_p
    assert real_k.read_bytes() == before_k
    assert (tmp_path / "c.json").read_bytes() == before_c


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes through any mode")
def test_destination_made_read_only_between_replacements_aborts_and_rolls_back(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    before_p, before_k, before_c = (tmp_path / "p.json").read_bytes(), (tmp_path / "k.jsonl").read_bytes(), (tmp_path / "c.json").read_bytes()
    real_replace = os.replace
    calls = 0

    def lock_down_second_after_first_replace(src, dst, **kw) -> None:
        nonlocal calls
        calls += 1
        real_replace(src, dst, **kw)
        if calls == 1:
            (tmp_path / "k.jsonl").chmod(0o444)

    monkeypatch.setattr("s1ops.cli.os.replace", lock_down_second_after_first_replace)
    try:
        line = _refused(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))
        assert line.startswith(f"{tmp_path / 'k.jsonl'}: ")
        assert ((tmp_path / "k.jsonl").stat().st_mode & 0o777) == 0o444
        assert (tmp_path / "p.json").read_bytes() == before_p
        assert (tmp_path / "k.jsonl").read_bytes() == before_k
        assert (tmp_path / "c.json").read_bytes() == before_c
    finally:
        (tmp_path / "k.jsonl").chmod(0o644)


def test_setgid_directory_group_inheritance_is_preserved_for_new_outputs(ws, tmp_path, capsys, monkeypatch) -> None:
    # Verify `_acquire_stage_dir` preserves `S_ISGID` when inherited from its parent directory.
    chmod_modes: list[int] = []
    real_stat = os.stat
    real_chmod = os.chmod

    class _WithSetgid:
        def __init__(self, st: os.stat_result) -> None:
            self.st_mode = st.st_mode | stat.S_ISGID

    with monkeypatch.context() as m:
        m.setattr("s1ops.cli.os.stat", lambda p, *a, **kw: _WithSetgid(real_stat(p, *a, **kw)) if str(p).startswith(".s1-stage-") else real_stat(p, *a, **kw))
        m.setattr("s1ops.cli.os.chmod", lambda target, mode: (chmod_modes.append(mode), real_chmod(target, mode & 0o777)))
        first = tmp_path / "sim"
        first.mkdir()
        assert _run(capsys, *_fit(ws, first, "--seed", "3"))[0] == 0
    assert chmod_modes == [0o700 | stat.S_ISGID]

    # Also compare real group ownership against ordinary file creation in a `0o2775` directory.
    shared = tmp_path / "shared"
    shared.mkdir()
    groups = os.getgroups() if hasattr(os, "getgroups") else []
    for gid in groups:
        if gid != shared.stat().st_gid:
            try:
                os.chown(shared, -1, gid)
                break
            except OSError:
                continue
    shared.chmod(0o2775)
    ordinary = shared / "ordinary.json"
    ordinary.write_text("{}\n", encoding="utf-8")
    assert _run(capsys, *_fit(ws, shared, "--seed", "3"))[0] == 0
    assert (shared / "c.json").stat().st_gid == ordinary.stat().st_gid
    assert (shared / "p.json").stat().st_gid == ordinary.stat().st_gid


def test_intervening_acl_change_during_staging_aborts_before_commit(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "3"))[0] == 0
    before = {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())}
    real_preserve = __import__("s1ops.cli", fromlist=["_preserve_access"])._preserve_access
    acl_state = {"value": None}

    monkeypatch.setattr("s1ops.cli._acl_snapshot", lambda target, path: acl_state["value"])

    def change_acl_after_snapshot(fd: int, target: str, st: os.stat_result, path: str) -> None:
        acl_state["value"] = b"restrictive-acl-added-mid-stage"
        real_preserve(fd, target, st, path)

    monkeypatch.setattr("s1ops.cli._preserve_access", change_acl_after_snapshot)
    line = _refused(capsys, *_fit(ws, tmp_path, "--records-output", tmp_path / "k.jsonl", "--error-budget", "0.1", "--seed", "9"))
    assert line.startswith(f"{tmp_path / 'p.json'}: ")
    assert {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())} == before


def test_non_posix_platform_gets_one_refusal_line_without_scratch_files(ws, tmp_path, capsys, monkeypatch) -> None:
    import runpy
    import types
    import s1ops.cli as cli_mod

    # Simulate `os.name != "posix"` inside `_validation` without mutating global `os.name`, which
    # causes `pathlib.Path` on Python 3.11–3.12 to instantiate `WindowsPath` on POSIX runners.
    monkeypatch.setattr("s1ops.contracts._validation.os", types.SimpleNamespace(name="nt"))
    # Also verify `s1ops.cli` imports cleanly when POSIX-only `os.fchmod` / `os.fchown` are absent (Windows).
    with monkeypatch.context() as m:
        m.delattr(os, "fchmod", raising=False)
        m.delattr(os, "fchown", raising=False)
        ns = runpy.run_path(cli_mod.__file__, run_name="_s1ops_cli_non_posix_import")
    assert callable(ns["main"])
    line = _refused(capsys, *_fit(ws, tmp_path, "--seed", "3"))
    assert "requires a local POSIX filesystem" in line and list(tmp_path.iterdir()) == []
    with pytest.raises(OSError, match="requires a local POSIX filesystem"):
        cli_mod._write_outputs([(str(tmp_path / "a.json"), b"{}")])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(not os.path.exists("/dev/fd/0"), reason="no /dev/fd here")
def test_an_inherited_pipe_descriptor_is_written_directly(ws, tmp_path, capsys, monkeypatch) -> None:
    import s1ops.cli as cli_mod

    read_fd, write_fd = os.pipe()
    chunks: list[bytes] = []

    def drain() -> None:
        with os.fdopen(read_fd, "rb") as stream:
            while part := stream.read(8192):
                chunks.append(part)

    reader = threading.Thread(target=drain)
    reader.start()
    try:
        # `_resolve_output` detects the pipe via `os.stat` without calling `readlink` (which on Linux yields `pipe:[...]`).
        with monkeypatch.context() as m:
            m.setattr("s1ops.cli.os.readlink", lambda p: pytest.fail(f"readlink called on {p}"))
            assert cli_mod._resolve_output(f"/dev/fd/{write_fd}")[0] is None
        code, _, err = _run(capsys, *_fit(ws, tmp_path, "--records-output", f"/dev/fd/{write_fd}", "--error-budget", "0.1", "--seed", "3"))
    finally:
        os.close(write_fd)
        reader.join(timeout=10)
    assert code == 0, err
    (policy,) = load_policies(tmp_path / "p.json")
    assert hashlib.sha256(b"".join(chunks)).hexdigest() == policy.source_sha256


def test_parent_directory_symlink_redirected_after_first_replace_rolls_back_the_original_folder(ws, tmp_path, capsys, monkeypatch) -> None:
    dir_a, dir_b, other = tmp_path / "dir_a", tmp_path / "dir_b", tmp_path / "other"
    dir_a.mkdir()
    dir_b.mkdir()
    other.mkdir()
    current = tmp_path / "current"
    current.symlink_to(dir_a)

    # Case 1: both outputs go through `current`, which moves from `dir_a` to `dir_b` after the policy replace.
    assert _run(capsys, *_fit(ws, current, "--error-budget", "0.1", "--seed", "3"))[0] == 0
    before_a = {p.name: p.read_bytes() for p in sorted(dir_a.iterdir())}
    real_replace = os.replace
    calls = 0

    def redirect_current_after_first(src, dst, *, src_dir_fd=None, dst_dir_fd=None) -> None:
        nonlocal calls
        calls += 1
        real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
        if calls == 1:
            current.unlink()
            current.symlink_to(dir_b)

    with monkeypatch.context() as m:
        m.setattr("s1ops.cli.os.replace", redirect_current_after_first)
        line = _refused(capsys, *_fit(ws, current, "--error-budget", "0.1", "--seed", "9"))
    assert line.startswith(f"{current / 'c.json'}: ")
    assert {p.name: p.read_bytes() for p in sorted(dir_a.iterdir())} == before_a
    assert list(dir_b.iterdir()) == []

    # Case 2: policy is under `current` -> `dir_a` and model is under `other`; `current` switches to `dir_b`
    # and the model replacement fails, yet `dir_a` still gets rolled back through its pinned directory fds.
    (dir_a / "c.json").unlink()
    current.unlink()
    current.symlink_to(dir_a)
    argv = ["combine", "fit", *ws["labeled"], "-o", other / "c.json", "--policy-output", current / "p.json", "--error-budget", "0.1"]
    assert _run(capsys, *argv, "--seed", "3")[0] == 0
    orig_policy = (dir_a / "p.json").read_bytes()
    orig_model = (other / "c.json").read_bytes()
    calls = 0

    def redirect_then_fail_second(src, dst, *, src_dir_fd=None, dst_dir_fd=None) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            current.unlink()
            current.symlink_to(dir_b)
            return
        if calls == 2:
            raise OSError(errno.EIO, os.strerror(errno.EIO), src, dst)
        real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    with monkeypatch.context() as m:
        m.setattr("s1ops.cli.os.replace", redirect_then_fail_second)
        line = _refused(capsys, *argv, "--seed", "9")
    assert line.startswith(f"{other / 'c.json'}: ")
    assert {p.name: p.read_bytes() for p in sorted(dir_a.iterdir())} == {"p.json": orig_policy}
    assert {p.name: p.read_bytes() for p in sorted(other.iterdir())} == {"c.json": orig_model}
    assert list(dir_b.iterdir()) == []


@pytest.mark.parametrize("same_size", [False, True])
def test_rollback_does_not_overwrite_an_in_place_edit_of_a_published_output(ws, tmp_path, capsys, monkeypatch, same_size) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--error-budget", "0.1", "--seed", "3"))[0] == 0
    original_policy = (tmp_path / "p.json").read_bytes()
    original_model = (tmp_path / "c.json").read_bytes()
    real_replace = os.replace
    calls = 0
    edited_bytes = b""

    def edit_in_place_then_fail(src, dst, *, src_dir_fd=None, dst_dir_fd=None) -> None:
        nonlocal calls, edited_bytes
        calls += 1
        if calls == 1:
            real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            published_ino = (tmp_path / "p.json").stat().st_ino
            cur_len = (tmp_path / "p.json").stat().st_size
            edited_bytes = (b"#" * cur_len) if same_size else b'{"in_place": true}\n'
            with open(tmp_path / "p.json", "r+b") as fh:
                fh.seek(0)
                fh.write(edited_bytes)
                fh.truncate()
            assert (tmp_path / "p.json").stat().st_ino == published_ino
            return
        raise OSError(errno.EIO, os.strerror(errno.EIO), src, dst)

    monkeypatch.setattr("s1ops.cli.os.replace", edit_in_place_then_fail)
    line = _refused(capsys, *_fit(ws, tmp_path, "--error-budget", "0.1", "--seed", "9"))
    assert (tmp_path / "p.json").read_bytes() == edited_bytes
    assert (tmp_path / "c.json").read_bytes() == original_model
    backups = list(tmp_path.glob(".s1-stage-*/.s1-bak-*"))
    assert len(backups) == 1 and backups[0].read_bytes() == original_policy
    assert "changed meanwhile; original kept at" in line and str(backups[0]) in line


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads through any mode")
def test_write_only_existing_output_rolls_back_and_preserves_mode(ws, tmp_path, capsys, monkeypatch) -> None:
    assert _run(capsys, *_fit(ws, tmp_path, "--error-budget", "0.1", "--seed", "3"))[0] == 0
    orig_policy = (tmp_path / "p.json").read_bytes()
    orig_model = (tmp_path / "c.json").read_bytes()
    (tmp_path / "p.json").chmod(0o200)
    try:
        with pytest.raises(PermissionError):
            (tmp_path / "p.json").read_bytes()
        real_replace = os.replace
        calls = 0

        def fail_second(src, dst, **kw) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError(errno.EIO, os.strerror(errno.EIO), src, dst)
            real_replace(src, dst, **kw)

        with monkeypatch.context() as m:
            m.setattr("s1ops.cli.os.replace", fail_second)
            line = _refused(capsys, *_fit(ws, tmp_path, "--error-budget", "0.1", "--seed", "9"))
        assert "rollback failed" not in line and list(tmp_path.glob(".s1-stage-*")) == []
        assert ((tmp_path / "p.json").stat().st_mode & 0o777) == 0o200
        assert (tmp_path / "c.json").read_bytes() == orig_model
        (tmp_path / "p.json").chmod(0o600)
        assert (tmp_path / "p.json").read_bytes() == orig_policy

        # Without hard links, an unreadable existing file cannot be stream-backed-up and is refused before publication.
        (tmp_path / "p.json").chmod(0o200)
        with monkeypatch.context() as m:
            m.setattr("s1ops.cli.os.link", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "no hard links")))
            line_no_link = _refused(capsys, *_fit(ws, tmp_path, "--error-budget", "0.1", "--seed", "9"))
        assert line_no_link.startswith(f"{tmp_path / 'p.json'}: ") and list(tmp_path.glob(".s1-stage-*")) == []
        assert (tmp_path / "c.json").read_bytes() == orig_model
    finally:
        (tmp_path / "p.json").chmod(0o600)
    assert (tmp_path / "p.json").read_bytes() == orig_policy
