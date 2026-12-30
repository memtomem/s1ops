"""`s1 combine fit` and `s1 combine apply`: the files they write, what reads them, and one line for each refusal."""

from __future__ import annotations

import hashlib
import json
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
