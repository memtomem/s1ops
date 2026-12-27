"""A refusal speaks to who reads it: the SDK's own message names Python arguments, and the command line
and the Workbench name the options and commands they have (#328)."""

from __future__ import annotations

import ast
import copy
import json
import pickle
import re
import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import s1ops
from s1ops.cli import _ADVICE, _PROMOTE_ADVICE, _apply, _failure, _promote_step, command_words
from s1ops.cli import main as cli_main
from s1ops.contracts._validation import advised, reworded
from s1ops.contracts.records import read_records, select
from s1ops.contracts.schemas import load_policies
from s1ops.demo import generate_workspace
from s1ops.improve.calibrate import FitApplyError, FitError, apply_fits, fit_group, load_fits
from s1ops.improve.trainrun import check_data
from s1ops.improve.trainset import build_manifest
from s1ops.ledger.journal import Ledger
from s1ops.lint.rules import LintConfig
from s1ops.monitor.drift import audit_drift
from s1ops.runtime.routing import route_record
from s1ops.web.app import create_app

FIT_NEEDED = (
    "; run `s1 apply` first (`--pass-through-unfitted` keeps records of models it has no fit for), "
    "or pass `s1 drift` or `s1 export` a `--fit` with a fit for this group"
)
CALIB_NEEDED = (
    "a calibrated comparison needs calibrated probabilities and this record has none; run `s1 apply` on both "
    "files, pass a `--fit` with a fit for this record's group, or compare raw probabilities"
)


@pytest.fixture(scope="module")
def ws(tmp_path_factory) -> dict:
    return generate_workspace(tmp_path_factory.mktemp("demo") / "ws")


def _rows(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def _write(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def _bare(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "calib"} for r in rows]


@pytest.fixture
def sides(ws: dict, tmp_path: Path) -> dict:
    """Records of the demo's fitted noul group with `calib` (`good`) and without (`bad`)."""
    policy = json.loads(Path(ws["policy"]).read_text(encoding="utf-8"))["policies"][0]
    assert policy["calibrated"]
    group = [r for r in _rows(ws["records"]) if (r["question_id"], r["model_served"]) == (policy["question_id"], policy["model_served"])]
    raw = _write(tmp_path / "bad.jsonl", _bare(group))
    good = str(tmp_path / "good.jsonl")
    assert cli_main(["apply", raw, "--fit", ws["fits"], "-o", good]) == 0
    return {"good": good, "bad": raw, "name": f"policy for {policy['question_id']} ({policy['model_served']})"}


def _pair(sides: dict, side: str) -> tuple[str, str]:
    return (sides["bad"], sides["good"]) if side == "reference" else (sides["good"], sides["bad"])


def _err(capsys, argv: list[str], code: int) -> str:
    capsys.readouterr()
    assert cli_main(argv) == code
    return capsys.readouterr().err


# ---- what the command line and the Workbench say, whole lines ----


@pytest.mark.parametrize("side", ["reference", "current"])
def test_drift_says_how_to_give_it_calibrated_records(ws: dict, sides: dict, capsys, side: str) -> None:
    pair = _pair(sides, side)
    routed = f"{sides['name']} was tuned on calibrated probabilities and this record has none{FIT_NEEDED}"
    assert _err(capsys, ["drift", *pair, "--policy", ws["policy"]], 1) == f"s1: {side} records: line 1: {routed}\n"
    assert _err(capsys, ["drift", *pair, "--calibrated"], 1) == f"s1: {side} records: line 1: {CALIB_NEEDED}\n"


@pytest.mark.parametrize("route", ["/api/drift", "/api/drift/histograms"])
@pytest.mark.parametrize("side", ["reference", "current"])
def test_the_workbench_says_it_in_the_commands_words(ws: dict, sides: dict, tmp_path: Path, side: str, route: str) -> None:
    ref, cur = _pair(sides, side)
    app = create_app(str(tmp_path), records_path=ref, canary_records_path=cur, policy_path=ws["policy"])
    answer = TestClient(app).get(route)
    assert answer.status_code == 400
    assert answer.json() == {"detail": f"bad.jsonl: line 1: {sides['name']} was tuned on calibrated probabilities and this record has none{FIT_NEEDED}"}


@pytest.mark.parametrize("command", ["apply", "drift", "export"])
def test_an_in_sample_item_names_the_override(ws: dict, tmp_path: Path, capsys, command: str) -> None:
    train, out = ws["records_train"], str(tmp_path / "o")
    argv = {
        "apply": ["apply", train, "-o", out],
        "drift": ["drift", train, train, "--policy", ws["policy"]],
        "export": ["export", "phoenix", train, "-o", out],
    }[command]
    first = _rows(train)[0]
    item = (first.get("dataset"), first["item_id"])
    expected = f"s1: {train}: line 1: refusing in-sample calibration apply on {item}; pass --allow-in-sample to override\n"
    assert _err(capsys, [*argv, "--fit", ws["fits"]], 2) == expected


def test_unlisted_training_data_names_the_option_that_would_miss_it(ws: dict, tmp_path: Path, capsys) -> None:
    manifest = str(tmp_path / "m.json")
    assert cli_main(["trainset", "export", ws["records_train"], "--split", _rows(ws["records_train"])[0]["split"], "--checkpoint", "c-1", "-o", manifest]) == 0
    data = _write(tmp_path / "data.jsonl", [{"dataset": "d", "item_id": "x"}])
    weights = tmp_path / "w.bin"
    weights.write_bytes(b"w")
    argv = ["trainset", "record", manifest, "--data", data, "--weights", str(weights), "-o", str(tmp_path / "r.json")]
    assert _err(capsys, argv, 2) == (
        f"s1: {data}: 1 item(s) are not in {manifest} for 'c-1', first ('d', 'x'); "
        "--training-manifest would not refuse them, so export the manifest from every row the trainer read\n"
    )


def _legacy(tmp_path: Path) -> Path:
    path = tmp_path / "old ledger.jsonl"
    path.write_text('{"usd": 0.12}\n', encoding="utf-8")
    return path


def test_a_legacy_ledger_names_the_command_that_migrates_it(ws: dict, tmp_path: Path, capsys) -> None:
    ledger = _legacy(tmp_path)
    argv = ["probe", ws["questions"], "--states", ws["states_local"], "--model", "m", "-o", str(tmp_path / "o"), "--ledger", str(ledger)]
    assert _err(capsys, argv, 1) == (
        f"s1: {ledger} is a settlement-only ledger and is never appended to; start a journal with "
        f"`s1 ledger migrate {ledger} <journal> --acknowledge-lost-reservations`\n"
    )


def test_the_lint_rule_names_a_setting_that_exists(capsys) -> None:
    assert cli_main(["lint", "rules"]) == 0
    printed = capsys.readouterr().out
    assert "or set `LintConfig(reserved_slots=...)`." in printed and "--reserved-slots" not in printed
    assert LintConfig(reserved_slots=2).reserved_slots == 2


# ---- what the SDK says, and what happens to it on the way ----


def _raised(call, *args, **kwargs) -> Exception:
    with pytest.raises(Exception) as caught:
        call(*args, **kwargs)
    return caught.value


@pytest.fixture
def refusals(ws: dict, sides: dict, tmp_path: Path) -> dict[str, tuple[Exception, str, str]]:
    """Each refusal that gives advice, raised by the SDK: the error, its message, the command line's."""
    records, fits, bad = read_records(ws["records_train"]), load_fits(ws["fits"]), read_records(sides["bad"])
    group = next(g for g in select(read_records(ws["records_categorical_train"])).groups if g.primitive == "choice")
    manifest = build_manifest(records, split=records[0].split, checkpoint="c-1", source_sha256="0" * 64).manifest
    ledger = _legacy(tmp_path)
    platt = f"platt is not defined for choice (question {group.question_id}); use one of ['temperature']"
    in_sample = f"{ws['records_train']}: line 1: refusing in-sample calibration apply on {records[0].item}"
    unlisted = "the data: 1 item(s) are not in the manifest for 'c-1', first ('d', 'x')"
    bare = f"{sides['name']} was tuned on calibrated probabilities and this record has none"
    legacy = f"{ledger} is a settlement-only ledger and is never appended to; start a journal with "
    policies = load_policies(ws["policy"])
    policy = policies[0]
    use_fits = (
        "; calibrate the records first with `apply_fits` and a fit for this group "
        "(`pass_through_unfitted=True` keeps records of models it has no fit for)"
    )
    return {
        "method": (
            _raised(fit_group, group, "platt", "train"),
            f"{platt}, or pass a group of a question this method fits",
            f"{platt}, or select a question this method fits with --question",
        ),
        "in_sample": (
            _raised(apply_fits, records, fits),
            f"{in_sample}; use held-out records (only a direct `apply_fits` call takes `allow_in_sample=True`)",
            f"{in_sample}; pass --allow-in-sample to override",
        ),
        "unlisted_data": (
            _raised(check_data, manifest, [("d", "x")]),
            f"{unlisted}; `compare_records(training_manifests=...)` would not refuse them, so build the manifest from every row the trainer read",
            f"{unlisted}; --training-manifest would not refuse them, so export the manifest from every row the trainer read",
        ),
        "policy_needs_calib": (
            _raised(route_record, policy, bad[0]),
            f"{sides['bad']}: line 1: {bare}{use_fits}",
            f"{sides['bad']}: line 1: {bare}{FIT_NEEDED}",
        ),
        "policy_needs_calib, with its side": (
            _raised(audit_drift, bad, bad, policies=policies),
            f"reference records: line 1: {bare}{use_fits}",
            f"reference records: line 1: {bare}{FIT_NEEDED}",
        ),
        "drift_needs_calib": (
            _raised(audit_drift, sides["good"], sides["bad"], use_calib=True),
            "current records: line 1: a calibrated comparison needs calibrated probabilities and this record has none; calibrate both sides "
            "first with `apply_fits` and a fit for this record's group, or compare raw probabilities (`use_calib=False`, and no calibrated policy)",
            f"current records: line 1: {CALIB_NEEDED}",
        ),
        "legacy_ledger": (
            _raised(Ledger, ledger, cap_usd=1.0),
            f"{legacy}`s1ops.ledger.journal.migrate({str(ledger)!r}, <journal>, acknowledge_lost_reservations=True)`",
            f"{legacy}`s1 ledger migrate {ledger} <journal> --acknowledge-lost-reservations`",
        ),
    }


def test_each_reader_gets_its_own_words_also_after_a_worker_process(refusals: dict) -> None:
    assert {name.partition(",")[0] for name in refusals} == set(_ADVICE) == set(_PROMOTE_ADVICE)
    for error, own, command in refusals.values():
        for again in (error, copy.copy(error), copy.deepcopy(error), pickle.loads(pickle.dumps(error))):
            assert type(again) is type(error)
            assert (str(again), command_words(again)) == (own, command)
            assert _failure(again)[0] == command
            assert str(again) == own  # choosing the words leaves the error as it was


def test_a_message_the_caller_made_is_not_reworded() -> None:
    plain = FitError("m; pass allow_in_sample=True to override")
    assert command_words(plain) == str(plain)
    assert reworded("another message", advised(FitError("fact; do"), "in_sample", "; do"), _ADVICE) == "another message"


def test_a_value_is_put_in_as_it_is() -> None:
    error = advised(FitError("fact {path} do"), "legacy_ledger", "do", path="a {b} {0}")
    assert command_words(error) == "fact {path} `s1 ledger migrate a {b} {0} <journal> --acknowledge-lost-reservations`"


def test_debug_mode_shows_the_sdks_words(ws: dict, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("S1_DEBUG", "1")
    with pytest.raises(FitApplyError, match=r"; use held-out records \(only a direct `apply_fits` call takes `allow_in_sample=True`\)$"):
        cli_main(["apply", ws["records_train"], "--fit", ws["fits"], "-o", str(tmp_path / "o")])
    with pytest.raises(FitApplyError, match=r"; use held-out records \(only a direct `apply_fits` call takes `allow_in_sample=True`\)$"):
        _promote_step("apply", _apply, ["apply", ws["records_train"], "--fit", ws["fits"], "-o", str(tmp_path / "o")])


# ---- no option in what the wheel ships ----

APPLICATION = ("cli.py", "demo.py", "registry.py", "web")  # left out of the wheel (pyproject.toml)
OPTION = re.compile(r"(?<![\w-])(--[a-z]|-[a-zA-Z]\b(?!-))")


def _said(tree: ast.AST):
    """Every string literal that is not a docstring or an attribute's description, f-string parts included."""
    described = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in described:
            yield node.lineno, node.value


def test_the_scan_sees_strings_and_skips_descriptions() -> None:
    source = '"""--doc"""\nx = 1\n"""--described"""\nraise E(f"{x}: pass --fit" "a--b" "non-x")\ny = "`--fit`"\nz = "s1 fit r -o f"\n'
    assert sorted(line for line, text in _said(ast.parse(source)) if OPTION.search(text)) == [4, 5, 6]


def test_no_message_of_the_wheel_names_an_option() -> None:
    root = Path(s1ops.__file__).parent
    excluded = set(tomllib.loads((root.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["hatch"]["build"]["targets"]["wheel"]["exclude"])
    assert excluded == {f"/src/s1ops/{name}" for name in APPLICATION}
    files = [p for p in root.rglob("*.py") if p.relative_to(root).parts[0] not in APPLICATION] + [*(root.parent / "s1").rglob("*.py")]
    assert len(files) > 30
    found = [f"{p.relative_to(root.parent)}:{line}: {text}" for p in files for line, text in _said(ast.parse(p.read_text(encoding="utf-8"))) if OPTION.search(text)]
    assert found == []
