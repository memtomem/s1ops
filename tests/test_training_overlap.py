"""`check_training_overlap` and the other training names of the SDK (#328): the leakage check of
`--training-manifest`, for code that calls `fit_group`, `tune_policy` or `check_policies` itself."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

import s1ops as s1
from s1ops.cli import main as cli_main
from s1ops.improve import trainset

ROOT = Path(__file__).resolve().parents[1]
QID, OTHER_QID = "q-aaaaaaaaaaaaaaaa", "q-bbbbbbbbbbbbbbbb"
CANDIDATE, BASELINE = "tickets-r1", "current-1"
NEW_NAMES = ("ManifestBuild", "TrainingItem", "check_training_overlap", "load_manifest_hashed")


def _row(item: str, model: str = CANDIDATE, *, i: int = 0, dataset: str | None = "d", qid: str = QID, split: str = "eval", requested: str | None = None) -> dict:
    return {
        "schema": "s1-record/1", "item_id": item, "dataset": dataset, "question_id": qid, "primitive": "noul",
        "model_requested": requested or model, "model_served": model, "p": 0.2 + 0.6 * (i % 2 == 0), "label": i % 2 == 0, "split": split,
    }


def _rows(prefix: str, n: int = 6, model: str = CANDIDATE, **kw) -> list[dict]:
    return [_row(f"{prefix}{i}", model, i=i, **kw) for i in range(n)]


def _groups(rows: list[dict]) -> list[s1.Group]:
    return s1.select([s1.parse_record(r, line=n) for n, r in enumerate(rows, start=1)]).groups


def _manifest(rows: list[dict], checkpoint: str = CANDIDATE, parent: s1.TrainingManifest | None = None) -> s1.TrainingManifest:
    return s1.build_manifest(rows, split="train", checkpoint=checkpoint, source_sha256="0" * 64, parent=parent).manifest


def _trained(prefix: str = "t", **kw) -> list[dict]:
    return _rows(prefix, model=BASELINE, split="train", **kw)


def _write(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


# ---- what it refuses ----


@pytest.mark.parametrize("case", ["trained", "inherited", "another question"])
def test_it_refuses_as_the_command_does_with_the_same_words(tmp_path: Path, capsys, case: str) -> None:
    manifest = _manifest(_trained("new"), parent=_manifest(_trained("t"), "r0")) if case == "inherited" else _manifest(_trained("t"))
    rows = _rows("h") + _rows("t", 2, qid=OTHER_QID if case == "another question" else QID)
    records = _write(tmp_path / "c.jsonl", rows)
    s1.save_manifest(manifest, tmp_path / "m.json")
    assert cli_main(["audit", records, "--training-manifest", str(tmp_path / "m.json")]) == 2
    said = capsys.readouterr().err
    with pytest.raises(s1.TrainedItemError) as e:
        s1.check_training_overlap(s1.select(s1.read_records(records)).groups, [manifest], source=records)
    assert said == f"s1: {e.value}\n"
    assert "line 7: 2 item(s)" in said


def test_another_models_answers_on_the_same_items_pass() -> None:
    assert s1.check_training_overlap(_groups(_rows("h") + _rows("t", model=BASELINE)), [_manifest(_trained())]) is None


def test_an_item_is_its_dataset_and_id() -> None:
    named, unnamed = _manifest(_trained(dataset="d")), _manifest(_trained(dataset=None))
    for dataset, manifest, refused in (("d", named, True), ("e", named, False), (None, named, False), (None, unnamed, True), ("d", unnamed, False)):
        groups = _groups(_rows("t", dataset=dataset))
        if refused:
            with pytest.raises(s1.TrainedItemError):
                s1.check_training_overlap(groups, [manifest])
        else:
            s1.check_training_overlap(groups, [manifest])


def test_the_first_trained_item_in_item_order_is_named_with_its_line() -> None:
    rows = [_row("t4", i=0), _row("h1", i=1), _row("t1", i=1), _row("t3", i=0)]
    with pytest.raises(s1.TrainedItemError, match=re.escape("the records: line 3: 3 item(s)") + ".*" + re.escape("first ('d', 't1')")):
        s1.check_training_overlap(_groups(rows), [_manifest(_trained())])


def test_a_group_without_lines_is_refused_without_one() -> None:
    (group,) = _groups(_rows("t"))
    with pytest.raises(s1.TrainedItemError, match=r"^the records: 6 item\(s\)"):
        s1.check_training_overlap([replace(group, lines=())], [_manifest(_trained())])


@pytest.mark.parametrize("prefix", ["a", "b"])
@pytest.mark.parametrize("reverse", [False, True])
def test_two_manifests_of_one_checkpoint_add_up(prefix: str, reverse: bool) -> None:
    manifests = [_manifest(_trained("a")), _manifest(_trained("b"))]
    with pytest.raises(s1.TrainedItemError):
        s1.check_training_overlap(_groups(_rows(prefix)), manifests[::-1] if reverse else manifests)


def test_generators_are_read_once() -> None:
    with pytest.raises(s1.TrainedItemError):
        s1.check_training_overlap((g for g in _groups(_rows("t"))), (m for m in [_manifest(_trained())]))
    s1.check_training_overlap((g for g in _groups(_rows("h"))), (m for m in [_manifest(_trained())]))


# ---- where it would check nothing ----


def test_what_would_check_nothing_is_refused() -> None:
    manifest, groups = _manifest(_trained()), _groups(_rows("h"))
    empty = replace(groups[0], P=groups[0].P[:0], y=groups[0].y[:0], items=(), splits=(), lines=())
    with pytest.raises(s1.ManifestError, match="no training manifest given"):
        s1.check_training_overlap(groups, [])
    with pytest.raises(s1.ManifestError, match=re.escape("the training manifest: lists no item")):
        s1.check_training_overlap(groups, [manifest, replace(manifest, items=())])
    unmatched = re.escape("the training manifest: checkpoint 'tickets-r1' answered no record in the records; its answered models are ")
    for given, models in (([], "[]"), ([empty], "[]"), (_groups(_rows("t", model=BASELINE)), "['current-1']")):
        with pytest.raises(s1.ManifestError, match=unmatched + re.escape(models)):
            s1.check_training_overlap(given, [manifest])


def test_a_manifest_of_inherited_items_alone_is_checked() -> None:
    manifest = replace(_manifest(_trained()), items=(), inherited_items=(("d", "t0"),))
    with pytest.raises(s1.TrainedItemError):
        s1.check_training_overlap(_groups(_rows("t")), [manifest])


def test_a_manifest_read_from_a_file_is_named_by_it(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    s1.save_manifest(_manifest(_trained()), path)
    with pytest.raises(s1.ManifestError, match="^" + re.escape(f"{path}: checkpoint")):
        s1.check_training_overlap(_groups(_rows("t", model=BASELINE)), [s1.load_manifest(path)])


def test_the_commands_loader_is_as_it_was(tmp_path: Path) -> None:
    """No path is no manifest, and a file is bound before the next one is opened."""
    assert trainset.load_trained([], [CANDIDATE], "r.jsonl") == {}
    s1.save_manifest(_manifest(_trained()), tmp_path / "m.json")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(s1.ManifestError, match=r"m\.json: checkpoint 'tickets-r1' answered no record in r\.jsonl"):
        trainset.load_trained([tmp_path / "m.json", tmp_path / "bad.json"], [BASELINE], "r.jsonl")


# ---- the names ----


def test_the_new_names_are_exported_everywhere() -> None:
    tree = ast.parse((ROOT / "src/s1ops/__init__.py").read_text(encoding="utf-8"))
    (block,) = [n for n in tree.body if isinstance(n, ast.If) and getattr(n.test, "id", None) == "TYPE_CHECKING"]
    typed = {a.name: i.module for i in block.body if isinstance(i, ast.ImportFrom) for a in i.names}
    for name in NEW_NAMES:
        assert name in s1.__all__, name
        assert typed.get(name) == "s1ops.improve.trainset", name
        assert getattr(s1, name) is getattr(trainset, name), name


def test_the_types_are_what_the_functions_return(tmp_path: Path) -> None:
    built = s1.build_manifest(_trained(), split="train", checkpoint=CANDIDATE, source_sha256="0" * 64)
    assert type(built) is s1.ManifestBuild and {type(i) for i in built.manifest.items} == {s1.TrainingItem}
    path = tmp_path / "m.json"
    s1.save_manifest(built.manifest, path)
    assert s1.load_manifest_hashed(path) == (s1.load_manifest(path), hashlib.sha256(path.read_bytes()).hexdigest())


# ---- the guide ----


def _guide() -> list[str]:
    section = (ROOT / "docs/TRAINING.md").read_text(encoding="utf-8").split("### From Python\n", 1)[1].split("\n### ", 1)[0]
    return re.findall(r"```python\n(.*?)```", section, re.S)


def _run(code: str) -> dict:
    scope: dict = {}
    exec(compile(code, "training guide", "exec"), scope)
    return scope


@pytest.fixture
def guide_files(tmp_path: Path, monkeypatch) -> Path:
    """The files the guide starts from, and those a trainer and two probes leave after its first block."""
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "current.jsonl", _trained("t", n=40) + _rows("e", 40, BASELINE))
    _write(tmp_path / "train.jsonl", [{"dataset": "d", "item_id": f"t{i}", "state": "text"} for i in range(40)])
    (tmp_path / "out").mkdir()
    (tmp_path / "out/adapter_model.safetensors").write_bytes(b"weights")
    # One in ten is labeled against its answer, so the fit and the band have something to find.
    for name, prefix in (("candidate_cal", "c"), ("candidate_eval", "e")):
        # The model in place answers the same items, in the same files.
        rows = [r for model in (CANDIDATE, BASELINE) for r in _rows(prefix, 40, model, split=name.removeprefix("candidate_"))]
        for r in rows[::10]:
            r["label"] = not r["label"]
        _write(tmp_path / f"{name}.jsonl", rows)
    return tmp_path


def test_the_guide_runs_as_written(guide_files: Path, monkeypatch) -> None:
    before, after, check = _guide()
    tuned, tune = {}, s1.tune_policy
    monkeypatch.setattr(s1, "tune_policy", lambda group, **kw: tuned.update({group.model_served: set(group.items)}) or tune(group, **kw))
    _run(before)
    _run(after)
    policies, fits = ({x.model_served: x for x in read} for read in (s1.load_policies("policy.json"), s1.load_fits("fits.json")))
    run = s1.load_trainrun("trainrun.json")
    assert {m: p.trainrun_id for m, p in policies.items()} == {CANDIDATE: run.trainrun_id, BASELINE: None}
    assert all(p.calibrated and p.fit_sha256 == fits[m].fit_sha256 for m, p in policies.items())
    # Fitted on the calibration items, tuned on the evaluation items.
    cal_sha256 = hashlib.sha256(Path("candidate_cal.jsonl").read_bytes()).hexdigest()
    for fit in fits.values():
        assert {tuple(i) for i in fit.items} == {("d", f"c{i}") for i in range(40)} and fit.source_sha256 == cal_sha256
    assert tuned == dict.fromkeys((CANDIDATE, BASELINE), {("d", f"e{i}") for i in range(40)})
    assert run.doc["manifest"]["sha256"] == hashlib.sha256(Path("training_manifest.json").read_bytes()).hexdigest()
    # What the guide leaves is what the commands write from the same files.
    assert cli_main(["policy", "tune", "candidate_eval_calibrated.jsonl", "--use-calib", "--training-run", "trainrun.json", "-o", "cli.json"]) == 0
    for same in s1.load_policies("cli.json"):
        policy = policies[same.model_served]
        assert (same.policy_sha256, same.source_sha256, same.trainrun_id) == (policy.policy_sha256, policy.source_sha256, policy.trainrun_id)

    _write(guide_files / "new_records.jsonl", _rows("n"))
    _run(check)


@pytest.mark.parametrize("name", ["candidate_cal", "candidate_eval"])
def test_the_guide_stops_on_a_trained_item_before_it_fits(guide_files: Path, monkeypatch, name: str) -> None:
    before, after, _ = _guide()
    _run(before)
    path = guide_files / f"{name}.jsonl"
    path.write_text(path.read_text() + json.dumps(_row("t0")) + "\n")
    fitted = []
    monkeypatch.setattr(s1, "fit_group", lambda *a, **kw: fitted.append(a))
    with pytest.raises(s1.TrainedItemError, match=rf"^{name}\.jsonl: line 81: 1 item"):
        _run(after)
    assert fitted == [] and not Path("fits.json").exists()


def test_a_refused_calibration_leaves_the_earlier_file(guide_files: Path) -> None:
    before, after, _ = _guide()
    _run(before)
    _run(after)
    written = Path("candidate_eval_calibrated.jsonl").read_bytes()
    with open("candidate_eval.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(_row("c0")) + "\n")  # a calibration item, which no training manifest lists
    with pytest.raises(s1.FitApplyError):
        _run(after)
    assert written and Path("candidate_eval_calibrated.jsonl").read_bytes() == written


def test_the_guides_selection_before_check_policies(guide_files: Path) -> None:
    before, after, check = _guide()
    _run(before)
    _run(after)
    # Served by the candidate, requested under another name: `check_policies` scores it, `select` drops it.
    rows = _rows("n") + [_row("t0", requested="alias")]
    _write(guide_files / "new_records.jsonl", rows)
    s1.check_training_overlap(_groups(rows), [s1.load_manifest("training_manifest.json")])
    with pytest.raises(s1.TrainedItemError, match=r"^new_records\.jsonl: line 7: 1 item"):
        _run(check)
    # A trained item only in a group no policy covers is not scored, so it is not refused.
    _write(guide_files / "new_records.jsonl", _rows("n") + [_row("t0", qid=OTHER_QID)])
    _run(check)


def test_a_record_read_without_its_answer_is_scored_but_in_no_group(guide_files: Path) -> None:
    """Why the guide says how to read the records: `check_policies` parses `raw` again."""
    before, after, _ = _guide()
    _run(before)
    _run(after)
    policies = [replace(p, calibrated=False, fit_sha256=None) for p in s1.load_policies("policy.json") if p.model_served == CANDIDATE]
    manifest = s1.load_manifest("training_manifest.json")
    clean, trained = _rows("n"), _row("t0")
    unread = s1.parse_record(trained, line=7, require_answer=False)
    records = [*(s1.parse_record(r, line=n) for n, r in enumerate(clean, start=1)), unread]
    s1.check_training_overlap(s1.select(records, allow_model_mismatch=True).groups, [manifest])
    key = (QID, CANDIDATE, "noul")
    assert s1.check_policies(records, policies, {key: ()})["policies"][0]["n"] == 7
    with pytest.raises(s1.TrainedItemError):
        s1.check_training_overlap(_groups([*clean, trained]), [manifest])
