"""`s1 promote`: README's promotion check for a fine-tuned candidate as one command (#89)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from s1ops.cli import main as cli_main
from s1ops.contracts.schemas import load_policies
from s1ops.improve.trainset import TrainedItemError

CURRENT, CANDIDATE = "current-1", "tickets-r1"
WALL_CLOCK = ("created_at", "fitted_at")


def _write(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def _rows(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def _without_wall_clock(value):
    if isinstance(value, dict):
        return {k: _without_wall_clock(v) for k, v in value.items() if k not in WALL_CLOCK}
    if isinstance(value, list):
        return [_without_wall_clock(v) for v in value]
    return value


def _source_checked(policies: dict, calibrated: Path) -> dict:
    """`policies` without `source_sha256`, once each is checked to hash `calibrated`: that file holds the fit's
    wall-clock `fitted_at`, so two runs a second apart hash it differently."""
    digest = hashlib.sha256(calibrated.read_bytes()).hexdigest()
    assert {p["source_sha256"] for p in policies["policies"]} == {digest}
    return {**policies, "policies": [{k: v for k, v in p.items() if k != "source_sha256"} for p in policies["policies"]]}


@pytest.fixture
def ws(tmp_path: Path, capsys) -> dict:
    """The files README's sequence has before step 4, probed on the offline mock."""
    questions = tmp_path / "q.json"
    questions.write_text(json.dumps({"urgent": {"type": "noul", "instructions": "Is this urgent?"}}), encoding="utf-8")
    states = [
        {"dataset": "d", "item_id": f"i{i}", "state": f"body {i}", "split": split, "label": i % 3 != 0}
        for split, span in (("train", range(0, 60)), ("cal", range(60, 120)), ("eval", range(120, 180)))
        for i in span
    ]
    files = {split: _write(tmp_path / f"states_{split}.jsonl", [s for s in states if s["split"] == split]) for split in ("train", "cal", "eval")}
    ledger = str(tmp_path / "ledger.jsonl")

    def probe(model: str, split: str, out: str) -> str:
        path = str(tmp_path / out)
        argv = ["probe", str(questions), "--no-expand-probes", "--model", model, "--states", files[split], "-o", path, "--ledger", ledger]
        assert cli_main(argv) == 0
        return path

    out = {
        "train": probe(CURRENT, "train", "current_train.jsonl"),
        "current": probe(CURRENT, "eval", "current_eval.jsonl"),
        "cal": probe(CANDIDATE, "cal", "candidate_cal.jsonl"),
        "eval": probe(CANDIDATE, "eval", "candidate_eval.jsonl"),
        "manifest": str(tmp_path / "training_manifest.json"),
        "dir": tmp_path,
    }
    assert cli_main(["trainset", "export", out["train"], "--split", "train", "--checkpoint", CANDIDATE, "-o", out["manifest"]]) == 0
    capsys.readouterr()
    return out


def _promote(ws: dict, out: Path, *extra: str, **replace: str) -> int:
    files = {**ws, **replace}
    argv = ["promote", "--current", files["current"], "--cal", files["cal"], "--eval", files["eval"], "--training-manifest", files["manifest"], "-o", str(out)]
    return cli_main([*argv, *extra])


def _json_out(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


def test_promote_is_the_documented_commands(ws: dict, tmp_path: Path, capsys) -> None:
    out = tmp_path / "promotion"
    assert _promote(ws, out) == 0
    report = _json_out(capsys)
    assert json.loads((out / "promotion.json").read_text()) == report
    assert sorted(p.name for p in out.iterdir()) == ["candidate_eval_calibrated.jsonl", "fits.json", "policy.json", "promotion.json"]
    assert (report["schema"], report["checkpoint"], report["current_models"]) == ("s1-promotion/1", CANDIDATE, [CURRENT])
    assert report["output"] == {
        "fits": str(out / "fits.json"),
        "calibrated": str(out / "candidate_eval_calibrated.jsonl"),
        "policy": str(out / "policy.json"),
        "report": str(out / "promotion.json"),
    }
    assert "trainrun_id" not in report

    # README step 4, by hand, into another directory.
    hand = tmp_path / "hand"
    hand.mkdir()
    flag = ["--training-manifest", ws["manifest"]]
    assert cli_main(["compare", ws["current"], ws["eval"], *flag]) == 0
    compared = _json_out(capsys)
    assert cli_main(["fit", ws["cal"], *flag, "-o", str(hand / "fits.json")]) == 0
    fitted = _json_out(capsys)
    assert cli_main(["apply", ws["eval"], "--fit", str(hand / "fits.json"), "-o", str(hand / "candidate_eval_calibrated.jsonl")]) == 0
    assert capsys.readouterr().out == ""
    assert cli_main(["policy", "tune", str(hand / "candidate_eval_calibrated.jsonl"), "--use-calib", *flag, "-o", str(hand / "policy.json")]) == 0
    tuned = _json_out(capsys)
    assert cli_main(["drift", ws["current"], ws["eval"]]) == 0
    drift = _json_out(capsys)

    def placed(value):
        """A hand-made summary as the promotion's directory would have it."""
        return json.loads(json.dumps(_without_wall_clock(value)).replace(str(hand), str(out)))

    assert report["compare"] == compared
    assert report["drift"] == drift
    assert report["fit"] == placed(fitted)
    assert report["apply"] == {"calibrated": 60}
    calibrated_out, calibrated_hand = out / "candidate_eval_calibrated.jsonl", hand / "candidate_eval_calibrated.jsonl"
    assert _source_checked(_without_wall_clock(report["policy"]), calibrated_out) == _source_checked(placed(tuned), calibrated_hand)
    assert report["replaceable"] is all(q["replaceable"] for q in compared["questions"])
    assert _without_wall_clock(json.loads((out / "fits.json").read_text())) == _without_wall_clock(json.loads((hand / "fits.json").read_text()))
    policy_out = _source_checked(_without_wall_clock(json.loads((out / "policy.json").read_text())), calibrated_out)
    assert policy_out == _source_checked(_without_wall_clock(json.loads((hand / "policy.json").read_text())), calibrated_hand)
    assert _without_wall_clock(_rows(str(out / "candidate_eval_calibrated.jsonl"))) == _without_wall_clock(_rows(str(hand / "candidate_eval_calibrated.jsonl")))


@pytest.mark.parametrize("how", [["--use-cp-upper", "--cp-alpha", "0.2"], ["--certify", "0.9", "--certify-method", "count"]])
def test_the_tune_and_fit_options_are_the_commands_own(ws: dict, tmp_path: Path, capsys, how: list[str]) -> None:
    out = tmp_path / "promotion"
    options = ["--error-budget", "0.02", "--noul-routing", "threshold", *how]
    assert _promote(ws, out, "--method", "platt", *options) == 0
    report = _json_out(capsys)
    assert {g["method"] for g in report["fit"]["groups"]} == {"platt"}
    hand = tmp_path / "p.json"
    assert cli_main(["policy", "tune", str(out / "candidate_eval_calibrated.jsonl"), "--use-calib", *options, "-o", str(hand)]) == 0
    assert _without_wall_clock(json.loads(hand.read_text())) == _without_wall_clock(json.loads((out / "policy.json").read_text()))
    (policy,) = load_policies(out / "policy.json")
    assert (policy.mode, policy.error_budget, policy.calibrated) == ("error_budget", 0.02, True)
    assert policy.metrics_on_split.get("certificate", {}).get("method") == ("count" if "--certify" in how else None)


def test_a_bad_tune_option_is_refused_as_policy_tune_refuses_it(ws: dict, tmp_path: Path, capsys) -> None:
    assert _promote(ws, tmp_path / "promotion", "--error-budget", "2") == 1
    assert capsys.readouterr().err == "s1: promote: policy tune: --error-budget must be a number in [0, 1], got 2.0\n"


def test_the_training_run_reaches_the_report_and_the_policy_file(ws: dict, tmp_path: Path, capsys) -> None:
    train = _write(tmp_path / "train.jsonl", [{"dataset": r["dataset"], "item_id": r["item_id"]} for r in _rows(ws["train"])])
    (tmp_path / "head.pt").write_bytes(b"w")
    run = tmp_path / "trainrun.json"
    assert cli_main(["trainset", "record", ws["manifest"], "--data", train, "--weights", str(tmp_path / "head.pt"), "-o", str(run)]) == 0
    trainrun_id = _json_out(capsys)["trainrun_id"]
    out = tmp_path / "promotion"
    assert _promote(ws, out, "--training-run", str(run)) == 0
    report = _json_out(capsys)
    assert report["trainrun_id"] == trainrun_id
    assert [(q["primary_trainrun_id"], q["shadow_trainrun_id"]) for q in report["compare"]["questions"]] == [(None, trainrun_id)]
    assert [p.trainrun_id for p in load_policies(out / "policy.json")] == [trainrun_id]


# ---- the manifest is on every step that takes one ----


def _relabeled(path: str, out: Path, model: str) -> str:
    return _write(out, [{**r, "model_served": model, "model_requested": model} for r in _rows(path)])


def test_an_evaluation_item_the_candidate_trained_on_stops_at_compare_with_nothing_written(ws: dict, tmp_path: Path, capsys) -> None:
    # The candidate "evaluated" on its training rows, with the model in place answering them too.
    trained_eval = _relabeled(ws["train"], tmp_path / "leaky_eval.jsonl", CANDIDATE)
    out = tmp_path / "promotion"
    assert _promote(ws, out, current=ws["train"], eval=trained_eval) == 2
    err = capsys.readouterr().err
    # `compare` checks pair by pair, so it names the first one.
    assert err.startswith(f"s1: promote: compare: {trained_eval}: line 1: 1 item(s)") and f"training set of '{CANDIDATE}'" in err
    assert not out.exists()


def test_a_calibration_item_the_candidate_trained_on_stops_at_fit(ws: dict, tmp_path: Path, capsys) -> None:
    trained_cal = _relabeled(ws["train"], tmp_path / "leaky_cal.jsonl", CANDIDATE)
    out = tmp_path / "promotion"
    assert _promote(ws, out, cal=trained_cal) == 2
    assert capsys.readouterr().err.startswith(f"s1: promote: fit: {trained_cal}: line 1: 60 item(s)")
    assert list(out.iterdir()) == []


def test_calibrating_on_the_evaluation_fold_stops_at_apply(ws: dict, tmp_path: Path, capsys) -> None:
    out = tmp_path / "promotion"
    assert _promote(ws, out, cal=ws["eval"]) == 2
    item = tuple(_rows(ws["eval"])[0][key] for key in ("dataset", "item_id"))
    assert capsys.readouterr().err == (
        f"s1: promote: apply: {ws['eval']}: line 1: {item} was used to fit this question's calibration; "
        "evaluate on items that --cal does not hold for it\n"
    )
    # The step before it had finished: its file stays, as it would after the commands by hand.
    assert [p.name for p in out.iterdir()] == ["fits.json"]


def test_debug_mode_raises_the_library_error(ws: dict, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("S1_DEBUG", "1")
    with pytest.raises(TrainedItemError):
        _promote(ws, tmp_path / "promotion", cal=_relabeled(ws["train"], tmp_path / "leaky_cal.jsonl", CANDIDATE))


# ---- what a promotion is of ----


def test_no_manifest_for_the_candidate_is_refused(ws: dict, tmp_path: Path, capsys) -> None:
    other = tmp_path / "other.json"
    assert cli_main(["trainset", "export", ws["train"], "--split", "train", "--checkpoint", "tickets-r0", "-o", str(other)]) == 0
    capsys.readouterr()
    out = tmp_path / "promotion"
    assert _promote(ws, out, manifest=str(other)) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"s1: no --training-manifest is for '{CANDIDATE}'") and "['tickets-r0']" in err
    assert not out.exists()


def test_a_manifest_for_the_model_in_place_goes_to_compare_alone(ws: dict, tmp_path: Path, capsys) -> None:
    """The model in place was fine-tuned too: its manifest names no record of the candidate's files,
    which `fit` and `policy tune` would refuse, and `compare` checks its side with it."""
    old = _write(tmp_path / "old.jsonl", [{**r, "item_id": f"old-{r['item_id']}"} for r in _rows(ws["train"])])
    current_manifest = tmp_path / "current_manifest.json"
    assert cli_main(["trainset", "export", old, "--split", "train", "--checkpoint", CURRENT, "-o", str(current_manifest)]) == 0
    capsys.readouterr()
    assert _promote(ws, tmp_path / "promotion", "--training-manifest", str(current_manifest)) == 0
    # ...and it is checked: the model in place answering its own training items is refused.
    leaky = tmp_path / "leaky_manifest.json"
    assert cli_main(["trainset", "export", _relabeled(ws["current"], tmp_path / "c.jsonl", "base-0"), "--split", "eval", "--checkpoint", CURRENT, "-o", str(leaky)]) == 0
    capsys.readouterr()
    assert _promote(ws, tmp_path / "promotion2", "--training-manifest", str(leaky)) == 2
    assert capsys.readouterr().err.startswith(f"s1: promote: compare: {ws['current']}: ")


def test_candidate_files_name_one_model_and_the_same_one(ws: dict, tmp_path: Path, capsys) -> None:
    mixed = _write(tmp_path / "mixed.jsonl", [*_rows(ws["cal"]), *_rows(ws["current"])])
    assert _promote(ws, tmp_path / "p", cal=mixed) == 1
    assert capsys.readouterr().err.startswith(f"s1: {mixed}: a candidate's records are answered by one model, and these name ['{CURRENT}', '{CANDIDATE}']")
    other = _relabeled(ws["eval"], tmp_path / "other_eval.jsonl", "tickets-r2")
    assert _promote(ws, tmp_path / "p", eval=other) == 1
    assert capsys.readouterr().err.startswith(f"s1: {other}: answered by ['tickets-r2'], and {ws['cal']} by '{CANDIDATE}'")
    assert _promote(ws, tmp_path / "p", current=ws["eval"]) == 1
    assert capsys.readouterr().err.startswith(f"s1: {ws['eval']}: holds answers of the candidate '{CANDIDATE}'")
    assert not (tmp_path / "p").exists()


def test_nothing_shared_with_the_model_in_place_is_refused(ws: dict, tmp_path: Path, capsys) -> None:
    out = tmp_path / "promotion"
    assert _promote(ws, out, current=ws["train"]) == 1
    assert capsys.readouterr().err == f"s1: promote: compare: no item was answered for the same question in both {ws['train']} and {ws['eval']}; nothing would be compared\n"
    assert not out.exists()


def test_a_question_the_model_in_place_never_answered_is_refused(ws: dict, tmp_path: Path, capsys) -> None:
    """A question added, or reworded, since the model in place was probed: `compare` and `drift`
    would skip it, and `replaceable` would speak for a policy nothing was compared on."""
    new_qid = "q-" + "0" * 16
    with_new = {key: _write(tmp_path / f"{key}_two.jsonl", [*_rows(ws[key]), *({**r, "question_id": new_qid} for r in _rows(ws[key]))]) for key in ("cal", "eval")}
    out = tmp_path / "promotion"
    assert _promote(ws, out, **with_new) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"s1: promote: compare: 1 question(s) were not compared, first {new_qid} ({ws['current']}: no answer to it)")
    assert not out.exists()


SECOND = "q-" + "1" * 16


def _two_questions(ws: dict, tmp_path: Path) -> dict[str, list[dict]]:
    return {key: [*_rows(ws[key]), *({**r, "question_id": SECOND} for r in _rows(ws[key]))] for key in ("current", "cal", "eval")}


def _failed(row: dict) -> dict:
    kept = {k: row[k] for k in ("schema", "dataset", "item_id", "question_id", "primitive", "model_requested")}
    return {**kept, "model_served": None, "error_code": "timeout"}


@pytest.mark.parametrize("side", ["current", "eval"])
@pytest.mark.parametrize("how", ["missing", "failed", "other items"])
def test_a_question_one_side_did_not_answer_is_refused(ws: dict, tmp_path: Path, capsys, side: str, how: str) -> None:
    rows = _two_questions(ws, tmp_path)
    second = [r for r in rows[side] if r["question_id"] == SECOND]
    changed = {"missing": [], "failed": [_failed(r) for r in second], "other items": [{**r, "item_id": f"x{r['item_id']}"} for r in second]}[how]
    rows[side] = [r for r in rows[side] if r["question_id"] != SECOND] + changed
    files = {key: _write(tmp_path / f"{key}_two.jsonl", value) for key, value in rows.items()}
    out = tmp_path / "promotion"
    assert _promote(ws, out, **files) == 1
    why = f"no item of it is answered in both {files['current']} and {files['eval']}" if how == "other items" else f"{files[side]}: no answer to it"
    assert capsys.readouterr().err == (
        f"s1: promote: compare: 1 question(s) were not compared, first {SECOND} ({why}); a promotion covers every question of both files\n"
    )
    assert not out.exists()


@pytest.mark.parametrize("sides", [("current",), ("eval",), ("current", "eval")])
def test_a_question_nobody_answered_is_refused(ws: dict, tmp_path: Path, capsys, sides: tuple[str, ...]) -> None:
    files = {key: _write(tmp_path / f"{key}_failed.jsonl", [*_rows(ws[key]), *(_failed({**r, "question_id": SECOND}) for r in _rows(ws[key]))]) for key in sides}
    assert _promote(ws, tmp_path / "promotion", **files) == 1
    paths = {**ws, **files}
    assert f"first {SECOND} ({paths['current']} and {paths['eval']}: no answer to it)" in capsys.readouterr().err


def test_a_question_without_labels_is_refused_and_one_label_that_is_false_is_a_label(ws: dict, tmp_path: Path, capsys) -> None:
    rows = _two_questions(ws, tmp_path)
    for r in rows["eval"]:
        if r["question_id"] == SECOND:
            del r["label"]
    files = {key: _write(tmp_path / f"{key}_two.jsonl", value) for key, value in rows.items()}
    out = tmp_path / "promotion"
    assert _promote(ws, out, **files) == 1
    assert capsys.readouterr().err == (
        f"s1: promote: policy tune: 1 question(s) of {files['eval']} have no labeled answer, first {SECOND}; no policy can be tuned for it\n"
    )
    assert not out.exists()
    next(r for r in rows["eval"] if r["question_id"] == SECOND)["label"] = False
    assert _promote(ws, out, **{**files, "eval": _write(tmp_path / "eval_one.jsonl", rows["eval"])}) == 0
    assert _json_out(capsys)["policy"]["n_policies"] == 2


@pytest.mark.parametrize("kept", [1, 59])
def test_an_evaluation_item_the_model_in_place_was_not_asked_is_refused(ws: dict, tmp_path: Path, capsys, kept: int) -> None:
    """Another sample that shares an item, or a file cut short: the shared items spoke for all of them (#457)."""
    rows = _rows(ws["current"])
    current = _write(tmp_path / "other.jsonl", [*rows[:kept], *({**r, "item_id": f"x{r['item_id']}"} for r in rows[kept:])])
    out = tmp_path / "promotion"
    assert _promote(ws, out, current=current) == 1
    assert capsys.readouterr().err == (
        f"s1: promote: compare: {60 - kept} of the 60 items of {ws['eval']} for question {rows[0]['question_id']} are not in {current}; "
        "the model in place must be asked every evaluation item (a call that failed counts as asked)\n"
    )
    assert not out.exists()


def test_an_item_asked_for_another_question_only_was_not_asked(ws: dict, tmp_path: Path, capsys) -> None:
    rows = _two_questions(ws, tmp_path)
    gone = next(r for r in rows["current"] if r["question_id"] == SECOND)
    rows["current"].remove(gone)
    files = {key: _write(tmp_path / f"{key}_two.jsonl", value) for key, value in rows.items()}
    assert _promote(ws, tmp_path / "promotion", **files) == 1
    assert f"1 of the 60 items of {files['eval']} for question {SECOND} are not in {files['current']}" in capsys.readouterr().err


def test_failed_calls_are_reported_and_do_not_stop_a_promotion(ws: dict, tmp_path: Path, capsys) -> None:
    current, evaluation = _rows(ws["current"]), _rows(ws["eval"])
    assert [r["item_id"] for r in current] == [r["item_id"] for r in evaluation]
    # Items 0-9 fail in place, 5-19 for the candidate; item 20 failed once and was asked again; two are of another fold.
    current = [*map(_failed, current[:10]), _failed(current[20]), *current[10:], *({**r, "item_id": f"x{r['item_id']}"} for r in current[30:32])]
    evaluation = [*evaluation[:5], *map(_failed, evaluation[5:20]), *evaluation[20:]]
    files = {"current": _write(tmp_path / "c.jsonl", current), "eval": _write(tmp_path / "e.jsonl", evaluation)}
    out = tmp_path / "promotion"
    assert _promote(ws, out, **files) == 0
    report = _json_out(capsys)
    (q,) = report["compare"]["questions"]
    assert report["coverage"] == [
        {"question_id": q["question_id"], "items": 60, "compared": 40, "candidate_unanswered": 15, "current_unanswered": 10}
    ]
    assert q["n"] == 40 and report["replaceable"] is q["replaceable"]
    assert json.loads((out / "promotion.json").read_text()) == report


@pytest.mark.parametrize("side", ["cal", "eval"])
def test_a_file_whose_every_call_failed_is_refused(ws: dict, tmp_path: Path, capsys, side: str) -> None:
    failed = _write(tmp_path / "failed.jsonl", [_failed(r) for r in _rows(ws[side])])
    assert _promote(ws, tmp_path / "promotion", **{side: failed}) == 1
    assert capsys.readouterr().err == f"s1: {failed}: no record holds an answer of the candidate\n"


def test_a_method_the_question_cannot_use_is_refused_after_the_trained_items(ws: dict, tmp_path: Path, capsys) -> None:
    def choice(r: dict) -> dict:
        kept = {k: r[k] for k in ("schema", "dataset", "item_id", "model_requested", "model_served")}
        label = "a" if r["label"] else "b"
        return {**kept, "question_id": SECOND, "primitive": "choice", "probabilities": {"a": 0.7, "b": 0.3}, "choice": "a", "confidence": 0.7, "label": label}

    files = {key: _write(tmp_path / f"{key}_choice.jsonl", [choice(r) for r in _rows(ws[key])]) for key in ("current", "cal", "eval")}
    out = tmp_path / "promotion"
    assert _promote(ws, out, "--method", "platt", **files) == 1
    assert capsys.readouterr().err == f"s1: promote: fit: platt is not defined for choice (question {SECOND}); use one of ['temperature']\n"
    assert list(out.iterdir()) == []
    # A trained item is still what is said first, with its exit code, in either fold of the candidate.
    train = [choice(r) for r in _rows(ws["train"])]
    leaky = _write(tmp_path / "leaky_choice.jsonl", [{**r, "model_served": CANDIDATE} for r in train])
    assert _promote(ws, out, "--method", "platt", **{**files, "cal": leaky}) == 2
    assert capsys.readouterr().err.startswith("s1: promote: fit: ")
    current = _write(tmp_path / "train_choice.jsonl", train)
    assert _promote(ws, out, "--method", "platt", **{**files, "current": current, "eval": leaky}) == 2
    assert capsys.readouterr().err.startswith("s1: promote: compare: ")
    assert _promote(ws, out, **files) == 0


# ---- inputs and outputs ----


def test_a_missing_input_is_named(ws: dict, tmp_path: Path, capsys) -> None:
    assert _promote(ws, tmp_path / "p", cal=str(tmp_path / "nope.jsonl")) == 1
    assert capsys.readouterr().err == f"s1: candidate calibration records file not found: {tmp_path / 'nope.jsonl'}\n"
    assert _promote(ws, tmp_path / "p", manifest=str(tmp_path / "nope.json")) == 1
    assert capsys.readouterr().err == f"s1: training manifest not found: {tmp_path / 'nope.json'} (run `s1 trainset export` first)\n"


def test_an_input_that_can_be_read_once_is_refused(ws: dict, tmp_path: Path, capsys) -> None:
    fifo = tmp_path / "eval.fifo"
    os.mkfifo(fifo)
    assert _promote(ws, tmp_path / "p", eval=str(fifo)) == 1
    assert capsys.readouterr().err == f"s1: {fifo}: more than one step reads each input, so it must be a regular file\n"


@pytest.mark.parametrize("name", ["fits.json", "candidate_eval_calibrated.jsonl", "policy.json", "promotion.json"])
def test_no_file_of_a_promotion_replaces_one_that_exists(ws: dict, tmp_path: Path, capsys, name: str) -> None:
    out = tmp_path / "promotion"
    out.mkdir()
    taken = out / name
    message = f"already holds {name}; a promotion is written as new files, so give it a new directory\n"
    # An input, a file of another run, and a link, dangling too, that a write would follow.
    taken.write_text(Path(ws["eval"]).read_text())
    assert _promote(ws, out, eval=str(taken)) == 1
    assert capsys.readouterr().err == f"s1: --output {out} {message}"
    assert taken.read_text() == Path(ws["eval"]).read_text()
    taken.unlink()
    taken.symlink_to(tmp_path / "elsewhere")
    assert _promote(ws, out) == 1
    assert capsys.readouterr().err == f"s1: --output {out} {message}"
    assert [p.name for p in out.iterdir()] == [name] and not (tmp_path / "elsewhere").exists()


def test_a_directory_reached_only_once_it_is_made_is_checked_too(ws: dict, tmp_path: Path, capsys) -> None:
    out = tmp_path / "promotion"
    assert _promote(ws, out) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    capsys.readouterr()
    assert _promote(ws, out / "missing" / "..") == 1
    assert "already holds fits.json" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()} == before


def test_an_output_that_is_a_file_is_refused_before_any_step(ws: dict, tmp_path: Path, capsys) -> None:
    out = tmp_path / "taken"
    out.write_text("not a directory")
    assert _promote(ws, out) == 1
    assert capsys.readouterr().err == f"s1: --output {out} is not a directory; the promotion's files are written into it\n"
    assert out.read_text() == "not a directory"


def test_a_second_run_leaves_the_first_as_it_was(ws: dict, tmp_path: Path, capsys) -> None:
    out = tmp_path / "promotion"
    assert _promote(ws, out) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    capsys.readouterr()
    # One that would have passed, and one that `apply` would have refused after `fit` had written.
    for replace in ({}, {"cal": ws["eval"]}):
        assert _promote(ws, out, **replace) == 1
        assert capsys.readouterr().err == f"s1: --output {out} already holds fits.json; a promotion is written as new files, so give it a new directory\n"
        assert {p.name: p.read_bytes() for p in out.iterdir()} == before


@pytest.mark.parametrize("n", [1, 2])
def test_a_promotion_with_tiny_drift_sides_is_strict_json_and_reads_back(ws: dict, tmp_path: Path, capsys, n: int) -> None:
    """One answer of the current model, or two tied ones: the KS numbers are finite, never NaN."""
    from s1ops.improve.promotion import load_promotion

    rows = _rows(ws["current"])
    for r in rows[:n]:
        r["p"] = 0.4
    ws["current"] = _write(tmp_path / "current_few.jsonl", [*rows[:n], *map(_failed, rows[n:])])
    out = tmp_path / "promotion"
    assert _promote(ws, out) == 0
    capsys.readouterr()

    def refuse(token: str):
        raise AssertionError(token)

    (q,) = json.loads((out / "promotion.json").read_text(), parse_constant=refuse)["drift"]["questions"]
    assert 0 < q["ks_statistic"] <= 1 and 0 < q["ks_p_value"] <= 1 and q["status"] == "CRITICAL"
    load_promotion(out / "promotion.json")
