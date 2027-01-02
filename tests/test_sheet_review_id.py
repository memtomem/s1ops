"""A review sheet goes with the key it was written with (#456).

Two sheets of one question number their items alike, so the answers of one were taken as answers to the
items of the other: wrong labels from `s1 labelaudit patch`, a wrong rate from the two `estimate`s."""

import json
import re
from pathlib import Path

import pytest

from s1ops.cli import main
from s1ops.demo import generate_workspace
from s1ops.improve.labelaudit import LabelPatchError, UnverifiedSheetError, check_review, patch_labels, read_sheet, review_id, score_sheet
from s1ops.improve.livecheck import estimate_accepted

COMMANDS = ["patch", "label estimate", "policy estimate"]
OTHER_REVIEW = "the sheet and the key are of two reviews, so its answers are for other items; pass the key written with this sheet"
BLOCK = re.compile(r"Review ID:\n\n> (r-[0-9a-f]{16})\n\n")


@pytest.fixture(scope="module")
def made(tmp_path_factory) -> dict:
    """Two sheets of one question from `s1 labelaudit sheet`, and two from `s1 policy sample`, by seed."""
    root = tmp_path_factory.mktemp("sheets")
    generate_workspace(root / "ws")
    records, states = root / "ws" / "records.jsonl", root / "ws" / "states_local.jsonl"
    question = json.loads(records.read_text().splitlines()[0])["question_id"]
    assert main(["policy", "tune", str(records), "-o", str(root / "p.json"), "--question", question, "--noul-routing", "threshold"]) == 0
    for seed in ("1", "2"):
        out = ["--states", str(states), "--question", question, "--seed", seed]
        assert main(["labelaudit", "sheet", str(records), *out, "-o", str(root / f"label{seed}.md"), "-k", str(root / f"label{seed}.json")]) == 0
        sample = ["policy", "sample", str(records), "--policy", str(root / "p.json"), "--size", "40"]
        assert main([*sample, *out, "-o", str(root / f"policy{seed}.md"), "-k", str(root / f"policy{seed}.json")]) == 0
    return {"root": root, "records": records}


def _finished(made: dict, kind: str, seed: str = "1") -> str:
    """The sheet answered so that nothing is wrong: with its label, or with what System 1 answered."""
    key = json.loads((made["root"] / f"{kind}{seed}.json").read_text())
    answer = {item["n"]: item["label" if kind == "label" else "predicted"] for item in key["items"]}
    return read_sheet((made["root"] / f"{kind}{seed}.md").read_text()).fill(answer)


def _run(made: dict, command: str, sheet: Path, seed: str, out: Path, *more: str) -> int:
    kind = "policy" if command == "policy estimate" else "label"
    key = str(made["root"] / f"{kind}{seed}.json")
    if command == "patch":
        return main(["labelaudit", "patch", str(made["records"]), "--sheet", str(sheet), "--key", key, "-o", str(out), *more])
    return main(["policy" if kind == "policy" else "labelaudit", "estimate", str(sheet), "--key", key, *more])


def _errors(command: str, printed: str) -> int:
    report = json.loads(printed)
    if command == "patch":
        return report["corrected"]
    if command == "policy estimate":
        return report["errors"]
    return sum(arm["reviewer_disagrees_with_label"] for arm in report["scored"].values())


@pytest.mark.parametrize("command", COMMANDS)
def test_a_sheet_is_taken_with_its_own_key_only(made: dict, command: str, tmp_path: Path, capsys) -> None:
    sheet, out = tmp_path / "done.md", tmp_path / "out.jsonl"
    sheet.write_text(_finished(made, "policy" if command == "policy estimate" else "label"))
    capsys.readouterr()
    assert _run(made, command, sheet, "1", out) == 0
    assert _errors(command, capsys.readouterr().out) == 0
    out.unlink(missing_ok=True)
    for more in ([], ["--allow-unverified-sheet"]):  # the option is for a sheet that says nothing
        assert _run(made, command, sheet, "2", out, *more) == 1
        assert capsys.readouterr() == ("", f"s1: {sheet}: {OTHER_REVIEW}\n")
    assert not out.exists()


@pytest.mark.parametrize("command", COMMANDS)
def test_a_sheet_without_an_id_is_taken_only_when_told(made: dict, command: str, tmp_path: Path, capsys) -> None:
    """What 0.30.0 printed: one may still be with a reviewer."""
    text, n = BLOCK.subn("", _finished(made, "policy" if command == "policy estimate" else "label"))
    assert n == 1
    sheet, out = tmp_path / "old.md", tmp_path / "out.jsonl"
    sheet.write_text(text)
    capsys.readouterr()
    assert _run(made, command, sheet, "1", out) == 1
    printed = capsys.readouterr()
    assert printed.out == "" and printed.err == (
        f"s1: {sheet}: the sheet has no review id that can be read (s1ops 0.30.0 and earlier printed none), so nothing shows that it was "
        "written with this key; if you know that it was, pass --allow-unverified-sheet\n"
    )
    assert not out.exists()
    assert _run(made, command, sheet, "1", out, "--allow-unverified-sheet") == 0
    assert _errors(command, capsys.readouterr().out) == 0


LABELS = {"indented": " Review ID:", "two spaces": "Review  ID:", "no-break space": "Review\u00a0ID:", "retyped": "**review id**", "gone": ""}
JOINED = "on the label's line"


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("label", [*LABELS, JOINED])
def test_the_id_counts_whatever_became_of_its_label(made: dict, command: str, label: str, tmp_path: Path, capsys) -> None:
    """Else an edited label would make another review's sheet one that says nothing, which the option takes."""
    text = _finished(made, "policy" if command == "policy estimate" else "label")
    text = text.replace("Review ID:\n\n> ", "Review ID: ") if label == JOINED else text.replace("Review ID:", LABELS[label])
    sheet, out = tmp_path / "done.md", tmp_path / "out.jsonl"
    sheet.write_text(text)
    assert _run(made, command, sheet, "1", out) == 0
    out.unlink(missing_ok=True)
    capsys.readouterr()
    assert _run(made, command, sheet, "2", out, "--allow-unverified-sheet") == 1
    assert capsys.readouterr().err == f"s1: {sheet}: {OTHER_REVIEW}\n"
    assert not out.exists()


def test_an_id_cut_short_is_no_id(made: dict) -> None:
    form, key = _finished(made, "label"), json.loads((made["root"] / "label1.json").read_text())
    own = BLOCK.search(form)[1]
    with pytest.raises(UnverifiedSheetError):
        score_sheet(form.replace(own, own[:-1]), key)


@pytest.mark.parametrize("command", COMMANDS)
def test_an_unanswered_sheet_of_another_review_is_named_as_one(made: dict, command: str, tmp_path: Path, capsys) -> None:
    """Said before the answers are read: "item 1: no answer" would send the user to the wrong file."""
    sheet = tmp_path / "blank.md"
    sheet.write_text((made["root"] / ("policy1.md" if command == "policy estimate" else "label1.md")).read_text())
    capsys.readouterr()
    assert _run(made, command, sheet, "2", tmp_path / "out.jsonl") == 1
    assert capsys.readouterr().err == f"s1: {sheet}: {OTHER_REVIEW}\n"


@pytest.mark.parametrize("command", COMMANDS)
def test_debug_keeps_the_library_exception(made: dict, command: str, tmp_path: Path, monkeypatch) -> None:
    sheet = tmp_path / "old.md"
    sheet.write_text(BLOCK.sub("", _finished(made, "policy" if command == "policy estimate" else "label")))
    monkeypatch.setenv("S1_DEBUG", "1")
    with pytest.raises(UnverifiedSheetError):
        _run(made, command, sheet, "1", tmp_path / "out.jsonl")


def test_the_sdk_says_which_input_is_at_fault(made: dict) -> None:
    from s1ops import read_records

    records = read_records(made["records"])
    form, old = _finished(made, "label"), BLOCK.sub("", _finished(made, "label"))
    other = json.loads((made["root"] / "label2.json").read_text())
    with pytest.raises(LabelPatchError) as refused:
        patch_labels(records, form, other)
    assert refused.value.source == "sheet"
    for call in (lambda: patch_labels(records, old, other), lambda: score_sheet(old, other)):
        with pytest.raises(UnverifiedSheetError) as unverified:
            call()
        assert "--" not in str(unverified.value)  # an SDK refusal names no option
    with pytest.raises(UnverifiedSheetError):
        estimate_accepted(BLOCK.sub("", _finished(made, "policy")), json.loads((made["root"] / "policy1.json").read_text()))


def test_a_key_that_names_no_items_scores_only_an_unverified_sheet(made: dict) -> None:
    key = json.loads((made["root"] / "label1.json").read_text())
    for field in ("dataset", "item_id"):
        bare = {**key, "items": [{k: v for k, v in item.items() if k != field} for item in key["items"]]}
        with pytest.raises(ValueError, match="the key does not say which question or items it has"):
            score_sheet(_finished(made, "label"), bare)
        assert score_sheet(BLOCK.sub("", _finished(made, "label")), bare, allow_unverified=True)["flag"]["n"] == 10


def test_the_order_of_the_keys_list_is_not_part_of_the_review(made: dict) -> None:
    key = json.loads((made["root"] / "label1.json").read_text())
    assert score_sheet(_finished(made, "label"), {**key, "items": key["items"][::-1]})["flag"]["n"] == 10


def test_the_id_is_of_the_items_and_says_nothing_of_the_key(made: dict) -> None:
    items = [("d", "a"), (None, "b")]
    given = review_id("q", items)
    assert given == review_id("q", items) and re.fullmatch(r"r-[0-9a-f]{16}", given)
    assert len({given, review_id("q", items[::-1]), review_id("q2", items), review_id("q", [("d", "a"), ("None", "b")])}) == 4
    for kind in ("label", "policy"):
        key = json.loads((made["root"] / f"{kind}1.json").read_text())
        printed = BLOCK.search((made["root"] / f"{kind}1.md").read_text())[1]
        assert printed == review_id(key["question_id"], [(i["dataset"], i["item_id"]) for i in key["items"]])
        assert printed not in json.dumps(key)


def test_a_question_whose_own_id_looks_like_one_is_not_the_sheets_id() -> None:
    """The record reader takes any question id, and a sheet of 0.30.0 prints no other."""
    question, items = "r-0123456789abcdef", [("d", "a")]
    old = f"# t\n\nQuestion ID:\n\n> {question}\n\n## 1\n\n> x\n\nAnswer: True\n"
    check_review(old, question, items, allow_unverified=True)
    with pytest.raises(UnverifiedSheetError):
        check_review(old, question, items, allow_unverified=False)
    check_review(f"> {review_id(question, items)}\n\n{old}", question, items, allow_unverified=False)


def test_text_of_an_item_or_the_question_is_not_the_sheets_id() -> None:
    items = [("d", "a")]
    own = f"Review ID:\n\n> {review_id('q', items)}\n\n"
    other = f"Review ID:\n\n> {review_id('q', [('d', 'z')])}\n\n"
    quoted = "".join(f"> {line}\n" for line in other.splitlines())
    check_review(f"# t\n\n{own}Question:\n\n{quoted}\n## 1\n\n{quoted}\nAnswer: True\n\n{other}", "q", items, allow_unverified=False)
    with pytest.raises(UnverifiedSheetError):
        check_review(f"# t\n\n## 1\n\n> x\n\nAnswer: True\n\n{own}", "q", items, allow_unverified=False)


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("moved", ["Answer: True\n\n> {state}", "Answer: {state}"])
def test_a_refused_answer_does_not_print_the_items_text(made: dict, command: str, moved: str, tmp_path: Path, capsys) -> None:
    """Below a marker moved above it, the state counts as the answer (#468)."""
    text, n = re.subn(r"(?<=^## 1\n\n).*?^Answer: \w+$", moved.format(state="SECRET item text"),
                      _finished(made, "policy" if command == "policy estimate" else "label"), count=1, flags=re.M | re.S)  # fmt: skip
    assert n == 1
    sheet, out = tmp_path / "done.md", tmp_path / "out.jsonl"
    sheet.write_text(text)
    capsys.readouterr()
    assert _run(made, command, sheet, "1", out) == 1
    assert capsys.readouterr() == ("", f"s1: {sheet}: item 1: the answer is not one of ['False', 'True']; everything after the item's answer marker is read as its answer\n")
    assert not out.exists()
