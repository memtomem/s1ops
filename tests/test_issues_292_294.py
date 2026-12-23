"""The small-alpha bound (#292), the line in a `--training-manifest` refusal (#293), and one FIFO given
as two inputs (#294)."""

import json
import os
import threading

import pytest

import s1ops as s1
from s1ops.cli import main
from s1ops.demo import generate_workspace
from s1ops.eval.compare import compare_records
from s1ops.improve.policy import clopper_pearson_upper
from s1ops.improve.trainset import TrainedItemError

needs_fifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a FIFO")


@pytest.mark.parametrize("alpha", [0.5, 0.05, 1e-6, 1e-12, 1e-16, 1e-17, 1e-100])
@pytest.mark.parametrize("n", [1, 20, 400])
def test_the_bound_for_no_error_is_the_closed_form(alpha, n):
    assert clopper_pearson_upper(0, n, alpha) == pytest.approx(1 - alpha ** (1 / n), rel=1e-9)


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    d = tmp_path_factory.mktemp("issues") / "ws"
    generate_workspace(d)
    main(["trainset", "export", str(d / "records.jsonl"), "--checkpoint", "jev-1.13.0", "--split", "eval", "-o", str(d / "m.json")])
    return d


def _line_of_first(path, err):
    """The line the refusal names, and the lines of the item it names."""
    line = int(err.split(": line ")[1].split(":")[0])
    first = err.split(", first ('")[1].split("')")[0].split("', '")
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    return line, [i for i, r in enumerate(rows, 1) if [r["dataset"], r["item_id"]] == first]


@pytest.mark.parametrize("command", [["audit"], ["fit", "-o", "OUT"], ["policy", "tune", "-o", "OUT"], ["policy", "curve"]])
def test_a_trained_item_is_refused_by_its_line(ws, tmp_path, capsys, command):
    # Reversed, so the first item in item order is not on the first line.
    records = tmp_path / "records.jsonl"
    records.write_text("".join(x + "\n" for x in reversed((ws / "records.jsonl").read_text().splitlines())))
    words = [str(tmp_path / "out.json") if w == "OUT" else w for w in command]
    at = 2 if command[0] == "policy" else 1
    capsys.readouterr()
    assert main([*words[:at], str(records), *words[at:], "--training-manifest", str(ws / "m.json")]) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"s1: {records}: line ")
    line, want = _line_of_first(records, err)
    assert [line] == want and line > 1


def test_compare_names_the_line_of_a_file_and_none_for_rows(ws, capsys):
    records = ws / "records.jsonl"
    shadow = ws / "records_kev.jsonl"
    capsys.readouterr()
    assert main(["compare", str(records), str(shadow), "--training-manifest", str(ws / "m.json")]) == 2
    line, want = _line_of_first(records, capsys.readouterr().err)
    assert [line] == want
    rows = [r.raw for r in s1.read_records(records)]
    with pytest.raises(TrainedItemError, match=r"^primary records: 1 item\(s\)"):
        compare_records(rows, shadow, training_manifests=[ws / "m.json"])


def _finishes(args):
    result = []
    worker = threading.Thread(target=lambda: result.append(main(args)), daemon=True)
    worker.start()
    worker.join(timeout=20)
    assert not worker.is_alive(), "the command opened the FIFO, which no one writes to"
    return result[0]


@needs_fifo
@pytest.mark.parametrize("command", [["drift", "F", "F"], ["compare", "F", "F"], ["compare", "F", "LINK"], ["audit", "F", "--fit", "F"],
                                     ["labelaudit", "estimate", "F", "--key", "F"],
                                     ["policy", "estimate", "F", "--key", "F"],
                                     ["labelaudit", "patch", "RECORDS", "--sheet", "F", "--key", "LINK", "-o", "OUT"],
                                     ["audit", "RECORDS", "--training-manifest", "F", "--training-manifest", "F"]])
def test_one_fifo_as_two_inputs_is_refused(ws, tmp_path, capsys, command):
    fifo, link = tmp_path / "f", tmp_path / "link"
    os.mkfifo(fifo)
    link.symlink_to(fifo)
    names = {"F": str(fifo), "LINK": str(link), "RECORDS": str(ws / "records.jsonl"), "OUT": str(tmp_path / "out")}
    assert _finishes([names.get(w, w) for w in command]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "a pipe can be read only once" in err


@needs_fifo
def test_two_fifos_and_one_file_twice_still_work(ws, tmp_path, capsys):
    data = (ws / "records.jsonl").read_bytes()
    fifos = [tmp_path / "a", tmp_path / "b"]
    for f in fifos:
        os.mkfifo(f)
        threading.Thread(target=f.write_bytes, args=(data,), daemon=True).start()
    capsys.readouterr()
    assert _finishes(["compare", *map(str, fifos)]) == 0
    piped = json.loads(capsys.readouterr().out)
    assert main(["compare", str(ws / "records.jsonl"), str(ws / "records.jsonl")]) == 0
    assert piped == json.loads(capsys.readouterr().out)
