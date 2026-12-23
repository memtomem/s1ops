"""What a first use of the pip-installed SDK runs into: another platform, NumPy outputs, a missing key."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import s1ops as s1
from s1ops.bridges.langfuse import build_langfuse_events
from s1ops.bridges.openinference import build_openinference_spans
from s1ops.cli import main as cli_main
from s1ops.eval.compare import compare

ROOT = Path(__file__).resolve().parents[1]
QID = "q-0000000000000001"
NO_FCNTL = """
import builtins, os, sys
real = builtins.__import__
def without(name, *args, **kwargs):
    if name == "fcntl":
        raise ModuleNotFoundError("No module named 'fcntl'")
    return real(name, *args, **kwargs)
builtins.__import__ = without
"""


def _python(code: str, *args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-P", "-c", code, *args], env=env, capture_output=True, text=True, timeout=timeout)


def _noul(**over) -> dict:
    base = dict(item_id="t1", question_id=QID, primitive="noul", model_requested="m", model_served="m", answer={"p": 0.8})
    return s1.build_record(**{**base, **over})


# ---- a platform without fcntl (Windows) ----


def test_every_export_imports_without_fcntl() -> None:
    done = _python(NO_FCNTL + "import s1, s1ops\nfor name in s1ops.__all__: getattr(s1, name)\nprint('ok')")
    assert done.stdout == "ok\n", done.stderr


@pytest.mark.parametrize(
    "call",
    ["s1ops.DecisionStore(target)", "s1ops.Ledger(target + '/l.jsonl', cap_usd=1.0)",
     "s1ops.sync_records(target + '/r.jsonl', [])", "s1ops.DecisionStore.restore('x', target)"],
)
def test_what_needs_posix_says_so_before_it_writes(tmp_path: Path, call: str) -> None:
    code = NO_FCNTL + f"""
import s1ops
target = sys.argv[1]
s1ops.DecisionStore, s1ops.Ledger, s1ops.sync_records
os.name = "nt"
try:
    {call}
except OSError as e:
    print(e)
"""
    done = _python(code, str(tmp_path / "new"))
    assert "requires a local POSIX filesystem" in done.stdout, done.stderr
    assert not (tmp_path / "new").exists()


# ---- NumPy scalars, which is what a model's output is made of ----


def test_numpy_scalars_become_plain_values() -> None:
    row = _noul(answer={"p": np.float32(0.5)}, label=np.bool_(True), latency_ms=np.int64(12))
    assert (row["p"], row["label"], row["latency_ms"]) == (0.5, True, 12)
    assert [type(row[k]) for k in ("p", "label", "latency_ms")] == [float, bool, int]
    score = _noul(primitive="score", label=np.int64(1), answer={
        "score": np.int64(1), "confidence": np.float32(0.75), "probabilities": {"0": np.float32(0.25), "1": np.float32(0.75)}})
    assert score["probabilities"] == {"0": 0.25, "1": 0.75} and type(score["probabilities"]["1"]) is float
    assert (score["score"], score["label"]) == (1, 1) and type(score["label"]) is int
    json.dumps([row, score])


def test_a_numpy_longdouble_is_a_float() -> None:
    row = _noul(answer={"p": np.longdouble(0.5)})
    assert row["p"] == 0.5 and type(row["p"]) is float


@pytest.mark.parametrize("over", [{"latency_ms": np.int64(5)}, {"latency_ms": np.float32(7)},
                                  {"model_served": None, "error_code": "timeout", "label": np.bool_(True)}])
def test_sync_refuses_numpy_put_into_a_finished_row(tmp_path: Path, over: dict) -> None:
    row = {**_noul(), **over}
    if row["model_served"] is None:
        del row["p"]
    with pytest.raises(ValueError, match="batch row 1"):
        s1.sync_records(tmp_path / "new" / "r.jsonl", [row])
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("bad", [np.array(0.5), np.array([0.5]), np.float32("nan"), np.float64("inf"), np.bool_(True), np.str_("0.5"), np.datetime64("2026-01-01"), np.datetime64(1, "ns"), np.timedelta64(1, "ns"), np.complex64(0.5)])
def test_numpy_values_that_are_no_probability_are_refused(bad) -> None:
    with pytest.raises(s1.RecordBuildError):
        _noul(answer={"p": bad})


@pytest.mark.parametrize("bad", [np.datetime64(1, "ns"), np.timedelta64(1, "ns")])
def test_a_numpy_time_is_no_label_or_latency(bad) -> None:
    for over in ({"label": bad}, {"latency_ms": bad}):
        with pytest.raises(s1.RecordBuildError):
            _noul(primitive="score", answer={"score": 1, "confidence": 1.0, "probabilities": {"0": 0.0, "1": 1.0}}, **over)


def test_an_object_with_an_item_method_is_not_converted() -> None:
    class Sneaky:
        def item(self):
            raise AssertionError("called")

    with pytest.raises(s1.RecordBuildError):
        _noul(answer={"p": Sneaky()})
    _noul(answer={"p": 0.5, "extra": Sneaky()})  # a key that is not an answer key is never touched


# ---- the first mistakes ----


def test_question_id_of_plain_text_names_the_question_type() -> None:
    with pytest.raises(ValueError, match=r"NoulQuestion\(instructions="):
        s1.question_id("Does the customer ask for a refund?")


@pytest.mark.parametrize("key", ["item_id", "question_id"])
def test_compare_names_a_key_a_row_lacks(key: str) -> None:
    row = {k: v for k, v in _noul().items() if k != key}
    failed = _noul(item_id="t0", model_served=None, answer=None, error_code="timeout")
    with pytest.raises(s1.CompareInputError, match=f"primary record 2 has no {key}"):
        s1.compare_records([failed, row], [_noul()])


def test_sync_names_the_batch_row_it_refuses(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="build_record.*batch row 2"):
        s1.sync_records(tmp_path / "r.jsonl", [_noul(), {**_noul(item_id="t2"), "note": "x"}])
    with pytest.raises(ValueError, match="line 2: latency_ms"):
        s1.sync_records(tmp_path / "r.jsonl", [_noul(), {**_noul(item_id="t2"), "latency_ms": -1}])


# ---- score levels written with leading zeros (#302) ----


def _score(item: str, probs: dict, label: int = 1, **over) -> dict:
    top = max(probs, key=probs.get)
    return {"schema": "s1-record/1", "dataset": "d", "item_id": item, "question_id": QID, "primitive": "score", "model_requested": "m",
            "model_served": "m", "score": int(top), "confidence": probs[top], "probabilities": probs, "label": label, **over}


def test_padded_levels_go_through_apply_and_tune(tmp_path: Path) -> None:
    def write(name: str, fold: str) -> str:
        rows = [_score(f"{fold}{i}", {"00": round(1 - p, 2), "01": p}, label=int(i % 4 != 0)) for i in range(60) for p in [0.55 + (i % 9) * 0.05]]
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        return str(tmp_path / name)

    fits, applied, policy = (str(tmp_path / n) for n in ("fits.json", "applied.jsonl", "policy.json"))
    assert cli_main(["fit", write("cal.jsonl", "c"), "-o", fits]) == 0
    assert cli_main(["apply", write("eval.jsonl", "e"), "--fit", fits, "-o", applied]) == 0
    row = json.loads(Path(applied).read_text().splitlines()[0])
    assert set(row["calib"]["probabilities"]) == {"00", "01"}
    assert cli_main(["policy", "tune", applied, "--use-calib", "--error-budget", "0.4", "-o", policy]) == 0
    decision = s1.DecisionGate.from_files(policy, fits).evaluate_score(question_id=QID, model_served="m", probs_raw=row["probabilities"])
    assert decision.p_calibrated is not None


def test_padded_and_plain_levels_are_one_distribution_to_compare() -> None:
    same = compare(_score("i", {"00": 0.4, "01": 0.6}), _score("i", {"0": 0.4, "1": 0.6}))
    assert (same.distance, same.flipped) == (0.0, False)
    # A tie takes the lowest level, as the reader and the gate do, not the first key in text order.
    assert compare(_score("i", {"2": 0.5, "10": 0.5}), _score("i", {"2": 0.5, "10": 0.5})).primary_pred == 2
    (q,) = s1.compare_records([_score("i", {"2": 0.5, "10": 0.5}, label=2)], [_score("i", {"2": 0.6, "10": 0.4}, label=2)])["questions"]
    assert q["flip_rate"] == 0.0 and q["flipped_items"] == []


@pytest.mark.parametrize("keys", [("0", "1"), ("00", "01")])
def test_padded_levels_keep_their_brier_score(keys) -> None:
    record = s1.parse_record(_score("i", dict(zip(keys, (0.4, 0.6)))))
    (span,) = build_openinference_spans([record])
    assert [s["value"] for s in build_langfuse_events([record])["scores"] if s["name"].endswith(".brier")] == [0.32]
    assert 0.32 in span["attributes"].values()


# ---- a FIFO is no ledger (#303) ----


@pytest.mark.parametrize("name", ["l.jsonl", "l.jsonl.lock"])
def test_a_fifo_ledger_or_lock_is_refused_without_waiting(tmp_path: Path, name: str) -> None:
    os.mkfifo(tmp_path / name)
    done = _python("import sys, s1ops\ntry:\n    s1ops.Ledger(sys.argv[1], cap_usd=1.0)\nexcept ValueError as e:\n    print(e)", str(tmp_path / "l.jsonl"), timeout=20)
    assert "must be a regular file" in done.stdout, done.stderr


@pytest.mark.parametrize("name", ["f", "f.lock"])
def test_probe_refuses_a_fifo_ledger_before_it_reads_the_states(tmp_path: Path, name: str) -> None:
    fifo = tmp_path / name
    os.mkfifo(fifo)
    questions = tmp_path / "q.json"
    questions.write_text('{"refund": {"type": "noul", "instructions": "Does the customer ask for a refund?"}}')
    done = _python("import sys\nfrom s1ops.cli import main\nsys.exit(main(sys.argv[1:]))", "probe", str(questions), "--states", str(fifo), "--ledger", str(tmp_path / "f"),
                   "-o", str(tmp_path / "o.jsonl"), "--cap-usd", "1", "--no-expand-probes", timeout=20)
    assert done.returncode == 1 and "--ledger" in done.stderr and "regular file" in done.stderr


def test_migrate_refuses_a_fifo_and_a_second_name(tmp_path: Path) -> None:
    from s1ops.ledger.journal import migrate

    os.mkfifo(tmp_path / "legacy")
    code = "import sys\nfrom s1ops.ledger.journal import migrate\ntry:\n    migrate(sys.argv[1], sys.argv[2], acknowledge_lost_reservations=True)\nexcept ValueError as e:\n    print(e)"
    done = _python(code, str(tmp_path / "legacy"), str(tmp_path / "new" / "j.jsonl"), timeout=20)
    assert "must be a regular file" in done.stdout, done.stderr
    linked = tmp_path / "one"
    linked.write_text("")
    os.link(linked, tmp_path / "two")
    with pytest.raises(s1.LedgerUnusable, match="hard links"):
        migrate(linked, tmp_path / "j.jsonl", acknowledge_lost_reservations=True)


# ---- the documented batch example ----


def test_the_run_batch_example_runs(tmp_path: Path, monkeypatch) -> None:
    guide = (ROOT / "docs/PROBES.md").read_text(encoding="utf-8")
    (code,) = [c for c in re.findall(r"```python\n(.*?)```", guide, re.S) if "run_batch" in c]
    monkeypatch.chdir(tmp_path)
    done = subprocess.run([sys.executable, "-P", "-c", code], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert len(s1.read_records(tmp_path / "records.jsonl")) == 2
    # A second run stops before it spends or loses anything: the answers of the first are paid for.
    ledger = (tmp_path / "ledger.jsonl").read_bytes()
    again = subprocess.run([sys.executable, "-P", "-c", code], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True)
    assert "FileExistsError" in again.stderr and (tmp_path / "ledger.jsonl").read_bytes() == ledger
    assert len(s1.read_records(tmp_path / "records.jsonl")) == 2
