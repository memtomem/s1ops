"""`s1 drift` warns by a Kolmogorov-Smirnov test of the scores where PSI, over ten fixed bins, does not alert."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from scipy.stats import ks_2samp

from s1ops.cli import main as cli_main
from s1ops.monitor import drift
from s1ops.monitor.drift import DriftReport, audit_drift, ks_test
from s1ops.web.app import create_app


def _rows(scores, *, served: str = "m", calib: float | None = None) -> list[dict]:
    rows = []
    for i, p in enumerate(scores):
        row = {"schema": "s1-record/1", "item_id": f"i{i}", "question_id": "q", "primitive": "noul", "model_requested": served, "model_served": served, "p": p}
        if p is None:
            del row["p"]
            row["model_served"] = None
        elif calib is not None:
            row["calib"] = {"p": calib}
        rows.append(row)
    return rows


def _pair(tmp_path: Path, ref: list[dict], cur: list[dict]) -> tuple[str, str]:
    out = []
    for name, rows in (("records.jsonl", ref), ("records_canary.jsonl", cur)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        out.append(str(tmp_path / name))
    return out[0], out[1]


def _question(tmp_path: Path, ref, cur, **kw) -> dict:
    return audit_drift(*_pair(tmp_path, _rows(ref), _rows(cur)), **kw)["questions"][0]


def test_a_shift_psi_keeps_under_its_threshold_is_a_warning(tmp_path: Path) -> None:
    """Every score moves a little: no bin changes much, whatever the number of records."""
    ref = [(i + 0.5) / 3000 for i in range(3000)]
    q = _question(tmp_path, ref, [s**0.85 for s in ref])
    assert q["psi"] < 0.05 and 0.05 <= q["ks_statistic"] < 0.07 and q["ks_p_value"] < 0.001
    assert q["status"] == "WARN" and len(q["alerts"]) == 1 and q["notes"] == []
    # As significant with more records, but too small to matter.
    ref = [(i + 0.5) / 20000 for i in range(20000)]
    q = _question(tmp_path, ref, [s**0.92 for s in ref])
    assert q["ks_statistic"] < 0.05 and q["ks_p_value"] < 0.001 and q["status"] == "OK"


@pytest.mark.parametrize(
    ("d", "p", "status"),
    [
        (0.05, 0.0499, "WARN"),
        (0.0499996, 0.0499, "WARN"),  # reported as 0.05
        (0.0499994, 0.0499, "OK"),
        (0.05, 0.05, "OK"),
        (0.05, 0.0499999999, "WARN"),  # p is compared as it is
        (1.0, 1e-300, "WARN"),  # never CRITICAL
    ],
)
def test_both_limits(tmp_path: Path, monkeypatch, d: float, p: float, status: str) -> None:
    monkeypatch.setattr(drift, "ks_test", lambda *a: (d, p))
    q = _question(tmp_path, [0.3] * 5, [0.3] * 5)
    assert (q["status"], q["ks_statistic"], q["ks_p_value"]) == (status, round(d, 6), p)
    assert len(q["alerts"]) == (status == "WARN") and q["notes"] == []


def test_a_warning_does_not_fail_the_cli(tmp_path: Path, capsys) -> None:
    r, c = _pair(tmp_path, _rows([0.31] * 40), _rows([0.37] * 40))
    assert cli_main(["drift", r, c, "--fail-on-critical"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ks_test"] == {"min_statistic": 0.05, "alpha": 0.05, "alerts": True}
    (q,) = doc["questions"]
    assert q["status"] == "WARN" and q["alerts"][0].startswith("score distribution shift: KS D=1.000 >= 0.05 (p < 0.05, ")
    assert "n_ref=40, n_cur=40" in q["alerts"][0]


def test_a_psi_that_is_not_significant_keeps_its_note_beside_the_warning(tmp_path: Path) -> None:
    q = _question(tmp_path, [0.31] * 40, [0.37] * 39 + [0.41])
    assert q["psi"] >= 0.10 and q["psi_p_value"] >= 0.01
    assert q["status"] == "WARN" and len(q["alerts"]) == 1 and "KS D=1.000" in q["alerts"][0]
    assert len(q["notes"]) == 1 and "did not reach significance" in q["notes"][0]


@pytest.mark.parametrize("psi", [0.2, 0.3])
def test_ks_speaks_only_where_psi_does_not_alert(tmp_path: Path, monkeypatch, psi: float) -> None:
    monkeypatch.setattr(drift, "ks_test", lambda *a: (0.2, 0.02))
    monkeypatch.setattr(drift, "psi_test", lambda *a, **k: (psi, 0.0099))
    q = _question(tmp_path, [0.3] * 3 + [None], [0.3] * 6 + [None] * 2)
    assert len(q["alerts"]) == 1 and f"PSI={psi:.3f}" in q["alerts"][0] and q["notes"] == []
    monkeypatch.setattr(drift, "psi_test", lambda *a, **k: (psi, 0.02))
    q = _question(tmp_path, [0.3] * 3 + [None], [0.3] * 6 + [None] * 2)
    assert q["status"] == "WARN" and q["alerts"] == ["score distribution shift: KS D=0.200 >= 0.05 (p < 0.05, n_ref=3, n_cur=6)"]
    assert len(q["notes"]) == 1 and "at p < 0.01 (p=0.020, n_ref=3, n_cur=6)" in q["notes"][0]


def test_one_alert_where_psi_already_alerted(tmp_path: Path) -> None:
    q = _question(tmp_path, [0.1] * 50, [0.9] * 50)
    assert q["ks_statistic"] == 1.0 and q["ks_p_value"] < 0.05
    assert q["status"] == "CRITICAL" and len(q["alerts"]) == 1 and "PSI=" in q["alerts"][0]


def test_a_warning_leaves_a_model_change_critical(tmp_path: Path) -> None:
    q = audit_drift(*_pair(tmp_path, _rows([0.31] * 40), _rows([0.37] * 40, served="m2")))["questions"][0]
    assert q["status"] == "CRITICAL" and [a[:12] for a in q["alerts"]] == ["model_served", "score distri"]


def test_threshold_only_reports_the_test_without_an_alert(tmp_path: Path) -> None:
    rep = audit_drift(*_pair(tmp_path, _rows([0.31] * 40), _rows([0.37] * 40)), psi_resamples=0)
    (q,) = rep["questions"]
    assert (q["status"], q["alerts"], q["ks_statistic"]) == ("OK", [], 1.0) and rep["ks_test"]["alerts"] is False


@pytest.mark.parametrize(
    ("ref", "cur", "d", "p"),
    [([0.3], [0.4], 1.0, 1.0), ([0.31] * 2, [0.37] * 2, 1.0, 1 / 3), ([0.5] * 9, [0.5] * 4, 0.0, 1.0), ([0.2] * 3, [None] * 3, None, None)],
)
def test_small_tied_and_empty_sides_stay_valid_json(tmp_path: Path, capsys, ref, cur, d, p) -> None:
    files = _pair(tmp_path, _rows(ref), _rows(cur))
    assert cli_main(["drift", *files]) == 0

    def refuse(token: str):
        raise AssertionError(token)

    cli = json.loads(capsys.readouterr().out, parse_constant=refuse)
    (q,) = cli["questions"]
    assert q["ks_statistic"] == d and q["ks_p_value"] == (None if p is None else pytest.approx(p))
    assert not any("KS" in a for a in q["alerts"])
    assert TestClient(create_app(tmp_path)).get("/api/drift").json() == cli


def test_the_numbers_are_scipys_and_ignore_record_order() -> None:
    rng = random.Random(3)
    a, b = [round(rng.random(), 4) for _ in range(300)], [round(rng.random() ** 1.3, 4) for _ in range(211)]
    r = ks_2samp(a, b)
    assert ks_test(a, b) == (float(r.statistic), float(r.pvalue)) == ks_test(sorted(a), b[::-1])


def test_only_the_console_command_drops_scipys_fallback_warning(tmp_path: Path) -> None:
    """A filter is the whole process's, so the library sets none; stderr of `s1` carries error lines only."""
    files = _pair(tmp_path, _rows([0.1, 0.2]), _rows([0.3, 0.4]))
    script = """
import sys, warnings, scipy.stats
real = scipy.stats.ks_2samp
def noisy(*a, **k):
    for m in ("ks_2samp: Exact calculation unsuccessful. Switching to method=asymp.", "another warning"):
        warnings.warn(m, RuntimeWarning, stacklevel=2)
    return real(*a, **k)
scipy.stats.ks_2samp = noisy
from s1ops.cli import console_main
console_main()
"""
    done = subprocess.run([sys.executable, "-c", script, "drift", *files], capture_output=True, text=True)
    assert done.returncode == 0 and "Exact calculation" not in done.stderr and "another warning" in done.stderr


def test_the_library_lets_scipys_warning_through(monkeypatch) -> None:
    import scipy.stats

    real = scipy.stats.ks_2samp

    def noisy(*a, **k):
        warnings.warn("ks_2samp: Exact calculation unsuccessful. Switching to method=asymp.", RuntimeWarning, stacklevel=2)
        return real(*a, **k)

    monkeypatch.setattr(scipy.stats, "ks_2samp", noisy)
    with pytest.warns(RuntimeWarning, match="Exact calculation unsuccessful"):
        ks_test([0.1, 0.2], [0.3, 0.4])


@pytest.mark.parametrize("p", [0.049999996, 0.0])
def test_the_alert_names_the_limit_not_a_rounded_p(tmp_path: Path, monkeypatch, p: float) -> None:
    monkeypatch.setattr(drift, "ks_test", lambda *a: (0.2, p))
    q = _question(tmp_path, [0.3] * 5, [0.3] * 5)
    assert q["alerts"] == ["score distribution shift: KS D=0.200 >= 0.05 (p < 0.05, n_ref=5, n_cur=5)"] and q["ks_p_value"] == p


def test_the_test_reads_the_distribution_compared(tmp_path: Path) -> None:
    files = _pair(tmp_path, _rows([0.31] * 40, calib=0.5), _rows([0.37] * 40, calib=0.5))
    raw, cal = (audit_drift(*files, use_calib=u)["questions"][0] for u in (False, True))
    assert (raw["ks_statistic"], raw["status"]) == (1.0, "WARN") and (cal["ks_statistic"], cal["status"]) == (0.0, "OK")


def test_a_noul_answer_that_turns_is_seen(tmp_path: Path) -> None:
    # 0.2 and 0.8 are equally confident; the score is p, not the confidence.
    assert _question(tmp_path, [0.2] * 30, [0.8] * 30)["ks_statistic"] == 1.0


def test_a_report_built_with_the_arguments_of_before_has_none(tmp_path: Path) -> None:
    before = (
        "question_id primitive ref_models cur_models model_drift_detected model_mismatch_count_cur n_ref n_cur n_ref_answered "
        "n_cur_answered failure_rate_ref failure_rate_cur psi psi_p_value js_divergence quantiles_ref quantiles_cur mean_entropy_ref "
        "mean_entropy_cur entropy_delta escalation_rate_ref escalation_rate_cur latency_ref latency_cur status alerts notes"
    ).split()
    later = ["ks_statistic", "ks_p_value", "expected_accuracy_ref", "expected_accuracy_cur", "accuracy_drop"]
    assert list(_question(tmp_path, [0.2], [0.2])) == [*before, *later]
    assert DriftReport(*before).as_dict() == {**{k: k for k in before}, **dict.fromkeys(later)}


def test_the_web_report_without_a_canary_has_every_key(tmp_path: Path) -> None:
    _pair(tmp_path, _rows([0.2]), _rows([0.2]))
    full = TestClient(create_app(tmp_path)).get("/api/drift").json()
    (tmp_path / "records_canary.jsonl").unlink()
    client = TestClient(create_app(tmp_path))
    empty = client.get("/api/drift").json()
    assert empty == audit_drift([], []) and list(empty) == list(full) and empty["questions"] == []
    assert client.get("/api/drift/histograms").json()["report"] == empty
