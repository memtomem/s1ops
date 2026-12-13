"""The simulator beside the policy in place: `/api/simulate-policy`'s `current_policy` (the policy
file's entry for the simulated group key, whether it routes the simulated distribution, and its band
counted as the active band is) and the page's Current Policy section."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops.cli import main as cli_main
from s1ops.contracts.schemas import load_policies
from s1ops.demo import generate_workspace
from s1ops.improve.policy import Band, Prices
from s1ops.improve.policy import evaluate as evaluate_band
from s1ops.web.app import create_app
from tests.test_web_policy import _noul_records, _view, needs_node


@pytest.fixture(scope="module")
def ws(tmp_path_factory) -> dict:
    return generate_workspace(tmp_path_factory.mktemp("ws") / "w")


def _get(client: TestClient, **params) -> dict:
    r = client.get("/api/simulate-policy", params=params)
    assert r.status_code == 200, r.text
    return r.json()


def _copy(ws: dict, tmp_path: Path) -> Path:
    root = tmp_path / "w"
    shutil.copytree(Path(ws["records"]).parent, root)
    return root


def _policy_doc(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _rewrite(path: Path, **fields) -> None:
    """The first policy with `fields` set, its fingerprint dropped (a hand edit, which the loader accepts)."""
    doc = _policy_doc(path)
    doc["policies"][0].update(fields)
    doc["policies"][0].pop("policy_sha256", None)
    path.write_text(json.dumps(doc), encoding="utf-8")


# ---- the route ----


def test_the_demo_policy_is_served_and_its_band_counted(ws) -> None:
    client = TestClient(create_app(Path(ws["records"]).parent))
    d = _get(client, tau_low=0.1, tau_high=0.6, cost_s1=0.001, cost_sys2=0.02)
    cp = d["current_policy"]
    (policy,) = load_policies(ws["policy"])
    assert cp["file"] == "policy.json" and cp["policy"] == policy.to_dict()
    assert (policy.question_id, policy.model_served, policy.primitive) == tuple(d["group"][k] for k in ("question_id", "model_served", "primitive"))
    assert d["distribution"] == "calibrated" and policy.calibrated
    assert cp["same_distribution"] is True and cp["group_fit_sha256"] == policy.fit_sha256
    expected = evaluate_band(_noul_records(ws, 0.001, 0.02), Band(policy.band_lo, policy.band_hi), Prices(jev_usd=0.001, llm_usd=0.02))
    assert cp["band"] == expected.as_row()
    # The active band is the sliders', not the policy's.
    assert d["active_band"]["band"] == "[0.1, 0.6)" and cp["band"]["band"] == "[0.25, 0.75)"


def test_raw_probabilities_are_not_compared_with_a_calibrated_policy(ws) -> None:
    d = _get(TestClient(create_app(Path(ws["records"]).parent)), use_calib=False)
    cp = d["current_policy"]
    assert d["distribution"] == "raw" and cp["policy"]["calibrated"] is True
    assert cp["same_distribution"] is False and cp["band"] is None and cp["group_fit_sha256"] is None


def test_a_policy_of_another_fit_is_not_compared(ws, tmp_path) -> None:
    root = _copy(ws, tmp_path)
    _rewrite(root / "policy.json", fit_sha256="0" * 16)
    cp = _get(TestClient(create_app(root)))["current_policy"]
    assert cp["policy"]["fit_sha256"] == "0" * 16 and cp["same_distribution"] is False and cp["band"] is None


def test_a_calibrated_policy_without_a_fit_hash_takes_any_fit(ws, tmp_path) -> None:
    root = _copy(ws, tmp_path)
    _rewrite(root / "policy.json", fit_sha256=None)
    cp = _get(TestClient(create_app(root)))["current_policy"]
    assert cp["same_distribution"] is True and cp["band"] is not None


def test_a_raw_policy_is_compared_on_raw_probabilities(ws, tmp_path) -> None:
    root = _copy(ws, tmp_path)
    _rewrite(root / "policy.json", calibrated=False, fit_sha256=None)
    client = TestClient(create_app(root))
    assert _get(client)["current_policy"]["same_distribution"] is False  # auto picks calibrated here
    cp = _get(client, use_calib=False)["current_policy"]
    assert cp["same_distribution"] is True and cp["band"]["band"] == "[0.25, 0.75)"


def test_no_policy_file_is_null(ws, tmp_path) -> None:
    root = _copy(ws, tmp_path)
    (root / "policy.json").unlink()
    d = _get(TestClient(create_app(root)))
    assert d["current_policy"] is None and d["active_band"] is not None


def test_a_file_without_the_group_names_itself(ws, tmp_path) -> None:
    root = _copy(ws, tmp_path)
    _rewrite(root / "policy.json", model_served="another-model")
    cp = _get(TestClient(create_app(root)))["current_policy"]
    assert cp == {"file": "policy.json", "policy": None, "same_distribution": None, "group_fit_sha256": cp["group_fit_sha256"], "band": None}


@pytest.mark.parametrize("text", ["{not json", json.dumps({"schema": "s1-policy/1", "policies": [{"question_id": 1}]})])
def test_a_malformed_policy_file_is_a_400_naming_it(ws, tmp_path, text) -> None:
    root = _copy(ws, tmp_path)
    (root / "policy.json").write_text(text, encoding="utf-8")
    r = TestClient(create_app(root)).get("/api/simulate-policy")
    assert r.status_code == 400 and r.json()["detail"].startswith(str(root / "policy.json"))


def test_the_policy_flag_names_the_file_read(ws, tmp_path) -> None:
    root = _copy(ws, tmp_path)
    other = tmp_path / "chosen.json"
    shutil.copy(root / "policy.json", other)
    (root / "policy.json").unlink()
    cp = _get(TestClient(create_app(root, policy_path=other)))["current_policy"]
    assert cp["file"] == "chosen.json" and cp["policy"] is not None


def test_a_threshold_policy_has_no_band(ws, tmp_path) -> None:
    root = _copy(ws, tmp_path)
    assert cli_main(["policy", "tune", str(root / "records.jsonl"), "-o", str(root / "policy.json"), "--noul-routing", "threshold", "--use-calib"]) == 0
    cp = _get(TestClient(create_app(root)))["current_policy"]
    assert cp["policy"]["mode"] == "error_budget" and cp["same_distribution"] is True and cp["band"] is None


@pytest.mark.parametrize("primitive", ["choice", "score"])
def test_choice_and_score_policies_are_served_without_a_band(ws, primitive) -> None:
    root = Path(ws["records"]).parent
    client = TestClient(create_app(root, records_path=ws["records_categorical"], fits_path=ws["fits_categorical"], policy_path=ws["policy_categorical"]))
    d = _get(client, primitive=primitive)
    cp = d["current_policy"]
    assert cp["file"] == "policy_categorical.json" and cp["policy"]["primitive"] == primitive
    assert cp["policy"]["mode"] == "error_budget" and cp["same_distribution"] is True and cp["band"] is None


def test_a_band_tuned_with_the_cli_is_the_band_the_simulator_counts(ws, tmp_path) -> None:
    """What S3's copied command relies on: `s1 policy tune --band` at the sliders' band writes a policy
    whose band, counted by the route, is the active band."""
    root = _copy(ws, tmp_path)
    (policy,) = load_policies(root / "policy.json")
    assert cli_main(["policy", "tune", str(root / "records.jsonl"), "-o", str(root / "policy.json"), "--question", policy.question_id,
                     "--model", policy.model_served, "--band", "0.35", "0.65", "--use-calib"]) == 0
    d = _get(TestClient(create_app(root)), tau_low=0.35, tau_high=0.65)
    assert d["current_policy"]["same_distribution"] is True and d["current_policy"]["band"] == d["active_band"]


# ---- the page ----


@pytest.fixture(scope="module")
def noul(ws) -> dict:
    return _get(TestClient(create_app(Path(ws["records"]).parent)))


def _with(d: dict, **policy) -> dict:
    cp = d["current_policy"]
    return {**d, "current_policy": {**cp, "policy": {**cp["policy"], **policy}}}


@needs_node
def test_a_band_policy_is_set_beside_the_active_band(noul) -> None:
    d = _get_with_band(noul, 0.1, 0.6)
    html = _view(d)["html"]
    assert "<h3 class=\"section-head\">Current Policy</h3>" in html
    assert "<th scope=\"col\">Current policy</th><th scope=\"col\">Active band</th><th scope=\"col\">Change</th>" in html
    cur, act = d["current_policy"]["band"], d["active_band"]
    change = act["escalated"] - cur["escalated"]
    sign = "+" if change > 0 else "−" if change < 0 else "±"
    assert f"<th scope=\"row\">Escalated</th><td class=\"mono num\">{cur['escalated']}</td><td class=\"mono num\">{act['escalated']}</td><td class=\"mono num\">{sign}{abs(change)}</td>" in html
    assert 'data-act="policy-apply-band" data-lo="0.25" data-hi="0.75">Set the sliders to the current band</button>' in html
    assert noul["current_policy"]["policy"]["policy_sha256"] in html


def _get_with_band(noul: dict, lo: float, hi: float) -> dict:
    """The demo's response with another active band (the page reads the served rows as they are)."""
    act = {**noul["active_band"], "band": f"[{lo}, {hi})", "lo": lo, "hi": hi, "escalated": noul["active_band"]["escalated"] + 7}
    return {**noul, "active_band": act}


@needs_node
@pytest.mark.parametrize("lo, hi", [(0.0, 0.5), (0.5, 1.0), (0.33, 0.8)])
def test_a_band_the_sliders_cannot_show_has_no_button(noul, lo, hi) -> None:
    html = _view(_with(noul, band_lo=lo, band_hi=hi))["html"]
    assert "The sliders cannot show this band" in html
    assert "Set the sliders to the current band" not in html


@needs_node
def test_a_cutoff_policy_is_worded_as_one_cutoff(noul) -> None:
    html = _view(_with(noul, band_lo=0.6, band_hi=0.6))["html"]
    assert "One cutoff at 0.6000" in html and "escalates nothing" in html


@needs_node
def test_a_policy_on_another_distribution_is_not_compared(noul) -> None:
    d = {**noul, "current_policy": {**noul["current_policy"], "same_distribution": False, "band": None}}
    html = _view(d)["html"]
    assert "Not compared</span>" in html and "Change</th>" not in html and "Set the sliders" not in html


@needs_node
def test_no_file_and_no_policy_are_said(noul) -> None:
    assert "No policy file was read" in _view({**noul, "current_policy": None})["html"]
    html = _view({**noul, "current_policy": {**noul["current_policy"], "policy": None, "same_distribution": None, "band": None}})["html"]
    assert "policy.json has no policy for this group." in html


@needs_node
def test_a_threshold_policy_shows_both_thresholds(noul) -> None:
    d = _with(noul, mode="error_budget", threshold=0.8125, band_lo=None, band_hi=None)
    d["current_policy"]["band"] = None
    html = _view(d)["html"]
    t = noul["tuned_threshold"]["threshold"]
    assert f"<th scope=\"row\">Threshold</th><td class=\"mono num\">0.8125</td><td class=\"mono num\">{t:.4f}</td>" in html
    assert "Set the sliders" not in html
