"""The simulator beside the policy in place: `/api/simulate-policy`'s `current_policy` (the policy
file's entry for the simulated group key, whether it routes the simulated distribution, and its band
counted as the active band is) and the page's Current Policy section."""

from __future__ import annotations

import json
import re
import shlex
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops.cli import main as cli_main
from s1ops.contracts.schemas import load_policies
from s1ops.demo import generate_workspace
from s1ops.improve.policy import Band, Prices
from s1ops.improve.policy import evaluate as evaluate_band
from s1ops.web.app import create_app, tuned_policy_name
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


def _own_file(root: Path, client: TestClient, monkeypatch, **params) -> Path:
    """Run the command the simulator offers, as a user does; the file it wrote."""
    words = shlex.split(_get(client, **params)["display"]["tune_command"])
    assert words[0] == "cd" and words[2:4] == ["&&", "s1"]
    with monkeypatch.context() as inside:  # the server does not run in the workspace
        inside.chdir(words[1])
        assert cli_main(words[4:]) == 0
    return root / words[words.index("-o") + 1]


def test_the_policy_the_copied_command_writes_is_read_on_the_next_request(ws, tmp_path, monkeypatch) -> None:
    root = _copy(ws, tmp_path)
    (root / "policy.json").unlink()
    client = TestClient(create_app(root))
    params = dict(tau_low=0.2, tau_high=0.6)
    before = _get(client, **params)
    assert before["current_policy"] is None and before["display"]["tuned_policy_is_read"] is True
    drift = client.get("/api/drift").json()
    own = _own_file(root, client, monkeypatch, **params)
    d = _get(client, **params)
    (written,) = load_policies(own)
    assert d["current_policy"]["file"] == own.name and d["current_policy"]["policy"] == written.to_dict()
    assert d["current_policy"]["same_distribution"] is True and d["current_policy"]["band"] == d["active_band"]
    # Only the simulator reads it: a policy tried out does not route the drift report.
    assert drift["questions"] and client.get("/api/drift").json() == drift
    assert all(q["escalation_rate_ref"] is None and q["escalation_rate_cur"] is None for q in drift["questions"])


def test_policy_json_comes_first_and_the_flag_reads_no_other_file(ws, tmp_path, monkeypatch) -> None:
    root = _copy(ws, tmp_path)
    client = TestClient(create_app(root))
    own = _own_file(root, client, monkeypatch, tau_low=0.2, tau_high=0.6)
    good = own.read_bytes()
    own.write_text("not read", encoding="utf-8")
    d = _get(client)
    assert d["current_policy"]["file"] == "policy.json" and d["display"]["tuned_policy_is_read"] is False
    # Without this group in policy.json, the group's own file is the next one, broken or not.
    _rewrite(root / "policy.json", model_served="another")
    r = client.get("/api/simulate-policy")
    assert r.status_code == 400 and own.name in r.json()["detail"]
    own.write_bytes(good)
    assert _get(client)["current_policy"]["file"] == own.name and _get(client)["current_policy"]["policy"]
    named = TestClient(create_app(root, policy_path=root / "policy.json"))
    d = _get(named)
    assert (d["current_policy"]["file"], d["current_policy"]["policy"], d["display"]["tuned_policy_is_read"]) == ("policy.json", None, False)


@pytest.mark.parametrize("question_id", ["q" * 300, "../policy", "a\u0000b", "a\nb"])
def test_a_question_id_that_names_no_file_is_simulated_as_before(ws, tmp_path, question_id) -> None:
    root = _copy(ws, tmp_path)
    (root / "policy.json").unlink()
    rows = [{**json.loads(line), "question_id": question_id} for line in (root / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    (root / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    d = _get(TestClient(create_app(root)))
    assert d["group"]["question_id"] == question_id and d["current_policy"] is None
    assert d["display"]["tuned_policy_is_read"] is question_id.isprintable()


def test_a_question_id_cannot_name_a_file_outside_the_workspace(ws, tmp_path, monkeypatch) -> None:
    root = _copy(ws, tmp_path)
    (root / "policy.json").unlink()
    (root / "policy.").mkdir()  # makes `policy./../../out` a path out of the workspace
    rows = [{**json.loads(line), "question_id": "/../../out"} for line in (root / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    (root / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    client = TestClient(create_app(root))
    own = _own_file(root, client, monkeypatch)
    assert own.parent == root and own.is_file() and [p.name for p in tmp_path.iterdir()] == ["w"]
    assert _get(client)["current_policy"]["file"] == own.name


def test_a_file_under_the_group_s_name_with_another_group_s_policy_is_not_taken(ws, tmp_path, monkeypatch) -> None:
    root = _copy(ws, tmp_path)
    (root / "policy.json").unlink()
    client = TestClient(create_app(root))
    own = _own_file(root, client, monkeypatch)
    _rewrite(own, model_served="another")
    current = _get(client)["current_policy"]
    assert (current["file"], current["policy"]) == (own.name, None)


def test_no_two_groups_write_one_file() -> None:
    names = ["m", "a/b", "a:b", "a_b", "a::b", "환불", "배송", "x" * 300, "x" * 301, "..", ".", "a.b", "a..b"]
    made = {(q, m): tuned_policy_name(q, m) for q in names for m in names}
    assert len({name.lower() for name in made.values()}) == len(made)
    for name in made.values():
        assert re.fullmatch(r"policy\.[A-Za-z0-9._-]+(\+[0-9a-f]{12})?\.json", name) and len(name) <= 255
    # What every id of this package's and an ordinary model name give is as it was.
    assert tuned_policy_name("q-0a75add9f6464fc5", "refund-v1") == "policy.q-0a75add9f6464fc5.refund-v1.json"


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
def test_a_malformed_policy_file_is_named_and_no_current_policy_is_served(ws, tmp_path, text) -> None:
    # The simulation needs no policy: it is served, with the file it could not read (tests/test_web_unread_policy.py).
    root = _copy(ws, tmp_path)
    (root / "policy.json").write_text(text, encoding="utf-8")
    d = _get(TestClient(create_app(root)))
    assert d["current_policy"] is None and d["tuned_threshold"] is not None
    [unread] = d["unread_files"]
    assert unread["role"] == "policy" and unread["detail"].startswith(str(root / "policy.json") + ": ")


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
    html = _view({**noul, "current_policy": None, "display": {**noul["display"], "tuned_policy_is_read": True}})["html"]
    assert "No policy file was read" in html and "Run the command or the Python code below, then press Refresh" in html
    html = _view({**noul, "current_policy": None, "display": {**noul["display"], "tuned_policy_is_read": True, "tune_python": None}})["html"]
    assert "Run the command below, then press Refresh" in html and "Python" not in html
    html = _view({**noul, "current_policy": None, "display": {**noul["display"], "tuned_policy_is_read": False}})["html"]
    assert "No policy file was read" in html and "Run the command" not in html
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
