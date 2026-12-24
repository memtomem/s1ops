"""`s1 policy sample` / `estimate`: the error of live automatic decisions, from a reviewed sample."""

import itertools
import json
from fractions import Fraction
from math import comb

import pytest

import s1ops as s1
from s1ops.cli import main
from s1ops.contracts.records import RecordError, parse_record
from s1ops.contracts.schemas import PolicyEntry, save_policies
from s1ops.improve.calibrate import Fit, FitApplyError, save_fits
from s1ops.improve.labelaudit import SheetInputError, check_key, read_sheet
from s1ops.improve.livecheck import errors_allowed, plan, population_errors_upper, smallest_sample

QUESTION = {"type": "noul", "instructions": "Does the customer ask for a refund?"}
QID = s1.question_id(s1.NoulQuestion(instructions=QUESTION["instructions"]))


def policy(**over) -> PolicyEntry:
    fields = {
        "question_id": QID, "model_served": "m1", "primitive": "noul", "mode": "error_budget", "threshold": 0.9,
        "error_budget": 0.1, "calibrated": False, "split": "eval", "n": 10, "source_sha256": "0" * 64,
        "created_at": "2026-01-01T00:00:00+00:00", "metrics_on_split": {},
    }
    return PolicyEntry(**{**fields, **over})


def row(i, p, **over) -> dict:
    return {
        "schema": "s1-record/1", "dataset": "live", "item_id": f"t{i}", "question_id": QID, "primitive": "noul",
        "model_requested": "m1", "model_served": "m1", "p": p, **over,
    }


def live(n=200) -> list[dict]:
    """Half accepted (`p` 0.95 or 0.05), half escalated (0.6), none labeled."""
    return [row(i, [0.95, 0.6, 0.05, 0.6][i % 4]) for i in range(n)]


def parsed(rows):
    return [parse_record(r, i) for i, r in enumerate(rows, 1)]


def states(rows):
    return {(r["dataset"], r["item_id"]): f"text {r['item_id']}" for r in rows}


def answered(sample, wrong=()):
    """The sheet as a reviewer who disagrees with System 1 on the items numbered `wrong` hands it in."""
    flip = {"True": "False", "False": "True"}
    form = read_sheet(sample.form)
    return form.fill({x["n"]: flip[x["predicted"]] if x["n"] in wrong else x["predicted"] for x in sample.key["items"]})


# --- the bound -------------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.05, 0.2])
def test_the_bound_is_under_the_true_count_no_more_often_than_alpha(alpha):
    """Exact, over every population up to 14, sample size and true count: no simulation, no float sum."""
    for population in range(1, 15):
        for n in range(1, population + 1):
            upper = [population_errors_upper(k, n, population, alpha) for k in range(n + 1)]
            for true in range(population + 1):
                missed = sum(
                    comb(true, k) * comb(population - true, n - k)
                    for k in range(n + 1)
                    if k <= true and n - k <= population - true and upper[k] < true
                )
                assert Fraction(missed, comb(population, n)) <= Fraction(alpha), (population, n, true)


def test_the_bound_is_the_largest_count_the_sample_does_not_rule_out():
    alpha = 0.05
    for population, n in [(12, 5), (40, 11), (60, 60), (200, 30)]:
        for k in range(n + 1):
            def tail(m, k=k, n=n, population=population):
                hits = sum(comb(m, j) * comb(population - m, n - j) for j in range(k + 1) if n - j <= population - m)
                return Fraction(hits, comb(population, n))

            possible = range(k, population - (n - k) + 1)
            exact = max(m for m in possible if tail(m) > Fraction(alpha))
            # A count whose tail is within the slack of alpha is kept: 1/20 is one such tail.
            kept = max(m for m in possible if tail(m) > Fraction(alpha) * (1 - Fraction(1, 10**5)))
            assert exact <= population_errors_upper(k, n, population, alpha) <= kept


def test_reviewing_every_decision_leaves_nothing_to_bound():
    assert [population_errors_upper(k, 25, 25) for k in (0, 3, 25)] == [0, 3, 25]


def test_the_bound_is_at_most_the_binomial_one_on_a_large_population():
    from s1ops.improve.policy import clopper_pearson_upper

    for k in (0, 2, 9):
        exact = population_errors_upper(k, 100, 1_000_000) / 1_000_000
        assert exact == pytest.approx(clopper_pearson_upper(k, 100), abs=2e-4)


@pytest.mark.parametrize("population", [1_000_000, 1_000_000_000])
@pytest.mark.parametrize("alpha", [0.05, 1e-6, 1e-12])
def test_the_bound_is_not_under_the_exact_one_on_a_large_population(population, alpha):
    def exact(errors, n):
        lo, hi, total = errors, population - (n - errors), comb(population, n)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            hits = sum(comb(mid, j) * comb(population - mid, n - j) for j in range(errors + 1) if n - j <= population - mid)
            lo, hi = (mid, hi) if Fraction(hits, total) > Fraction(alpha) else (lo, mid - 1)
        return lo

    for errors, n in [(0, 3), (0, 100), (7, 100), (150, 300), (300, 300)]:
        want = exact(errors, n)
        got = population_errors_upper(errors, n, population, alpha)
        assert want <= got <= want + 1 + population * 1e-6


@pytest.mark.parametrize("alpha", [0, 1, 1e-13, float("nan"), True])
def test_an_alpha_out_of_range_is_refused(alpha):
    with pytest.raises(ValueError, match="alpha must be"):
        population_errors_upper(0, 1, 2, alpha)


@pytest.mark.parametrize("args", [(1, 0, 5), (3, 2, 5), (-1, 2, 5), (0, 6, 5)])
def test_impossible_counts_are_refused(args):
    with pytest.raises(ValueError, match="errors <= n <= population"):
        population_errors_upper(*args)


def test_a_budget_no_review_can_show_has_no_smallest_size():
    assert smallest_sample(10**6, 0.0) is None
    assert smallest_sample(10**6, 0.05) == 59


def test_the_plan_matches_a_count_of_every_outcome():
    for population, n, budget in itertools.product((30, 150), (1, 10, 30), (0.0, 0.05, 0.1, 0.5, 1.0)):
        passing = [k for k in range(n + 1) if population_errors_upper(k, n, population) / population <= budget]
        assert errors_allowed(n, population, budget) == (max(passing) if passing else None)
        first = next(m for m in range(1, population + 1) if population_errors_upper(0, m, population) / population <= budget)
        assert smallest_sample(population, budget) == first


# --- the sample ------------------------------------------------------------------------------


def test_only_accepted_decisions_are_sampled_and_no_label_is_needed():
    rows = live()
    sample = s1.sample_accepted(parsed(rows), policy(), states(rows), 40)
    accepted = {r["item_id"] for r in rows if r["p"] != 0.6}
    drawn = [x["item_id"] for x in sample.key["items"]]
    assert (sample.key["answered"], sample.key["accepted"]) == (200, 100)
    assert len(set(drawn)) == 40 and set(drawn) <= accepted


def test_every_accepted_decision_is_drawn_equally_often():
    rows = live(40)
    counts = dict.fromkeys((r["item_id"] for r in rows if r["p"] != 0.6), 0)
    for seed in range(2000):
        for x in s1.sample_accepted(parsed(rows), policy(), states(rows), 5, seed=seed).key["items"]:
            counts[x["item_id"]] += 1
    # 2000 draws at 5 of 20: mean 500, standard deviation 19.4.
    assert len(counts) == 20 and all(abs(c - 500) < 5 * 19.4 for c in counts.values())


def test_the_draw_does_not_depend_on_file_order_or_on_labels():
    rows = live()
    first = s1.sample_accepted(parsed(rows), policy(), states(rows), 20, seed=0)
    again = s1.sample_accepted(parsed([{**r, "label": True} for r in reversed(rows)]), policy(), states(rows), 20, seed=0)
    assert (first.form, first.key) == (again.form, again.key)
    assert s1.sample_accepted(parsed(rows), policy(), states(rows), 20, seed=1).key["items"] != first.key["items"]


def test_a_draw_takes_a_fresh_seed_and_the_key_repeats_it():
    rows = live()
    draws = [s1.sample_accepted(parsed(rows), policy(), states(rows), 20) for _ in range(5)]
    assert len({json.dumps(d.key["items"]) for d in draws}) == 5
    again = s1.sample_accepted(parsed(rows), policy(), states(rows), 20, seed=draws[0].key["seed"])
    assert again.form == draws[0].form


def test_a_state_other_than_the_one_the_record_was_made_from_is_refused():
    texts = states(live())
    rows = [{**r, "state_sha256": s1.state_sha256(texts[("live", r["item_id"])])} for r in live()]
    s1.sample_accepted(parsed(rows), policy(), texts, 100)
    with pytest.raises(SheetInputError, match="item \\('live', 't2'\\) is not the one") as e:
        s1.sample_accepted(parsed(rows), policy(), {**texts, ("live", "t2"): "SECRET"}, 100)
    assert e.value.source == "states" and "SECRET" not in str(e.value)


def test_a_state_missing_for_an_accepted_item_is_refused_whatever_is_drawn():
    rows = live(20)
    texts = states(rows)
    del texts[("live", "t0")]
    for seed in range(20):
        with pytest.raises(SheetInputError, match="no state for 1 of the 10 accepted items"):
            s1.sample_accepted(parsed(rows), policy(), texts, 1, seed=seed)


def test_an_unusable_state_is_refused_whatever_is_drawn():
    rows = live(20)
    texts = {**states(rows), ("live", "t0"): "\ud800"}
    for seed in range(20):
        with pytest.raises(SheetInputError, match="item \\('live', 't0'\\)"):
            s1.sample_accepted(parsed(rows), policy(), texts, 1, seed=seed)


def test_a_deleted_heading_does_not_show_the_state():
    rows = live()
    sample = s1.sample_accepted(parsed(rows), policy(), {k: "SECRET" for k in states(rows)}, 5)
    with pytest.raises(ValueError, match="does not ask the key's question") as e:
        s1.estimate_accepted(sample.form.replace("\n\n## 1\n\n", "\n"), sample.key)
    assert "SECRET" not in str(e.value)


@pytest.mark.parametrize("seed", [True, 1.5, "x"])
def test_a_seed_that_is_not_an_integer_is_refused(seed):
    with pytest.raises(ValueError, match="seed must be an integer"):
        s1.sample_accepted(parsed(live()), policy(), {}, 5, seed=seed)


@pytest.mark.parametrize("wrap", [dict, lambda q: s1.ScoreQuestion(instructions=q["instructions"], criteria=q["criteria"])])
def test_a_score_sheet_offers_a_level_no_record_holds(wrap):
    wire = {"type": "score", "instructions": "How good?", "criteria": ["bad", "fair", "good"]}
    question = wrap(wire)
    qid = s1.question_id(s1.ScoreQuestion(instructions=wire["instructions"], criteria=wire["criteria"]))
    answer = {"score": 1.98, "confidence": 0.99, "probabilities": {"0": 0.01, "2": 0.99}}
    rows = [{**{k: v for k, v in row(i, 0).items() if k != "p"}, "primitive": "score", "question_id": qid, **answer} for i in range(4)]
    sample = s1.sample_accepted(parsed(rows), policy(primitive="score", question_id=qid), states(rows), 4, question=question)
    assert sample.key["options"] == ["0", "1", "2"]
    report = s1.estimate_accepted(read_sheet(sample.form).fill({1: "1", 2: "2", 3: "2", 4: "2"}), sample.key)
    assert report["errors"] == 1 and report["wrong"][0]["reviewed"] == "1"


def test_a_misplaced_answer_does_not_show_the_state():
    rows = live()
    sample = s1.sample_accepted(parsed(rows), policy(), {k: "SECRET" for k in states(rows)}, 5)
    moved = sample.form.replace("## 1\n\n> SECRET\n\nAnswer: \n", "## 1\n\nAnswer: True\n\n> SECRET\n")
    with pytest.raises(ValueError, match="item 1: the answer is not one of") as e:
        s1.estimate_accepted(moved, sample.key)
    assert "SECRET" not in str(e.value)


def test_the_sheet_shows_no_answer_and_is_the_form_the_workbench_reads():
    rows = live()
    sample = s1.sample_accepted(parsed(rows), policy(), states(rows), 10, question=QUESTION)
    form = read_sheet(sample.form)
    assert [i.state for i in form.items] == [f"text {x['item_id']}" for x in sample.key["items"]]
    assert "0.95" not in sample.form and "0.05" not in sample.form and "predicted" not in sample.form
    assert QUESTION["instructions"] in sample.form


def test_the_key_and_report_hold_no_state():
    rows = [{**r, "state": "SECRET"} for r in live()]
    texts = {k: "SECRET" for k in states(rows)}
    sample = s1.sample_accepted(parsed(rows), policy(), texts, 10)
    report = s1.estimate_accepted(answered(sample, {1}), sample.key)
    assert "SECRET" in sample.form
    assert "SECRET" not in json.dumps(sample.key) + json.dumps(report)


def test_other_groups_and_failed_calls_are_not_counted():
    rows = live(20)
    extra = [row(900, 0.99, model_served="m2"), row(901, 0.99, question_id="q-other"), row(902, None, model_served=None)]
    sample = s1.sample_accepted(parsed(rows + extra), policy(), states(rows + extra), 10)
    assert (sample.key["answered"], sample.key["accepted"]) == (20, 10)


def test_a_repeated_item_is_refused():
    with pytest.raises(RecordError, match="line 5: .*appears twice"):
        s1.sample_accepted(parsed([*live(4), row(0, 0.95)]), policy(), {}, 1)


def test_a_missing_state_and_too_few_accepted_are_refused():
    rows = live(20)
    with pytest.raises(SheetInputError, match="no state for 10 of the 10 accepted items") as e:
        s1.sample_accepted(parsed(rows), policy(), {}, 10)
    assert e.value.source == "states"
    with pytest.raises(SheetInputError, match="accepts 10 of the 20 answered records, fewer than the 11"):
        s1.sample_accepted(parsed(rows), policy(), states(rows), 11)
    with pytest.raises(SheetInputError, match="no answered record of the group"):
        s1.sample_accepted(parsed(rows), policy(model_served="m9"), states(rows), 1)


def fit(items=()) -> Fit:
    return Fit(
        question_id=QID, model_served="m1", primitive="noul", method="temperature", params={"temperature": 3.0}, classes=[False, True],
        split="cal", n=1, nll_before=1.0, nll_after=1.0, warnings=[], items=[list(i) for i in items], source_sha256="0" * 64, fitted_at="2026-01-01T00:00:00+00:00",
    )


def test_a_calibrated_policy_routes_what_its_fit_makes_of_the_raw_answer():
    rows = live()
    # T = 3 takes 0.95 to about 0.73: over a threshold of 0.7 calibrated, and 0.6 under it.
    pol = policy(calibrated=True, fit_sha256=fit().fit_sha256, threshold=0.7)
    stale = [{**r, "calib": {"p": 0.5}} for r in rows]
    sample = s1.sample_accepted(parsed(stale), pol, states(rows), 10, fit=fit())
    assert sample.key["accepted"] == 100 and sample.key["fit_sha256"] == fit().fit_sha256
    assert s1.sample_accepted(parsed(rows), policy(threshold=0.55), states(rows), 10).key["accepted"] == 200
    with pytest.raises(ValueError, match="pass the fit it was tuned through"):
        s1.sample_accepted(parsed(rows), pol, states(rows), 10)
    with pytest.raises(ValueError, match="but the fit given is"):
        s1.sample_accepted(parsed(rows), policy(calibrated=True, fit_sha256="f" * 16), states(rows), 10, fit=fit())
    with pytest.raises(FitApplyError) as e:
        s1.sample_accepted(parsed(rows), pol, states(rows), 10, fit=fit([("live", "t3")]))
    assert e.value.kind == "in_sample"


@pytest.mark.parametrize(
    "primitive, answer, options",
    [
        ("choice", {"choice": "b", "confidence": 0.97, "probabilities": {"a": 0.03, "b": 0.97}}, ["a", "b"]),
        ("score", {"score": 0.97, "confidence": 0.97, "probabilities": {"0": 0.03, "1": 0.97}}, ["0", "1"]),
    ],
)
def test_choice_and_score_decisions(primitive, answer, options):
    rows = [{**{k: v for k, v in row(i, 0).items() if k != "p"}, "primitive": primitive, **answer} for i in range(10)]
    sample = s1.sample_accepted(parsed(rows), policy(primitive=primitive), states(rows), 10)
    assert sorted(sample.key["options"]) == options
    form = read_sheet(sample.form)
    report = s1.estimate_accepted(form.fill({n: options[0] if n == 1 else options[1] for n in range(1, 11)}), sample.key)
    assert report["errors"] == 1 and report["wrong"][0]["reviewed"] == options[0]


# --- the estimate ----------------------------------------------------------------------------


def test_the_report_counts_disagreements_and_bounds_all_accepted_decisions():
    rows = live()
    sample = s1.sample_accepted(parsed(rows), policy(), states(rows), 50)
    report = s1.estimate_accepted(answered(sample, {2, 7}), sample.key)
    upper = population_errors_upper(2, 50, 100)
    assert (report["reviewed"], report["errors"], report["accepted_error"]) == (50, 2, 0.04)
    assert (report["accepted_errors_upper"], report["accepted_error_upper"]) == (upper, upper / 100)
    assert report["meets_budget"] is (upper / 100 <= 0.1) is True
    assert [w["item_id"] for w in report["wrong"]] == [sample.key["items"][i]["item_id"] for i in (1, 6)]


def test_the_verdict_agrees_with_the_plan():
    rows = live()
    sample = s1.sample_accepted(parsed(rows), policy(), states(rows), 50)
    allowed = plan(sample.key)["errors_allowed"]
    for k, met in ((allowed, True), (allowed + 1, False)):
        assert s1.estimate_accepted(answered(sample, set(range(1, k + 1))), sample.key)["meets_budget"] is met


def test_a_policy_without_a_budget_has_no_verdict():
    rows = live()
    pol = policy(mode="escalation_band", threshold=None, error_budget=None, band_lo=0.3, band_hi=0.9)
    sample = s1.sample_accepted(parsed(rows), pol, states(rows), 10)
    assert plan(sample.key) == {"errors_allowed": None, "smallest_size": None}
    assert s1.estimate_accepted(answered(sample), sample.key)["meets_budget"] is None


def test_an_unanswered_or_foreign_sheet_is_refused():
    rows = live()
    sample = s1.sample_accepted(parsed(rows), policy(), states(rows), 10)
    full = answered(sample)
    with pytest.raises(ValueError, match="item 1: no answer"):
        s1.estimate_accepted(sample.form, sample.key)
    with pytest.raises(ValueError, match="item 10: no answer"):
        s1.estimate_accepted(full[: full.index("## 10")], sample.key)
    with pytest.raises(ValueError, match="item 11 is not in the key"):
        s1.estimate_accepted(full + "\n## 11\n\n> x\n\nAnswer: True\n", sample.key)
    with pytest.raises(ValueError, match="does not ask the key's question"):
        s1.estimate_accepted(full.replace(QID, "q-other"), sample.key)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"schema": "x"}, "not a key from"),
        ({"state": "text"}, "state: Extra inputs"),
        ({"accepted": 10**20, "answered": 10**20}, "accepted: "),
        ({"accepted": 5}, "items <= accepted <= answered"),
        ({"alpha": 1.0}, "alpha: "),
        ({"error_budget": "0.1"}, "error_budget: "),
        ({"options": ["True"]}, "not one of the options"),
        ({"items": []}, "items: "),
        ({"options": ["True", "False", ""]}, "option '' cannot be answered"),
    ],
)
def test_a_key_that_was_not_written_by_sample_is_refused(change, message):
    rows = live()
    sample = s1.sample_accepted(parsed(rows), policy(), states(rows), 10)
    with pytest.raises(s1.SampleKeyError, match=message):
        s1.estimate_accepted(answered(sample), {**sample.key, **change})


def test_a_repeated_item_in_the_key_is_refused():
    rows = live()
    sample = s1.sample_accepted(parsed(rows), policy(), states(rows), 10)
    items = sample.key["items"]
    with pytest.raises(s1.SampleKeyError, match="more than once"):
        s1.estimate_accepted(answered(sample), {**sample.key, "items": [*items[:9], {**items[0], "n": 10}]})
    with pytest.raises(s1.SampleKeyError, match="numbered from 1"):
        s1.estimate_accepted(answered(sample), {**sample.key, "items": items[1:]})


def test_label_audit_names_the_command_that_reads_this_key():
    rows = live()
    key = s1.sample_accepted(parsed(rows), policy(), states(rows), 10).key
    with pytest.raises(ValueError, match="`s1 policy estimate` reads it"):
        check_key(key)


# --- the commands ----------------------------------------------------------------------------


@pytest.fixture
def files(tmp_path):
    rows = live()
    (tmp_path / "live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "states.jsonl").write_text(
        "".join(json.dumps({"dataset": r["dataset"], "item_id": r["item_id"], "state": f"text {r['item_id']}"}) + "\n" for r in rows)
    )
    (tmp_path / "questions.json").write_text(json.dumps({"refund": QUESTION}))
    save_policies([policy()], tmp_path / "policy.json")
    return tmp_path


def sample_args(d, *more):
    return ["policy", "sample", str(d / "live.jsonl"), "--policy", str(d / "policy.json"), "--states", str(d / "states.jsonl"),
            "-o", str(d / "sheet.md"), "-k", str(d / "key.json"), *more]


def test_the_commands_end_to_end(files, capsys):
    assert main(sample_args(files, "--size", "50", "--questions", str(files / "questions.json"))) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["answered"], out["accepted"], out["size"], out["question_shown"]) == (200, 100, 50, True)
    assert out["errors_allowed"] == errors_allowed(50, 100, 0.1) and out["smallest_size"] == smallest_sample(100, 0.1)
    key = json.loads((files / "key.json").read_text())
    form = read_sheet((files / "sheet.md").read_text())
    (files / "sheet.md").write_text(form.fill({x["n"]: x["predicted"] for x in key["items"]}))
    assert main(["policy", "estimate", str(files / "sheet.md"), "--key", str(files / "key.json")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["schema"], report["errors"], report["meets_budget"]) == ("s1-policy-sample/1", 0, True)
    assert len(report["records_sha256"]) == 64


def test_decisions_the_policy_does_not_decide_are_counted_apart(files, capsys):
    with open(files / "live.jsonl", "a") as f:
        for extra in (row(900, 0.99, model_served="m2"), row(901, None, model_served=None), row(902, 0.9, question_id="q-x")):
            f.write(json.dumps(extra) + "\n")
    assert main(sample_args(files, "--size", "5")) == 0
    assert json.loads(capsys.readouterr().out)["not_covered"] == {"no_response": 1, "other_models": {"m2": 1}}


@pytest.mark.parametrize(
    "more, code, message",
    [
        (["--size", "0"], 1, "--size must be from 1 to 10000"),
        (["--size", "101"], 1, "fewer than the 101 to review"),
        (["--alpha", "1"], 1, "--alpha must be at least 1e-12"),
        (["--alpha", "nan"], 1, "--alpha must be at least 1e-12"),
        (["--model", "m9"], 1, "no policy in"),
        (["--fit", "FITS"], 1, "--fit is for a policy tuned on calibrated"),
    ],
)
def test_refusals_write_nothing(files, capsys, more, code, message):
    save_fits([fit()], files / "fits.json")
    before = (files / "live.jsonl").read_bytes()
    more = [str(files / "fits.json") if a == "FITS" else a for a in more]
    assert main(sample_args(files, *more)) == code
    err = capsys.readouterr().err
    assert err.startswith("s1: ") and err.count("\n") == 1 and message in err
    assert not (files / "sheet.md").exists() and not (files / "key.json").exists()
    assert (files / "live.jsonl").read_bytes() == before


@pytest.mark.parametrize("flag, name", [("-o", "states.jsonl"), ("-k", "live.jsonl"), ("-k", "old.json"), ("-o", "dangling"), ("-k", "loop")])
def test_a_path_that_exists_is_never_replaced(files, capsys, flag, name):
    (files / "old.json").write_text("the key of an earlier sheet")
    (files / "dangling").symlink_to(files / "nothing")
    (files / "loop").symlink_to(files / "loop")
    before = {p.name: p.read_bytes() for p in files.iterdir() if p.is_file()}
    listed = sorted(p.name for p in files.iterdir())
    assert main(sample_args(files, "--size", "5", flag, str(files / name))) == 1
    err = capsys.readouterr().err
    assert err.startswith("s1: ") and err.count("\n") == 1 and "already exists" in err
    assert sorted(p.name for p in files.iterdir()) == listed
    assert {p.name: p.read_bytes() for p in files.iterdir() if p.is_file()} == before


@pytest.mark.parametrize("sheet", ["sheet.md", "missing/sheet.md"])
def test_when_the_second_file_cannot_be_made_the_first_is_not_left(files, capsys, sheet):
    (files / "sub").mkdir()
    args = sample_args(files, "--size", "5", "-o", str(files / sheet), "-k", str(files / "sub" / ".." / "sheet.md"))
    assert main(args) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"s1: {files / sheet}") and err.count("\n") == 1  # the one that failed
    assert not (files / "sheet.md").exists()


def test_a_missing_key_asks_for_the_one_written_with_the_sheet(files, capsys):
    assert main(sample_args(files, "--size", "5")) == 0
    capsys.readouterr()
    assert main(["policy", "estimate", str(files / "sheet.md"), "--key", str(files / "kye.json")]) == 1
    assert capsys.readouterr().err == f"s1: secret key not found: {files / 'kye.json'} (scoring needs the key written with this sheet)\n"


def test_both_files_are_for_their_owner_only(files):
    assert main(sample_args(files, "--size", "5")) == 0
    assert [(files / n).stat().st_mode & 0o777 for n in ("sheet.md", "key.json")] == [0o600, 0o600]


def test_an_item_the_fit_used_exits_2(files, capsys):
    f = fit([("live", "t3")])
    save_fits([f], files / "fits.json")
    save_policies([policy(calibrated=True, fit_sha256=f.fit_sha256, threshold=0.7)], files / "policy.json")
    assert main(sample_args(files)) == 1
    assert "pass --fit" in capsys.readouterr().err
    assert main(sample_args(files, "--fit", str(files / "fits.json"))) == 2
    err = capsys.readouterr().err
    assert "line 4: the fit given was fitted on this record's item" in err and "--allow-in-sample" not in err


def test_several_policies_need_a_choice(files, capsys):
    save_policies([policy(), policy(model_served="m2")], files / "policy.json")
    assert main(sample_args(files, "--size", "5")) == 1
    assert "holds 2 policies" in capsys.readouterr().err
    assert main(sample_args(files, "--size", "5", "--model", "m1")) == 0


def test_estimate_names_the_file_at_fault(files, capsys):
    assert main(["policy", "estimate", str(files / "sheet.md"), "--key", str(files / "key.json")]) == 1
    assert "run `s1 policy sample` first" in capsys.readouterr().err
    main(sample_args(files, "--size", "5"))
    capsys.readouterr()
    assert main(["policy", "estimate", str(files / "sheet.md"), "--key", str(files / "key.json")]) == 1
    assert f"{files / 'sheet.md'}: item 1: no answer" in capsys.readouterr().err
    (files / "key.json").write_text("{}")
    assert main(["policy", "estimate", str(files / "sheet.md"), "--key", str(files / "key.json")]) == 1
    assert f"{files / 'key.json'}: not a key from `s1 policy sample`" in capsys.readouterr().err
