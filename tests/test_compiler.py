"""Compiling one question: what is trained on, what the certificate rests on, and what leaves the machine."""

from __future__ import annotations

import dataclasses
import json
import random

import numpy as np
import pytest

from s1ops.contracts.questions import NoulQuestion, question_id
from s1ops.contracts.records import build_record, parse_record, select, state_sha256
from s1ops.improve import compiler, recipe
from s1ops.improve.compiler import CompileError, FeatureTable, near_copies
from s1ops.improve.holdout import HeldOutItemError, check_policies, read_tuned_on
from s1ops.improve.recipe import Trained, train
from s1ops.improve.trainset import TrainedItemError, check_not_trained, load_manifest, save_manifest
from s1ops.ledger.journal import Ledger
from s1ops.ledger.journal import read as journal_read
from s1ops.monitor.backends import CompiledBackend
from s1ops.monitor.runner import BackendError, run_batch
from s1ops.runtime.compiled import CompiledModel, FeatureSpec, TrafficMonitor, load_compiled, text_hashes
from s1ops.runtime.routing import routed_metrics

TOPICS = [
    "refund money back charge card return paid cancel".split(),
    "login password screen frozen crash update install slow".split(),
    "배송 택배 도착 주소 늦어요 포장 기사 송장".split(),
]
FILLER = [a + b for a in ("ka", "lo", "mi", "ne", "pu", "ra", "so", "ti") for b in ("bel", "dor", "fin", "gus", "hap", "jet")]
QUESTIONS = {
    "noul": {"type": "noul", "instructions": "Does the customer ask for money back?"},
    "choice": {"type": "choice", "instructions": "Which team?", "criteria": {"pay": "Payments", "app": None, "배송": "Delivery"}},
    "score": {"type": "score", "instructions": "How urgent?", "criteria": ["can wait", "today", "now"]},
}


def compile_question(*args, **options):
    """With one seed, so a test sees the same model every time; `compiler.compile_question` draws a fresh one."""
    return compiler.compile_question(*args, **{"seed": 0, **options})


@pytest.fixture(autouse=True)
def fixed_draws(monkeypatch) -> None:
    """The fresh seeds, drawn from one sequence in every run, so no test passes or fails by chance."""
    monkeypatch.setattr("secrets.randbelow", random.Random(0).randrange)


def rows(kind: str = "noul", n: int = 320, *, start: int = 0, noise: float = 0.0, seed: int = 5) -> list[dict]:
    r = random.Random(f"{seed}:{start}")
    out = []
    for i in range(start, start + n):
        topic = r.randrange(2 if kind == "noul" else 3)
        words = r.choices(TOPICS[topic], k=4) + r.choices(FILLER, k=8)
        r.shuffle(words)
        if r.random() < noise:
            topic = (topic + 1) % (2 if kind == "noul" else 3)
        label = {"noul": topic == 0, "choice": ["pay", "app", "배송"][topic], "score": topic}[kind]
        out.append({"item_id": f"item-{i}", "state": " ".join(words), "label": label})
    return out


@pytest.fixture(scope="module", params=["noul", "choice", "score"])
def made(request):
    return compile_question(QUESTIONS[request.param], rows(request.param), error_budget=0.1)


@pytest.fixture(scope="module")
def noul():
    return compile_question(QUESTIONS["noul"], rows(), error_budget=0.1)


def _records(result, given: list[dict]) -> list[dict]:
    m = result.model
    return [
        build_record(item_id=r["item_id"], question_id=m.question_id, primitive=m.primitive, model_requested=m.name, model_served=m.name, answer=m.answer(r["state"]), label=r["label"])
        for r in given
        if m.decide(r["state"]).reason != "unfamiliar"
    ]


# --- what comes out --------------------------------------------------------------------------------------


def test_it_learns_the_question(made) -> None:
    kind = made.model.primitive
    fresh = rows(kind, 150, start=5000)
    decided = [(made.model.decide(r["state"]), r["label"]) for r in fresh]
    accepted = [(d, label) for d, label in decided if not d.escalated]
    assert made.summary["certified"] and made.policy.threshold is not None
    assert len(accepted) > 100 and sum(d.predicted != label for d, label in accepted) <= 0.1 * len(accepted)
    assert len(made.data) < 1_000_000


def test_the_file_is_the_model_it_returns(made, tmp_path) -> None:
    made.save(tmp_path / "m.s1c")
    loaded = load_compiled(tmp_path / "m.s1c")
    assert loaded.name == made.model.name == made.policy.model_served == made.manifest.checkpoint == made.summary["model"]
    assert loaded.policy.policy_sha256 == made.policy.policy_sha256 == made.model.decide("refund money").policy_sha256
    assert loaded.answer(rows(made.model.primitive, 1)[0]["state"]) == made.model.answer(rows(made.model.primitive, 1)[0]["state"])


def test_the_policy_is_what_the_tuner_gives_on_the_kept_rows(made) -> None:
    """The certificate counts the finished file's own answers, as `s1 policy tune --certify` would."""
    (group,) = select(made.records).groups
    metrics = routed_metrics(made.policy, group)
    stored = made.policy.metrics_on_split
    assert {k: stored[k] for k in metrics} == metrics and stored["certificate"]["certified"] is True
    assert made.summary["accepted"] == metrics["accepted"] and made.summary["certified_on"] == len(made.records)
    by_item = {r["item_id"]: r for r in rows(made.model.primitive)}
    for r in made.records:
        state = by_item[r["item_id"]]["state"]
        assert r["state_sha256"] == state_sha256(state) and r["label"] == by_item[r["item_id"]]["label"]
        if r["model_served"] is not None:
            answer = made.model.answer(state)
            assert {k: r[k] for k in answer} == answer
        else:
            assert r["error_code"] == "unfamiliar_input" and made.model.decide(state).reason == "unfamiliar"


def test_a_policy_check_takes_it_as_any_policy(noul, tmp_path) -> None:
    (tmp_path / "kept.jsonl").write_text(noul.records_jsonl, encoding="utf-8")
    tuned, _ = read_tuned_on(tmp_path / "kept.jsonl", [noul.policy])
    fresh = [parse_record(r, i) for i, r in enumerate(_records(noul, rows(start=5000, n=150)), start=1)]
    assert check_policies(fresh, [noul.policy], tuned)
    kept = [parse_record(r, i) for i, r in enumerate(noul.records, start=1)]
    with pytest.raises(HeldOutItemError):
        check_policies(kept, [noul.policy], tuned)


def test_the_manifest_refuses_every_item_it_saw(noul, tmp_path) -> None:
    save_manifest(noul.manifest, tmp_path / "manifest.json")
    manifest = load_manifest(tmp_path / "manifest.json")
    assert manifest.trained == {("default", f"item-{i}") for i in range(320)} and manifest.checkpoint == noul.model.name
    key = (noul.model.question_id, noul.model.name, "noul")
    trained = {manifest.checkpoint: manifest.trained}
    for item in ("item-0", noul.records[0]["item_id"]):
        with pytest.raises(TrainedItemError):
            check_not_trained(key, [("default", item)], trained, "x")
    check_not_trained(key, [("default", "item-5000")], trained, "x")


def test_nothing_but_the_question_is_readable_in_the_file(made) -> None:
    text = made.data.decode("utf-8", errors="replace")
    for word in [w for t in TOPICS for w in t if w not in ("배송", "money", "back")] + FILLER + ["item-"]:
        assert word not in text and word not in json.dumps(made.summary), word
    states = {r["state"] for r in rows(made.model.primitive)}
    assert not any(s in made.records_jsonl for s in states)
    assert set(made.model.training) == {
        "recipe", "seed", "labeled", "trained_on", "certified_on", "certify_rows", "unlabeled", "labels", "near_copy_families", "answer_descriptions", "teacher", "helper", "penalty",
        "error_budget", "certify", "certify_share", "refuse_share", "items_sha256", "versions",
    }


# --- the same in, the same out -----------------------------------------------------------------------------


def test_the_same_rows_give_the_same_bytes_in_any_order(noul) -> None:
    shuffled = rows()
    random.Random(1).shuffle(shuffled)
    again = compile_question(NoulQuestion(**QUESTIONS["noul"]), (r for r in shuffled), error_budget=0.1)
    assert again.data == noul.data
    assert dataclasses.replace(again.policy, created_at="") == dataclasses.replace(noul.policy, created_at="")


def test_the_seed_and_the_labels_are_part_of_it(noul) -> None:
    other = compile_question(QUESTIONS["noul"], rows(), error_budget=0.1, seed=1)
    assert other.model.name != noul.model.name
    assert {r["item_id"] for r in other.records} != {r["item_id"] for r in noul.records}


def test_each_compile_draws_a_seed_of_its_own_and_that_seed_repeats_it() -> None:
    a, b = (compiler.compile_question(QUESTIONS["noul"], rows(), error_budget=0.1) for _ in range(2))
    assert a.summary["seed"] == a.model.training["seed"] != b.summary["seed"]
    assert {r["item_id"] for r in a.records} != {r["item_id"] for r in b.records}
    assert compile_question(QUESTIONS["noul"], rows(), error_budget=0.1, seed=a.summary["seed"]).data == a.data


def test_ids_that_sort_by_source_do_not_bend_the_certificate() -> None:
    # A source of 22% of the rows is always answered wrong, and its ids sort first. With the seed fixed at 0
    # the draw keeps none of the first 14 places: 189 of 1,000 such sets were certified at 21.5%; with fresh seeds, none.
    certified = 0
    for trial in range(60):
        r, given = random.Random(trial), []
        for i in range(82):
            wrong, text = r.random() < 0.22, "".join(r.choices("abcdefghijklmnopqrstuvwxyz", k=10))
            given.append({"item_id": f"{'a' if wrong else 'b'}{i:03}", "state": text + "!" * wrong, "label": not wrong})
        certified += compiler.compile_question(QUESTIONS["noul"], given, error_budget=0.215, refuse_share=0).summary["certified"]
    assert certified <= 3


def test_accuracy_counts_an_answer_of_one_half_as_the_policy_does() -> None:
    given = [{"item_id": f"{label}{i}", "state": f"topic{i} word{i}", "label": label} for i in range(20) for label in (True, False)]
    made = compile_question(QUESTIONS["noul"], given, certify_rows=[{"item_id": "z", "state": "topic1 word1", "label": True}], refuse_share=0)
    assert made.records[0]["p"] == 0.5 and made.model.decide("topic1 word1").predicted is True
    assert made.summary["accuracy"] == 1.0


def test_a_teacher_named_by_a_text_is_refused_without_showing_it() -> None:
    text = "Private refund request 4102"
    record = {"schema": "s1-record/1", "dataset": "default", "item_id": "u", "question_id": question_id(NoulQuestion(**QUESTIONS["noul"])), "primitive": "noul", "model_requested": "t", "model_served": text, "p": 0.9}
    with pytest.raises(CompileError, match="^teacher: the model_served on line 1 is not a model name") as e:
        compile_question(QUESTIONS["noul"], rows(), unlabeled=[{"item_id": "u", "state": text}], teacher=[record])
    assert "4102" not in str(e.value)


def test_an_integer_option_is_its_float(noul) -> None:
    a = compile_question(QUESTIONS["noul"], rows(), refuse_share=0)
    b = compile_question(QUESTIONS["noul"], rows(), refuse_share=0.0)
    assert a.data == b.data and a.summary["unfamiliar"] == 0


def test_lint_keys_are_left_out_of_the_question(noul) -> None:
    question = {**QUESTIONS["noul"], "x-s1-lint": {"ignore": ["JL010"]}}
    assert compile_question(question, rows(), error_budget=0.1).data == noul.data


# --- the split ---------------------------------------------------------------------------------------------


def test_near_copies_are_one_family() -> None:
    base = [r["state"] for r in rows(n=60)]
    texts = base + [t + " !!" for t in base[:10]] + [t + " ka" for t in base[10:20]]
    families = near_copies([text_hashes(t) for t in texts])
    assert [families[60 + i] == families[i] for i in range(20)].count(False) == 0
    assert len(set(families[:60])) >= 58


def test_two_copies_of_one_text_are_always_found() -> None:
    """Texts from one template crowd every candidate group, and only neighbours in it are compared."""
    r = random.Random(1)
    texts = list(dict.fromkeys(f"{r.randrange(10**6)} {r.choice(FILLER)} card payment" for _ in range(1500)))
    order = r.sample(range(2 * len(texts)), 2 * len(texts))
    families = dict(zip(order, near_copies([text_hashes((texts * 2)[i]) for i in order])))
    assert all(families[i] == families[i + len(texts)] for i in range(len(texts)))


def test_the_model_does_not_hang_on_the_rows_it_is_certified_on() -> None:
    """Not on their texts, copies of training rows or not, and not on their labels."""
    given, live, pool = rows(n=200), _live(), [{k: r[k] for k in ("item_id", "state")} for r in rows(n=60, start=900)]
    taught = _taught("noul", pool)
    before = compile_question(QUESTIONS["noul"], given, certify_rows=live, unlabeled=pool, teacher=taught)
    kept = {r["item_id"] for r in before.records}
    others = [*given, *pool]
    changed = [{**r, "state": others[i]["state"].upper(), "label": not r["label"]} if r["item_id"] in kept else r for i, r in enumerate(live)]
    after = compile_question(QUESTIONS["noul"], given, certify_rows=changed, unlabeled=pool, teacher=taught)
    assert after.summary["trained_on"] == 200 and {r["item_id"] for r in after.records} == kept
    for r in rows(n=20, start=5000):
        a, b = before.model.decide(r["state"]), after.model.decide(r["state"])
        assert (a.answer, a.familiarity) == (b.answer, b.familiarity)


def _repeating(n: int, seed: int, item: str) -> list[dict]:
    """Easy texts, and 40% from 250 repeated ones whose label is a coin toss the model cannot read."""
    words, r = random.Random(99), random.Random(seed)
    texts = [" ".join("".join(words.choices("abcdefghijklmnopqrstuvwxyz", k=6)) for _ in range(2)) for _ in range(250)]
    out = []
    for i, row in enumerate(rows(n=n, start=seed * 10_000)):
        if r.random() < 0.4:
            row = {"state": r.choice(texts), "label": r.random() < 0.5}
            row["state"] += "!" * row["label"]
        out.append({**row, "item_id": f"{item}{i}"})
    return out


@pytest.mark.parametrize("live", [False, True])
def test_the_certificate_counts_the_texts_the_model_has_met(live) -> None:
    result = compile_question(QUESTIONS["noul"], _repeating(1200, 1, "t"), certify_rows=_repeating(500, 2, "l") if live else None)
    traffic, wrong = TrafficMonitor(result.model), []
    for r in _repeating(1500, 3, "f"):
        d = result.model.decide(r["state"])
        assert not traffic.update(d)
        if not d.escalated:
            wrong.append(d.predicted != r["label"])
    assert not wrong or np.mean(wrong) <= 0.05


@pytest.mark.parametrize("live", [False, True])
def test_a_text_repeated_very_often_is_certified_on_as_often(live) -> None:
    """More than half of the texts are one, and its label is close to a coin toss: a certificate without it would
    promise 5% where every second accepted answer to it is wrong."""
    def drawn(n: int, seed: int, item: str) -> list[dict]:
        r = random.Random(seed)
        return [
            {"item_id": f"{item}{i}", "state": "thank you for the message" + "!" * r.randint(1, 3), "label": r.random() < 0.6} if r.random() < 0.55 else {**row, "item_id": f"{item}{i}"}
            for i, row in enumerate(rows(n=n, start=seed * 1000))
        ]

    result = compile_question(QUESTIONS["noul"], drawn(600, 1, "t"), certify_rows=drawn(400, 2, "l") if live else None)
    repeated = {r["item_id"] for r in [*drawn(600, 1, "t"), *drawn(400, 2, "l")] if r["state"].startswith("thank")}
    share = np.mean([r["item_id"] in repeated for r in result.records])
    assert 0.45 < share < 0.65
    fresh = drawn(600, 4, "f")  # the monitor may raise a false alarm on 1 draw in 100, and does on 3
    accepted = [(d.predicted, r["label"]) for r in fresh if not (d := result.model.decide(r["state"])).escalated]
    assert not accepted or np.mean([a != b for a, b in accepted]) <= 0.08
    traffic = TrafficMonitor(result.model)
    assert not any([traffic.update(result.model.decide(r["state"])) for r in fresh])


def test_every_row_has_the_same_chance_to_be_drawn() -> None:
    rng = np.random.default_rng(0)
    times = sum(compiler._drawn(10, 0.2, rng).astype(int) for _ in range(5000))
    assert times.sum() == 10_000 and np.abs(times - 1000).max() < 150
    assert [int(compiler._drawn(n, 0.2, rng).sum()) for n in (1, 4, 5, 15, 160)] == [0, 0, 1, 3, 32]


def test_copies_of_one_text_cannot_be_calibrated() -> None:
    same = [{"item_id": i, "state": "refund money back please", "label": i % 2 == 0} for i in range(40)]
    with pytest.raises(CompileError, match="too few different texts"):
        compile_question(QUESTIONS["noul"], same)


def test_no_family_is_split_between_folds() -> None:
    families = np.array([0, 0, 0, 3, 4, 5, 5, 7, 8, 9, 10, 11])
    folds = compiler._folds(families, 4, np.random.default_rng(0))
    assert all(len(set(folds[families == f])) == 1 for f in set(families)) and set(folds) == {0, 1, 2, 3}


def test_only_so_many_labels_are_kept() -> None:
    assert [compiler.kept_at_most(b) for b in (0.5, 0.075, 0.05, 0.01)] == [2000, 2000, 3000, 15000]


def test_the_rest_trains(monkeypatch) -> None:
    monkeypatch.setattr(compiler, "kept_at_most", lambda budget: 100)
    result = compile_question(QUESTIONS["noul"], rows(), error_budget=0.1)
    assert result.summary["certified_on"] == 100 and result.summary["trained_on"] == 220


# --- certified on live texts -------------------------------------------------------------------------------------


def _live(kind: str = "noul", n: int = 160) -> list[dict]:
    return rows(kind, n, start=8000)


@pytest.mark.parametrize("kind", ["noul", "choice"])
def test_the_certificate_is_given_on_the_live_rows_alone(kind, monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(compiler, "train", lambda X, Y, **kw: seen.append(len(Y)) or train(X, Y, **kw))
    given, live = rows(kind, 200), _live(kind)
    result = compile_question(QUESTIONS[kind], given, certify_rows=live, error_budget=0.1)
    assert result.summary["trained_on"] == 200 and max(seen) == 200 + (3 if kind == "choice" else 0)
    kept = {r["item_id"] for r in result.records}
    assert kept < {r["item_id"] for r in live} and len(kept) == result.summary["certified_on"] == 128
    assert result.summary["certify_rows"] == 160 and result.summary["certified"]
    assert result.manifest.trained == {("default", r["item_id"]) for r in given + live}
    assert compile_question(QUESTIONS[kind], given[::-1], certify_rows=live[::-1], error_budget=0.1).data == result.data


def test_live_rows_correct_the_mix_of_answers() -> None:
    """Trained on as many of each, and live texts are mostly of one: the calibration follows the live ones."""
    r = random.Random(0)
    given = [{**row, "label": r.random() < 0.5} for row in rows(n=300)]  # the words say nothing
    live = [{**row, "label": r.random() < 0.9} for row in _live(n=400)]
    text = rows(n=1, start=9900)[0]["state"]
    assert abs(compile_question(QUESTIONS["noul"], given).model.answer(text)["p"] - 0.5) < 0.15
    assert compile_question(QUESTIONS["noul"], given, certify_rows=live).model.answer(text)["p"] == pytest.approx(0.82, abs=0.07)  # (72 + 10) of (80 + 20)


def test_the_mix_shift_is_the_ratio_of_the_shares() -> None:
    before = np.repeat([0, 1, 2], [499, 299, 199])
    same = compiler._mix_shift(before, np.repeat([0, 1, 2], [50, 30, 20]), 3, "choice")
    assert same == pytest.approx([0, 0, 0], abs=1e-9)
    moved = compiler._mix_shift(before, np.repeat([0, 1, 2], [20_000, 30_000, 50_000]), 3, "choice")
    assert moved == pytest.approx(np.log([0.2 / 0.5, 0.3 / 0.3, 0.5 / 0.2]), abs=0.01)
    few = compiler._mix_shift(before, np.array([2]), 3, "choice")
    assert np.abs(few).max() < 0.15  # one row says next to nothing
    assert compiler._mix_shift(np.repeat([0, 1], [499, 499]), np.repeat([0, 1], [100, 900]), 2, "noul") == pytest.approx([np.log(910 / 110)])


@pytest.mark.parametrize(
    ("live", "message"),
    [
        (lambda: [{**_live()[0], "label": None}], "row 1 has no label; leaving some out"),
        (lambda: [_live()[0], rows()[0]], "row 2 is the same item as one of the other rows"),
        (lambda: [{**_live()[0], "label": "yes"}], "row 1: "),
        (lambda: [{"item_id": "x"}], "row 1 is missing"),
        (lambda: [], "no row asks this question"),
        (lambda: [{**_live()[0], "questions": ["refund"]}], "row 1: has 'questions'; pass name"),
    ],
)
def test_live_rows_it_cannot_use_are_refused(live, message) -> None:
    with pytest.raises(CompileError, match="certify_rows: .*" + message):
        compile_question(QUESTIONS["noul"], rows(n=40), certify_rows=live())


# --- a certificate that cannot be given ------------------------------------------------------------------------


def test_what_cannot_be_certified_escalates_everything() -> None:
    result = compile_question(QUESTIONS["noul"], rows(n=60), error_budget=0.02)
    assert result.policy.threshold is None and result.summary["certified"] is False and result.summary["accepted"] == 0
    needed = result.summary["labels_needed"]
    nearest = result.policy.metrics_on_split["certificate"]["nearest"]
    assert needed == (None if nearest is None else pytest.approx(nearest["records_needed"] / 0.8 * result.summary["certified_on"] / (result.summary["certified_on"] - result.summary["unfamiliar"]), abs=1))  # a fifth calibrates
    assert "The least that can ever do" in result.summary["note"] if needed is None else needed > 24
    d = result.model.decide(rows(n=1)[0]["state"])
    assert (d.action, d.reason) == ("ESCALATE", "unsure") and d.answer is not None


def test_the_labels_needed_count_the_ones_that_calibrate() -> None:
    result = compile_question(QUESTIONS["noul"], rows(n=300), certify_rows=_live(n=60), error_budget=0.03)
    nearest = result.policy.metrics_on_split["certificate"]["nearest"]
    assert result.summary["labels_needed"] * 0.8 == pytest.approx(nearest["records_needed"], abs=1)


def test_the_labels_needed_count_the_ones_it_does_not_answer() -> None:
    strange = [{"item_id": f"s{i}", "state": f"Der schnelle braune Fuchs springt {i}", "label": False} for i in range(60)]
    result = compile_question(QUESTIONS["noul"], rows(n=300), certify_rows=[*_live(n=60), *strange], error_budget=0.03)
    shown, nearest = result.summary, result.policy.metrics_on_split["certificate"]["nearest"]
    assert shown["unfamiliar"] > 30
    assert shown["labels_needed"] * 0.8 * (1 - shown["unfamiliar"] / shown["certified_on"]) == pytest.approx(nearest["records_needed"], abs=1)


def test_the_labels_to_train_on_are_counted_apart_from_the_live_ones() -> None:
    with pytest.raises(CompileError, match="at least 20 labeled rows .* got 19 beside the ones to certify on"):
        compile_question(QUESTIONS["noul"], rows(n=19), certify_rows=_live())


def test_random_labels_are_not_certified() -> None:
    r = random.Random(3)
    given = [{**row, "label": r.random() < 0.5} for row in rows()]
    result = compile_question(QUESTIONS["noul"], given, error_budget=0.1)
    assert result.policy.threshold is None and result.summary["accuracy"] < 0.65


def test_a_strange_text_is_unfamiliar(made) -> None:
    for text in ("Der schnelle braune Fuchs springt", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 𝔱𝔢𝔵𝔱", "1029384756"):
        assert made.model.decide(text).reason == "unfamiliar"
    ordinary = [made.model.decide(r["state"]).reason for r in rows(made.model.primitive, 200, start=5000)]
    assert ordinary.count("unfamiliar") <= 10


# --- rows ----------------------------------------------------------------------------------------------------------


def test_unlabeled_rows_are_listed_and_not_learned_from() -> None:
    more = [{"item_id": f"more-{i}", "state": "완전히 다른 이야기 " + r["state"]} for i, r in enumerate(rows(n=50, start=900))]
    given = rows()
    blank = {**given[3], "item_id": "blank", "label": None}
    result = compile_question(QUESTIONS["noul"], [*given, blank], unlabeled=more, error_budget=0.1)
    assert result.summary["unlabeled"] == 51 and result.summary["labeled"] == 320
    assert {i for _, i in result.manifest.inherited_items} == {"blank", *(r["item_id"] for r in more)}
    without = compile_question(QUESTIONS["noul"], given, error_budget=0.1)
    strange = "완전히 다른 이야기 " + rows(n=1, start=3000)[0]["state"]
    assert result.model.familiarity(strange) > 0.05 > without.model.familiarity(strange)


def test_labels_by_question_name() -> None:
    given = [{"item_id": r["item_id"], "state": r["state"], "labels": {"refund": r["label"], "other": "x"}} for r in rows(n=60)]
    result = compile_question(QUESTIONS["noul"], given, name="refund")
    assert result.data == compile_question(QUESTIONS["noul"], rows(n=60)).data
    with pytest.raises(CompileError, match="row 1: has 'labels' by question name; pass name"):
        compile_question(QUESTIONS["noul"], given)


def test_structured_states() -> None:
    given = [{**r, "state": {"subject": r["state"], "tags": ["a", i % 3]}} for i, r in enumerate(rows())]
    result = compile_question(QUESTIONS["noul"], given, error_budget=0.1)
    d = result.model.decide({"tags": ["a", 1], "subject": rows(n=1, start=7000)[0]["state"]})
    assert d.answer is not None and result.summary["certified"]


def test_an_answer_no_label_names_is_reported() -> None:
    given = [r for r in rows("choice", 200) if r["label"] != "배송"]
    result = compile_question(QUESTIONS["choice"], given, error_budget=0.2)
    assert result.summary["answers_never_trained"] == ["배송"] and result.model.training["labels"]["배송"] == 0
    assert result.model.answer(given[0]["state"])["probabilities"]["배송"] < 0.1


SECRET = "secret words nobody may repeat"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r[:19], "at least 20 labeled rows"),
        (lambda r: [{**x, "label": True} for x in r], "only one label"),
        (lambda r: [{**r[0], "label": "yes"}, *r[1:]], "row 1: "),
        (lambda r: [r[0], {**r[1], "label": 1}, *r[2:]], "row 2: "),
        (lambda r: [{**r[0], "labels": {}}, *r[1:]], "not both"),
        (lambda r: [*r, r[0]], "same item"),
        (lambda r: [{**r[0], "state": "?!"}, *r[1:]], "hold no text"),
        (lambda r: [{**r[0], "state": SECRET + "\ud800"}, *r[1:]], "surrogate"),
        (lambda r: [{**r[0], "state": 5}, *r[1:]], "row 1: "),
        (lambda r: [{"state": SECRET}, *r[1:]], "missing 'item_id'"),
    ],
)
def test_rows_it_cannot_use_are_refused(change, message) -> None:
    given = [{**r, "state": f"{SECRET} {r['state']}"} for r in rows(n=40)]
    with pytest.raises(ValueError, match=message) as e:
        compile_question(QUESTIONS["noul"], change(given))
    assert "secret" not in str(e.value)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"error_budget": 0}, "error_budget must be"),
        ({"error_budget": 1.0}, "error_budget must be"),
        ({"error_budget": float("nan")}, "error_budget must be"),
        ({"certify": 0.4}, "certify must be"),
        ({"certify": True}, "certify must be"),
        ({"certify_share": 0.95}, "certify_share must be"),
        ({"refuse_share": -0.1}, "refuse_share must be"),
        ({"seed": -1}, "seed must be"),
        ({"source_sha256": "bogus"}, "source_sha256 must be"),
        ({"source_sha256": "A" * 64}, "source_sha256 must be"),
        ({"seed": 1.0}, "seed must be"),
        ({"max_bytes": 0}, "max_bytes must be"),
        ({"max_bytes": 1000}, "max_bytes is too small"),
        ({"features": FeatureSpec(char_min=3, char_max=2)}, "char_min is over"),
        ({"features": FeatureSpec(char_max=9)}, "char_max"),
        ({"features": None}, "features must be a FeatureSpec, got NoneType"),
        ({"teacher": [{"item_id": 1}]}, "teacher: line 1: .*schema"),
        ({"unlabeled": [{"item_id": "item-3", "state": "x"}]}, "unlabeled: row 1 is the same item"),
        ({"unlabeled": [{"item_id": "u"}]}, "unlabeled: row 1 is missing"),
    ],
)
def test_options_it_cannot_use_are_refused(options, message) -> None:
    with pytest.raises(CompileError, match=message):
        compile_question(QUESTIONS["noul"], rows(n=40), **options)


def test_rows_that_are_no_states_are_refused() -> None:
    given = rows(n=40)
    with pytest.raises(CompileError, match="row 41 is the same item as row 1"):
        compile_question(QUESTIONS["noul"], [*given, given[0]])


def test_a_row_of_another_question_is_not_read() -> None:
    other = [{**r, "item_id": f"o{i}", "label": "pay", "questions": ["team"]} for i, r in enumerate(rows(n=10, start=700))]
    given, live = [{**r, "questions": ["refund", "team"]} for r in rows(n=40)], _live(n=40)
    plain = compile_question(QUESTIONS["noul"], rows(n=40), certify_rows=live)
    assert compile_question(QUESTIONS["noul"], [*other[:5], *given], certify_rows=[*other[5:], *live], name="refund").data == plain.data
    with pytest.raises(CompileError, match="certify_rows: no row asks this question"):
        compile_question(QUESTIONS["noul"], given, certify_rows=other, name="refund")
    with pytest.raises(CompileError, match="certify_rows: row 6 has no label"):
        compile_question(QUESTIONS["noul"], given, certify_rows=[*other[:5], {**live[0], "label": None}], name="refund")
    for bad, message in (("refund", "must be a list"), ([], "must not be empty"), (["refund", "refund"], "duplicate question")):
        with pytest.raises(CompileError, match=f"certify_rows: row 1: .*{message}"):
            compile_question(QUESTIONS["noul"], given, certify_rows=[{**live[0], "questions": bad}, *live[1:]], name="refund")


def test_one_row_to_certify_on_is_kept_and_certifies_nothing() -> None:
    result = compile_question(QUESTIONS["noul"], rows(n=40), certify_rows=_live(n=1))
    assert result.summary["certify_rows"] == result.summary["certified_on"] == 1 and not result.summary["certified"]


@pytest.mark.parametrize(
    "question",
    [{"type": "noul"}, {"type": "choice", "instructions": "x", "criteria": {"only": None}}, {"type": "choice", "instructions": "x", "criteria": {"a": None, "": None}}, {"type": "score", "instructions": "x", "criteria": []}, {"type": "noul", "instructions": "\ud800"}],
)
def test_a_question_it_cannot_compile_is_refused(question) -> None:
    with pytest.raises(CompileError):
        compile_question(question, rows(n=40))


# --- the recipe -----------------------------------------------------------------------------------------------------


def _problem(n: int = 60):
    given = rows("choice", n)
    hashes = [text_hashes(r["state"]) for r in given]
    Y = np.eye(3)[[["pay", "app", "배송"].index(r["label"]) for r in given]]
    return FeatureTable.of(hashes, 14).matrix(hashes), Y, np.linspace(0.5, 2, n)


def _objective(X, Y, weight, trained, penalty: float) -> float:
    S = X @ trained.table + trained.bias
    loss = Y * np.maximum(0, 1 - S) ** 2 + (1 - Y) * np.maximum(0, 1 + S) ** 2
    return float((weight[:, None] * loss).sum() + 0.5 * penalty * (trained.table**2).sum())


def test_the_solver_is_near_the_best_table(monkeypatch) -> None:
    X, Y, weight = _problem()
    Y[-20:] = 0.7 * Y[-20:] + 0.1  # a teacher's
    kw = dict(primitive="choice", weight=weight, directions=None, seed=0)
    quick = train(X, Y, penalties=(3.0, 0.3), **kw)
    monkeypatch.setattr(recipe, "_NEWTON", 100)
    monkeypatch.setattr(recipe, "_CONJUGATE", 100)
    exact = train(X, Y, penalties=(3.0, 0.3), **kw)
    for a, b, penalty in zip(quick, exact, (3.0, 0.3)):
        best = _objective(X, Y, weight, b, penalty)
        assert best <= _objective(X, Y, weight, a, penalty) < 1.02 * best
        nudged = Trained(b.table * 1.01, 3, b.bias)
        assert _objective(X, Y, weight, nudged, penalty) > best


def test_an_answer_against_the_rest_is_a_problem_of_its_own(monkeypatch) -> None:
    X, Y, weight = _problem()
    kw = dict(primitive="choice", weight=weight, directions=None, seed=0, penalties=(0.3,))
    (together,) = train(X, Y, **kw)
    monkeypatch.setattr(recipe, "_TOGETHER", 1)
    (alone,) = train(X, Y, **kw)
    assert compiler._apply(alone, X) == pytest.approx(compiler._apply(together, X), abs=0.05)


def test_directions_come_from_texts_alone() -> None:
    X, *_ = _problem(80)
    V = recipe.learn_directions(X, 0)
    assert V.shape == (X.shape[1], 79) or V.shape[1] <= 150
    assert float(((X @ V) ** 2).sum(axis=1).mean()) == pytest.approx(1, rel=1e-3)
    assert recipe.learn_directions(X[:49], 0) is None
    known = np.random.default_rng(0).normal(size=(80, 4))
    both = recipe.learn_directions(X, 0, known)
    assert both.shape[1] == V.shape[1] + 4 and (both[:, :-4] == V).all()
    told = X @ both[:, -4:]
    assert min(np.corrcoef(told[:, i], known[:, i])[0, 1] for i in range(4)) > 0.7


def _topics(texts: list[str]) -> np.ndarray:
    """A helper that knows what the words are about."""
    return np.array([[sum(w in t for w in topic) for topic in TOPICS] for t in texts], dtype=float)


def _accuracy(result, fresh: list[dict]) -> float:
    return float(np.mean([(result.model.scores(r["state"])[0] > 0) == r["label"] for r in fresh]))


def test_a_helper_is_asked_once_and_helps() -> None:
    given, fresh = rows(n=24), rows(n=300, start=5000)
    pool = [{k: r[k] for k in ("item_id", "state")} for r in rows(n=300, start=900)]
    asked = []

    def helper(texts):
        asked.append(texts)
        return _topics(texts)

    helped = compile_question(QUESTIONS["noul"], given, unlabeled=pool, helper=helper, seed=3)
    alone = compile_question(QUESTIONS["noul"], given, seed=3)  # one of the draws that are not enough alone
    assert len(asked) == 1 and len(asked[0]) == 300 + helped.summary["trained_on"]
    assert not {given[int(r["item_id"].split("-")[1])]["state"] for r in helped.records} & set(asked[0])  # none kept for the certificate
    assert helped.model.training["helper"] is True and alone.model.training["helper"] is False
    assert _accuracy(helped, fresh) > max(0.9, _accuracy(alone, fresh))


@pytest.mark.parametrize(
    "answer",
    [lambda t: None, lambda t: np.ones(len(t)), lambda t: np.ones((len(t) - 1, 3)), lambda t: np.full((len(t), 3), np.nan), lambda t: [["a"]] * len(t), lambda t: np.ones((len(t), 0))],
)
def test_a_helper_that_gives_no_vectors_is_refused(answer) -> None:
    with pytest.raises(CompileError, match="helper must return one row of finite numbers"):
        compile_question(QUESTIONS["noul"], rows(n=100), helper=answer)


def test_with_many_labels_the_penalty_is_chosen(monkeypatch) -> None:
    monkeypatch.setattr(compiler, "FEW_LABELS", 50)
    r = random.Random(0)
    noisy = [{**row, "label": row["label"] if r.random() < 0.6 else not row["label"]} for row in rows(n=300)]
    chosen = compile_question(QUESTIONS["noul"], noisy).model.training["penalty"]
    assert chosen == 3.0 and compile_question(QUESTIONS["noul"], rows(n=300)).model.training["penalty"] < 3.0
    monkeypatch.setattr(compiler, "_MANY_LABELS", 100)  # one fold held out
    assert compile_question(QUESTIONS["noul"], rows(n=300), error_budget=0.1).summary["certified"]


def test_the_matrix_is_what_the_runtime_sums(noul) -> None:
    """Before its table is rounded, a trained model scores a text as the file does."""
    seen = {}

    def spy(X, Y, **kw):
        made = train(X, Y, **kw)
        seen["trained"], seen["X"] = made[-1], X
        return made

    mp = pytest.MonkeyPatch()
    with mp.context() as m:
        m.setattr(compiler, "train", spy)
        result = compile_question(QUESTIONS["noul"], rows(), error_budget=0.1)
    assert result.data == noul.data
    kept = {r["item_id"] for r in result.records}
    texts = [r["state"] for r in sorted(rows(), key=lambda r: r["item_id"]) if r["item_id"] not in kept]
    exact = compiler._apply(seen["trained"], seen["X"])[:, 0]
    assert [result.model.scores(t)[0] for t in texts] == pytest.approx(exact.tolist(), abs=0.05)


def test_a_recipe_with_an_embedding_and_dense_layers_fits_the_file(monkeypatch) -> None:
    def mixed(X, Y, *, seed, **kw):
        base = train(X, Y, seed=seed, **kw)[-1]
        rng = np.random.default_rng(seed)
        extra = rng.normal(size=(X.shape[1], 4)) * 0.1
        layers = ((rng.normal(size=(4, 6)), np.zeros(6)), (rng.normal(size=(6, Y.shape[1])) * 0.01, np.zeros(Y.shape[1])))
        return [Trained(np.hstack([base.table, extra]), base.linear, base.bias, layers)]

    monkeypatch.setattr(compiler, "train", mixed)
    result = compile_question(QUESTIONS["choice"], rows("choice"), error_budget=0.1)
    assert result.summary["certified"] and CompiledModel(result.data).name == result.model.name


def test_a_file_stays_within_its_limit() -> None:
    small = compile_question(QUESTIONS["choice"], rows("choice", 200), max_bytes=300_000)
    assert len(small.data) <= 300_000


@pytest.mark.parametrize("kind", ["noul", "choice"])
def test_what_the_recipe_is_given(kind, monkeypatch) -> None:
    """Labeled rows, then a choice's descriptions, then the teacher's; no row twice, none kept for the certificate, but a teacher's answer to a copy of one."""
    calls = []

    def spy(X, Y, **kw):
        calls.append((X, Y, kw))
        return train(X, Y, **kw)

    monkeypatch.setattr(compiler, "train", spy)
    given = rows(kind, 100)
    pool = [{"item_id": f"u{i}", "state": r["state"]} for i, r in enumerate(rows(kind, 40, start=900))]
    pool.append({"item_id": "copy", "state": "placeholder"})
    first = compile_question(QUESTIONS[kind], given, unlabeled=pool)
    kept_state = next(r["state"] for r in given if r["item_id"] == first.records[0]["item_id"])
    pool[-1] = {"item_id": "copy", "state": kept_state.upper()}
    calls.clear()
    result = compile_question(QUESTIONS[kind], given, unlabeled=pool, teacher=_taught(kind, pool[:30] + pool[-1:]))
    assert {r["item_id"] for r in result.records} == {r["item_id"] for r in first.records}
    X, Y, kw = calls[-1]
    n, options = result.summary["trained_on"], 3 if kind == "choice" else 0
    assert len(calls) == 6 and X.shape[0] == len(Y) == n + options + 31
    assert kw["weight"].tolist() == [1.0] * n + [recipe.OPTION_WEIGHT] * options + [recipe.TEACHER_WEIGHT] * 31
    assert kw["directions"] is None and kw["penalties"] == (0.3,)
    assert np.asarray(X.multiply(X).sum(axis=1)).ravel() == pytest.approx(1)
    assert set(np.unique(Y[: n + options])) <= {0.0, 1.0} and 0 < Y[-1].min() < 1
    assert sum(c[0].shape[0] < X.shape[0] for c in calls[:-1]) == 5
    assert result.summary["teacher"] == {"model": "open-1", "rows": 31} == result.model.training["teacher"]


def _taught(kind: str, given: list[dict], *, model: str = "open-1", question: dict | None = None) -> list[dict]:
    classes = {"noul": None, "choice": ["pay", "app", "배송"]}[kind]
    out = []
    for r in given:
        answer = {"p": 0.75} if classes is None else {"choice": "app", "confidence": 0.6, "probabilities": dict(zip(reversed(classes), (0.1, 0.6, 0.3)))}
        out.append(build_record(item_id=str(r["item_id"]), question_id=question_id(question or QUESTIONS[kind]), primitive=kind, model_requested=model, model_served=model, answer=answer))
    return out


def test_a_teacher_adds_what_the_labels_lack() -> None:
    given = rows(n=24)
    pool = [{"item_id": f"u{i}", "state": r["state"], "topic": r["label"]} for i, r in enumerate(rows(n=300, start=900))]
    taught = [
        build_record(item_id=r["item_id"], question_id=question_id(QUESTIONS["noul"]), primitive="noul", model_requested="open-1", model_served="open-1", answer={"p": 0.95 if r["topic"] else 0.05})
        for r in pool
    ]
    pool = [{k: r[k] for k in ("item_id", "state")} for r in pool]
    fresh = rows(n=200, start=5000)

    alone, helped = (compile_question(QUESTIONS["noul"], given, unlabeled=pool, teacher=t) for t in ((), taught))
    assert _accuracy(helped, fresh) > 0.95 and _accuracy(helped, fresh) >= _accuracy(alone, fresh)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: [*t, *_taught("noul", [{"item_id": "nobody"}])], r"item \('default', 'nobody'\), which no row holds"),
        (lambda t: [*t, t[0]], "is answered twice"),
        (lambda t: [{**t[0], "state_sha256": state_sha256("another text")}, *t[1:]], r"line 1 answered another text of item \('default', 'u0'\)"),
        (lambda t: [*t[1:], {**t[0], "model_served": "open-2"}], "more than one model: open-1 and open-2"),
        (lambda t: _taught("noul", [{"item_id": "u0"}], question={"type": "noul", "instructions": "else?"}), "answers another question"),
    ],
)
def test_a_teacher_it_cannot_use_is_refused(change, message) -> None:
    pool = [{"item_id": f"u{i}", "state": r["state"]} for i, r in enumerate(rows(n=5, start=900))]
    with pytest.raises(CompileError, match="teacher: .*" + message):
        compile_question(QUESTIONS["noul"], rows(n=40), unlabeled=pool, teacher=change(_taught("noul", pool)))


def test_a_teachers_records_are_read_one_at_a_time() -> None:
    def records():
        yield from _taught("noul", [{"item_id": "nobody"}])
        raise AssertionError("read past the record it refuses")

    with pytest.raises(CompileError, match="which no row holds"):
        compile_question(QUESTIONS["noul"], rows(n=40), teacher=records())


def test_a_teachers_word_on_a_labeled_or_unanswered_row_changes_nothing() -> None:
    failed = build_record(item_id="u", question_id=question_id(QUESTIONS["noul"]), primitive="noul", model_requested="open-1", model_served=None, error_code="timeout")
    plain = compile_question(QUESTIONS["noul"], rows(n=40))
    assert compile_question(QUESTIONS["noul"], rows(n=40), teacher=[*_taught("noul", rows(n=40)), failed]).data == plain.data


# --- pairs of records ---------------------------------------------------------------------------------------------------


def _people(n: int, start: int = 0) -> list[dict]:
    r = random.Random(f"people:{start}")
    out = []
    for i in range(start, start + n):
        a = {"name": " ".join(r.choices(FILLER, k=2)), "street": f"{r.randint(1, 99)} {r.choice(FILLER)}", "zip": str(r.randint(10000, 99999)), "phone": None if r.random() < 0.2 else r.randint(10**6, 10**7)}
        same = r.random() < 0.5
        b = dict(a) if same else {**a, "name": " ".join(r.choices(FILLER, k=2)), "zip": str(r.randint(10000, 99999)), "phone": r.randint(10**6, 10**7)}
        if same:
            at = r.randrange(len(b["name"]))
            b["name"] = b["name"][:at] + "x" + b["name"][at + 1 :]
        out.append({"item_id": f"p{i}", "state": {"left": a, "right": b}, "label": same})
    return out


def test_two_records_are_compared_field_by_field() -> None:
    question = {"type": "noul", "instructions": "Are these the same person?"}
    result = compile_question(question, _people(300), error_budget=0.1)
    assert result.summary["pair_fields"] == 4 and result.summary["certified"]
    decided = [(result.model.decide(r["state"]), r["label"]) for r in _people(200, start=5000)]
    accepted = [d.predicted == label for d, label in decided if not d.escalated]
    assert len(accepted) > 150 and np.mean(accepted) > 0.95
    assert result.model.decide("some text").reason == "unfamiliar"
    for name in ("street", "phone"):
        assert name.encode() not in result.data
    mixed = [*_people(299), {"item_id": "t", "state": "just a text", "label": True}]
    assert "pair_fields" not in compile_question(question, mixed).summary


def test_the_rows_of_the_certificate_do_not_choose_the_fields() -> None:
    question, given, live = {"type": "noul", "instructions": "Are these the same person?"}, _people(120), _people(120, start=5000)
    before = compile_question(question, given, certify_rows=live)
    kept = {r["item_id"] for r in before.records}
    at = next(i for i, r in enumerate(live) if r["item_id"] in kept)
    sides = live[at]["state"]
    state = _people(1, start=9000)[0]["state"]
    for other in ({k: {**v, "extra": "q"} for k, v in sides.items()}, "just a text"):
        after = compile_question(question, given, certify_rows=[*live[:at], {**live[at], "state": other}, *live[at + 1 :]])
        assert after.summary["pair_fields"] == 4 and after.model.answer(state) == before.model.answer(state)
    everything = compile_question(question, given, certify_rows=[*live[:60], *({**r, "state": "just a text"} for r in live[60:])])
    assert everything.summary["pair_fields"] == 4 and everything.summary["unfamiliar"] > 30


# --- as a backend -----------------------------------------------------------------------------------------------------


def _run(result, states, tmp_path, question=None):
    with Ledger(tmp_path / "l.jsonl", cap_usd=0.01) as ledger:
        out = run_batch(states, {"q": question or QUESTIONS[result.model.primitive]}, backend=CompiledBackend(result.model), ledger=ledger, model_requested=result.model.name)
    return out, journal_read(tmp_path / "l.jsonl").spent_usd


def test_a_probe_with_a_compiled_model(made, tmp_path) -> None:
    states = [*rows(made.model.primitive, 5, start=6000), {"item_id": "odd", "state": "Der schnelle braune Fuchs", "label": None}, {"item_id": "long", "state": rows(made.model.primitive, 1)[0]["state"] * 20_000}]
    out, spent = _run(made, states, tmp_path)
    assert spent == 0 and [r["model_served"] for r in out] == [made.model.name] * 5 + [None, None]  # the last far too long, and still free
    assert out[5]["error_code"] == out[6]["error_code"] == "unfamiliar_input" and "state" not in out[5]
    for r, s in zip(out[:5], states):
        answer = made.model.answer(s["state"])
        assert {k: r[k] for k in answer} == answer and r["latency_ms"] >= 0
        parse_record(r)


def test_the_backend_answers_no_other_question(noul, tmp_path) -> None:
    other = {"type": "noul", "instructions": "Does the customer ask for money back"}
    with pytest.raises(ValueError, match=f"answers only the question {noul.model.question_id}.*{question_id(other)}"):
        _run(noul, rows(n=1), tmp_path, other)
    with pytest.raises(ValueError, match="answers only"):
        CompiledBackend(noul.model).infer("x", NoulQuestion(**other), model_requested="m")
    with pytest.raises(BackendError) as e:
        CompiledBackend(noul.model).infer("Der schnelle braune Fuchs", NoulQuestion(**QUESTIONS["noul"]), model_requested="m")
    assert (e.value.error_code, e.value.sent, e.value.retryable) == ("unfamiliar_input", False, False) and "Fuchs" not in str(e.value)


def test_the_backend_knows_its_batch(noul) -> None:
    question = NoulQuestion(**QUESTIONS["noul"])
    ordinary, strange = CompiledBackend(noul.model), CompiledBackend(noul.model)
    for r in rows(n=300, start=6000):
        try:
            ordinary.infer(r["state"], question, model_requested="m")
        except BackendError:
            pass
    for i in range(40):
        with pytest.raises(BackendError):
            strange.infer(f"Der schnelle braune Fuchs {i}", question, model_requested="m")
    assert ordinary.traffic().texts == 300 and not ordinary.traffic().alarm
    assert strange.traffic().alarm and strange.traffic().alarm_at <= 40


def test_the_certified_texts_are_the_reference(made) -> None:
    kept, totals = len(made.records), {name: sum(c) for name, c in made.model.traffic.items()}
    assert totals == {"confidence": kept, "familiarity": kept, "answer": kept}
    assert made.model.traffic["answer"][-1] == made.summary["unfamiliar"]


def test_the_backend_takes_a_path(noul, tmp_path) -> None:
    noul.save(tmp_path / "m.s1c")
    assert CompiledBackend(tmp_path / "m.s1c").model.name == noul.model.name
