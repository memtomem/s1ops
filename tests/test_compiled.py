"""Running a compiled model: the hashed features, the file's checks and what it answers.

Models here are made by hand, so each output is known; `test_compiler.py` trains them."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import random
import subprocess
import sys
import tracemalloc
import typing
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel

from s1ops.contracts._validation import read_json_bytes
from s1ops.contracts.questions import parse_wire_question, question_id
from s1ops.contracts.records import build_record, parse_record
from s1ops.contracts.schemas import load_policies, save_policies
from s1ops.runtime import compiled
from s1ops.runtime.compiled import (
    COMPILED_SCHEMA,
    CompiledModel,
    CompiledModelError,
    FeatureSpec,
    UnfamiliarInputError,
    TrafficMonitor,
    batch_traffic,
    counted,
    encode_compiled,
    field_hash,
    load_compiled,
    normalize,
    pair_sides,
    pair_values,
    text_hashes,
    traffic_bins,
)
from s1ops.runtime.gate import DecisionGate
from tests.test_compiler import compile_question, fixed_draws, rows as labeled_rows  # noqa: F401

NOUL = {"type": "noul", "instructions": "Does the customer ask for a refund?"}
CHOICE = {"type": "choice", "instructions": "Which team?", "criteria": {"결제": "Payments", "app": None, "other": "Else"}}
SCORE = {"type": "score", "instructions": "How urgent?", "criteria": ["can wait", "today", "now"]}
QUESTIONS = {"noul": NOUL, "choice": CHOICE, "score": SCORE}
PINNED = ([803224320, 682374840, 4216063410], "de8afb105dc248f7")
LABELS = {"noul": {"false": 60, "true": 40}, "choice": {"결제": 50, "app": 30, "other": 20}, "score": {"0": 50, "1": 30, "2": 20}}
TRAINING = {
    "recipe": "hinge/1", "seed": 0, "labeled": 100, "trained_on": 60, "certified_on": 40, "certify_rows": 0, "unlabeled": 0, "labels": {}, "near_copy_families": 60,
    "answer_descriptions": 0, "teacher": None, "helper": False, "penalty": 0.3, "error_budget": 0.05, "certify": 0.95, "certify_share": 0.4, "refuse_share": 0.01,
    "items_sha256": "0" * 64, "versions": {"s1ops": "0.27.0", "numpy": "2.5.4", "scipy": "1.18.1"},
}
WORDS = ["refund", "money", "login", "crash", "please", "today", "환불", "결제"]


# --- features ---------------------------------------------------------------------------------------


def _mix(h: int, family: int) -> int:
    m = 0xFFFFFFFF
    h = (h + family * 0x9E3779B9) & m
    h ^= h >> 16
    h = h * 0x85EBCA6B & m
    h ^= h >> 13
    h = h * 0xC2B2AE35 & m
    return h ^ h >> 16


def _reference(text: str, spec: FeatureSpec = FeatureSpec()) -> list[int]:
    """`text_hashes`, one feature at a time in plain integers."""
    def poly(s: str) -> int:
        return sum((ord(c) + 1) * pow(0x9E3779B1, i, 2**32) for i, c in enumerate(s)) & 0xFFFFFFFF

    s = normalize(text, spec)
    out = [_mix(poly(s[i : i + k]), k) for k in range(spec.char_min, spec.char_max + 1) for i in range(len(s) - k + 1)]
    words = s.split()
    out += [_mix(poly(w), 101) for w in words] if spec.words else []
    m, join = 0xFFFFFFFF, 0xCC9E2D51
    for gap in range(1, spec.word_gap + 1):
        out += [_mix(poly(a) * join + poly(b) & m, 102) for a, b in zip(words, words[gap:])]
    if spec.prefix_chars:
        begins = [poly(w[: spec.prefix_chars]) for w in words]
        out += [_mix(b, 103) for b in begins]
        for gap in range(1, spec.prefix_gap + 1):
            out += [_mix(min(a, b) * join + max(a, b) & m, 104) for a, b in zip(begins, begins[gap:])]
    return out


@pytest.mark.parametrize(
    "text",
    ["a", "I want my money back!", "환불해 주세요, 결제가 두 번 됐어요.", "tab\tand\nline", "emoji 👩‍👩‍👧 \U0001f600 x", "a" * 50, "ﬁ ß İ Σς", "é vs é"],
)
@pytest.mark.parametrize("spec", [
    FeatureSpec(),
    FeatureSpec(char_min=3, char_max=5, words=False, word_gap=0, prefix_chars=0),
    FeatureSpec(char_max=8, word_gap=1, prefix_chars=1, prefix_gap=0, punctuation=True),
    FeatureSpec(words=False, word_gap=3, prefix_chars=8, prefix_gap=16),
])
def test_the_vectorized_hashes_are_the_ones_of_the_rule(text: str, spec: FeatureSpec) -> None:
    assert text_hashes(text, spec).tolist() == _reference(text, spec)


def test_the_hashes_are_pinned() -> None:
    """A file holds nothing but hashes, so another rule needs another `HASH_RULE`."""
    h = text_hashes("환불 please!")
    assert h.dtype == np.uint32 and h[:3].tolist() == PINNED[0]
    assert hashlib.sha256(h.astype("<u4").tobytes()).hexdigest()[:16] == PINNED[1]


def test_ngrams_do_not_share_hashes_more_than_chance_has_it() -> None:
    r = random.Random(0)
    grams = {"".join(chr(r.choice([r.randrange(97, 123), r.randrange(0xAC00, 0xD7A4)])) for _ in range(4)) for _ in range(20_000)}
    hashes = {int(text_hashes(g, FeatureSpec(char_min=6, char_max=6, words=False))[0]) for g in grams}
    assert len(hashes) > len(grams) - 5  # 0.05 expected by chance in 32 bits


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  Hello,   WORLD!! ", " hello world "),
        ("don't-stop", " don t stop "),
        ("İSTANBUL ß", " i̇stanbul ss "),
        ("ﬁle", " file "),
        ("각", " 각 "),  # decomposed Hangul is composed
        ("「안녕」。", " 안녕 "),
        ("$5 + €3", " $5 + €3 "),  # symbols are not punctuation
        ("", ""),
        (" ,.!? \n", ""),
    ],
)
def test_normalizing(text: str, expected: str) -> None:
    assert normalize(text) == expected


def test_a_long_text_is_read_by_its_two_ends() -> None:
    spec = FeatureSpec(head_chars=20, tail_chars=10)
    text = "start of it " + "x" * 5000 + " the end"
    assert normalize(text, spec) == normalize(text[:20] + " " + text[-10:], spec)
    assert normalize(text, spec) != normalize(text[:-1], spec)
    assert normalize("a" * 40 + "x", spec) == " " + "a" * 20 + " " + "a" * 9 + "x "  # to its last letter
    assert len(normalize("ß" * 100, spec)) == 33  # folding doubles it; still cut, plus a space at each end and one between
    assert normalize("ß" + "a" * 40 + "x", spec) == " ss" + "a" * 18 + " " + "a" * 9 + "x "
    longest = "ab " * 5000 + "end"
    assert text_hashes(longest).tolist() == _reference(longest)
    assert normalize("y" * 30, spec) == " " + "y" * 30 + " "


def test_the_punctuation_table_stays_small() -> None:
    normalize("".join(map(chr, range(0x20000, 0x21000))) + "é")
    assert not any(0x20000 <= c < 0x21000 for c in compiled._SPACED)


def test_counting() -> None:
    rows, n = counted(np.array([5, 1, 5, 9, 5], dtype=np.uint32), 3)
    assert rows.tolist() == [1, 5] and n.tolist() == [2, 3]  # 9 is 1 in 3 bits
    rows, n = counted(np.zeros(0, dtype=np.uint32), 3)
    assert len(rows) == len(n) == 0


def test_the_count_weights_do_not_hang_on_a_rounding() -> None:
    """`log` may differ in its last bit between C libraries; no weight is near enough to a half for that."""
    exact = [256 * (1 + math.log(c)) for c in range(1, compiled.MAX_COUNT + 1)]
    assert min(abs(x % 1 - 0.5) for x in exact) > 1e-7
    assert compiled.count_weights()[:4].tolist() == [0, 256, 433, 537]


# --- a model made by hand -----------------------------------------------------------------------------


def _parts(kind: str = "noul", *, hidden: list[int] | None = None, linear: bool = True, bits: int = 12, **over) -> tuple[dict, dict]:
    question = QUESTIONS[kind]
    outputs = 1 if kind == "noul" else 3
    rng = np.random.default_rng(7)
    every = np.concatenate([text_hashes(w) for w in WORDS] + [text_hashes(" ".join(WORDS))])
    rows = np.unique(every & np.uint32((1 << bits) - 1))
    used = np.zeros(1 << bits, dtype=np.uint8)
    used[rows] = 1
    surprise = np.full(1 << 13, 160, dtype=np.uint8)
    surprise[every & np.uint32((1 << 13) - 1)] = 16
    n_linear, embedding = outputs if linear else 0, 0 if hidden is None else 4
    header = {
        "question_id": question_id(question),
        "question": question,
        "features": {"hash": "s1-ngram/1", "char_min": 1, "char_max": 4, "words": True, "word_gap": 2, "prefix_chars": 2, "prefix_gap": 8, "punctuation": False, "head_chars": 300, "tail_chars": 100},
        "table": {"bits": bits, "rows": len(rows), "linear": n_linear, "embedding": embedding, "hidden": hidden or [], "unseen_weight": 255},
        "calibration": {"temperature": 0.7, "bias": [0.1] * outputs},
        "familiarity": {
            "bits": 13, "refuse": 0.01, "max_features": 3000, "lengths": [10, 100], "centres": [2.0, 3.0], "spreads": [0.5, 1.0],
            "texts": 200, "kept": 5,
        },
        "pair_fields": 0,
        "traffic": {"confidence": [0] * 15 + [40], "familiarity": [40] + [0] * 15, "answer": [40] + [0] * (2 if kind == "noul" else 3)},
        "policy": {
            "question_id": question_id(question), "primitive": kind, "mode": "error_budget", "split": "eval", "n": 40,
            "threshold": 0.6, "error_budget": 0.05, "calibrated": False,
        },
        "training": {**TRAINING, "labels": LABELS[kind]},
    }
    arrays = {
        "used": np.packbits(used, bitorder="little"),
        "weights": rng.integers(1, 256, len(rows)).astype(np.uint8),
        "table": rng.integers(-127, 128, (len(rows), n_linear + embedding)).astype(np.int8),
        "scales": np.full(n_linear + embedding, 0.12, dtype=np.float32),
        "bias": np.linspace(-0.2, 0.3, outputs).astype(np.float32),
        "surprise": surprise,
        "tail": np.array([-3.0, -1.0, 0.0, 6.0, 8.0]),
        "tail_ranks": np.array([0, 50, 100, 198, 199], dtype=np.int32),
    }
    widths = [4, *(hidden or []), outputs]
    if embedding:
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            arrays[f"layer{i}_w"] = rng.normal(size=(a, b)).astype(np.float32)
            arrays[f"layer{i}_b"] = rng.normal(size=b).astype(np.float32)
    for path, value in over.items():
        at, *rest = path.split("__")
        header[at] = {**header[at], rest[0]: value} if rest else value
    return header, arrays


def _model(kind: str = "noul", **kw) -> CompiledModel:
    return CompiledModel(encode_compiled(*_parts(kind, **kw)))


def _sealed(header: bytes | dict, arrays: bytes) -> bytes:
    """A file with a right hash whatever it holds, as someone who edits one can make."""
    text = header if isinstance(header, bytes) else json.dumps(header, ensure_ascii=True).encode()
    body = len(text).to_bytes(4, "little") + text + arrays
    return f"{COMPILED_SCHEMA} {hashlib.sha256(body).hexdigest()}\n".encode() + body


def _split(data: bytes) -> tuple[dict, bytes]:
    body = data[data.index(b"\n") + 1 :]
    size = int.from_bytes(body[:4], "little")
    return json.loads(body[4 : 4 + size]), body[4 + size :]


def _by_hand(header: dict, arrays: dict, text: str) -> np.ndarray:
    """The outputs by the rule in the module's docstring, one feature at a time."""
    bits = header["table"]["bits"]
    used = np.flatnonzero(np.unpackbits(arrays["used"], bitorder="little")).tolist()
    spec = FeatureSpec(head_chars=300, tail_chars=100)
    counts: dict[int, int] = {}
    for h in _reference(text, spec):
        counts[h % 2**bits] = counts.get(h % 2**bits, 0) + 1
    total, length = np.zeros(arrays["table"].shape[1]), 0.0
    for row, n in counts.items():
        w = round(256 * (1 + math.log(n))) * (int(arrays["weights"][used.index(row)]) if row in used else 255)
        length += w * w
        if row in used:
            total += w * arrays["table"][used.index(row)].astype(float)
    x = total * arrays["scales"].astype(float) / math.sqrt(length)
    n_linear = header["table"]["linear"]
    z = arrays["bias"].astype(float) + (x[:n_linear] if n_linear else 0.0)
    if header["table"]["embedding"]:
        h = x[n_linear:]
        for i in range(len(header["table"]["hidden"]) + 1):
            h = (np.maximum(h, 0) if i else h) @ arrays[f"layer{i}_w"].astype(float) + arrays[f"layer{i}_b"].astype(float)
        z = z + h
    return z


@pytest.mark.parametrize("kind", ["noul", "choice", "score"])
@pytest.mark.parametrize("shape", [{}, {"hidden": []}, {"hidden": [5]}, {"hidden": [5, 3], "linear": False}])
def test_the_scores_are_the_ones_of_the_rule(kind: str, shape: dict) -> None:
    header, arrays = _parts(kind, **shape)
    model = CompiledModel(encode_compiled(header, arrays))
    for text in ("refund money please", "환불 환불 환불 login", "refund money crash zq"):
        expected = _by_hand(header, arrays, text)
        assert model.scores(text) == pytest.approx(expected, rel=1e-9)
        z = expected / 0.7 + 0.1
        answer = model.answer(text)
        if kind == "noul":
            assert answer == {"p": pytest.approx(1 / (1 + math.exp(-z[0])), abs=6e-7)}
        else:
            assert list(answer["probabilities"].values()) == pytest.approx((np.exp(z) / np.exp(z).sum()).tolist(), abs=6e-7)


@pytest.mark.parametrize("kind", ["noul", "choice", "score"])
def test_an_answer_is_a_records_answer(kind: str) -> None:
    model = _model(kind)
    assert model.primitive == kind and model.classes == {"noul": (False, True), "choice": ("결제", "app", "other"), "score": (0, 1, 2)}[kind]
    answer = model.answer("refund money please")
    row = build_record(
        item_id="1", question_id=model.question_id, primitive=kind, model_requested=model.name, model_served=model.name, answer=answer,
    )
    assert {k: row[k] for k in answer} == answer
    if kind == "choice":
        assert answer["choice"] == max(answer["probabilities"], key=answer["probabilities"].get)
    if kind == "score":
        assert answer["score"] == pytest.approx(sum(int(k) * p for k, p in answer["probabilities"].items()), abs=1e-5)


@pytest.mark.parametrize("kind", ["noul", "choice", "score"])
def test_it_decides_as_a_gate_does_with_its_policy(kind: str, tmp_path: Path) -> None:
    model = _model(kind, policy__threshold=0.9)
    save_policies([model.policy], tmp_path / "policy.json")
    gate = DecisionGate(load_policies(tmp_path / "policy.json"))
    evaluate = {
        "noul": lambda a: gate.evaluate_noul(question_id=model.question_id, model_served=model.name, p_raw=a["p"]),
        "choice": lambda a: gate.evaluate_choice(question_id=model.question_id, model_served=model.name, probs_raw=a["probabilities"]),
        "score": lambda a: gate.evaluate_score(question_id=model.question_id, model_served=model.name, probs_raw=a["probabilities"]),
    }[kind]
    r, seen = random.Random(1), set()
    for _ in range(80):
        d = model.decide(" ".join(r.choices(WORDS, k=r.randint(1, 5))))
        expected = evaluate(d.answer)
        assert (d.action, d.escalated, d.predicted, d.policy_sha256) == (expected.action, expected.escalated, expected.predicted, expected.policy_sha256)
        assert d.reason == ("unsure" if d.escalated else None)
        seen.add(d.escalated)
    assert seen == {True, False}


def test_a_strange_text_is_refused_not_answered() -> None:
    model = _model()
    for text in ("zxcv qwertyuiop", "", " ?! ", "Ω"):
        d = model.decide(text)
        assert (d.action, d.escalated, d.reason, d.answer, d.predicted) == ("ESCALATE", True, "unfamiliar", None, None)
        with pytest.raises(UnfamiliarInputError) as e:
            model.answer(text)
        assert not text.strip(" ?!") or text not in str(e.value)
    assert model.familiarity("refund money") > 0.5 and 0 < model.familiarity("zxcv qwertyuiop") <= 0.01


def test_a_text_with_nothing_to_read_or_far_too_long_is_always_refused() -> None:
    model = _model(familiarity__refuse=0.0)
    assert model.decide("zxcv").reason != "unfamiliar"  # 0 refuses nothing that can be read
    assert model.decide("...").reason == "unfamiliar"
    model = _model(familiarity__refuse=0.0, familiarity__max_features=100)
    assert model.decide("refund money").answer and model.decide("refund money please " * 9).reason == "unfamiliar"


def test_a_structured_state_is_read_as_its_canonical_text() -> None:
    model = _model()
    state = {"b": "refund", "a": ["money", 1, None]}
    assert model.answer(state) == model.answer({"a": ["money", 1, None], "b": "refund"}) == model.answer('{"a":["money",1,null],"b":"refund"}')


@pytest.mark.parametrize("state", ["bad \ud800 text", {"k": "\udc00"}, 7, None, {"x": float("nan")}])
def test_a_state_a_probe_refuses_is_refused_here(state) -> None:
    for call in (_model().answer, _model().decide):
        with pytest.raises(ValueError) as e:
            call(state)
        assert not isinstance(e.value, UnfamiliarInputError) and "bad" not in str(e.value)


def test_threads_share_a_model() -> None:
    model = _model("choice")
    texts = [" ".join(random.Random(i).choices(WORDS, k=4)) for i in range(200)]
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(model.answer, texts)) == [model.answer(t) for t in texts]


def test_a_long_text_takes_no_longer_than_its_cut() -> None:
    model = _model()
    assert model.answer("refund " * 200_000) == model.answer("refund " * 1000)


def test_the_errors_survive_pickling() -> None:
    for e in (CompiledModelError("m"), UnfamiliarInputError("m")):
        back = pickle.loads(pickle.dumps(e))
        assert type(back) is type(e) and str(back) == "m"


# --- how ordinary a text is ---------------------------------------------------------------------------------


def test_familiarity_by_the_rule() -> None:
    header, arrays = _parts()
    model, f = CompiledModel(encode_compiled(header, arrays)), header["familiarity"]
    for text in ("refund", "refund money please", "refund zq", "환불 결제 login crash today", "zxcv"):
        h = _reference(text, FeatureSpec(head_chars=300, tail_chars=100))
        raw = sum(int(arrays["surprise"][x % 2**13]) for x in h) / (16 * len(h))
        z = (raw - np.interp(len(h), f["lengths"], f["centres"])) / np.interp(len(h), f["lengths"], f["spreads"])
        below = next((r if t == z else (r if i == 0 else arrays["tail_ranks"][i - 1] + 1) for i, (t, r) in enumerate(zip(arrays["tail"], arrays["tail_ranks"])) if t >= z), 200)
        assert model.familiarity(text) == pytest.approx((200 - below + 1) / 201)


@pytest.mark.parametrize(("z", "expected"), [(-9, 201), (-3, 201), (-2, 200), (-1, 151), (0, 101), (5, 100), (6, 3), (7, 2), (8, 2), (8.1, 1)])
def test_the_share_as_strange_counts_the_text_itself_and_rounds_up(z, expected) -> None:
    assert compiled.share_as_strange(z, [-3.0, -1.0, 0.0, 6.0, 8.0], [0, 50, 100, 198, 199], 200) == expected / 201


# --- pairs of records -----------------------------------------------------------------------------------------


def _fields(*names: str) -> dict[int, int]:
    return {field_hash(n): i for i, n in enumerate(names)}


def test_what_a_pair_is() -> None:
    assert pair_sides({"b": {"x": 1}, "a": {"y": 2}}) == ({"y": 2}, {"x": 1})
    for state in ("text", ["a", "b"], {"a": {}}, {"a": {}, "b": 1}, {"a": {}, "b": {}, "c": {}}):
        assert pair_sides(state) is None
    assert field_hash("이름") == zlib.crc32("이름".encode())


def test_a_pair_is_compared_field_by_field() -> None:
    a = {"name": "Ana Lee", "zip": 12345, "note": None, "tags": ["x"], "only": "here"}
    b = {"name": "ana lee!", "zip": 12346, "note": "", "tags": ["x"], "extra": "z"}
    values = pair_values((a, b), _fields("name", "zip", "note", "tags", "only"), FeatureSpec())
    # " 12345 " and " 12346 " share 4 of 6 pairs of characters each
    alike = 2 * 4 / 12
    assert values[:5] == [1, 1, 1, 0, 0] and values[5:10] == [0, pytest.approx(alike), pytest.approx(alike**2), 0, 0]
    assert values[10:15] == [0, 0, 0, 0, 1] and values[15:20] == [1, 1, 1, 0, 0] and values[20:25] == [0, 0, 0, 1, 0]
    assert values[25:] == [pytest.approx(2 * 3 / (5 + 4)), 2 / 3]
    assert pair_values((a, {"other": 1}), _fields("name"), FeatureSpec()) is None
    assert pair_values(({"name": "x" * 256 + "a"}, {"name": "x" * 256 + "b"}), _fields("name"), FeatureSpec())[0] == 1  # 256 are read


def _pair_model() -> tuple[CompiledModel, dict, dict]:
    header, arrays = _parts(pair_fields=2, familiarity__refuse=0.0)
    names = sorted([field_hash("name"), field_hash("zip")])
    arrays |= {"pair_names": np.array(names, dtype=np.uint32), "pair_table": np.arange(12, dtype=np.float32)[:, None]}
    return CompiledModel(encode_compiled(header, arrays)), header, arrays


def test_a_pair_model_adds_its_comparisons() -> None:
    model, header, arrays = _pair_model()
    state = {"a": {"name": "refund", "zip": 1}, "b": {"name": "refund", "zip": 2}}
    text = '{"a":{"name":"refund","zip":1},"b":{"name":"refund","zip":2}}'
    order = {h: i for i, h in enumerate(arrays["pair_names"].tolist())}
    values = pair_values(pair_sides(state), order, FeatureSpec())
    assert model.scores(state) == pytest.approx(_by_hand(header, arrays, text) + np.dot(values, np.arange(12)), rel=1e-6)
    assert model.decide(state).answer is not None


@pytest.mark.parametrize("state", ["refund money", {"a": {"name": "refund"}}, {"a": {"name": "refund"}, "b": {"zip": 1}}, {"a": {"who": "x"}, "b": {"who": "x"}}, ["refund"]])
def test_a_pair_model_refuses_what_is_no_pair_it_knows(state) -> None:
    model, *_ = _pair_model()
    d = model.decide(state)
    assert (d.reason, d.familiarity, d.answer) == ("unfamiliar", 0.0, None)


def test_a_pair_model_names_each_field_once() -> None:
    _, header, arrays = _pair_model()
    with pytest.raises(CompiledModelError, match="name twice"):
        CompiledModel(encode_compiled(header, {**arrays, "pair_names": np.array([5, 5], dtype=np.uint32)}))


# --- traffic -----------------------------------------------------------------------------------------------------


def _traffic_model(texts: list[str]) -> CompiledModel:
    """A model whose certificate was given on `texts`."""
    draft = _model("choice")
    counts = {"confidence": [0] * 16, "familiarity": [0] * 16, "answer": [0] * 4}
    for t in texts:
        for name, b in zip(compiled.SIGNALS, traffic_bins(draft.decide(t), draft.classes)):
            counts[name][b] += 1
    return _model("choice", traffic=counts)


def _texts(n: int, seed: int, words: list[str] = WORDS) -> list[str]:
    r = random.Random(seed)
    return [" ".join(r.choices(words, k=r.randint(1, 5))) for _ in range(n)]


def test_the_bins_of_a_decision() -> None:
    model = _model("choice")
    d = model.decide("zxcv qwertyuiop")
    assert traffic_bins(d, model.classes) == (0, 0, 3)
    d = model.decide("refund money")
    confidence, familiarity, answer = traffic_bins(d, model.classes)
    assert answer == model.classes.index(d.predicted) and familiarity == int(d.familiarity * 16)
    assert confidence == sum(d.answer["confidence"] >= e for e in compiled._CONFIDENCE_EDGES)
    noul = _model()
    d = noul.decide("refund money")
    assert traffic_bins(d, noul.classes)[0] == sum(max(d.answer["p"], 1 - d.answer["p"]) >= e for e in compiled._CONFIDENCE_EDGES)


def test_the_alarm_is_rare_on_the_same_traffic_and_quick_on_another() -> None:
    model = _traffic_model(_texts(300, 0))
    bins = [traffic_bins(model.decide(t), model.classes) for t in _texts(6000, 1)]
    r, false = random.Random(2), 0
    for _ in range(60):
        monitor = TrafficMonitor(model, alpha=0.05, seed=r.randrange(10**6))
        for b in r.choices(bins, k=400):
            monitor.add(b)
        false += monitor.alarm
    assert false <= 8  # at most 5% are expected, 3 of 60
    monitor = TrafficMonitor(model)
    raised = [monitor.update(model.decide(t)) for t in _texts(200, 3, ["refund", "zxcv", "qwer", "tyui"])]
    assert raised[-1] and raised.index(True) + 1 == monitor.alarm_at < 100 and monitor.signal in compiled.SIGNALS
    assert monitor.as_dict() == {"alarm": True, "alarm_at": monitor.alarm_at, "signal": monitor.signal, "texts": 200, "alpha": 0.01, "seed": monitor.seed}


def test_a_change_that_comes_late_is_seen() -> None:
    model = _traffic_model(_texts(300, 0))
    monitor = TrafficMonitor(model)
    for t in _texts(1500, 4):
        monitor.update(model.decide(t))
    assert not monitor.alarm
    for t in _texts(300, 5, ["zxcv", "qwer"]):
        monitor.update(model.decide(t))
    assert monitor.alarm_at > 1500


def test_a_batch_is_judged_by_what_is_in_it_not_by_its_order() -> None:
    model = _traffic_model(_texts(500, 0))
    ordered = sorted(traffic_bins(model.decide(t), model.classes) for t in _texts(500, 6))
    in_turn = TrafficMonitor(model)
    for b in ordered:
        in_turn.add(b)
    assert in_turn.alarm and not batch_traffic(model, ordered).alarm
    # A batch near the alarm: with one seed the order of the file decides nothing, with fresh ones the alarm varies.
    near = [traffic_bins(model.decide(t), model.classes) for t in _texts(300, 0)][:200] + [(0, 0, 0)] * 30
    seen, drawn = set(), set()
    for turn in range(50):
        random.Random(turn).shuffle(near)
        seen.add(tuple(batch_traffic(model, near, seed=7).as_dict().values()))
        drawn.add(batch_traffic(model, near).alarm)
    assert len(seen) == 1 and drawn == {True, False}
    fresh = batch_traffic(model, near)
    assert batch_traffic(model, near, seed=fresh.seed).as_dict() == fresh.as_dict()


@pytest.mark.parametrize("judge", ["batch", "stream"])
def test_one_text_repeated_raises_no_more_alarms_than_promised(judge) -> None:
    # Every batch is the same, so only the random numbers can keep the promise: a fixed seed alarms always or never.
    model, alarms = _traffic_model(_texts(20, 0)[:1] * 100), 0
    same = [traffic_bins(model.decide(_texts(20, 0)[0]), model.classes)] * 141
    seeds = set()
    for _ in range(600):
        monitor = batch_traffic(model, same) if judge == "batch" else TrafficMonitor(model)
        for b in same if judge == "stream" else ():
            monitor.add(b)
        alarms += monitor.alarm
        seeds.add(monitor.seed)
    # At most 1% are expected, 6; and some, or the ties would not hang on the seed at all.
    assert len(seeds) == 600 and 0 < alarms <= 12


def test_the_order_of_a_batch_and_its_ties_have_generators_of_their_own(monkeypatch) -> None:
    seeds, made = [], random.Random
    monkeypatch.setattr(compiled.random, "Random", lambda seed: seeds.append(seed) or made(seed))
    monitor = batch_traffic(_model(), [(0, 0, 0)])
    assert len(seeds) == len(set(map(str, seeds))) == 2 and monitor.seed in seeds


def test_a_monitor_is_for_one_model() -> None:
    with pytest.raises(ValueError, match="this monitor is for"):
        TrafficMonitor(_model()).update(_model("choice").decide("refund"))
    for alpha in (0, 1, True, "x", float("nan")):
        with pytest.raises(ValueError, match="alpha must be"):
            TrafficMonitor(_model(), alpha=alpha)


# --- the file --------------------------------------------------------------------------------------------


def test_the_file_names_itself(tmp_path: Path) -> None:
    data = encode_compiled(*_parts())
    path = tmp_path / "m.s1c"
    path.write_bytes(data)
    model = load_compiled(path)
    first, rest = data.split(b"\n", 1)
    digest = hashlib.sha256(rest).hexdigest()
    assert first.decode() == f"{COMPILED_SCHEMA} {digest}"
    assert model.name == f"compiled-{digest[:12]}" == model.policy.model_served and model.content_sha256 == digest
    assert model.size_bytes == len(data) and model.training == {**TRAINING, "labels": {"false": 60, "true": 40}}
    assert encode_compiled(*_parts()) == data
    assert _model(training__seed=1).name != model.name


def test_any_changed_or_missing_byte_is_refused(tmp_path: Path) -> None:
    data = encode_compiled(*_parts(bits=8))
    path = tmp_path / "m.s1c"
    r = random.Random(0)
    for at in [0, 13, 14, 77, 78, 79, 82, len(data) - 1, *(r.randrange(len(data)) for _ in range(150))]:
        path.write_bytes(data[:at] + bytes([data[at] ^ 1]) + data[at + 1 :])
        with pytest.raises(CompiledModelError, match=r"^.*m\.s1c: "):
            load_compiled(path)
    for cut in [0, 1, 14, 60, 79, 80, 82, 83, 100, len(data) - 1]:
        path.write_bytes(data[:cut])
        with pytest.raises(CompiledModelError):
            load_compiled(path)
    path.write_bytes(data + b"\0")
    with pytest.raises(CompiledModelError, match="damaged"):
        load_compiled(path)


def _with(**over) -> dict:
    header, _ = _parts()
    for path, value in over.items():
        at, *rest = path.split("__")
        header[at] = {**header[at], rest[0]: value} if rest else value
    return header


@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"extra": 1}, "extra"),
        ({"question_id": "q-0000000000000000"}, "question_id is not the id"),
        ({"question": {"type": "noul"}}, "not a question"),
        ({"question": {"type": "essay", "instructions": "x"}}, "not a question"),
        ({"question": {**NOUL, "criteria": None}}, "question_id is not the id"),
        ({"question": {"type": "predicate", "name": "x", "instructions": NOUL["instructions"]}}, "question_id is not the id"),
        ({"features__hash": "s1-ngram/2"}, "features.hash"),
        ({"features__char_min": 6}, "char_min is over"),
        ({"features__char_max": 9}, "features.char_max"),
        ({"features__head_chars": 10**9}, "features.head_chars"),
        ({"features__words": 1}, "features.words"),
        ({"table__bits": 40}, "table.bits"),
        ({"table__bits": 12.0}, "table.bits"),
        ({"table__bits": True}, "table.bits"),
        ({"table__rows": 0}, "table.rows"),
        ({"table__rows": 1 << 22}, "bytes of arrays"),
        ({"table__linear": 2}, "table.linear"),
        ({"table__linear": 0}, "table.linear"),
        ({"table__hidden": [3]}, "table.hidden"),
        ({"table__embedding": 4, "table__hidden": [0]}, "table.hidden"),
        ({"table__embedding": 1024, "table__hidden": [1024, 1024]}, "table|bytes of arrays"),
        ({"calibration__temperature": 0}, "calibration.temperature"),
        ({"calibration__temperature": -1.0}, "calibration.temperature"),
        ({"calibration__temperature": "1"}, "calibration.temperature"),
        ({"calibration__bias": [0.0, 0.0]}, "calibration.bias"),
        ({"calibration__bias": [1e300]}, "calibration.bias"),
        ({"familiarity__refuse": 1.5}, "familiarity.refuse"),
        ({"familiarity__bits": 31}, "familiarity.bits"),
        ({"familiarity__lengths": [100, 10]}, "must ascend"),
        ({"familiarity__lengths": [10]}, "one centre and one spread each"),
        ({"familiarity__lengths": []}, "familiarity.lengths"),
        ({"familiarity__spreads": [0.0, 1.0]}, "out of range"),
        ({"familiarity__kept": 4}, "bytes of arrays"),
        ({"familiarity__texts": 4}, "out of range"),
        ({"familiarity__texts": 199}, "tail_ranks must ascend"),
        ({"pair_fields": 65}, "pair_fields"),
        ({"pair_fields": 1}, "bytes of arrays"),
        ({"traffic__answer": [40, 0]}, "traffic.answer"),
        ({"traffic__answer": [39, 0, 0]}, "traffic.answer"),
        ({"traffic__confidence": [-1] + [0] * 14 + [41]}, "traffic.confidence"),
        ({"traffic__familiarity": [0] * 16}, "traffic.familiarity"),
        ({"traffic__other": []}, "traffic.other"),
        ({"policy__model_served": "x"}, "must leave out model_served"),
        ({"policy__policy_sha256": "x"}, "must leave out"),
        ({"policy__threshold": 2.0}, "policy: threshold"),
        ({"policy__threshold": "0.6"}, "policy: threshold"),
        ({"policy__surprise": 1}, "policy: surprise"),
        ({"policy__mode": "escalation_band"}, "band"),
        ({"policy__question_id": "q-0000000000000000"}, "another question"),
        ({"policy__primitive": "score"}, "another question"),
        ({"policy__calibrated": True}, "calibrated"),
        ({"training": {"note": "\ud800"}}, "surrogate"),
        ({"training": [1]}, "training"),
        ({"training__state": "a private text"}, "training.state: Extra"),
        ({"training__item_id": "t1"}, "training.item_id: Extra"),
        ({"training": {k: v for k, v in TRAINING.items() if k != "penalty"}}, "training.penalty"),
        ({"training__labeled": True}, "training.labeled"),
        ({"training__trained_on": -1}, "training.trained_on"),
        ({"training__seed": 2**63}, "training.seed"),
        ({"training__helper": 1}, "training.helper"),
        ({"training__penalty": 0.0}, "training.penalty"),
        ({"training__certify": "0.95"}, "training.certify"),
        ({"training__refuse_share": 1.5}, "training.refuse_share"),
        ({"training__recipe": "a text of words"}, "training.recipe"),
        ({"training__items_sha256": "A" * 64}, "training.items_sha256"),
        ({"training__items_sha256": "0" * 64 + "\n"}, "training.items_sha256"),
        ({"training__teacher": {"model": "please refund my order", "rows": 1}}, "training.teacher.model"),
        ({"training__teacher": {"model": "open-1", "rows": 1, "state": "x"}}, "training.teacher.state: Extra"),
        ({"training__versions": {"s1ops": "0.27.0", "numpy": "2.5.4"}}, "training.versions.scipy"),
        ({"training__versions": {**TRAINING["versions"], "numpy": "2 5"}}, "training.versions.numpy"),
        ({"training__labels": {"false": 100}}, "training.labels must hold"),
        ({"training__labels": {"true": 40, "false": 50, "a private text": 10}}, "training.labels must hold"),
        ({"training__labels": {"true": 105, "false": -5}}, "training.labels must hold"),
        ({"training__labels": {"true": 99, "false": True}}, "training.labels must hold"),
        ({"training__labels": {"true": 40, "false": 59}}, "training.labels must add up to training.labeled"),
        ({"training__labeled": 101}, "training.labels must add up to training.labeled"),
    ],
)
def test_a_header_no_compiler_writes_is_refused(tmp_path: Path, over: dict, message: str) -> None:
    _, arrays = _split(encode_compiled(*_parts()))
    path = tmp_path / "m.s1c"
    path.write_bytes(_sealed(_with(**over), arrays))
    with pytest.raises(CompiledModelError, match=message) as e:
        load_compiled(path)
    assert str(e.value).startswith(f"{path}: ") and "\n" not in str(e.value)


def test_a_label_of_another_answer_is_not_shown() -> None:
    _, arrays = _split(encode_compiled(*_parts()))
    with pytest.raises(CompiledModelError, match="training.labels must hold") as e:
        CompiledModel(_sealed(_with(training__labels={"true": 40, "false": 61, "Private refund request 4102": -1}), arrays))
    assert "4102" not in str(e.value)


def test_an_option_without_a_name_is_refused() -> None:
    header, arrays = _split(encode_compiled(*_parts("choice")))
    question = {**CHOICE, "criteria": {"": "Payments", "app": None, "other": "Else"}}
    header |= {"question": question, "question_id": question_id(parse_wire_question(question))}
    header["policy"]["question_id"] = header["question_id"]
    header["training"]["labels"] = {"": 50, "app": 30, "other": 20}
    with pytest.raises(CompiledModelError, match="an option of the question has an empty name"):
        CompiledModel(_sealed(header, arrays))


@pytest.mark.parametrize("at", ["training", "policy", "question"])
def test_a_number_too_large_for_a_float_is_refused_wherever_it_is(at: str) -> None:
    header, arrays = _split(encode_compiled(*_parts()))
    if at == "training":
        header["training"]["penalty"] = "HUGE"
    elif at == "policy":
        header["policy"]["metrics_on_split"] = {"accuracy": "HUGE"}
    else:
        header["question"] = {**NOUL, "instructions": [float("inf")]}
        header["question_id"] = header["policy"]["question_id"] = question_id(parse_wire_question(header["question"]))
        header["question"]["instructions"] = ["HUGE"]
    text = json.dumps(header).replace('"HUGE"', "1e400").encode()
    with pytest.raises(CompiledModelError, match="non-finite number 1e400"):
        CompiledModel(_sealed(text, arrays))


def test_a_long_number_is_not_shown_whole() -> None:
    with pytest.raises(ValueError, match=r"non-finite number 10{39}\.\.\. is") as e:
        read_json_bytes(b'{"a": 1' + b"0" * 100_000 + b".0}", "x", refuse_overflow=True)
    assert len(str(e.value)) < 100


def test_other_files_read_such_a_number_as_before() -> None:
    assert read_json_bytes(b'{"a": 1e400}', "x") == {"a": math.inf}


@pytest.mark.parametrize("version", ["2.6.0.dev12345+git20261230." + "abcdef01" * 5, "1.18.1+vendor~1", "2.0.0rc1"])
def test_any_version_of_a_library_can_be_written(version: str) -> None:
    versions = {"s1ops": version, "numpy": version, "scipy": version}
    assert _model(training__versions=versions, training__teacher={"model": "open-1", "rows": 3}).training["versions"] == versions


def test_the_largest_questions_still_load() -> None:
    parts = {"type": "noul", "instructions": ["part"] * 1026}
    assert CompiledModel(compile_question(parts, labeled_rows(n=40), error_budget=0.4).data).primitive == "noul"
    many = {"type": "choice", "instructions": "Which?", "criteria": {f"option {i}": None for i in range(1024)}}
    given = [{**r, "label": f"option {i % 2}"} for i, r in enumerate(labeled_rows(n=40))]
    model = CompiledModel(compile_question(many, given, error_budget=0.4).data)
    assert len(model.training["labels"]) == 1024 and len(model.traffic["answer"]) == 1025


# --- a header made to fail in many places ------------------------------------------------------------

MANY = 20_000


def _keys(n: int) -> dict[str, int]:
    return {f"k{i}": 0 for i in range(n)}


def _refusal(over: dict, monkeypatch) -> tuple[str, list[int], int]:
    """The message a header is refused with, how many errors pydantic made each time they were read, and how
    often the question was parsed."""
    counts, parsed = [], []
    errors, parse = compiled.pydantic_errors, compiled.parse_wire_question
    data = _sealed(_with(**over), _split(encode_compiled(*_parts()))[1])
    monkeypatch.setattr(compiled, "pydantic_errors", lambda e: counts.append(e.error_count()) or errors(e))
    monkeypatch.setattr(compiled, "parse_wire_question", lambda raw: parsed.append(1) or parse(raw))
    with pytest.raises(CompiledModelError) as e:
        CompiledModel(data, path="m.s1c")
    assert str(e.value).startswith("m.s1c: ")
    return str(e.value), counts, len(parsed)


@pytest.mark.parametrize("at", [
    "table__hidden", "calibration__bias", "familiarity__lengths", "familiarity__centres", "familiarity__spreads",
    "traffic__confidence", "traffic__familiarity", "traffic__answer",
])
def test_a_list_of_bad_values_is_one_error(at: str, monkeypatch) -> None:
    message, counts, _ = _refusal({at: ["x"] * MANY}, monkeypatch)
    assert counts == [1] and at.replace("__", ".") in message and len(message) < 200


@pytest.mark.parametrize("at", ["", "features", "table", "calibration", "familiarity", "traffic", "training", "training.teacher", "training.versions"])
def test_a_part_with_many_unknown_keys_is_one_error(at: str, monkeypatch) -> None:
    if at == "training.teacher":
        over = {"training__teacher": {"model": "open-1", "rows": 1, **_keys(MANY)}}
    elif at == "training.versions":
        over = {"training__versions": {**TRAINING["versions"], **_keys(MANY)}}
    else:
        over = {at: {**_with()[at], **_keys(MANY)}} if at else _keys(MANY)
    message, counts, _ = _refusal(over, monkeypatch)
    assert counts == [1] and f"m.s1c: {at or '(root)'}: " in message and "keys, where at most" in message and len(message) < 200


def test_a_policy_with_many_unknown_keys_is_refused_before_it_is_validated(monkeypatch) -> None:
    message, counts, _ = _refusal({"policy": {**_with()["policy"], **_keys(MANY)}}, monkeypatch)
    assert counts == [] and message == f"m.s1c: policy: holds {MANY + 8} keys, where at most 17 are known"


@pytest.mark.parametrize("question", [{**NOUL, **_keys(MANY)}, {**NOUL, "criteria": _keys(MANY)}, {**NOUL, "criteria": {"true": 1, "false": 0, "x": 0}}])
def test_a_question_with_keys_none_has_is_not_parsed(question: dict, monkeypatch) -> None:
    message, _, parsed = _refusal({"question": question}, monkeypatch)
    assert parsed == 0 and message == "m.s1c: question is not a question s1ops can read"


def test_every_part_of_the_header_is_bounded() -> None:
    """pydantic makes one error for each bad item of a list and each unknown key of a model. A field added
    without its bound fails here."""
    plain, seen, todo = set(), set(), [compiled._Header, compiled._PolicyRow]
    while todo:
        model = todo.pop()
        seen.add(model)
        assert issubclass(model, compiled._Strict) or model is compiled._PolicyRow
        for name, field in model.model_fields.items():
            kinds = [field.annotation, *typing.get_args(field.annotation)]
            if any(k is list or typing.get_origin(k) is list for k in kinds):
                assert field.annotation in (list[int], list[float]), f"{model.__name__}.{name}: a list inside it has no bound"
                assert any(getattr(m, "max_length", None) for m in field.metadata), f"{model.__name__}.{name} needs a max_length"
            if any(k is dict or typing.get_origin(k) is dict for k in kinds):
                assert field.annotation is dict, f"{model.__name__}.{name}: pydantic must not check what it holds"
                plain.add(f"{model.__name__}.{name}")
            todo += [k for k in kinds if isinstance(k, type) and issubclass(k, BaseModel) and k not in seen]
    assert {compiled._Teacher, compiled._Versions, compiled._Traffic} < seen
    assert plain == {"_Header.question", "_Header.policy", "_Training.labels", "_PolicyRow.metrics_on_split"}


def test_only_the_first_errors_are_shown(monkeypatch) -> None:
    message, counts, _ = _refusal({"traffic__answer": ["x"] * 1025}, monkeypatch)
    assert counts == [1025] and message.endswith("; and 1020 more")
    assert [e.split(": ")[0] for e in message.removeprefix("m.s1c: ").split("; ")[:-1]] == [f"traffic.answer.{i}" for i in range(5)]


def test_a_few_unknown_keys_are_named(monkeypatch) -> None:
    message, counts, _ = _refusal(_keys(8), monkeypatch)
    assert counts == [8] and message.startswith("m.s1c: k0: Extra inputs are not permitted; k1: ") and message.endswith("; and 3 more")


def test_one_key_more_is_counted(monkeypatch) -> None:
    message, counts, _ = _refusal(_keys(9), monkeypatch)
    assert counts == [1] and "holds 19 keys, where at most 10 are known" in message


@pytest.mark.parametrize(("total", "validated"), [(25, True), (26, False)])
def test_a_policy_is_counted_by_all_its_keys(total: int, validated: bool, monkeypatch) -> None:
    policy = _with()["policy"]
    message, counts, _ = _refusal({"policy": {**policy, **_keys(total - len(policy))}}, monkeypatch)
    assert counts == ([total - len(policy)] if validated else [])
    assert message.startswith("m.s1c: policy: k0: Extra" if validated else "m.s1c: policy: holds 26 keys")


@pytest.mark.parametrize("over", [
    {"k" * 100_000: 1},
    {"policy": {**_parts()[0]["policy"], "k" * 100_000: 1}},
    {"policy": {**_parts()[0]["policy"], "question_id": "q" * 100_000, "mode": "escalation_band", "band_lo": 0.8, "band_hi": 0.2}},
], ids=["header key", "policy key", "policy question_id"])
def test_a_long_text_is_not_shown_whole(over: dict, monkeypatch) -> None:
    assert len(_refusal(over, monkeypatch)[0]) < 500


def test_the_longest_familiarity_lists_still_load() -> None:
    model = _model(familiarity__lengths=list(range(1, 65)), familiarity__centres=[2.0] * 64, familiarity__spreads=[1.0] * 64)
    assert len(model._lengths) == 64


# --- the table product ------------------------------------------------------------------------------


def _wide(columns: int, used_rows: int, chars: int = 8191) -> tuple[CompiledModel, str]:
    """A small file with many columns and the longest features, and a text that hits every row it uses."""
    r = random.Random(1)
    text = " ".join("".join(chr(r.randrange(0x4E00, 0x9000)) for _ in range(3)) for _ in range(chars // 4))
    spec = {"char_min": 1, "char_max": 8, "word_gap": 16, "prefix_chars": 8, "prefix_gap": 16, "head_chars": chars, "tail_chars": 1}
    header, arrays = _parts(hidden=[], linear=False)
    header["features"] |= spec
    header["table"] |= {"bits": 22, "rows": used_rows, "embedding": columns}
    hit = np.unique(text_hashes(text, FeatureSpec(**{k: v for k, v in header["features"].items() if k != "hash"})) & np.uint32((1 << 22) - 1))
    assert len(hit) > used_rows
    used = np.zeros(1 << 22, dtype=np.uint8)
    used[hit[:used_rows]] = 1
    arrays |= {
        "used": np.packbits(used, bitorder="little"), "weights": np.full(used_rows, 200, dtype=np.uint8), "table": np.full((used_rows, columns), 3, dtype=np.int8),
        "scales": np.ones(columns, dtype=np.float32), "layer0_w": np.ones((columns, 1), dtype=np.float32), "layer0_b": np.zeros(1, dtype=np.float32),
    }
    return CompiledModel(encode_compiled(header, arrays)), text


def test_a_wide_table_is_multiplied_in_blocks() -> None:
    model, text = _wide(256, 32_768)
    traced = tracemalloc.is_tracing()  # someone may be looking for a leak
    if not traced:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        model.scores(text)
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        if not traced:
            tracemalloc.stop()
    assert peak < 60e6  # the rows as one array of floats take 67 MB


def test_features_no_training_text_had_stay_out_of_the_product(monkeypatch) -> None:
    model, text = _wide(256, 1)
    seen, blocks = [], compiled._blocks
    monkeypatch.setattr(compiled, "_blocks", lambda rows, columns: seen.append(len(rows)) or blocks(rows, columns))
    model.scores(text)
    assert seen == [1]
    # In a table that fits one block they stay: taking them out costs a small model more than it saves.
    small, text = _model(), "refund zxcv 뷁"
    small.scores(text)
    assert seen[1:] == [len(counted(text_hashes(text, small.features), small._bits)[0])]


@pytest.mark.parametrize("cells", [1, 7, None])
@pytest.mark.parametrize("hidden", [None, [], [3]])
@pytest.mark.parametrize("kind", list(QUESTIONS))
def test_blocks_change_no_bit(kind: str, hidden: list[int] | None, cells: int | None, monkeypatch) -> None:
    model = _model(kind, hidden=hidden)
    if cells is not None:
        monkeypatch.setattr(compiled, "_BLOCK_CELLS", cells)
    made, blocks = [], compiled._blocks
    monkeypatch.setattr(compiled, "_blocks", lambda rows, columns: made.append(list(blocks(rows, columns))) or made[-1])
    for text in [*WORDS, " ".join(WORDS), "refund zxcv 뷁", "zxcv", ""]:
        rows, n = counted(text_hashes(text, model.features), model._bits)
        rows = model._row.take(rows)
        w = model._counts.take(n) * model._weights.take(rows)
        x = (w @ model._table.take(rows, axis=0).astype(np.float64)) * model._scales / (math.sqrt(float(w @ w)) or 1.0)
        z = model._bias.copy()
        if model._linear:
            z += x[: model._linear]
        if model._embedding:
            h = x[model._linear :]
            for i, (weights, bias) in enumerate(model._layers):
                h = (h if i == 0 else np.maximum(h, 0.0)) @ weights + bias
            z += h
        assert model.scores(text).tobytes() == z.tobytes(), text
    assert cells is None or max(map(len, made)) > 1


@pytest.mark.parametrize("missing", ["question", "features", "table", "calibration", "familiarity", "pair_fields", "traffic", "policy", "training", "question_id"])
def test_a_header_without_a_key_is_refused(missing: str) -> None:
    header, arrays = _split(encode_compiled(*_parts()))
    del header[missing]
    with pytest.raises(CompiledModelError, match=missing):
        CompiledModel(_sealed(header, arrays))


@pytest.mark.parametrize(
    "header",
    [b"", b"{", b"[]", b"null", b"\xff", b'{"a": NaN}', b'{"a": 1e400}', b"[" * 100_000, b'{"a": ' + b"9" * 5000 + b"}"],
    ids=["empty", "open", "list", "null", "bytes", "nan", "overflow", "deep", "digits"],
)
def test_a_header_that_is_no_json_object_is_refused(header: bytes) -> None:
    with pytest.raises(CompiledModelError):
        CompiledModel(_sealed(header, b""))


def test_a_header_length_past_the_file_is_refused() -> None:
    for size in (2**32 - 1, 5):
        body = size.to_bytes(4, "little") + b"{}"
        data = f"{COMPILED_SCHEMA} {hashlib.sha256(body).hexdigest()}\n".encode() + body
        with pytest.raises(CompiledModelError, match="header's length"):
            CompiledModel(data)


def test_arrays_the_header_does_not_describe_are_refused() -> None:
    header, arrays = _parts()
    with pytest.raises(CompiledModelError, match="rows marked as used"):
        used = np.unpackbits(arrays["used"])
        used[np.flatnonzero(used)[0]] = 0
        CompiledModel(encode_compiled(header, {**arrays, "used": np.packbits(used)}))
    for name in ("scales", "bias"):
        for bad in (np.nan, np.inf):
            with pytest.raises(CompiledModelError, match=f"{name} holds a number that is not finite"):
                CompiledModel(encode_compiled(header, {**arrays, name: np.full_like(arrays[name], bad)}))
    for name, bad in (("tail", [0.0, -1.0, 0.0, 6.0, 8.0]), ("tail_ranks", [0, 50, 50, 198, 199]), ("tail_ranks", [-1, 50, 100, 198, 199]), ("tail", [0.0, 1, 2, 3, np.nan])):
        with pytest.raises(CompiledModelError, match="tail"):
            CompiledModel(encode_compiled(header, {**arrays, name: np.array(bad, dtype=arrays[name].dtype)}))
    with warnings.catch_warnings():  # a warning is a second line of stderr
        warnings.simplefilter("error")
        CompiledModel(encode_compiled(header, {**arrays, "tail": np.array([-1.7e308, 1, 2, 3, 1.7e308])}))
    with pytest.raises(ValueError, match="shape"):
        encode_compiled(header, {**arrays, "weights": arrays["weights"][:-1]})


def test_the_largest_numbers_a_file_may_hold_still_give_an_answer() -> None:
    header, arrays = _parts("choice", hidden=[5, 3], calibration__temperature=1e-3)
    for name in arrays:
        if arrays[name].dtype == np.float32:
            arrays[name] = np.where(np.arange(arrays[name].size).reshape(arrays[name].shape) % 2, 3e38, -3e38).astype(np.float32)
    with np.errstate(all="raise", under="ignore"):
        answer = CompiledModel(encode_compiled(header, arrays)).answer("refund money")
    assert sum(answer["probabilities"].values()) == pytest.approx(1)


def test_other_files_are_not_models(tmp_path: Path) -> None:
    path = tmp_path / "x"
    for content in (b"", b"{}", pickle.dumps({"a": 1}), b"s1-compiled/2 " + b"0" * 64 + b"\n", b"\x93NUMPY"):
        path.write_bytes(content)
        with pytest.raises(CompiledModelError, match="not a s1-compiled/1 file"):
            load_compiled(path)
    with pytest.raises(FileNotFoundError):
        load_compiled(tmp_path / "none")


def test_a_file_past_the_limit_is_not_read_whole(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(compiled, "MAX_FILE_BYTES", 1 << 20)
    path = tmp_path / "big"
    path.write_bytes(b"x" * ((1 << 20) + 5))
    with pytest.raises(CompiledModelError, match="larger than the 1 MiB"):
        load_compiled(path)


_PROBE = """
import json, sys
from s1ops.runtime.compiled import load_compiled
model = load_compiled(sys.argv[1])
d = model.decide("refund money please")
heavy = ("scipy", "sklearn", "fastapi", "s1ops.cli", "s1ops.monitor", "s1ops.improve.compiler", "s1ops.improve.tune")
print(json.dumps({"action": d.action, "loaded": sorted(m for m in heavy if m in sys.modules)}))
"""


def test_running_a_model_loads_no_training_code(tmp_path: Path) -> None:
    (tmp_path / "m.s1c").write_bytes(encode_compiled(*_parts()))
    out = subprocess.run([sys.executable, "-I", "-c", _PROBE, str(tmp_path / "m.s1c")], capture_output=True, text=True, check=True, cwd=tmp_path)
    result = json.loads(out.stdout)
    assert result["loaded"] == [] and result["action"] in ("ALLOW", "BLOCK", "ESCALATE")


def test_the_question_is_the_one_compiled() -> None:
    model = _model("choice")
    assert model.question == parse_wire_question(CHOICE) and model.question_id == question_id(CHOICE)
    assert list(model.answer("refund money")["probabilities"]) == list(CHOICE["criteria"])
    assert parse_record({
        "schema": "s1-record/1", "item_id": "i", "question_id": model.question_id, "primitive": "choice",
        "model_requested": model.name, "model_served": model.name, **model.answer("refund money"),
    }).classes == model.classes
