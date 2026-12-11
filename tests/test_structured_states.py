"""Structured JSON object/array states across `state_sha256`, `run_batch`, live backends, CLI probe,
and blind review sheets (`labelaudit sheet` / `read_sheet` / `GET /api/sheet`)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fastapi.testclient import TestClient

import s1
import s1ops
from s1ops.cli import main as cli_main
from s1ops.contracts.questions import ChoiceQuestion, NoulQuestion, ScoreQuestion
from s1ops.contracts.records import canonical_state, inspect_json_state, parse_record, read_records, state_sha256
from s1ops.improve.labelaudit import (
    SheetInputError,
    build_sheet,
    parse_answers,
    patch_labels,
    read_sheet,
    score_sheet,
)
from s1ops.ledger.journal import Ledger, read as ledger_read, token_bound
from s1ops.monitor import backends as backends_mod
from s1ops.monitor.backends import (
    HttpSystemOneBackend,
    OpenAIDecisionsBackend,
    _OPENAI_JSON_ENVELOPE,
    _OPENAI_JSON_MAX_BYTES,
    _OPENAI_JSON_MAX_DEPTH,
    _OPENAI_JSON_MAX_VALUES,
    _SYSTEMONE_MAX_BYTES,
    _SYSTEMONE_MAX_DEPTH,
)
from s1ops.monitor.runner import (
    BackendError,
    BackendResponse,
    DeterministicMockBackend,
    check_states,
    run_batch,
)
from s1ops.web.app import create_app

SECRET = "TOP_SECRET_STRUCTURED_STATE"
PRICE = 1e-7
NOUL = NoulQuestion(instructions="Is this movie review positive?")
CHOICE = ChoiceQuestion(instructions="Topic?", criteria={"world": None, "sports": None})
SCORE = ScoreQuestion(instructions="Rating?", criteria=["1", "2", "3"])
LOOPBACK = {"client": ("127.0.0.1", 50000), "base_url": "http://127.0.0.1:8765"}


# --- canonical_state, inspect_json_state, state_sha256 -----------------------------------------


PINNED_VECTORS = [
    ("string", "hello", "hello", "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"),
    ("empty-dict", {}, "{}", "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"),
    ("empty-list", [], "[]", "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"),
    ("sorted-keys", {"b": 2, "a": 1}, '{"a":1,"b":2}', "43258cff783fe7036d8a43033f830adfc60ec037382473548ac742b888292777"),
    (
        "non-ascii",
        {"한글": "값", "a": [True, None, 0]},
        '{"a":[true,null,0],"한글":"값"}',
        "a34674fff07cd1643f1ff9e0ba84f240b06aae8c37440d54f015fecad51aef20",
    ),
    (
        "bmp-vs-astral",
        {"\U0001f600": 2, "\ue000": 1},
        '{"\ue000":1,"😀":2}',
        "871954531859c7572c6279f90eb83a594ddc3a289e8bdc28d2a84ffb8c1a1703",
    ),
    ("int-1", {"n": 1}, '{"n":1}', "2bfd14f43d17fc7cea24e0917a8879b4b2f880b8baeec1b9d90fbaad655e71bd"),
    ("float-1.0", {"n": 1.0}, '{"n":1.0}', "3b6b06ecd1c968c8e738e0f11c4bb361fca80a9a694de22fe66a05286afbd081"),
    ("neg-zero", {"n": -0.0}, '{"n":-0.0}', "a8a313cade05001e69f7ddb5db01e1e2d06fb8f6913ab492cc4506d4e65d465a"),
    ("1e16", {"n": 1e16}, '{"n":1e+16}', "3b2cb112e050812d03ee42b0c83897293d662709d335a4f1ce7e59d29de23ac1"),
    ("1e-05", {"n": 0.00001}, '{"n":1e-05}', "a4aaff4cb2776bd827d3e6a14a54ccc534ca6b62e36579fc1c53b537c89752a4"),
    ("1e21", {"n": 1e21}, '{"n":1e+21}', "f1ee2b60ee95a3170fdc07a577e5f3514ced26867443d69da265acadead81007"),
    ("big-int", {"n": 2**53 + 1}, '{"n":9007199254740993}', "4ac8309cc76123ef6c5325ef925fc873e9b5856ec4f844ef1462f9303960378a"),
]


@pytest.mark.parametrize("name, value, expected_canon, expected_sha", PINNED_VECTORS, ids=[v[0] for v in PINNED_VECTORS])
def test_canonical_state_and_sha256_pinned_vectors(name, value, expected_canon, expected_sha) -> None:
    assert canonical_state(value) == expected_canon
    assert state_sha256(value) == expected_sha


def test_state_sha256_is_key_order_independent_and_untagged() -> None:
    a = {"b": [{"y": 2, "x": 1}], "a": "ok"}
    b = {"a": "ok", "b": [{"x": 1, "y": 2}]}
    assert state_sha256(a) == state_sha256(b)
    # Untagged (no type prefix): string '{"a":1}' and object {"a": 1} share a digest by design.
    assert state_sha256('{"a":1}') == state_sha256({"a": 1})


def test_shared_dag_references_are_accepted_while_cycles_are_refused() -> None:
    shared = {"k": [1, 2]}
    dag = [shared, shared]
    assert inspect_json_state(dag) == (3, 9)
    assert canonical_state(dag) == '[{"k":[1,2]},{"k":[1,2]}]'

    cyclic_list: list[Any] = []
    cyclic_list.append(cyclic_list)
    with pytest.raises(ValueError, match=r"^'state' contains a circular reference$"):
        canonical_state(cyclic_list)

    cyclic_dict: dict[str, Any] = {}
    cyclic_dict["self"] = cyclic_dict
    with pytest.raises(ValueError, match=r"^'state' contains a circular reference$"):
        canonical_state(cyclic_dict)


@pytest.mark.parametrize(
    "bad, expected",
    [
        (None, "'state' must be a string, JSON object, or array, got NoneType"),
        (True, "'state' must be a string, JSON object, or array, got bool"),
        (42, "'state' must be a string, JSON object, or array, got int"),
        (1.5, "'state' must be a string, JSON object, or array, got float"),
        ((1, 2), "'state' must be a string, JSON object, or array, got tuple"),
        ({"x"}, "'state' must be a string, JSON object, or array, got set"),
        ({1: SECRET}, "'state' object keys must be strings, got int"),
        ({None: SECRET}, "'state' object keys must be strings, got NoneType"),
        ({"x": float("nan"), "s": SECRET}, "'state' contains a non-finite number"),
        ([1, math.inf, SECRET], "'state' contains a non-finite number"),
        ({"x": -math.inf, "s": SECRET}, "'state' contains a non-finite number"),
        ({"x": (1, 2), "s": SECRET}, "'state' contains a non-JSON value of type tuple"),
        ([{"x": {1}}, SECRET], "'state' contains a non-JSON value of type set"),
        ({"s": SECRET, "bad": object()}, "'state' contains a non-JSON value of type object"),
        (SECRET + "\ud800", "'state' holds a lone surrogate (U+D800), which is not a character"),
        ({SECRET + "\udc00": 1}, "'state' holds a lone surrogate (U+DC00), which is not a character"),
        ([{"k": SECRET + "\udfff"}], "'state' holds a lone surrogate (U+DFFF), which is not a character"),
    ],
)
def test_canonical_state_refusals_never_leak_state(bad, expected) -> None:
    with pytest.raises(ValueError) as caught:
        canonical_state(bad)
    assert str(caught.value) == expected
    assert SECRET not in str(caught.value)


def test_canonical_state_refuses_excessive_nesting_without_crashing(monkeypatch) -> None:
    deep: Any = [SECRET]
    for _ in range(250):
        deep = [deep]

    def boom(*args, **kwargs):
        raise RecursionError

    monkeypatch.setattr(json, "dumps", boom)
    with pytest.raises(ValueError, match=r"^'state' is nested too deeply$") as caught:
        canonical_state(deep)
    assert SECRET not in str(caught.value)


def test_canonical_state_refuses_oversized_int_without_leaking() -> None:
    huge = {"n": 10 ** (sys.get_int_max_str_digits() + 10)}
    with pytest.raises(ValueError, match=r"^'state' cannot be serialized as JSON$") as caught:
        canonical_state(huge)
    assert "10000" not in str(caught.value)


def test_state_sha256_lazy_export() -> None:
    assert s1ops.state_sha256 is state_sha256
    assert s1.state_sha256 is state_sha256


# --- Backend opt-in & DeterministicMockBackend -------------------------------------------------


class _StringOnlyBackend:
    def __init__(self) -> None:
        self.seen: list[Any] = []

    def infer(self, state, question, *, model_requested):
        self.seen.append(state)
        return BackendResponse(model_served="m", answer={"p": 0.5}, cost_usd=1e-7, latency_ms=1.0)


class _JsonAwareBackend(_StringOnlyBackend):
    accepts_json_state = True


def test_custom_backend_without_opt_in_refuses_structured_states_before_reserving(tmp_path: Path) -> None:
    backend = _StringOnlyBackend()
    journal = tmp_path / "journal.jsonl"
    with Ledger(journal, cap_usd=1.0) as ledger:
        with pytest.raises(ValueError, match=r"^row 2: 'state' must be a string for this backend, got dict$"):
            run_batch(
                [{"item_id": "a", "state": "ok"}, {"item_id": "b", "state": {"k": SECRET}}],
                {"q": NOUL},
                backend=backend,
                ledger=ledger,
                model_requested="m",
            )
    assert backend.seen == [] and not journal.exists()


def test_custom_backend_with_opt_in_receives_structured_state_unchanged(tmp_path: Path) -> None:
    backend = _JsonAwareBackend()
    journal = tmp_path / "journal.jsonl"
    obj_state = {"z": 1, "a": [2, {"k": "v"}]}
    arr_state = ["first", {"b": 3}]
    with Ledger(journal, cap_usd=1.0) as ledger:
        recs = run_batch(
            [{"item_id": "i1", "state": obj_state}, {"item_id": "i2", "state": arr_state}],
            {"q": NOUL},
            backend=backend,
            ledger=ledger,
            model_requested="m",
        )
    assert backend.seen == [obj_state, arr_state]
    assert list(backend.seen[0].keys()) == ["z", "a"]  # original key order preserved for backend
    assert [r["state_sha256"] for r in recs] == [state_sha256(obj_state), state_sha256(arr_state)]


@pytest.mark.parametrize(
    "bad_bound",
    [float("nan"), float("inf"), -1.0, True, SECRET],
    ids=["nan", "inf", "negative", "bool", "str-secret"],
)
def test_custom_backend_invalid_state_token_bound_is_refused_before_reserving(tmp_path: Path, bad_bound) -> None:
    class _BadBound(_JsonAwareBackend):
        def state_token_bound(self, state):
            return 10.0 if state == "ok" else bad_bound

    backend = _BadBound()
    journal = tmp_path / "journal.jsonl"
    with Ledger(journal, cap_usd=1.0) as ledger:
        with pytest.raises(ValueError, match=r"^row 2: state_token_bound must return a finite number >= 0") as caught:
            run_batch(
                [{"item_id": "a", "state": "ok"}, {"item_id": "b", "state": {"k": 1}}],
                {"q": NOUL},
                backend=backend,
                ledger=ledger,
                model_requested="m",
            )
    assert SECRET not in str(caught.value)
    assert backend.seen == [] and not journal.exists()


def test_run_batch_and_cli_check_questions_before_backend_states(tmp_path: Path) -> None:
    handler, bodies = _openai_server(_openai_ok())
    b = _openai_backend(handler)
    bad_q = NoulQuestion(instructions="x", criteria={"true": "yes"})
    journal = tmp_path / "journal.jsonl"
    with Ledger(journal, cap_usd=1.0) as ledger:
        with pytest.raises(ValueError, match="no criteria"):
            run_batch([{"item_id": "i1", "state": ["scalar"]}], {"q": bad_q}, backend=b, ledger=ledger, model_requested="gpt-6-luna")
    assert bodies == [] and not journal.exists()


def test_mock_backend_handles_structured_states_and_keeps_string_output_unchanged(tmp_path: Path) -> None:
    mock = DeterministicMockBackend()
    # Regression: string states keep the exact same seed, hash, and prediction.
    str_text = "Customer asks for a refund on order #42."
    str_resp = mock.infer(str_text, NOUL, model_requested="mock-1")
    seed = hashlib.sha256(f"{str_text}::{s1ops.question_id(NOUL)}".encode("utf-8")).digest()
    expected_p = round(0.05 + 0.90 * (int.from_bytes(seed[:4], "big") / 0xFFFFFFFF), 6)
    assert str_resp.answer == {"p": expected_p}

    # Structured dict: key-order invariant mock output and valid records.
    s1_obj = {"b": 2, "a": 1}
    s2_obj = {"a": 1, "b": 2}
    assert mock.infer(s1_obj, NOUL, model_requested="mock-1") == mock.infer(s2_obj, NOUL, model_requested="mock-1")

    journal = tmp_path / "journal.jsonl"
    states = [
        {"item_id": "s", "state": str_text},
        {"item_id": "d", "state": s1_obj},
        {"item_id": "l", "state": ["review", {"stars": 5}]},
    ]
    with Ledger(journal, cap_usd=1.0) as ledger:
        recs = run_batch(states, {"q": NOUL}, backend=mock, ledger=ledger, model_requested="mock-1")
    assert [r["state_sha256"] for r in recs] == [state_sha256(row["state"]) for row in states]
    out = tmp_path / "recs.jsonl"
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs), encoding="utf-8")
    parsed = read_records(out)
    assert len(parsed) == 3
    assert [r.raw["state_sha256"] for r in parsed] == [state_sha256(row["state"]) for row in states]
    assert SECRET not in out.read_text(encoding="utf-8")


# --- HttpSystemOneBackend ----------------------------------------------------------------------


def _nested_lists(depth: int) -> list[Any]:
    node: list[Any] = []
    for _ in range(depth - 1):
        node = [node]
    return node


def _systemone_server(*replies):
    bodies: list[dict] = []
    queue = list(replies)

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        return reply

    return handler, bodies


def _systemone_ok(tokens: int = 40) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={"model": "jev-1.14.0", "usage": {"input_tokens": tokens, "output_tokens": 0}, "answers": {"q": {"type": "noul", "noul": 0.7}}},
    )


def test_systemone_sends_structured_states_unchanged_and_reserves_indented(tmp_path: Path) -> None:
    handler, bodies = _systemone_server(_systemone_ok())
    b = HttpSystemOneBackend(
        usd_per_input_token=PRICE,
        api_key="k",
        base_url="https://api.test",
        transport=httpx2.MockTransport(handler),
    )
    states = [
        {"item_id": "d", "state": {"z": 1, "a": {"k": "v"}}},
        {"item_id": "l", "state": ["one", 2, {"nested": True}]},
        {"item_id": "ed", "state": {}},
        {"item_id": "el", "state": []},
    ]
    journal = tmp_path / "journal.jsonl"
    with Ledger(journal, cap_usd=1.0) as ledger:
        recs = run_batch(states, {"q": NOUL}, backend=b, ledger=ledger, model_requested="jev-1.14.0")
    assert [body["state"] for body in bodies] == [row["state"] for row in states]
    assert list(bodies[0]["state"].keys()) == ["z", "a"]
    assert [r["state_sha256"] for r in recs] == [state_sha256(row["state"]) for row in states]
    # First item's reservation uses indent=2 JSON token_bound + question + overhead.
    reserved = [json.loads(line)["worst_usd"] for line in journal.read_text().splitlines() if json.loads(line).get("event") == "reserve"]
    pretty = json.dumps(states[0]["state"], indent=2, ensure_ascii=False, allow_nan=False)
    expected_est = token_bound(pretty) + token_bound(json.dumps(NOUL.wire_dict())) + HttpSystemOneBackend.reserve_overhead_tokens
    assert reserved[0] == pytest.approx(round(expected_est * 2e-6, 8))


def test_systemone_depth_and_size_limits_and_unsent_infer_guard(tmp_path: Path, monkeypatch) -> None:
    handler, bodies = _systemone_server(_systemone_ok())
    b = HttpSystemOneBackend(
        usd_per_input_token=PRICE,
        api_key="k",
        base_url="https://api.test",
        transport=httpx2.MockTransport(handler),
    )
    b.check_state(_nested_lists(_SYSTEMONE_MAX_DEPTH))
    with pytest.raises(ValueError, match=rf"nesting limit of {_SYSTEMONE_MAX_DEPTH} container levels"):
        b.check_state(_nested_lists(_SYSTEMONE_MAX_DEPTH + 1))

    # Payload limit check (patched to a small limit to stay fast in tests): covers structured and string states.
    monkeypatch.setattr(backends_mod, "_SYSTEMONE_MAX_BYTES", 32)
    b.check_state({"a": "12345"})
    b.check_state("x" * 32)
    with pytest.raises(ValueError, match="payload limit"):
        b.check_state({"a": "x" * 40})
    with pytest.raises(ValueError, match="payload limit"):
        b.check_state("x" * 33)

    # Direct `infer` on a refused state raises BackendError(sent=False), never hits transport.
    with pytest.raises(BackendError) as caught:
        b.infer({"a": "x" * 40}, NOUL, model_requested="jev-1.14.0")
    assert (caught.value.error_code, caught.value.sent) == ("invalid_request", False)
    assert bodies == []


def test_systemone_structured_secret_never_leaks_in_records_ledger_errors_or_logs(tmp_path: Path, caplog) -> None:
    secret_state = {"review": SECRET, "tags": [SECRET]}
    handler, _ = _systemone_server(
        httpx2.Response(500, json={"detail": secret_state}, headers={"x-typesafe-request-id": SECRET}),
    )
    b = HttpSystemOneBackend(
        usd_per_input_token=PRICE,
        api_key="k",
        base_url="https://api.test",
        transport=httpx2.MockTransport(handler),
    )
    journal = tmp_path / "journal.jsonl"
    with caplog.at_level(logging.DEBUG, logger="typesafe_sdk"):
        with Ledger(journal, cap_usd=1.0) as ledger:
            recs = run_batch([{"item_id": "i1", "state": secret_state}], {"q": NOUL}, backend=b, ledger=ledger, model_requested="jev-1.14.0")
    assert recs[0]["error_code"] == "http_500"
    assert SECRET not in json.dumps(recs) + journal.read_text(encoding="utf-8") + caplog.text


# --- OpenAIDecisionsBackend --------------------------------------------------------------------


def _openai_server(*replies):
    bodies: list[dict] = []
    queue = list(replies)

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        return reply

    return handler, bodies


def _openai_ok(tokens: int = 40) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "model": "gpt-6-luna",
            "answers": [{"name": "q", "type": "predicate", "probability": 0.65}],
            "usage": {"input_tokens": tokens, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}},
        },
    )


def _openai_backend(handler) -> OpenAIDecisionsBackend:
    return OpenAIDecisionsBackend(
        usd_per_input_token=PRICE,
        api_key="k",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )


def test_openai_wraps_object_and_array_of_objects_in_input_json_and_keeps_string(tmp_path: Path) -> None:
    handler, bodies = _openai_server(_openai_ok())
    b = _openai_backend(handler)
    states = [
        {"item_id": "s", "state": "plain text"},
        {"item_id": "d", "state": {"z": 1, "a": "ok"}},
        {"item_id": "l", "state": [{"text": "one", "stars": 4}, {"text": "two", "stars": 2}]},
        {"item_id": "e", "state": []},
    ]
    journal = tmp_path / "journal.jsonl"
    with Ledger(journal, cap_usd=1.0) as ledger:
        recs = run_batch(states, {"q": NOUL}, backend=b, ledger=ledger, model_requested="gpt-6-luna")

    assert bodies[0]["input"] == "plain text"
    for idx in (1, 2, 3):
        assert bodies[idx]["input"] == [
            {"role": "user", "type": "message", "content": [{"type": "input_json", "data": states[idx]["state"]}]}
        ]
    assert list(bodies[1]["input"][0]["content"][0]["data"].keys()) == ["z", "a"]
    assert [r["state_sha256"] for r in recs] == [state_sha256(row["state"]) for row in states]

    # Check conservative reservation: string uses token_bound(str), dict uses indent=2 + envelope.
    reserved = [json.loads(line)["worst_usd"] for line in journal.read_text().splitlines() if json.loads(line).get("event") == "reserve"]
    q_tokens = token_bound(json.dumps(NOUL.wire_dict()))
    str_est = token_bound("plain text") + q_tokens + OpenAIDecisionsBackend.reserve_overhead_tokens
    pretty_d = json.dumps(states[1]["state"], indent=2, ensure_ascii=False, allow_nan=False)
    dict_est = token_bound(pretty_d) + token_bound(_OPENAI_JSON_ENVELOPE) + q_tokens + OpenAIDecisionsBackend.reserve_overhead_tokens
    assert reserved[0] == pytest.approx(round(str_est * 2e-6, 8))
    assert reserved[1] == pytest.approx(round(dict_est * 2e-6, 8))


@pytest.mark.parametrize(
    "bad_list",
    [["a", "b"], [1, 2], [{"ok": 1}, "not-a-dict"], [[{"nested": 1}]]],
    ids=["strings", "ints", "mixed", "nested-list"],
)
def test_openai_refuses_array_with_non_object_elements_before_reserving(tmp_path: Path, bad_list) -> None:
    handler, bodies = _openai_server(_openai_ok())
    b = _openai_backend(handler)
    journal = tmp_path / "journal.jsonl"
    with Ledger(journal, cap_usd=1.0) as ledger:
        with pytest.raises(ValueError, match=r"^row 1: OpenAI Decisions input_json takes a JSON object or an array of JSON objects$"):
            run_batch([{"item_id": "i1", "state": bad_list}], {"q": NOUL}, backend=b, ledger=ledger, model_requested="gpt-6-luna")
    assert bodies == [] and not journal.exists()


def test_openai_input_json_boundary_limits_and_unsent_infer(tmp_path: Path) -> None:
    handler, bodies = _openai_server(_openai_ok())
    b = _openai_backend(handler)

    # Depth: 32 accepted, 33 refused (root dict = level 1).
    d32: Any = {}
    for _ in range(_OPENAI_JSON_MAX_DEPTH - 1):
        d32 = {"a": d32}
    b.check_state(d32)
    with pytest.raises(ValueError, match=rf"nesting limit of {_OPENAI_JSON_MAX_DEPTH} container levels"):
        b.check_state({"a": d32})

    # Values: 10,000 accepted, 10,001 refused (root dict = 1, list = 1, plus 9,998 scalars = 10,000).
    b.check_state({"v": [0] * (_OPENAI_JSON_MAX_VALUES - 2)})
    with pytest.raises(ValueError, match=rf"limit of {_OPENAI_JSON_MAX_VALUES} JSON values"):
        b.check_state({"v": [0] * (_OPENAI_JSON_MAX_VALUES - 1)})

    # Compact UTF-8 bytes: 256 KiB accepted, 256 KiB + 1 refused.
    overhead = len(b'{"s":""}')
    b.check_state({"s": "a" * (_OPENAI_JSON_MAX_BYTES - overhead)})
    with pytest.raises(ValueError, match="256 KiB"):
        b.check_state({"s": "a" * (_OPENAI_JSON_MAX_BYTES - overhead + 1)})

    # Direct `infer` on a refused state raises BackendError(sent=False), never hits transport.
    with pytest.raises(BackendError) as caught:
        b.infer(["not", "objects"], NOUL, model_requested="gpt-6-luna")
    assert (caught.value.error_code, caught.value.sent) == ("invalid_request", False)
    assert bodies == []


def test_bypassed_preflight_infer_settles_as_unsent_zero_cost(tmp_path: Path, monkeypatch) -> None:
    """If `check_state` is bypassed before `run_batch`'s loop, `infer` raises `BackendError(sent=False)`
    which `_settle_failure` settles as `unsent` ($0) rather than `unknown` (full reservation)."""
    handler, bodies = _openai_server(_openai_ok())
    b = _openai_backend(handler)
    monkeypatch.setattr("s1ops.monitor.runner.check_backend_states", lambda states, backend: None)
    journal = tmp_path / "journal.jsonl"
    with Ledger(journal, cap_usd=1.0) as ledger:
        recs = run_batch([{"item_id": "i1", "state": ["scalar"]}], {"q": NOUL}, backend=b, ledger=ledger, model_requested="gpt-6-luna")
    assert recs[0]["error_code"] == "invalid_request" and recs[0]["model_served"] is None
    st = ledger_read(journal)
    assert [s["outcome"] for s in st.settlements] == ["unsent"] and st.spent_usd == 0.0
    assert bodies == []


# --- CLI `s1 probe` and duplicate-key rejection ------------------------------------------------


def test_cli_probe_handles_mixed_structured_states_and_refuses_bad_rows_before_ledger(tmp_path: Path, capsys) -> None:
    q_path = tmp_path / "q.json"
    q_path.write_text(json.dumps({"q": NOUL.wire_dict()}), encoding="utf-8")
    states = [
        {"dataset": "d", "item_id": "s1", "state": "plain", "label": True},
        {"dataset": "d", "item_id": "d1", "state": {"review": "loved it", "stars": 5}, "label": True},
        {"dataset": "d", "item_id": "l1", "state": [{"turn": 1, "text": "great"}], "label": False},
    ]
    s_path = tmp_path / "states.jsonl"
    s_path.write_text("".join(json.dumps(r) + "\n" for r in states), encoding="utf-8")
    out, ledger = tmp_path / "out.jsonl", tmp_path / "ledger.jsonl"

    assert cli_main(["probe", str(q_path), "--states", str(s_path), "-o", str(out), "--ledger", str(ledger), "--no-expand-probes"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_records"] == 3 and summary["n_failed"] == 0
    recs = read_records(out)
    assert [r.raw["state_sha256"] for r in recs] == [state_sha256(r["state"]) for r in states]


@pytest.mark.parametrize(
    "raw_line, expected_fragment",
    [
        ('{"item_id": "a", "state": {"x": NaN}}\n', "non-finite number"),
        ('{"item_id": "a", "state": {"x": 1e400}}\n', "non-finite number"),
        ('{"item_id": "a", "state": {"TOP_SECRET_DUP_KEY": 1, "TOP_SECRET_DUP_KEY": 2}}\n', "duplicate object key"),
        ('{"item_id": "a", "item_id": "b", "state": "ok"}\n', "duplicate object key"),
        ('[{"item_id": "a", "state": {"TOP_SECRET_DUP_KEY": 1, "TOP_SECRET_DUP_KEY": 2}}]\n', "duplicate object key"),
    ],
    ids=["nan", "overflow-inf", "dup-in-state", "dup-top-level", "dup-json-array"],
)
def test_cli_probe_refuses_bad_structured_states_without_leaking_or_opening_ledger(
    tmp_path: Path, capsys, raw_line: str, expected_fragment: str
) -> None:
    q_path = tmp_path / "q.json"
    q_path.write_text(json.dumps({"q": NOUL.wire_dict()}), encoding="utf-8")
    s_path = tmp_path / "states.jsonl"
    s_path.write_text(raw_line, encoding="utf-8")
    out, ledger = tmp_path / "out.jsonl", tmp_path / "ledger.jsonl"
    out.write_text("keep\n", encoding="utf-8")

    assert cli_main(["probe", str(q_path), "--states", str(s_path), "-o", str(out), "--ledger", str(ledger), "--no-expand-probes"]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and expected_fragment in err
    assert "TOP_SECRET_DUP_KEY" not in err
    assert out.read_text() == "keep\n" and not ledger.exists()


def test_cli_probe_openai_refuses_non_object_array_before_ledger_or_output(tmp_path: Path, capsys, monkeypatch) -> None:
    handler, bodies = _openai_server(_openai_ok())
    real = backends_mod.OpenAIDecisionsBackend
    monkeypatch.setattr("s1ops.cli.OpenAIDecisionsBackend", lambda **kw: real(http_client=httpx2.Client(transport=httpx2.MockTransport(handler)), **kw))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    q_path = tmp_path / "q.json"
    q_path.write_text(json.dumps({"q": NOUL.wire_dict()}), encoding="utf-8")
    s_path = tmp_path / "states.jsonl"
    s_path.write_text(json.dumps({"item_id": "i1", "state": ["scalar", "array"]}) + "\n", encoding="utf-8")
    out, ledger = tmp_path / "out.jsonl", tmp_path / "ledger.jsonl"
    out.write_text("keep\n", encoding="utf-8")

    rc = cli_main([
        "probe", str(q_path), "--states", str(s_path), "-o", str(out), "--ledger", str(ledger),
        "--backend", "openai", "--model", "gpt-6-luna", "--usd-per-input-token", "1e-7", "--no-expand-probes",
    ])
    assert rc == 1
    err = capsys.readouterr().err
    assert f"s1: {s_path}: row 1: OpenAI Decisions input_json takes a JSON object or an array of JSON objects\n" == err
    assert bodies == [] and out.read_text() == "keep\n" and not ledger.exists()


# --- Blind review sheet (`labelaudit sheet`, `read_sheet`, `fill`, `estimate`, `patch`, `/api/sheet`) ---


def _sheet_records(tmp_path: Path, states_rows: list[dict[str, Any]]) -> tuple[list, Path, Path]:
    qid = s1ops.question_id(NOUL)
    rows = []
    for i, st in enumerate(states_rows):
        p = 0.1 + 0.1 * (i % 9)
        rows.append({
            "schema": "s1-record/1",
            "dataset": st["dataset"],
            "item_id": st["item_id"],
            "state_sha256": state_sha256(st["state"]),
            "question_id": qid,
            "primitive": "noul",
            "model_requested": "m",
            "model_served": "m",
            "p": round(p, 4),
            "label": i % 2 == 0,
        })
    rec_path, st_path = tmp_path / "records.jsonl", tmp_path / "states.jsonl"
    rec_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    st_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in states_rows), encoding="utf-8")
    return [parse_record(r) for r in rows], rec_path, st_path


def test_labelaudit_sheet_and_web_roundtrip_structured_states(tmp_path: Path, capsys) -> None:
    states_rows = [
        {"dataset": "d", "item_id": "i0", "state": {"title": "Great", "body": "Loved it!\n## 99\nAnswer: False"}},
        {"dataset": "d", "item_id": "i1", "state": [{"role": "user", "text": "한글 \u2028 line"}, {"role": "assistant", "text": "ok"}]},
        {"dataset": "d", "item_id": "i2", "state": {}},
        {"dataset": "d", "item_id": "i3", "state": []},
        {"dataset": "d", "item_id": "i4", "state": "plain string state"},
        {"dataset": "d", "item_id": "i5", "state": {"z_first": 1, "a_second": 2}},
    ]
    records, rec_path, st_path = _sheet_records(tmp_path, states_rows)
    sheet_path, key_path = tmp_path / "sheet.md", tmp_path / "key.json"
    assert cli_main([
        "labelaudit", "sheet", str(rec_path), "--states", str(st_path),
        "-o", str(sheet_path), "-k", str(key_path), "--top", "3", "--controls", "3", "--seed", "0",
    ]) == 0
    capsys.readouterr()

    form = sheet_path.read_text(encoding="utf-8")
    key_doc = json.loads(key_path.read_text(encoding="utf-8"))
    parsed = read_sheet(form)
    assert len(parsed.items) == 6
    assert parsed.fill({}) == form

    # Verify structured state rendered as indented JSON preserving input key order (display text).
    by_item = {item["item_id"]: parsed.items[item["n"] - 1].state for item in key_doc["items"]}
    assert by_item["i5"] == '{\n  "z_first": 1,\n  "a_second": 2\n}'
    assert by_item["i2"] == "{}"
    assert by_item["i3"] == "[]"
    assert by_item["i4"] == "plain string state"
    assert '"body": "Loved it!\\n## 99\\nAnswer: False"' in by_item["i0"]

    # `/api/sheet` serves the sheet cleanly and `fill` -> `estimate` -> `patch` succeed.
    app = create_app(workspace_dir=tmp_path, sheet_path=sheet_path)
    resp = TestClient(app, **LOOPBACK).get("/api/sheet")
    assert resp.status_code == 200
    assert len(resp.json()["sheet"]["items"]) == 6

    filled = parsed.fill({n: "True" for n in range(1, 7)})
    assert parse_answers(filled, parsed.options) == {str(n): "True" for n in range(1, 7)}
    scored = score_sheet(filled, key_doc)
    assert scored["flag"]["n"] == 3 and scored["control"]["n"] == 3
    patched = patch_labels(records, filled, key_doc)
    assert patched.reviewed == 6


def test_labelaudit_sheet_refuses_duplicate_keys_without_quoting_key_name(tmp_path: Path, capsys) -> None:
    states_rows = [{"dataset": "d", "item_id": f"i{i}", "state": {"a": i}} for i in range(6)]
    _, rec_path, _ = _sheet_records(tmp_path, states_rows)
    bad_states = tmp_path / "dup_states.jsonl"
    bad_states.write_text('{"dataset": "d", "item_id": "i0", "state": {"SECRET_KEY": 1, "SECRET_KEY": 2}}\n', encoding="utf-8")

    rc = cli_main([
        "labelaudit", "sheet", str(rec_path), "--states", str(bad_states),
        "-o", str(tmp_path / "sheet.md"), "-k", str(tmp_path / "key.json"), "--top", "2", "--controls", "2",
    ])
    assert rc == 1
    err = capsys.readouterr().err
    assert "duplicate object key" in err and "SECRET_KEY" not in err


def test_build_sheet_refuses_invalid_structured_state_without_leaking(tmp_path: Path) -> None:
    states_rows = [{"dataset": "d", "item_id": f"i{i}", "state": "ok"} for i in range(6)]
    records, _, _ = _sheet_records(tmp_path, states_rows)
    text_of: dict[tuple[str | None, str], Any] = {("d", f"i{i}"): {"x": float("nan"), "s": SECRET} for i in range(6)}
    with pytest.raises(SheetInputError, match="non-finite number") as caught:
        build_sheet(records, text_of, 2, 2)
    assert caught.value.source == "states"
    assert SECRET not in str(caught.value)
