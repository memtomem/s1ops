"""OpenAI and vLLM chat completion `logprobs` -> `s1-record/1` answers, rows and batch import."""

from __future__ import annotations

from enum import StrEnum
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import s1ops as s1
from s1ops.bridges.logprobs import (
    MAX_COMPLETION_TOKENS,
    MAX_TOP_LOGPROBS,
    LogprobsError,
    answer_from_logprobs,
    record_from_chat_completion,
)

PIP_ONLY = (
    "import sys\n"
    "for name in ('s1ops.cli', 's1ops.demo', 's1ops.registry', 's1ops.web', 'fastapi', 'starlette', 'uvicorn', 'httpx', 'pytest'):\n"
    "    sys.modules[name] = None\n"
)


def _step(token: str, probs: list[tuple[str, float]], *, step_prob: float | None = None, step_bytes=None) -> dict:
    chosen_lp = math.log(step_prob if step_prob is not None else dict(probs)[token])
    out: dict = {
        "token": token,
        "logprob": chosen_lp,
        "top_logprobs": [{"token": tok, "logprob": math.log(p)} for tok, p in probs],
    }
    if step_bytes is not None:
        out["bytes"] = step_bytes
    return out


def _completion(
    steps: list[dict],
    *,
    model: str = "gpt-4o-mini-2024-07-18",
    finish_reason: str = "stop",
    content: str | None = None,
    refusal: str | None = None,
) -> dict:
    text = "".join(s["token"] for s in steps) if content is None else content
    msg: dict = {"role": "assistant", "content": text}
    if refusal is not None:
        msg["refusal"] = refusal
    return {
        "id": "chatcmpl-test",
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": msg,
                "logprobs": {"content": steps},
            }
        ],
    }


def test_bpe_surface_variants_aggregate_and_renormalize_for_all_primitives() -> None:
    q_noul = s1.NoulQuestion(instructions="Does the customer ask for a refund?")
    comp = _completion(
        [
            _step(
                "Yes",
                [
                    ("Yes", 0.78),
                    (" yes", 0.06),
                    ("No", 0.14),
                    (" no", 0.01),
                    (".", 0.005),
                ],
            )
        ]
    )
    row = record_from_chat_completion(
        comp,
        dataset="refunds",
        item_id="t-1",
        question=q_noul,
        model_requested="gpt-4o-mini",
        label=True,
        latency_ms=np.float64(84.5),
        state="sensitive customer message",
    )
    assert row["p"] == pytest.approx(0.84 / 0.99)
    assert row["model_served"] == "gpt-4o-mini-2024-07-18"
    assert "state" not in row and row["state_sha256"] == s1.state_sha256("sensitive customer message")
    parsed = s1.parse_record(row)
    assert parsed.probs == pytest.approx((0.15 / 0.99, 0.84 / 0.99))

    # Choice question with single-token prompt codes mapped through `aliases`.
    q_choice = s1.ChoiceQuestion(
        instructions="Which team owns this ticket?",
        criteria={"billing": "Payments", "technical_support": "Outages", "other": "Everything else"},
    )
    choice_ans = answer_from_logprobs(
        [{"token": " B", "logprob": math.log(0.60)}, {"token": "b", "logprob": math.log(0.10)}, {"token": "A", "logprob": math.log(0.20)}, {"token": "C", "logprob": math.log(0.05)}],
        question=q_choice,
        aliases={"billing": ("A",), "technical_support": ("B",), "other": ("C",)},
    )
    assert choice_ans["choice"] == "technical_support"
    assert list(choice_ans["probabilities"]) == ["billing", "technical_support", "other"]
    assert choice_ans["probabilities"]["technical_support"] == pytest.approx(0.70 / 0.95)
    assert choice_ans["confidence"] == pytest.approx(0.70 / 0.95)

    # Score question from a vLLM-style `{token: logprob}` mapping and integer level count.
    score_ans = answer_from_logprobs(
        {"0": math.log(0.10), "1": math.log(0.20), " 2": math.log(0.65), "other": math.log(0.03)},
        primitive="score",
        levels=3,
    )
    assert list(score_ans["probabilities"]) == ["0", "1", "2"]
    assert score_ans["confidence"] == pytest.approx(0.65 / 0.95)
    assert score_ans["score"] == pytest.approx((0 * 0.10 + 1 * 0.20 + 2 * 0.65) / 0.95)


def test_sdk_attribute_objects_leading_whitespace_and_sampled_token_outside_top_k() -> None:
    q = s1.NoulQuestion(instructions="Approve?")
    ws_step = SimpleNamespace(
        token="\n",
        logprob=-0.01,
        top_logprobs=[
            SimpleNamespace(token="\n", logprob=-0.01, bytes=[10]),
            SimpleNamespace(token=" ", logprob=-5.0, bytes=[32]),
        ],
    )
    # Sampled token `"no"` was outside top-2 (`"yes"`, `"Yes"`), and `bytes` is present on step only.
    decision_step = SimpleNamespace(
        token="no",
        logprob=math.log(0.08),
        bytes=[110, 111],
        top_logprobs=[
            SimpleNamespace(token="yes", logprob=math.log(0.70), bytes=None),
            SimpleNamespace(token="Yes", logprob=math.log(0.15), bytes=None),
        ],
    )
    sdk_obj = SimpleNamespace(
        model="Qwen/Qwen2.5-7B-Instruct",
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="\nno", refusal=None),
                logprobs=SimpleNamespace(content=[ws_step, decision_step]),
            )
        ],
    )
    row = record_from_chat_completion(
        sdk_obj,
        item_id="i-1",
        question=q,
        model_requested="qwen",
    )
    assert row["p"] == pytest.approx(0.85 / 0.93)

    # When step.token IS already in top_logprobs (even if bytes is only on step), it must not be double-counted.
    same_step = _step("yes", [("yes", 0.80), ("no", 0.15)], step_bytes=[121, 101, 115])
    ans = answer_from_logprobs(same_step, question=q)
    assert ans["p"] == pytest.approx(0.80 / 0.95)


def test_multi_token_or_ambiguous_completions_are_refused_unless_token_index_is_given() -> None:
    q_score = s1.ScoreQuestion(instructions="Urgency?", criteria=["low", "med", "high"])
    # `"10"` split across two tokens `"1"` and `"0"` must NOT be misread as level `1`.
    two_digits = _completion(
        [
            _step("1", [("1", 0.80), ("0", 0.15)]),
            _step("0", [("0", 0.90), ("1", 0.05)]),
        ]
    )
    with pytest.raises(LogprobsError) as exc:
        record_from_chat_completion(two_digits, item_id="i-10", question=q_score, model_requested="m")
    assert exc.value.error_code == "unmatched_token"

    # Explicit `token_index=1` selects the answer token after a fixed prefix token `"Answer:"`.
    prefixed = _completion(
        [
            _step("Answer:", [("Answer:", 0.99), ("Result:", 0.005)]),
            _step(" 2", [(" 2", 0.75), (" 1", 0.20)]),
        ]
    )
    row = record_from_chat_completion(
        prefixed,
        item_id="i-pref",
        question=q_score,
        model_requested="m",
        token_index=1,
    )
    assert row["probabilities"]["2"] == pytest.approx(0.75 / 0.95)

    too_long = _completion([_step(" ", [(" ", 0.9), ("\n", 0.05)])] * (MAX_COMPLETION_TOKENS + 1))
    with pytest.raises(LogprobsError) as exc_long:
        record_from_chat_completion(too_long, item_id="i-long", question=q_score, model_requested="m")
    assert exc_long.value.error_code == "unmatched_token"

    # A 66-step completion with malformed/empty `top_logprobs` on step 65 still raises `missing_logprobs` under `on_unmatched='error_record'`.
    long_malformed_tail = _completion(
        [*([_step(" ", [(" ", 0.9), ("\n", 0.05)])] * (MAX_COMPLETION_TOKENS + 1)), {"token": " ", "logprob": -0.1, "top_logprobs": []}]
    )
    with pytest.raises(LogprobsError) as exc_tail:
        record_from_chat_completion(long_malformed_tail, item_id="i-tail", question=q_score, model_requested="m", on_unmatched="error_record")
    assert exc_tail.value.error_code == "missing_logprobs"


def test_missing_single_candidate_low_mass_and_corrupt_logprobs_are_refused() -> None:
    q = s1.NoulQuestion(instructions="Refund?")

    # Single candidate in top_logprobs would falsely inflate 0.80 to 1.0 if renormalized.
    with pytest.raises(LogprobsError) as single:
        answer_from_logprobs([{"token": "yes", "logprob": math.log(0.80)}], question=q)
    assert single.value.error_code == "missing_logprobs"

    # Float32 serialization jitter (+5e-7) is clamped, while a genuinely positive number is refused.
    jitter = answer_from_logprobs([{"token": "yes", "logprob": 5e-7}, {"token": "no", "logprob": -20.0}], question=q)
    assert jitter["p"] == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(LogprobsError) as pos:
        answer_from_logprobs([{"token": "yes", "logprob": 0.05}, {"token": "no", "logprob": -1.0}], question=q)
    assert pos.value.error_code == "invalid_logprobs"

    # Duplicate raw candidate entries (including one with `bytes` and one without) or probabilities summing past 1.02 are refused.
    with pytest.raises(LogprobsError) as dup:
        answer_from_logprobs(
            [{"token": "yes", "logprob": -0.3}, {"token": "yes", "logprob": -0.3}],
            question=q,
        )
    assert dup.value.error_code == "invalid_logprobs"

    with pytest.raises(LogprobsError) as dup_mixed_bytes:
        answer_from_logprobs(
            [
                {"token": "yes", "logprob": math.log(0.4), "bytes": [121, 101, 115]},
                {"token": "yes", "logprob": math.log(0.4)},
            ],
            question=q,
        )
    assert dup_mixed_bytes.value.error_code == "invalid_logprobs"

    with pytest.raises(LogprobsError) as dup_diff_bytes:
        answer_from_logprobs(
            [
                {"token": "yes", "logprob": math.log(0.3), "bytes": [121, 101, 115]},
                {"token": "yes", "logprob": math.log(0.3), "bytes": [1]},
            ],
            question=q,
        )
    assert dup_diff_bytes.value.error_code == "invalid_logprobs"

    # Sampled token already in `top_logprobs` with contradictory step `logprob` raises `invalid_logprobs`.
    contradictory = {
        "id": "c-contra",
        "model": "gpt-4o-mini",
        "choices": [{
            "finish_reason": "stop",
            "logprobs": {"content": [{
                "token": "yes",
                "logprob": math.log(0.01),
                "top_logprobs": [
                    {"token": "yes", "logprob": math.log(0.90)},
                    {"token": "no", "logprob": math.log(0.10)},
                ],
            }]},
        }],
    }
    with pytest.raises(LogprobsError) as contra_err:
        record_from_chat_completion(contradictory, item_id="i-contra", question=q, model_requested="m", on_unmatched="error_record")
    assert contra_err.value.error_code == "invalid_logprobs"

    # Floating-point boundary: `log(0.15)` + `log(0.35)` (= 0.4999999999999999 in IEEE-754) meets `min_mass=0.5`,
    # `log(0.3)` + `log(0.7)` meets `min_mass=1.0`, while `0.499` fails `min_mass=0.5`.
    boundary_half = answer_from_logprobs(
        [{"token": "yes", "logprob": math.log(0.15)}, {"token": "no", "logprob": math.log(0.35)}, {"token": "?", "logprob": math.log(0.50)}],
        question=q,
        min_mass=0.5,
    )
    assert boundary_half["p"] == pytest.approx(0.30)
    boundary_one = answer_from_logprobs(
        [{"token": "yes", "logprob": math.log(0.30)}, {"token": "no", "logprob": math.log(0.70)}],
        question=q,
        min_mass=1.0,
    )
    assert boundary_one["p"] == pytest.approx(0.30)
    with pytest.raises(LogprobsError) as just_below:
        answer_from_logprobs(
            [{"token": "yes", "logprob": math.log(0.149)}, {"token": "no", "logprob": math.log(0.35)}, {"token": "?", "logprob": math.log(0.501)}],
            question=q,
            min_mass=0.5,
        )
    assert just_below.value.error_code == "low_mass"

    # Underflowed logprobs (-1000, -1001) do not slip past a tiny positive `min_mass` such as `1e-15`.
    with pytest.raises(LogprobsError) as underflowed:
        answer_from_logprobs({"yes": -1000.0, "no": -1001.0}, question=q, min_mass=1e-15)
    assert underflowed.value.error_code == "low_mass"

    # Duplicate keys yielded by a custom `Mapping.items()` are refused just like duplicate sequence entries.
    class _DupMapping(dict):
        def items(self):  # type: ignore[override]
            return iter([("yes", math.log(0.4)), ("yes", math.log(0.4)), ("no", math.log(0.1))])

    with pytest.raises(LogprobsError) as dup_map:
        answer_from_logprobs(_DupMapping(), question=q)
    assert dup_map.value.error_code == "invalid_logprobs"

    # Contradiction between `message.content` ("no") and `logprobs.content` ("yes") raises `invalid_logprobs` without quoting text.
    mismatch_msg = _completion([_step("yes", [("yes", 0.90), ("no", 0.10)])], content="no SECRET_ECHO")
    with pytest.raises(LogprobsError) as msg_err:
        record_from_chat_completion(mismatch_msg, item_id="i-msg", question=q, model_requested="m", on_unmatched="error_record")
    assert msg_err.value.error_code == "invalid_logprobs" and "SECRET_ECHO" not in str(msg_err.value)

    # A sampled token missing from top_logprobs cannot be more probable than a returned candidate.
    impossible_rank = {"token": "no", "logprob": math.log(0.70), "top_logprobs": [{"token": "yes", "logprob": math.log(0.20)}, {"token": "Yes", "logprob": math.log(0.10)}]}
    with pytest.raises(LogprobsError) as rank_err:
        answer_from_logprobs(impossible_rank, question=q)
    assert rank_err.value.error_code == "invalid_logprobs"

    # Candidates summing past 1 by more than float rounding are refused in every input form.
    overfull = [("yes", 0.76), ("no", 0.25)]
    for form in (
        {tok: math.log(p) for tok, p in overfull},
        [{"token": tok, "logprob": math.log(p)} for tok, p in overfull],
        {"top_logprobs": [{"token": tok, "logprob": math.log(p)} for tok, p in overfull]},
    ):
        with pytest.raises(LogprobsError) as over_err:
            answer_from_logprobs(form, question=q, min_mass=1.0)
        assert over_err.value.error_code == "invalid_logprobs"

    # A refusal field that is not a string is malformed metadata, not a model refusal.
    for bad_refusal in (False, 0, {}):
        comp = _completion([_step("yes", [("yes", 0.9), ("no", 0.1)])])
        comp["choices"][0]["message"]["refusal"] = bad_refusal
        with pytest.raises(LogprobsError) as ref_err:
            record_from_chat_completion(comp, item_id="i-ref", question=q, model_requested="m", on_unmatched="error_record")
        assert ref_err.value.error_code == "invalid_logprobs"

    # `LogprobsError` accepts only its six documented codes.
    with pytest.raises(ValueError, match="error_code must be one of"):
        LogprobsError("arbitrary", "bad code")
    for missing_lp_step in (
        {"token": "no", "top_logprobs": [{"token": "yes", "logprob": math.log(0.70)}, {"token": "Yes", "logprob": math.log(0.15)}]},
        {"token": "no", "logprob": None, "top_logprobs": [{"token": "yes", "logprob": math.log(0.70)}, {"token": "Yes", "logprob": math.log(0.15)}]},
    ):
        with pytest.raises(LogprobsError) as missing_sampled_lp:
            answer_from_logprobs(missing_lp_step, question=q)
        assert missing_sampled_lp.value.error_code == "invalid_logprobs"

    # A step mapping/object lacking `top_logprobs` raises `missing_logprobs`, while a flat `{token: logprob}`
    # mapping containing the literal vocabulary token `"top_logprobs"` is parsed as a mapping.
    for step_without_top in ({"token": "yes", "logprob": -0.1}, SimpleNamespace(token="yes", logprob=-0.1)):
        with pytest.raises(LogprobsError) as no_top_field:
            answer_from_logprobs(step_without_top, question=q)
        assert no_top_field.value.error_code == "missing_logprobs"
    reserved_tok_map = {"yes": math.log(0.80), "no": math.log(0.15), "top_logprobs": math.log(0.01)}
    assert answer_from_logprobs(reserved_tok_map, question=q)["p"] == pytest.approx(0.80 / 0.95)

    # Multi-token completions with empty/missing `top_logprobs` still raise `missing_logprobs` under `on_unmatched='error_record'`.
    multi_empty_top = {
        "id": "c-mempty",
        "model": "gpt-4o-mini",
        "choices": [{
            "finish_reason": "stop",
            "logprobs": {"content": [
                {"token": "not", "logprob": -0.2, "top_logprobs": []},
                {"token": "yes", "logprob": -0.1, "top_logprobs": []},
            ]},
        }],
    }
    with pytest.raises(LogprobsError) as multi_empty_err:
        record_from_chat_completion(multi_empty_top, item_id="i-mempty", question=q, model_requested="m", on_unmatched="error_record")
    assert multi_empty_err.value.error_code == "missing_logprobs"

    # Token-step objects/mappings holding only `top_logprobs` (no `token` or `logprob`) are accepted.
    bare_candidates = [{"token": "yes", "logprob": math.log(0.80)}, {"token": "no", "logprob": math.log(0.15)}]
    assert answer_from_logprobs({"top_logprobs": bare_candidates}, question=q)["p"] == pytest.approx(0.80 / 0.95)
    assert answer_from_logprobs(SimpleNamespace(top_logprobs=bare_candidates), question=q)["p"] == pytest.approx(0.80 / 0.95)

    # Explicit `token_index` requires a string `token` on the chosen step.
    for bad_step in ({"logprob": -0.1, "top_logprobs": bare_candidates}, {"token": None, "logprob": -0.1, "top_logprobs": bare_candidates}):
        bad_comp = {"id": "c-bad", "model": "gpt-4o-mini", "choices": [{"finish_reason": "stop", "logprobs": {"content": [bad_step]}}]}
        with pytest.raises(LogprobsError) as missing_tok:
            record_from_chat_completion(bad_comp, item_id="i-bad", question=q, model_requested="m", token_index=0, on_unmatched="error_record")
        assert missing_tok.value.error_code == "invalid_logprobs"

    # Candidate validation runs BEFORE unmatched-token classification, so `on_unmatched='error_record'` never masks malformed logprobs.
    unmatched_empty_top = {"id": "c-u1", "model": "gpt-4o-mini", "choices": [{"finish_reason": "stop", "logprobs": {"content": [{"token": "maybe", "logprob": -0.5, "top_logprobs": []}]}}]}
    with pytest.raises(LogprobsError) as empty_top_err:
        record_from_chat_completion(unmatched_empty_top, item_id="i-u1", question=q, model_requested="m", on_unmatched="error_record")
    assert empty_top_err.value.error_code == "missing_logprobs"

    unmatched_pos_lp = {"id": "c-u2", "model": "gpt-4o-mini", "choices": [{"finish_reason": "stop", "logprobs": {"content": [{"token": "maybe", "logprob": -0.5, "top_logprobs": [{"token": "maybe", "logprob": 2.0}, {"token": "yes", "logprob": -1.0}]}]}}]}
    with pytest.raises(LogprobsError) as pos_lp_err:
        record_from_chat_completion(unmatched_pos_lp, item_id="i-u2", question=q, model_requested="m", on_unmatched="error_record")
    assert pos_lp_err.value.error_code == "invalid_logprobs"

    with pytest.raises(LogprobsError) as over_one:
        answer_from_logprobs(
            [{"token": "yes", "logprob": math.log(0.7)}, {"token": "no", "logprob": math.log(0.7)}],
            question=q,
        )
    assert over_one.value.error_code == "invalid_logprobs"

    # Low covered mass (< min_mass) raises `low_mass` instead of stretching 0.02 vs 0.01 to 0.67.
    with pytest.raises(LogprobsError) as low:
        answer_from_logprobs(
            [{"token": "Sure", "logprob": math.log(0.95)}, {"token": "yes", "logprob": math.log(0.02)}, {"token": "no", "logprob": math.log(0.01)}],
            question=q,
            min_mass=0.5,
        )
    assert low.value.error_code == "low_mass"

    # Oversized iterables are bounded without consuming everything.
    class _InfiniteMapping(dict):
        def items(self):  # type: ignore[override]
            return ((f"tok-{i}", -10.0) for i in itertools.count())

    with pytest.raises(LogprobsError) as huge:
        answer_from_logprobs(_InfiniteMapping(), question=q)
    assert huge.value.error_code == "invalid_logprobs" and str(MAX_TOP_LOGPROBS) in str(huge.value)


def test_case_collisions_and_alias_validation() -> None:
    with pytest.raises(ValueError, match="share a normalized token"):
        answer_from_logprobs(
            {"A": math.log(0.7), "a": math.log(0.3)},
            primitive="choice",
            options=["A", "a"],
            case_sensitive=False,
        )
    ans = answer_from_logprobs(
        {"A": math.log(0.7), "a": math.log(0.3)},
        primitive="choice",
        options=["A", "a"],
        case_sensitive=True,
    )
    assert ans["choice"] == "A" and ans["probabilities"] == pytest.approx({"A": 0.7, "a": 0.3})

    # String subclasses (`np.str_` and `StrEnum`) work cleanly in `options`, `aliases` and `label`.
    class _Desk(StrEnum):
        BILLING = "billing"
        OTHER = "other"

    sub_ans = answer_from_logprobs(
        {"A": math.log(0.8), "B": math.log(0.2)},
        primitive="choice",
        options=[np.str_("billing"), _Desk.OTHER],
        aliases={_Desk.BILLING: (np.str_("A"),), np.str_("other"): ("B",)},
    )
    assert sub_ans["choice"] == "billing" and type(sub_ans["choice"]) is str
    sub_row = record_from_chat_completion(
        _completion([_step("A", [("A", 0.8), ("B", 0.2)])]),
        item_id="i-sub",
        question_id="q-0000000000000001",
        primitive="choice",
        options=[np.str_("billing"), _Desk.OTHER],
        aliases={_Desk.BILLING: ("A",), _Desk.OTHER: ("B",)},
        model_requested="m",
        label=_Desk.BILLING,
    )
    assert sub_row["choice"] == "billing" and sub_row["label"] == "billing"

    # Partial aliases (leaving out `False`) or `1` colliding with `True` in noul are refused.
    with pytest.raises(ValueError, match="every target class"):
        answer_from_logprobs({"예": -0.1, "아니오": -2.4}, primitive="noul", aliases={True: ("예",)})
    with pytest.raises(ValueError, match="target classes"):
        answer_from_logprobs({"예": -0.1, "아니오": -2.4}, primitive="noul", aliases={1: ("예",), 0: ("아니오",)})


def test_on_unmatched_error_record_and_safe_v1_zero_state() -> None:
    q = s1.NoulQuestion(instructions="Refund?")
    secret = "SECRET_CUSTOMER_CARD_4242_\ud800"
    clean_secret = "SECRET_CUSTOMER_CARD_4242"

    cases = [
        ("refusal", _completion([_step("I", [("I", 0.9), ("Sorry", 0.05)])], refusal=secret)),
        ("content_filter", _completion([_step("x", [("x", 0.9), ("y", 0.05)])], finish_reason="content_filter", content=secret)),
        ("unmatched_token", _completion([_step(secret, [(secret, 0.9), ("other", 0.05)])])),
        ("low_mass", _completion([_step("yes", [("yes", 0.05), ("no", 0.02), (secret, 0.90)])])),
    ]
    for expected_code, payload in cases:
        with pytest.raises(LogprobsError) as raised:
            record_from_chat_completion(payload, item_id="t-1", question=q, model_requested="gpt-4o-mini")
        assert raised.value.error_code == expected_code
        assert clean_secret not in str(raised.value)

        failed_row = record_from_chat_completion(
            payload,
            item_id=f"t-{expected_code}",
            question=q,
            model_requested="gpt-4o-mini",
            on_unmatched="error_record",
            latency_ms=55.0,
            state=clean_secret,
        )
        assert failed_row["model_served"] is None and failed_row["error_code"] == expected_code
        assert "latency_ms" not in failed_row and clean_secret not in json.dumps(failed_row)
        assert s1.parse_record(failed_row).model_served is None

    # Out-of-domain labels are refused even on failed rows (`on_unmatched='error_record'`).
    q_score3 = s1.ScoreQuestion(instructions="Urgency?", criteria=["low", "med", "high"])
    q_choice2 = s1.ChoiceQuestion(instructions="Which desk?", criteria={"billing": "Pay", "other": "Rest"})
    refusal_payload = _completion([_step("I", [("I", 0.9), ("Sorry", 0.05)])], refusal="cannot answer")
    with pytest.raises(s1.RecordBuildError):
        record_from_chat_completion(refusal_payload, item_id="t-s", question=q_score3, model_requested="m", on_unmatched="error_record", label=99)
    with pytest.raises(s1.RecordBuildError):
        record_from_chat_completion(refusal_payload, item_id="t-c", question=q_choice2, model_requested="m", on_unmatched="error_record", label="unknown")

    # Configuration mistakes (`missing_logprobs`, `invalid_logprobs`) still raise under `on_unmatched='error_record'`.
    no_lp = {"id": "c-1", "model": "gpt-4o-mini", "choices": [{"finish_reason": "stop", "message": {"content": "yes"}, "logprobs": None}]}
    with pytest.raises(LogprobsError) as cfg_err:
        record_from_chat_completion(
            no_lp,
            item_id="t-cfg",
            question=q,
            model_requested="gpt-4o-mini",
            on_unmatched="error_record",
        )
    assert cfg_err.value.error_code == "missing_logprobs"


def test_from_logprobs_example_and_python_guide_snippet_run_under_pip_only(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    guide = (root / "docs" / "PYTHON.md").read_text(encoding="utf-8")
    section = guide.split("## Convert OpenAI or vLLM chat completion logprobs\n", 1)[1].split("\n## ", 1)[0]
    snippet = section.split("```python\n", 1)[1].split("```", 1)[0]
    env = {"PYTHONPATH": str(root / "src"), "PATH": ""}
    out = subprocess.run(
        [sys.executable, "-c", PIP_ONLY + snippet],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.strip() == "0.8485"

    # End-to-end `examples/from_logprobs.py` over wrapped, raw (with literal U+2028 in content) and OpenAI Batch API rows, then label backfill + gate.
    log_path = tmp_path / "completions.jsonl"
    rows_initial = [
        {"id": "t-1", "completion": _completion([_step("yes", [("yes", 0.88), ("no", 0.10)])]), "latency_ms": 40},
        {
            **_completion(
                [
                    _step("no", [("no", 0.91), ("yes", 0.07)]),
                    _step("\u2028", [("\u2028", 0.99), ("\n", 0.005)]),
                ],
                content="no\u2028",
            ),
            "id": "t-2",
        },
        {"custom_id": "t-3", "response": {"status_code": 200, "body": _completion([_step("Yes", [("Yes", 0.55), ("No", 0.43)])])}},
        {"custom_id": "t-4", "response": {"status_code": 503, "body": None}},
        {"custom_id": "t-5", "response": {"status_code": 200, "body": None}},
        {"custom_id": "t-6", "response": {"status_code": 200.0, "body": _completion([_step("Yes", [("Yes", 0.55), ("No", 0.43)])])}},
    ]
    log_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_initial), encoding="utf-8")
    script = str(root / "examples" / "from_logprobs.py")

    # Malformed non-integer batch `status_code` is never echoed into stderr on failure.
    bad_batch = tmp_path / "bad_batch.jsonl"
    bad_batch.write_text('{"custom_id": "t-x", "response": {"status_code": "SECRET_STATUS_TEXT", "body": null}}\n', encoding="utf-8")
    bad_cmd = (
        f"import runpy\nsys.argv = [{script!r}, {str(bad_batch)!r}, {str(tmp_path / 'ws_bad')!r}, "
        "'--question', 'Does the customer ask for a refund?', '--model', 'gpt-4o-mini']\n"
        f"runpy.run_path({script!r}, run_name='__main__')\n"
    )
    failed_proc = subprocess.run([sys.executable, "-c", PIP_ONLY + bad_cmd], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert failed_proc.returncode != 0 and "status invalid" in failed_proc.stderr and "SECRET_STATUS_TEXT" not in failed_proc.stderr
    cmd_code = (
        f"import runpy\nsys.argv = [{script!r}, {str(log_path)!r}, {str(tmp_path / 'ws')!r}, "
        "'--question', 'Does the customer ask for a refund?', '--model', 'gpt-4o-mini', '--on-unmatched', 'error-record']\n"
        f"runpy.run_path({script!r}, run_name='__main__')\n"
    )
    first_out = subprocess.run(
        [sys.executable, "-c", PIP_ONLY + cmd_code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "inserted=6" in first_out

    # Fill in labels on a second pass and confirm `labels_filled=3` without rewriting predictions.
    rows_labeled = [
        {**rows_initial[0], "label": "yes"},
        {**rows_initial[1], "label": False},
        {**rows_initial[2], "label": True},
        rows_initial[3],
        rows_initial[4],
        rows_initial[5],
    ]
    log_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_labeled), encoding="utf-8")
    second_out = subprocess.run(
        [sys.executable, "-c", PIP_ONLY + cmd_code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "labels_filled=3" in second_out

    records = s1.read_records(tmp_path / "ws" / "records.jsonl")
    assert len(records) == 6
    assert records[3].model_served is None and records[3].raw["error_code"] == "http_503"
    assert records[4].model_served is None and records[4].raw["error_code"] == "invalid_response"
    assert records[5].model_served is None and records[5].raw["error_code"] == "invalid_response"
    (grp,) = s1.select(records, allow_model_mismatch=True).groups
    assert grp.n == 3

    # A workspace `questions.json` carrying `x-s1-lint` (`ignore` / `inverse`) imports under the stripped wire `question_id`.
    q_file = tmp_path / "questions.json"
    q_doc = {
        "refund": {
            "type": "noul",
            "instructions": "Does the customer ask for a refund?",
            "x-s1-lint": {"ignore": ["JL010"], "inverse": {"instructions": "Does the customer ask for something other than a refund?"}},
        }
    }
    q_file.write_text(json.dumps(q_doc), encoding="utf-8")
    q_cmd = (
        f"import runpy\nsys.argv = [{script!r}, {str(log_path)!r}, {str(tmp_path / 'ws_qfile')!r}, "
        f"'--questions-file', {str(q_file)!r}, '--question-name', 'refund', '--model', 'gpt-4o-mini', '--on-unmatched', 'error-record']\n"
        f"runpy.run_path({script!r}, run_name='__main__')\n"
    )
    q_out = subprocess.run([sys.executable, "-c", PIP_ONLY + q_cmd], cwd=tmp_path, env=env, capture_output=True, text=True, check=True).stdout
    assert "inserted=6" in q_out
    expected_qid = s1.question_id(s1.NoulQuestion(instructions="Does the customer ask for a refund?"))
    assert {r.question_id for r in s1.read_records(tmp_path / "ws_qfile" / "records.jsonl")} == {expected_qid}
