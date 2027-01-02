"""Korean branches of JL010, JL011, JL012 and JL023's catch-all (`lint/text_ko.py`): each example in
`tests/data/korean_questions.json` gets exactly its findings, and a question without Hangul gets what it
got before."""

from __future__ import annotations

import json
import time
import unicodedata
from pathlib import Path

import pytest

from s1ops.demo import generate_workspace
from s1ops.lint import text_ko as KO
from s1ops.lint.lint import lint_path

EXAMPLES = Path(__file__).parent / "data" / "korean_questions.json"

# Every finding of every example: `_flag` names a construction the rule is for, `_ok` one it must not take.
EXPECTED = {
    "neg_flag_refund_not_requested": ["JL010", "JL060"],
    "neg_flag_no_space": ["JL010", "JL060"],
    "neg_flag_could_not_login": ["JL010", "JL060"],
    "neg_flag_is_not_payment": ["JL010", "JL060"],
    "neg_flag_not_resolved": ["JL010", "JL060"],
    "neg_flag_in_criteria_true": ["JL010", "JL050", "JL060"],
    "neg_ok_inside_an": ["JL060"],
    "neg_ok_nail_mot": ["JL060"],
    "neg_ok_existential_eopda": ["JL060"],
    "neg_ok_whether_or_not": ["JL060"],
    "neg_ok_not_only": ["JL060"],
    "neg_ok_or": ["JL060"],
    "neg_ok_yes_no": ["JL060"],
    "neg_ok_short_form_an": ["JL060"],
    "dneg_flag_cannot_not": ["JL010", "JL011", "JL060"],
    "dneg_flag_not_without": ["JL010", "JL011", "JL060"],
    "dneg_flag_not_that_not": ["JL010", "JL011", "JL060"],
    "dneg_flag_must": ["JL011", "JL060"],  # a choice: JL010 is for a Noul only
    "dneg_ok_two_clauses": ["JL010", "JL060"],  # one negation per clause: no JL011
    "dneg_ok_cannot_login": ["JL060"],
    "count_flag_how_many": ["JL012", "JL060"],
    "count_miss_times": ["JL060"],  # 몇 번 is left out: a count, or a seat or window number
    "count_miss_sum": ["JL060"],  # 합계 is left out: a request to add, or a document or a button
    "count_flag_at_least_n": ["JL012", "JL060"],
    "count_flag_how_much_many": ["JL012", "JL014", "JL060"],  # 열 명 이상, not 얼마나 많은
    "count_ok_window_number": ["JL060"],
    "count_ok_integrated_account": ["JL060"],
    "count_ok_how_angry": ["JL060"],
    "count_ok_ordinal": ["JL060"],
    "catch_ok_gita": ["JL060"],
    "catch_ok_gita_inquiry": ["JL060"],
    "catch_ok_haedang_eopseum": ["JL060"],
    "catch_ok_geu_oe": ["JL060"],
    "catch_ok_moreum": ["JL060"],
    "catch_ok_al_su_eopseum": ["JL060"],
    "catch_flag_none": ["JL023", "JL060"],
    "catch_flag_munje_eopseum": ["JL023", "JL060"],  # "no problem" is an answer, not a catch-all
    "catch_flag_guitarist": ["JL023", "JL060"],  # 기타리스트 holds 기타 (guitar), not "other"
    "score_ok_levels_with_counts": ["JL060"],  # JL012 does not read a Score's level descriptions
    "mixed_english_first": ["JL010", "JL014"],
    "neg_flag_two_spaces": ["JL010", "JL060"],
    "neg_miss_conditional": ["JL060"],  # 아니면 is left out: a negative condition here, "or" as often
    "dneg_ok_answer_label": ["JL010", "JL060"],  # 아니오 is an answer label: one negation, no JL011
    "count_flag_total_n": ["JL012", "JL060"],
    "count_flag_grouped_digits": ["JL012", "JL060"],
    "count_ok_ordinal_spaced": ["JL060"],
    "count_ok_ordinal_myeot": ["JL060"],
    "count_ok_sum_sheet": ["JL060"],  # 합계표: a document
    "count_ok_intensity": ["JL060"],  # 얼마나 많이 화가: how much, not how many
    "catch_flag_electric_guitar": ["JL023", "JL060"],
    "catch_flag_guitar_repair": ["JL023", "JL060"],
    "catch_flag_unknown_error": ["JL023", "JL060"],
    "neg_ok_alternative": ["JL060"],  # 결제가 아니면 배송: "or"
    "dneg_ok_alternative": ["JL010", "JL060"],  # 아닌 건 아니면: one negation, then "or"
    "count_flag_decimal": ["JL012", "JL060"],
    "count_ok_months": ["JL060"],  # 몇 개월: how many months, a duration
    "count_ok_seat": ["JL060"],
    "catch_flag_bare_eopseum": ["JL023", "JL060"],  # a bare 없음 ("none reported") is an answer of its own
    "neg_ok_reluctantly": ["JL060"],
    "neg_ok_soon": ["JL060"],
    "neg_ok_no_less_than": ["JL060"],
    "neg_ok_whether_comma": ["JL060"],
    "neg_ok_whether_polite": ["JL060"],
    "neg_ok_whether_did_or_not": ["JL060"],
    "neg_flag_indirect_then_negated": ["JL010", "JL060"],
    "neg_flag_repeated_verb_whether": ["JL010", "JL060"],  # stated limit: same shape as indirect + negated verb
}

MESSAGES = {
    ("neg_flag_refund_not_requested", "JL010"): 'negation "요청하지 않" in instructions',
    ("neg_flag_no_space", "JL010"): 'negation "하지않" in instructions',
    ("neg_flag_is_not_payment", "JL010"): 'negation "아닙니까" in instructions',
    ("neg_flag_in_criteria_true", "JL010"): 'negation "확인되지 않" in criteria.true',
    ("dneg_flag_cannot_not", "JL011"): 'double negation "지 않을 수 없"',
    ("dneg_flag_must", "JL011"): 'double negation "않으면 안 되"',
    ("count_flag_how_many", "JL012"): '"몇 개"',
    ("count_flag_at_least_n", "JL012"): '"3개 이상"',
    ("mixed_english_first", "JL010"): 'negation "not satisfied" in instructions',  # English first
    ("neg_flag_two_spaces", "JL010"): 'negation "요청하지  않" in instructions',
    ("dneg_flag_not_that_not", "JL011"): 'double negation "아닌 것은 아닙니까"',
    ("count_flag_decimal", "JL012"): '"1.5회 이상"',
    ("count_flag_total_n", "JL012"): '"3건 이상"',
    ("count_flag_grouped_digits", "JL012"): '"1,000개 이상"',
    ("neg_flag_indirect_then_negated", "JL010"): 'negation "확인하지 않" in instructions',
    ("neg_flag_repeated_verb_whether", "JL010"): 'negation "요청하지 않" in instructions',
}


def _findings(path) -> dict[str, list[tuple[str, str]]]:
    by: dict[str, list[tuple[str, str]]] = {}
    for f in lint_path(path).findings:
        by.setdefault(f.question, []).append((f.rule, f.message))
    return by


def test_each_example_gets_exactly_its_findings() -> None:
    names = list(json.loads(EXAMPLES.read_text(encoding="utf-8")))
    assert names == list(EXPECTED)
    found = _findings(EXAMPLES)
    assert {n: sorted(rule for rule, _ in found.get(n, [])) for n in names} == EXPECTED


def test_the_korean_messages_quote_what_matched() -> None:
    found = _findings(EXAMPLES)
    assert {key: dict(found[key[0]])[key[1]] for key in MESSAGES} == MESSAGES


def test_decomposed_hangul_gets_the_same_korean_findings(tmp_path) -> None:
    doc = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    nfd = tmp_path / "nfd.json"
    nfd.write_text(json.dumps(_nfd(doc), ensure_ascii=False), encoding="utf-8")
    targeted = {"JL010", "JL011", "JL012", "JL023"}
    composed, decomposed = _findings(EXAMPLES), _findings(nfd)
    for name in doc:
        # Only the Korean rules: JL060 counts letters, and decomposed Hangul has more of them.
        assert sorted(r for r, _ in decomposed.get(name, []) if r in targeted) == sorted(
            r for r, _ in composed.get(name, []) if r in targeted
        ), name


def _nfd(node):
    if isinstance(node, str):
        return unicodedata.normalize("NFD", node)
    if isinstance(node, dict):
        return {_nfd(k): _nfd(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_nfd(v) for v in node]
    return node


def test_a_korean_finding_is_suppressed_by_its_rule_id(tmp_path) -> None:
    path = tmp_path / "q.json"
    q = {"type": "noul", "instructions": "고객이 환불을 요청하지 않았습니까?", "x-s1-lint": {"ignore": ["JL010"]}}
    path.write_text(json.dumps({"q": q}, ensure_ascii=False), encoding="utf-8")
    result = lint_path(path)
    assert [f.rule for f in result.findings] == ["JL060"]
    assert [f.rule for f in result.suppressed] == ["JL010"]


def test_an_english_hit_in_a_later_text_wins_over_a_korean_one_earlier(tmp_path) -> None:
    path = tmp_path / "q.json"
    q = {
        "type": "noul",
        "instructions": "고객이 환불을 요청하지 않았습니까?",
        "criteria": {"true": "The refund was not requested", "false": "A refund was requested"},
    }
    path.write_text(json.dumps({"q": q}, ensure_ascii=False), encoding="utf-8")
    assert dict(_findings(path)["q"])["JL010"] == 'negation "not requested" in criteria.true'


# The demo questions' findings as the release before the Korean branches gave them.
DEMO_FINDINGS = [
    ("support_intent", "JL023", "no option for items that fit none of the labels"),
    ("bad_negation_compound", "JL010", 'negation "not unsafe" in instructions'),
    ("bad_negation_compound", "JL011", "2 negations in one clause: not, unsafe"),
    ("bad_negation_compound", "JL014", '"and does" joins two predicates'),
    ("bad_hedge", "JL010", 'negation "without major" in instructions'),
    ("bad_choice_yes_no", "JL023", "no option for items that fit none of the labels"),
]


def test_questions_without_hangul_lint_as_before(tmp_path, monkeypatch) -> None:
    ws = generate_workspace(tmp_path / "w")
    assert [(f.question, f.rule, f.message) for f in lint_path(ws["questions"]).findings] == DEMO_FINDINGS
    for name in ("negation", "double_negation", "counting"):
        monkeypatch.setattr(KO, name, lambda text: None)
    monkeypatch.setattr(KO, "catch_all", lambda words: False)
    assert [(f.question, f.rule, f.message) for f in lint_path(ws["questions"]).findings] == DEMO_FINDINGS


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        # JL011: Korean double negation in the instructions, an English one in a later description.
        (
            {
                "type": "noul",
                "instructions": "고객이 화를 내지 않을 수 없는 상황입니까?",
                "criteria": {"true": "The customer is not unhappy", "false": "Calm"},
            },
            {"JL011": "2 negations in one clause: not, unhappy"},
        ),
        # JL012: Korean counting in the instructions, English counting in a later description.
        (
            {
                "type": "noul",
                "instructions": "불만 사항이 몇 개 있습니까?",
                "criteria": {"true": "At least three complaints", "false": "Fewer"},
            },
            {"JL012": '"at least three"'},
        ),
    ],
)
def test_an_english_hit_in_any_text_wins_for_every_rule(tmp_path, question, expected) -> None:
    path = tmp_path / "q.json"
    path.write_text(json.dumps({"q": question}, ensure_ascii=False), encoding="utf-8")
    found = dict(_findings(path)["q"])
    assert {rule: found[rule] for rule in expected} == expected


@pytest.mark.parametrize(
    ("helper", "text", "expected"),
    [
        ("negation", "배송뿐만이 아니라 교환 절차도 묻습니까?", None),
        ("negation", "배송뿐만이    아니라 교환도 요청했습니까?", None),
        ("negation", "배송뿐만이\n    아니라 교환도 요청했습니까?", None),
        ("negation", "다름    아닌 고객 본인입니까?", None),
        ("negation", "마지못한 동의입니까?", None),
        ("negation", "머지않은 시점에 해지합니까?", None),
        ("negation", "그에 못지않은 만족도를 보입니까?", None),
        ("negation", "환불 요청인지 아닌지를 판단하세요.", None),
        ("negation", "환불 요청인지 아닌지라고 물었습니까?", None),
        ("negation", "환불이 가능한가요, 아닌가요?", None),
        ("negation", "고객이 동의하는지, 하지 않는지 판단하세요.", None),
        ("negation", "고객이 계약을 연장할지 하지 않을지를 판단하세요.", None),
        ("negation", "고객이 마지못해 동의하지 않았습니까?", "동의하지 않"),
        ("negation", "고객이 마지못하지 않았습니까?", "마지못하지 않"),
        ("negation", "이전 못지않지 않습니까?", "못지않지 않"),
        ("negation", "배송지 아닌지라 반송했습니까?", "아닌지라"),
        ("negation", "환불 요청인지, 결제 문의가 아닌지 판단하세요.", "아닌지"),
        ("negation", "상담원이 사전 공지 하지 않았는지 판단하세요.", "하지 않"),
        ("negation", "고객과 거리가 멀지 않은 매장입니까?", "멀지 않"),
        ("negation", "고객이 만족하는지 그렇지 않은지 판단하세요.", "그렇지 않"),
        ("double_negation", "염료가 아닌 건 아닐린 원액입니까?", None),
        ("double_negation", "본인 인증을 하지 않으면 안 되돌려 주나요?", None),
        ("double_negation", "본인 인증을 하지 않으면 안 되나요?", "않으면 안 되"),
        ("double_negation", "환불 요청이 아닌 것은 아닙니까?", "아닌 것은 아닙니까"),
    ],
)
def test_word_forms_round_three_raised(helper, text, expected) -> None:
    assert getattr(KO, helper)(text) == expected


def test_a_catch_all_label_past_the_limit_is_not_read(tmp_path) -> None:
    path = tmp_path / "q.json"
    label = " " * KO.MAX_TEXT + "기타"
    q = {"type": "choice", "instructions": "어떤 유형입니까?", "criteria": {"결제": "결제", label: "그 밖의 문의"}}
    path.write_text(json.dumps({"q": q}, ensure_ascii=False), encoding="utf-8")
    assert "JL023" in dict(_findings(path)["q"])


def test_a_number_is_quoted_whole_or_not_at_all() -> None:
    assert [KO.counting(t) for t in ("1,000개 이상", "총12건 이상", "1.5회 이상", "1,0000개 이상", "v2.5회 이상")] == [
        "1,000개 이상", "12건 이상", "1.5회 이상", None, "2.5회 이상",
    ]  # fmt: skip


def test_a_text_past_the_limit_gets_no_korean_check() -> None:
    # Normalization can be quadratic on adversarial combining marks; question text is far shorter.
    sentence = "고객이 환불을 요청하지 않았습니까?"
    assert KO.negation(sentence) == "요청하지 않"
    assert KO.negation(" " * (KO.MAX_TEXT - len(sentence)) + sentence) == "요청하지 않"
    assert KO.negation(" " * (KO.MAX_TEXT - len(sentence) + 1) + sentence) is None
    started = time.perf_counter()
    KO.negation("가" + "\u0301\u0300" * KO.MAX_TEXT)
    assert time.perf_counter() - started < 1.0


def test_negation_scans_many_exempt_matches_in_linear_time() -> None:
    many_exempt = "못지않 " * (KO.MAX_TEXT // 4)
    assert len(many_exempt) <= KO.MAX_TEXT
    started = time.perf_counter()
    assert KO.negation(many_exempt) is None
    assert KO.negation("못지않 " * 990 + "요청하지 않았습니까?") == "요청하지 않"
    assert time.perf_counter() - started < 0.2


@pytest.mark.parametrize("pattern", ["_NOT_NEGATION", "_NEGATION", "_DOUBLE_NEGATION", "_COUNTING", "_CATCH_ALL"])
@pytest.mark.parametrize(
    "text",
    ["가" * 50_000, "1" * 50_000, "1," * 25_000, "않" * 50_000, "지 " * 25_000, "는지 " * 16_000, "기타 " * 12_500],
)
def test_each_pattern_scans_a_long_text_in_linear_time(pattern, text) -> None:
    # The patterns themselves, past MAX_TEXT, which the public helpers would stop at: a leading open-ended
    # run made a scan quadratic (20,000 characters took 2.5 s), so 50,000 then take seconds, and still
    # finish, which fails this bound instead of hanging. Linear, they take milliseconds.
    started = time.perf_counter()
    getattr(KO, pattern).search(text)
    assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize(
    "text", ["Is the customer not satisfied?", "How many items?", "none of the above", "plain text"]
)
def test_no_korean_pattern_matches_text_without_hangul(text) -> None:
    assert (KO.negation(text), KO.double_negation(text), KO.counting(text), KO.catch_all(text)) == (None, None, None, False)
