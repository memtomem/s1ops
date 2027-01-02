"""Korean patterns for the static lint rules: negation, double negation, counting and catch-all labels.

A deliberately small set, kept to constructions that read one way (owner decision 2026-12-12, after two
review rounds found a new reading for each broader pattern). Each pattern holds Hangul, so text without
Hangul matches none of them, and each rule tries them only after its English check found nothing in any
of its texts: a question without Hangul gets exactly the findings it got before.

Left out, as often not what they look like: short-form negation (`안`, `못`) and the existential `없다`
("계정 안에", "벽에 못을", "첨부 파일이 없는"); `아니면`, which is "or" as often as a negative condition;
`몇 번` (a count, or a seat or window number); `합계` / `총합` (a request to add, or a document or a
button); and a bare `없음` label, which is an answer of its own.

The rules' evidence was measured on English questions; a Korean match says the construction is
there, not that it costs a model the same.
"""

from __future__ import annotations

import re
import unicodedata

_H = "[가-힣]"
_WORD_REACH = 16
"""How far a match is widened to the rest of its word, so a quoted phrase reads as written."""
MAX_TEXT = 4000
"""Longer texts get no Korean check: NFC normalization can take quadratic time on adversarial runs of
combining marks, and a question's text is far shorter."""

# Negation-shaped text that negates nothing: fixed words ("마지못하-", "머지않-", "못지않-"), "whether or not"
# ("-지(, )아닌지", "-인가(요)(, )아닌가(요)", "-는지(, )하지 않(았)는지", "-(할/을)지(, )하지 않을지"; forms that repeat
# a full verb or use "그렇지 않은지" share their shape with negated clauses and are not stripped), "not only ...
# but", "yes or no", and every 아니면 ("A 아니면 B" is "A or B"; a negative condition, "본인이 아니면", is
# missed with it).
_NOT_NEGATION = re.compile(
    r"뿐\s*(?:만\s*)?(?:이\s*)?아니라"
    r"|다름\s*아닌"
    rf"|(?<!{_H})(?:마지\s*못\s*(?:하|한|했|해|할|합)|머지\s*않|못지\s*않)"
    rf"|지\s*(?:,\s*)?(?:아니면\s+)?아닌지(?!라(?:서|도)?(?!{_H}))"
    r"|(?:인가|는가|은가|한가)요?\s*(?:,\s*)?(?:아니면\s+)?아닌가요?"
    rf"|(?<={_H})는지\s*(?:,\s*)?(?:아니면\s+)?하지\s*않(?:았)?는지(?!라(?:서|도)?(?!{_H}))"
    rf"|(?<={_H})(?:할|을)지\s*(?:,\s*)?(?:아니면\s+)?하지\s*않을지(?!라(?:서|도)?(?!{_H}))"
    r"|아니면"
    r"|아니[요오]"
)

# No pattern starts with an open-ended repetition: each begins at a fixed syllable, after a lookbehind,
# so a long run of text is scanned once. The match is widened to its word afterwards (`_word`).
_NEGATION = re.compile(
    rf"(?<={_H})지(?:[는도를가]|조차)?\s{{0,3}}(?:않|못\s{{0,3}}(?:하|한|했|해|할|합))"  # -지 않다, -지 못하다
    rf"|(?<!{_H})아(?:닌|닙니|니었|니라|니고|니며|니다|니지|닐)"  # 아니다 and its forms
)

# The second negation is a whole form of 아니다, ending the word, so 아니오 (an answer), 아니면 (or) and the
# first syllables of another word (아닐린) are not one.
_COPULA_NEGATIVE = rf"아(?:닙니다|닙니까|니다|닌가요|닌가|니에요|니야|닐까)(?!{_H})"
_DOUBLE_NEGATION = re.compile(
    r"지\s{0,3}않을\s{0,3}수(?:가|는|도)?\s{0,3}없"  # -지 않을 수 없다
    r"|없지(?:는|도|가)?\s{0,3}않"  # 없지 않다
    rf"|(?:아닌|않[은는]|없는)\s{{0,3}}(?:것|건|게)(?:은|이|도)?\s{{0,3}}{_COPULA_NEGATIVE}"  # 아닌 것은 아니다
    r"|않으면\s{0,3}안\s{0,3}(?:되(?=[다요나지는며고면어서]|\s|$|[?.!])|된다|됩니|돼|될)"  # -지 않으면 안 되다, not 안 되돌려
)

# A whole number, grouped digits or a decimal included, not a tail of one; 총 may come before it.
_NUMBER = rf"(?:(?<![\d,.가-힣])|(?<=총))(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?|(?<!{_H})(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)"
_COUNTING = re.compile(
    r"몇\s{0,3}(?:개(?!월)|명|건)"  # how many (not 몇 개월, how many months)
    rf"|(?:{_NUMBER})\s{{0,3}}(?:개(?!월)|명|번|건|회)\s{{0,3}}(?:이상(?![한하해합])|이하|초과|미만)"  # N or more
)

# The whole label, optionally with a word such as 문의: 전기 기타 (electric guitar) is not one, and a bare
# 없음 ("none reported") is an answer of its own.
_CATCH_ALL = re.compile(r"(?:기타|그\s*외|모름|해당\s*(?:사항\s*)?없음|알\s*수\s*없음)(?:\s*(?:문의|사항|항목|유형|의견))?")


def _nfc(text: str) -> str | None:
    """`text` in composed form, or `None` past `MAX_TEXT` characters (no Korean check)."""
    return None if len(text) > MAX_TEXT else unicodedata.normalize("NFC", text)


def _word(text: str, start: int, end: int, *, left: bool) -> str:
    """`text[start:end]` widened over the Hangul next to it, on one side, at most `_WORD_REACH` syllables."""
    if left:
        stop = max(0, start - _WORD_REACH)
        while start > stop and "가" <= text[start - 1] <= "힣":
            start -= 1
    else:
        stop = min(len(text), end + _WORD_REACH)
        while end < stop and "가" <= text[end] <= "힣":
            end += 1
    return text[start:end].strip()


def negation(text: str) -> str | None:
    """The first negation in `text`, as written, else `None`."""
    text = _nfc(text)
    if text is None:
        return None
    exempt = [m.span() for m in _NOT_NEGATION.finditer(text)]
    idx = 0
    for found in _NEGATION.finditer(text):
        start, end = found.span()
        while idx < len(exempt) and exempt[idx][1] <= start:
            idx += 1
        if idx < len(exempt) and exempt[idx][0] <= start and end <= exempt[idx][1]:
            continue
        return _word(text, start, end, left=found.group(0).startswith("지"))
    return None


def double_negation(text: str) -> str | None:
    text = _nfc(text)
    found = None if text is None else _DOUBLE_NEGATION.search(text)
    return found.group(0).strip() if found else None


def counting(text: str) -> str | None:
    text = _nfc(text)
    found = None if text is None else _COUNTING.search(text)
    return found.group(0).strip() if found else None


def catch_all(label_words: str) -> bool:
    """Whether a choice label, as `identifier_words` gives it (separators as spaces), is a catch-all: the
    whole label, so "전기 기타" (electric guitar) or "기타 수리" (guitar repair) is not one."""
    text = _nfc(label_words)
    return text is not None and _CATCH_ALL.fullmatch(text.strip()) is not None
