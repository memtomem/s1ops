"""Korean patterns for the static lint rules: negation, double negation, counting and catch-all labels.

Each pattern holds Hangul, so text without Hangul matches none of them, and each rule tries them only
after its English check found nothing in any of its texts: a question without Hangul gets exactly the
findings it got before. They aim at precision, not recall. Short-form negation (`안`, `못`) and the
existential `없다` are left out, since as written they are as often a noun or a statement of absence
("계정 안에", "벽에 못을", "첨부 파일이 없는") as a negation.

The rules' evidence was measured on English questions; a Korean match says the construction is
there, not that it costs a model the same.
"""

from __future__ import annotations

import re
import unicodedata

_H = "[가-힣]"
_WORD_REACH = 16
"""How far a match is widened to the rest of its word, so a quoted phrase reads as written."""

# Negation-shaped text that negates nothing: "whether or not", "not only ... but", "A or B" (아니면 after a
# bare noun; after a subject particle, "본인이 아니면", it is a negative condition and kept), "yes or no".
_NOT_NEGATION = re.compile(
    r"뿐\s*(?:만\s*)?아니라|다름\s*아닌|지\s*아닌지|(?:인가|는가|은가)\s*아닌가|(?<![이가]\s)(?<![이가])아니면|아니[요오]"
)

# No pattern starts with an open-ended repetition: each begins at a fixed syllable, after a lookbehind,
# so a long run of text is scanned once. The match is widened to its word afterwards (`_word`).
_NEGATION = re.compile(
    rf"(?<={_H})지(?:[는도를가]|조차)?\s{{0,3}}(?:않|못\s{{0,3}}(?:하|한|했|해|할|합))"  # -지 않다, -지 못하다
    rf"|(?<!{_H})아(?:닌|닙니|니었|니라|니고|니며|니다|니지|닐|니면)"  # 아니다 and its forms
)

_DOUBLE_NEGATION = re.compile(
    r"지\s{0,3}않을\s{0,3}수(?:가|는|도)?\s{0,3}없"  # -지 않을 수 없다
    r"|없지(?:는|도|가)?\s{0,3}않"  # 없지 않다
    r"|(?:아닌|않[은는]|없는)\s{0,3}(?:것|건|게)(?:은|이|도)?\s{0,3}아(?:닙|닌|닐|니(?![오요]))"  # 아닌 것은 아니다
    r"|않으면\s{0,3}안\s{0,3}[되된됩돼될]"  # -지 않으면 안 되다
    r"|아니라고\s{0,3}(?:할|볼)\s{0,3}수(?:는|도)?\s{0,3}없"  # 아니라고 할 수 없다
)

_NUMBER = rf"(?:(?<![\d,{_H[1:-1]}])|(?<=총))(?:\d{{1,3}}(?:,\d{{3}})+|\d+)|(?<!{_H})(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)"
_COUNTING = re.compile(
    r"몇\s{0,3}(?:개|명|건|회|번(?!\s{0,3}째|\s{0,3}(?:창구|출구|버스|옵션|선택지|문항)))"
    rf"|(?<!{_H})(?:총합|합계)(?:가|는|를|이|은|에|의|도|로)?(?!{_H})"
    r"|얼마나\s{0,3}많(?:은|았|습|으)"
    rf"|(?:{_NUMBER})\s{{0,3}}(?:개|명|번|건|회)\s{{0,3}}(?:이상(?![한하해합])|이하|초과|미만)"
)

_CATCH_ALL = re.compile(
    r"(?:기타|그\s*외|그\s*밖|없음|모름|잘\s*모름|해당\s*(?:사항\s*)?없음|알\s*수\s*없음)"
    r"(?:\s*(?:문의|사항|항목|유형|의견|기타))?"
)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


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
    text = _NOT_NEGATION.sub(" ", _nfc(text))
    found = _NEGATION.search(text)
    if found is None:
        return None
    long_form = found.group(0).startswith("지")
    return _word(text, found.start(), found.end(), left=long_form)


def double_negation(text: str) -> str | None:
    found = _DOUBLE_NEGATION.search(_nfc(text))
    return found.group(0).strip() if found else None


def counting(text: str) -> str | None:
    found = _COUNTING.search(_nfc(text))
    return found.group(0).strip() if found else None


def catch_all(label_words: str) -> bool:
    """Whether a choice label, as `identifier_words` gives it (separators as spaces), is a catch-all: the
    whole label, so "전기 기타" (electric guitar) or "기타 수리" (guitar repair) is not one."""
    return _CATCH_ALL.fullmatch(_nfc(label_words).strip()) is not None
