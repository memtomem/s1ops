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

# Negation-shaped text that negates nothing: "whether or not", "not only ... but", "or", "yes or no".
_NOT_NEGATION = re.compile(
    r"뿐\s?(?:만\s?)?아니라|다름\s?아닌|지\s?아닌지|(?:인가|는가|은가)\s?아닌가|아니면|아니[요오]"
)

_NEGATION = re.compile(
    rf"{_H}*지(?:[는도를가]|조차)?\s?(?:않|못\s?(?:하|한|했|해|할|합))"  # long form: -지 않다, -지 못하다
    rf"|(?<!{_H})아(?:닌|닙니|니었|니라|니고|니며|니다|니지|닐){_H}*"  # 아니다 and its forms
)

_DOUBLE_NEGATION = re.compile(
    r"지\s?않을\s?수(?:가|는|도)?\s?없"  # -지 않을 수 없다
    r"|없지(?:는|도|가)?\s?않"  # 없지 않다
    r"|(?:아닌|않[은는]|없는)\s?(?:것|건|게)(?:은|이|도)?\s?아(?:니|닌|닙|닐)"  # 아닌 것은 아니다
    r"|않으면\s?안\s?[되된됩돼될]"  # -지 않으면 안 되다
    r"|아니라고\s?(?:할|볼)\s?수(?:는|도)?\s?없"  # 아니라고 할 수 없다
)

_COUNTING = re.compile(
    rf"몇\s?(?:개|명|건|회|번(?!째|\s?(?:창구|출구|버스|옵션|선택지|문항)))"
    rf"|(?<!{_H})(?:총합|합계)"
    rf"|얼마나\s?많"
    rf"|(?<!{_H})(?:\d+|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s?(?:개|명|번|건|회)\s?(?:이상(?![한하해합])|이하|초과|미만)"
)

_CATCH_ALL = re.compile(
    rf"^(?:기타|그\s?외|그\s?밖|없음|모름|잘\s?모름|해당\s?(?:사항\s?)?없음|알\s?수\s?없음)(?:\s?(?:문의|사항|항목|유형|의견))?$"
    rf"|(?<!{_H})기타(?!{_H})"
    rf"|해당\s?(?:사항\s?)?없음|알\s?수\s?없음"
)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def negation(text: str) -> str | None:
    """The first negation in `text`, as written, else `None`."""
    found = _NEGATION.search(_NOT_NEGATION.sub(" ", _nfc(text)))
    return found.group(0).strip() if found else None


def double_negation(text: str) -> str | None:
    found = _DOUBLE_NEGATION.search(_nfc(text))
    return found.group(0).strip() if found else None


def counting(text: str) -> str | None:
    found = _COUNTING.search(_nfc(text))
    return found.group(0).strip() if found else None


def catch_all(label_words: str) -> bool:
    """Whether a choice label, as `identifier_words` gives it (separators as spaces), is a catch-all."""
    return _CATCH_ALL.search(_nfc(label_words).strip()) is not None
