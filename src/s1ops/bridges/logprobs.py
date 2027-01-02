"""Turn OpenAI-compatible chat completion `logprobs` into `s1-record/1` answers and records.

Supports chat completion payloads from the `openai` Python SDK, vLLM, SGLang, LiteLLM, Together,
Fireworks and OpenAI Batch API responses without importing any client library. Distinct BPE surface
tokens that normalize to the same decision class (such as `' yes'`, `'Yes'` and `'yes'`) are summed
before renormalizing over the target classes, while responses whose matched tokens cover less than
`min_mass` of the next-token distribution are refused rather than stretched to sum to 1.

safe-v1: no `LogprobsError` or record ever quotes completion text, a model refusal string or an
unmatched token from the server response, because a completion can echo raw item `state`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from s1ops.contracts._validation import PicklableError
from s1ops.contracts.questions import (
    ChoiceQuestion,
    NoulQuestion,
    QuestionModel,
    ScoreQuestion,
    parse_wire_question,
)
from s1ops.contracts.questions import question_id as _compute_question_id
from s1ops.contracts.records import (
    MAX_SCORE_LEVEL,
    MODEL_NAME,
    PRIMITIVES,
    RecordBuildError,
    StateValue,
    build_record,
    label_problem,
    probability_total,
    surrogate_problem,
)

MAX_CLASSES = 1024
MAX_TOP_LOGPROBS = 4096
MAX_COMPLETION_TOKENS = 64
_LOGPROB_JITTER = 1e-6
_MASS_ROUND_TOL = 1e-12
_STEP_PROB_TOL = 1e-4
_RAW_SUM_TOL = 1e-3
"""How far over 1 the returned candidates' probabilities may sum: float32 logprobs round, a real
next-token distribution cannot exceed 1 by more."""
_NOUL_DEFAULTS: dict[bool, tuple[str, ...]] = {
    False: ("no", "false", "0"),
    True: ("yes", "true", "1"),
}
LOGPROBS_ERROR_CODES = frozenset(
    {"refusal", "content_filter", "missing_logprobs", "invalid_logprobs", "unmatched_token", "low_mass"}
)
_RUNTIME_UNMATCHED_CODES = frozenset({"refusal", "content_filter", "unmatched_token", "low_mass"})
_UNSET: Any = object()
_REQUIRED: Any = object()


class LogprobsError(PicklableError, ValueError):
    """A completion or `top_logprobs` payload cannot be converted to a valid decision answer.

    `error_code` is one of `LOGPROBS_ERROR_CODES` (`'refusal'`, `'content_filter'`,
    `'missing_logprobs'`, `'invalid_logprobs'`, `'unmatched_token'`, `'low_mass'`), never server text.
    """

    def __init__(self, error_code: str, reason: str) -> None:
        if not isinstance(error_code, str) or error_code not in LOGPROBS_ERROR_CODES:
            raise ValueError(f"error_code must be one of {sorted(LOGPROBS_ERROR_CODES)}")
        super().__init__(reason)
        self.error_code = error_code
        self.reason = reason


def _kind(value: object) -> str:
    if value is None or isinstance(value, bool):
        return repr(value)
    if isinstance(value, (str, bytes, bytearray, list, tuple, dict)):
        return f"{type(value).__name__} of length {len(value)}"
    return type(value).__name__


def _plain(value: Any) -> Any:
    if not isinstance(value, np.generic) or value.dtype.kind not in "biuf":
        return value
    return float(value) if value.dtype.kind == "f" else value.item()


def _plain_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _norm_token(token: str, *, case_sensitive: bool) -> str:
    stripped = token.strip()
    return stripped if case_sensitive else stripped.casefold()


def _has_field(obj: Any, name: str) -> bool:
    if isinstance(obj, Mapping):
        return name in obj
    if isinstance(obj, (str, bytes, bytearray, Sequence)):
        return False
    return hasattr(obj, name)


def _get_field(obj: Any, name: str, default: Any = _REQUIRED) -> Any:
    if isinstance(obj, Mapping):
        if name in obj:
            return obj[name]
    elif not isinstance(obj, (str, bytes, bytearray, Sequence)) and hasattr(obj, name):
        return getattr(obj, name)
    if default is _REQUIRED:
        raise LogprobsError("invalid_logprobs", f"logprob entry is missing {name!r}")
    return default


def _check_min_mass(min_mass: object) -> float:
    raw = _plain(min_mass)
    if not _plain_number(raw):
        raise ValueError(f"min_mass must be a number in (0, 1], got {_kind(min_mass)}")
    try:
        val = float(raw)
        ok = math.isfinite(val) and 0.0 < val <= 1.0
    except OverflowError:
        ok = False
        val = math.nan
    if not ok:
        raise ValueError("min_mass must be a finite number in (0, 1]")
    return val


def _parse_question_arg(question: QuestionModel | Mapping[str, Any]) -> QuestionModel:
    if isinstance(question, (NoulQuestion, ChoiceQuestion, ScoreQuestion)):
        return question
    if isinstance(question, Mapping):
        raw = dict(question)
        if "x-s1-lint" in raw or "x-jev-lint" in raw:
            from s1ops.lint.lint import KNOWN_RULES
            from s1ops.lint.loader import parse_question

            spec = parse_question("question", raw, KNOWN_RULES)
            if spec.errors or spec.question is None:
                raise ValueError("; ".join(spec.errors) if spec.errors else "invalid question")
            return spec.question
        return parse_wire_question(raw)
    raise ValueError(f"question must be a QuestionModel or mapping, got {_kind(question)}")


def _same_class_key(primitive: str, key: object) -> bool:
    if primitive == "noul":
        return isinstance(key, bool)
    if primitive == "choice":
        return isinstance(key, str)
    return isinstance(key, int) and not isinstance(key, bool)


def _resolve_targets(
    *,
    question: QuestionModel | Mapping[str, Any] | None,
    primitive: str | None,
    options: Sequence[str] | None,
    levels: int | Sequence[int] | None,
    aliases: Mapping[Any, Sequence[str]] | None,
    case_sensitive: bool,
) -> tuple[str, tuple[Any, ...], dict[str, Any], QuestionModel | None]:
    if not isinstance(case_sensitive, bool):
        raise ValueError(f"case_sensitive must be a bool, got {_kind(case_sensitive)}")

    parsed_q: QuestionModel | None = None
    resolved_primitive: str
    if question is not None:
        if options is not None or levels is not None:
            raise ValueError("pass question or options/levels, not both")
        parsed_q = _parse_question_arg(question)
        if primitive is not None and primitive != parsed_q.type:
            raise ValueError(f"primitive {primitive!r} does not match question type {parsed_q.type!r}")
        resolved_primitive = parsed_q.type
    else:
        if not isinstance(primitive, str) or primitive not in PRIMITIVES:
            raise ValueError(f"primitive must be one of {PRIMITIVES}, got {_kind(primitive)}")
        resolved_primitive = primitive

    classes: tuple[Any, ...]
    if resolved_primitive == "noul":
        if options is not None or levels is not None:
            raise ValueError("noul takes neither options nor levels")
        classes = (False, True)
    elif resolved_primitive == "choice":
        if levels is not None:
            raise ValueError("choice takes options, not levels")
        raw_opts: Iterable[Any]
        if parsed_q is not None:
            assert isinstance(parsed_q, ChoiceQuestion)
            raw_opts = parsed_q.criteria.keys()
        else:
            if not isinstance(options, Sequence) or isinstance(options, (str, bytes, bytearray)):
                raise ValueError("choice requires options as a sequence of at least 2 option strings")
            raw_opts = options
        opt_list: list[str] = []
        seen_opts: set[str] = set()
        for opt in raw_opts:
            if not isinstance(opt, str) or not opt:
                raise ValueError("each choice option must be a non-empty string")
            opt_str = str(opt)
            problem = surrogate_problem("choice option", opt_str)
            if problem is not None:
                raise ValueError(problem)
            if opt_str in seen_opts:
                raise ValueError(f"duplicate choice option {opt_str!r}")
            seen_opts.add(opt_str)
            opt_list.append(opt_str)
            if len(opt_list) > MAX_CLASSES:
                raise ValueError(f"choice supports at most {MAX_CLASSES} options")
        if len(opt_list) < 2:
            raise ValueError("choice requires at least 2 options")
        classes = tuple(opt_list)
    else:
        if options is not None:
            raise ValueError("score takes levels, not options")
        lvl_list: list[int] = []
        if parsed_q is not None:
            assert isinstance(parsed_q, ScoreQuestion)
            count = len(parsed_q.criteria)
            if not 2 <= count <= MAX_CLASSES:
                raise ValueError(f"score requires between 2 and {MAX_CLASSES} levels, got {count}")
            lvl_list = list(range(count))
        elif isinstance(levels, int) and not isinstance(levels, bool):
            if not 2 <= levels <= MAX_CLASSES:
                raise ValueError(f"score levels count must be between 2 and {MAX_CLASSES}, got {levels}")
            lvl_list = list(range(levels))
        elif isinstance(levels, Sequence) and not isinstance(levels, (str, bytes, bytearray)):
            seen_lvls: set[int] = set()
            for item in levels:
                plain_lvl = _plain(item)
                if not isinstance(plain_lvl, int) or isinstance(plain_lvl, bool) or not 0 <= plain_lvl <= MAX_SCORE_LEVEL:
                    raise ValueError(f"each score level must be an integer in 0..{MAX_SCORE_LEVEL}")
                if plain_lvl in seen_lvls:
                    raise ValueError(f"duplicate score level {plain_lvl}")
                seen_lvls.add(plain_lvl)
                lvl_list.append(plain_lvl)
                if len(lvl_list) > MAX_CLASSES:
                    raise ValueError(f"score supports at most {MAX_CLASSES} levels")
            if len(lvl_list) < 2:
                raise ValueError("score requires at least 2 levels")
            lvl_list.sort()
        else:
            raise ValueError("score requires levels as an integer count or sequence of integer levels")
        classes = tuple(lvl_list)

    raw_alias_map: dict[tuple[type, Any], Sequence[str]] = {}
    expected_keys = {(type(c), c): c for c in classes}
    if aliases is None:
        if resolved_primitive == "noul":
            for b, toks in _NOUL_DEFAULTS.items():
                raw_alias_map[(bool, b)] = toks
        elif resolved_primitive == "choice":
            for c in classes:
                raw_alias_map[(str, c)] = (c,)
        else:
            for c in classes:
                raw_alias_map[(int, c)] = (str(c),)
    else:
        if not isinstance(aliases, Mapping):
            raise ValueError(f"aliases must be a mapping, got {_kind(aliases)}")
        for k, v in aliases.items():
            plain_k = str(k) if resolved_primitive == "choice" and isinstance(k, str) else _plain(k)
            if not _same_class_key(resolved_primitive, plain_k) or (type(plain_k), plain_k) not in expected_keys:
                raise ValueError("aliases keys must match the target classes of the question")
            typed_key = (type(plain_k), plain_k)
            if typed_key in raw_alias_map:
                raise ValueError("aliases repeats a target class key")
            if not isinstance(v, Sequence) or isinstance(v, (str, bytes, bytearray)) or len(v) == 0:
                raise ValueError("each class in aliases must map to a non-empty sequence of token strings")
            raw_alias_map[typed_key] = v
        if set(raw_alias_map) != set(expected_keys):
            raise ValueError("aliases must provide token strings for every target class")

    token_to_class: dict[str, Any] = {}
    for typed_key, target_class in expected_keys.items():
        seq = raw_alias_map[typed_key]
        if len(seq) > MAX_TOP_LOGPROBS:
            raise ValueError(f"aliases for one class may hold at most {MAX_TOP_LOGPROBS} tokens")
        added_for_class = 0
        for tok in seq:
            if not isinstance(tok, str):
                raise ValueError("alias tokens must be strings")
            tok_str = str(tok)
            problem = surrogate_problem("alias token", tok_str)
            if problem is not None:
                raise ValueError(problem)
            norm = _norm_token(tok_str, case_sensitive=case_sensitive)
            if not norm:
                raise ValueError("alias tokens must not be empty or whitespace-only")
            prev = token_to_class.get(norm, _UNSET)
            if prev is not _UNSET and (type(prev), prev) != typed_key:
                raise ValueError(
                    "two target classes share a normalized token; pass case_sensitive=True or distinct aliases"
                )
            token_to_class[norm] = target_class
            added_for_class += 1
        if added_for_class == 0:
            raise ValueError("each target class needs at least one alias token")

    return resolved_primitive, classes, token_to_class, parsed_q


def _check_logprob_number(value: object) -> float:
    raw = _plain(value)
    if not _plain_number(raw):
        raise LogprobsError("invalid_logprobs", f"logprob must be a finite number <= 0, got {_kind(value)}")
    try:
        lp = float(raw)
        finite = math.isfinite(lp)
    except OverflowError:
        lp = math.nan
        finite = False
    if not finite or lp > _LOGPROB_JITTER:
        raise LogprobsError("invalid_logprobs", "logprob must be a finite number <= 0")
    return min(lp, 0.0)


def _validate_bytes_field(raw_bytes: Any) -> None:
    if raw_bytes is None:
        return
    if not isinstance(raw_bytes, Sequence) or isinstance(raw_bytes, (str, bytes, bytearray)):
        raise LogprobsError("invalid_logprobs", "logprob entry bytes must be a sequence of integers or None")
    if len(raw_bytes) > 256:
        raise LogprobsError("invalid_logprobs", "logprob entry bytes exceeds 256 bytes")
    for b in raw_bytes:
        pb = _plain(b)
        if not isinstance(pb, int) or isinstance(pb, bool) or not 0 <= pb <= 255:
            raise LogprobsError("invalid_logprobs", "logprob entry bytes must hold integers in 0..255")


def _bounded_iter(items: Iterable[Any], limit: int, what: str) -> Iterator[Any]:
    for idx, item in enumerate(items):
        if idx >= limit:
            raise LogprobsError("invalid_logprobs", f"{what} exceeds {limit} entries")
        yield item


def _is_token_step(obj: Any) -> bool:
    if isinstance(obj, (str, bytes, bytearray, Sequence)):
        return False
    if isinstance(obj, Mapping):
        if "top_logprobs" in obj:
            # A `{token: logprob}` dictionary may hold the literal vocabulary token `"top_logprobs"` mapped to a float.
            return not _plain_number(_plain(obj["top_logprobs"]))
        return "token" in obj and not _plain_number(_plain(obj["token"]))
    return hasattr(obj, "top_logprobs") or hasattr(obj, "token") or hasattr(obj, "logprob")


def _extract_step_candidates(
    step: Any,
    *,
    require_step_token: bool,
) -> tuple[list[tuple[str, float]], str | None]:
    if not _has_field(step, "top_logprobs"):
        raise LogprobsError(
            "missing_logprobs",
            "top_logprobs is missing; request logprobs=True and top_logprobs >= 5 from the chat completions API",
        )
    raw_top = _get_field(step, "top_logprobs")
    if raw_top is None:
        raise LogprobsError(
            "missing_logprobs",
            "top_logprobs is missing; request logprobs=True and top_logprobs >= 5 from the chat completions API",
        )
    if not isinstance(raw_top, Sequence) or isinstance(raw_top, (str, bytes, bytearray)):
        raise LogprobsError("invalid_logprobs", f"top_logprobs must be a sequence, got {_kind(raw_top)}")

    step_token = _get_field(step, "token", _UNSET)
    step_lp_raw = _get_field(step, "logprob", _UNSET)
    _validate_bytes_field(_get_field(step, "bytes", None))

    checked_step_token: str | None = None
    if require_step_token:
        if not isinstance(step_token, str):
            shown = "missing" if step_token is _UNSET else _kind(step_token)
            raise LogprobsError("invalid_logprobs", f"completion step token must be a string, got {shown}")
        checked_step_token = step_token
    elif step_token is not _UNSET and step_token is not None:
        if not isinstance(step_token, str):
            raise LogprobsError("invalid_logprobs", f"step token must be a string, got {_kind(step_token)}")
        checked_step_token = step_token

    checked_step_lp: float | None = None
    if require_step_token:
        if step_lp_raw is _UNSET or step_lp_raw is None:
            raise LogprobsError("invalid_logprobs", "completion step is missing a finite logprob")
        checked_step_lp = _check_logprob_number(step_lp_raw)
    elif step_lp_raw is not _UNSET and step_lp_raw is not None:
        checked_step_lp = _check_logprob_number(step_lp_raw)

    candidates, by_token = _parse_candidate_sequence(raw_top)
    if len(candidates) < 2:
        raise LogprobsError(
            "missing_logprobs",
            "top_logprobs needs at least 2 candidate tokens; request top_logprobs >= 5 from the chat completions API",
        )
    if checked_step_token is not None:
        if checked_step_token in by_token:
            if checked_step_lp is not None:
                cand_lp = by_token[checked_step_token]
                if abs(math.exp(checked_step_lp) - math.exp(cand_lp)) > _STEP_PROB_TOL and abs(checked_step_lp - cand_lp) > 1e-3:
                    raise LogprobsError("invalid_logprobs", "step logprob disagrees with its top_logprobs entry")
        else:
            if checked_step_lp is None:
                raise LogprobsError(
                    "invalid_logprobs",
                    "sampled token outside top_logprobs requires a finite logprob on the step",
                )
            lowest_lp = min(lp for _, lp in candidates)
            if checked_step_lp > lowest_lp + 1e-3:
                raise LogprobsError(
                    "invalid_logprobs",
                    "sampled token outside top_logprobs is more probable than a returned candidate",
                )
            candidates.append((checked_step_token, checked_step_lp))

    raw_probs = [math.exp(lp) for _, lp in candidates]
    if probability_total(raw_probs) > 1.0 + _RAW_SUM_TOL:
        raise LogprobsError("invalid_logprobs", "top_logprobs probabilities sum to more than 1")
    return candidates, checked_step_token


def _extract_candidates(top_logprobs: Any) -> tuple[list[tuple[str, float]], str | None]:
    if _is_token_step(top_logprobs):
        return _extract_step_candidates(top_logprobs, require_step_token=False)

    if isinstance(top_logprobs, Mapping):
        entries: list[tuple[str, float]] = []
        seen_map_tokens: set[str] = set()
        for k, v in _bounded_iter(top_logprobs.items(), MAX_TOP_LOGPROBS, "top_logprobs"):
            if not isinstance(k, str):
                raise LogprobsError("invalid_logprobs", f"top_logprobs keys must be strings, got {_kind(k)}")
            if k in seen_map_tokens:
                raise LogprobsError("invalid_logprobs", "top_logprobs repeats a candidate token entry")
            seen_map_tokens.add(k)
            entries.append((k, _check_logprob_number(v)))
        if len(entries) < 2:
            raise LogprobsError(
                "missing_logprobs",
                "top_logprobs needs at least 2 candidate tokens so competing classes are observed",
            )
        raw_probs = [math.exp(lp) for _, lp in entries]
        if probability_total(raw_probs) > 1.0 + _RAW_SUM_TOL:
            raise LogprobsError("invalid_logprobs", "top_logprobs probabilities sum to more than 1")
        return entries, None

    if isinstance(top_logprobs, Sequence) and not isinstance(top_logprobs, (str, bytes, bytearray)):
        candidates, _ = _parse_candidate_sequence(top_logprobs)
        if len(candidates) < 2:
            raise LogprobsError(
                "missing_logprobs",
                "top_logprobs needs at least 2 candidate tokens; request top_logprobs >= 5 from the chat completions API",
            )
        raw_probs = [math.exp(lp) for _, lp in candidates]
        if probability_total(raw_probs) > 1.0 + _RAW_SUM_TOL:
            raise LogprobsError("invalid_logprobs", "top_logprobs probabilities sum to more than 1")
        return candidates, None

    raise LogprobsError(
        "invalid_logprobs",
        f"top_logprobs must be a token-step object, a sequence of candidate entries or a token-to-logprob mapping, got {_kind(top_logprobs)}",
    )


def _parse_candidate_sequence(
    raw_seq: Sequence[Any],
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    candidates: list[tuple[str, float]] = []
    by_token: dict[str, float] = {}
    for entry in _bounded_iter(raw_seq, MAX_TOP_LOGPROBS, "top_logprobs"):
        tok = _get_field(entry, "token")
        if not isinstance(tok, str):
            raise LogprobsError("invalid_logprobs", f"candidate token must be a string, got {_kind(tok)}")
        lp = _check_logprob_number(_get_field(entry, "logprob"))
        _validate_bytes_field(_get_field(entry, "bytes", None))
        if tok in by_token:
            raise LogprobsError("invalid_logprobs", "top_logprobs repeats a candidate token entry")
        by_token[tok] = lp
        candidates.append((tok, lp))
    return candidates, by_token


def _answer_from_candidates(
    candidates: Sequence[tuple[str, float]],
    step_token: str | None,
    *,
    primitive: str,
    classes: tuple[Any, ...],
    token_to_class: Mapping[str, Any],
    min_mass: float,
    case_sensitive: bool,
) -> dict[str, Any]:
    if step_token is not None:
        norm_step = _norm_token(step_token, case_sensitive=case_sensitive)
        if not norm_step or norm_step not in token_to_class:
            raise LogprobsError("unmatched_token", "the chosen completion token does not match any target class")

    buckets_lp: dict[tuple[type, Any], list[float]] = {(type(c), c): [] for c in classes}
    for tok, lp in candidates:
        norm = _norm_token(tok, case_sensitive=case_sensitive)
        if not norm:
            continue
        target = token_to_class.get(norm, _UNSET)
        if target is not _UNSET:
            buckets_lp[(type(target), target)].append(lp)

    if not any(buckets_lp.values()):
        raise LogprobsError("unmatched_token", "no token in top_logprobs matched a target class")

    log_masses: list[float] = []
    for c in classes:
        lps = buckets_lp[(type(c), c)]
        if not lps:
            log_masses.append(-math.inf)
            continue
        top_lp = max(lps)
        lm = top_lp + math.log(math.fsum(math.exp(lp - top_lp) for lp in lps))
        log_masses.append(lm)

    best_lm = max(log_masses)
    log_covered = best_lm + math.log(math.fsum(math.exp(lm - best_lm) for lm in log_masses if math.isfinite(lm)))
    if log_covered + _MASS_ROUND_TOL < math.log(min_mass):
        covered_mass = math.exp(log_covered)
        raise LogprobsError(
            "low_mass",
            f"matched class tokens hold probability mass {covered_mass:.6g}, below min_mass {min_mass:g}",
        )

    weights = [math.exp(lm - best_lm) if math.isfinite(lm) else 0.0 for lm in log_masses]
    total = probability_total(weights)
    probs = [min(1.0, max(0.0, w / total)) for w in weights]

    if primitive == "noul":
        return {"p": probs[1]}
    top = max(probs)
    if primitive == "choice":
        shown_choice = {str(c): q for c, q in zip(classes, probs)}
        return {"choice": str(classes[probs.index(top)]), "probabilities": shown_choice, "confidence": top}
    shown_score = {str(c): q for c, q in zip(classes, probs)}
    mean = math.fsum(int(c) * q for c, q in zip(classes, probs)) / probability_total(probs)
    return {"score": mean, "probabilities": shown_score, "confidence": top}


def answer_from_logprobs(
    top_logprobs: Any,
    *,
    question: QuestionModel | Mapping[str, Any] | None = None,
    primitive: str | None = None,
    options: Sequence[str] | None = None,
    levels: int | Sequence[int] | None = None,
    aliases: Mapping[Any, Sequence[str]] | None = None,
    min_mass: float = 0.5,
    case_sensitive: bool = False,
) -> dict[str, Any]:
    """Convert one token position's `top_logprobs` into an `s1-record/1` `answer` dictionary.

    `top_logprobs` may be a token-step mapping or SDK object holding `top_logprobs` (and optional
    `token` / `logprob`), a sequence of `{token, logprob}` entries, or a `{token: logprob}` mapping.
    Pass `question` (`NoulQuestion`, `ChoiceQuestion`, `ScoreQuestion`, or wire dict) or name
    `primitive` directly (with `options` for `'choice'` or `levels` for `'score'`). Distinct BPE
    tokens that normalize to the same target class are summed before renormalizing over the classes;
    `LogprobsError` is raised when candidate logprobs are missing, invalid, unmatched or cover less
    than `min_mass` of the next-token probability distribution.
    """
    checked_min_mass = _check_min_mass(min_mass)
    resolved_primitive, classes, token_to_class, _ = _resolve_targets(
        question=question,
        primitive=primitive,
        options=options,
        levels=levels,
        aliases=aliases,
        case_sensitive=case_sensitive,
    )
    candidates, step_token = _extract_candidates(top_logprobs)
    return _answer_from_candidates(
        candidates,
        step_token,
        primitive=resolved_primitive,
        classes=classes,
        token_to_class=token_to_class,
        min_mass=checked_min_mass,
        case_sensitive=case_sensitive,
    )


def _select_completion_candidates(
    completion: Any,
    *,
    token_index: int | None,
) -> tuple[list[tuple[str, float]], str | None]:
    choices = _get_field(completion, "choices", _UNSET)
    if choices is _UNSET or not isinstance(choices, Sequence) or isinstance(choices, (str, bytes, bytearray)):
        raise LogprobsError("invalid_logprobs", f"completion must carry a choices sequence, got {_kind(choices)}")
    if len(choices) != 1:
        raise LogprobsError("invalid_logprobs", f"completion choices must hold 1 choice, got {len(choices)}")
    choice0 = choices[0]

    message = _get_field(choice0, "message", None)
    msg_content: Any = None
    if message is not None:
        refusal = _get_field(message, "refusal", None)
        if refusal is not None and not isinstance(refusal, str):
            raise LogprobsError("invalid_logprobs", f"message.refusal must be a string or None, got {type(refusal).__name__}")
        if refusal is not None and refusal != "":
            raise LogprobsError("refusal", "completion choice reported a model refusal")
        msg_content = _get_field(message, "content", None)
    finish_reason = _get_field(choice0, "finish_reason", None)
    if finish_reason == "content_filter":
        raise LogprobsError("content_filter", "completion choice stopped for content_filter")
    if msg_content is not None and not isinstance(msg_content, str):
        raise LogprobsError("invalid_logprobs", f"message.content must be a string or None, got {_kind(msg_content)}")

    logprobs_obj = _get_field(choice0, "logprobs", None)
    if logprobs_obj is None:
        raise LogprobsError(
            "missing_logprobs",
            "completion choice has no logprobs; request logprobs=True and top_logprobs >= 5 from the chat completions API",
        )
    content = _get_field(logprobs_obj, "content", None)
    if content is None:
        raise LogprobsError(
            "missing_logprobs",
            "completion choice has no logprobs.content; request logprobs=True and top_logprobs >= 5 from the chat completions API",
        )
    if not isinstance(content, Sequence) or isinstance(content, (str, bytes, bytearray)):
        raise LogprobsError("invalid_logprobs", f"logprobs.content must be a sequence, got {_kind(content)}")
    if len(content) == 0:
        raise LogprobsError("missing_logprobs", "logprobs.content is empty")
    if len(content) > MAX_TOP_LOGPROBS:
        raise LogprobsError("invalid_logprobs", f"logprobs.content exceeds {MAX_TOP_LOGPROBS} tokens")

    if msg_content is not None:
        step_tokens: list[str] = []
        for idx, step in enumerate(content):
            tok = _get_field(step, "token", _UNSET)
            if not isinstance(tok, str):
                shown = "missing" if tok is _UNSET else _kind(tok)
                raise LogprobsError("invalid_logprobs", f"logprobs.content[{idx}].token must be a string, got {shown}")
            step_tokens.append(tok)
        if "".join(step_tokens) != msg_content:
            raise LogprobsError("invalid_logprobs", "message.content does not match logprobs.content tokens")

    if token_index is not None:
        if not isinstance(token_index, int) or isinstance(token_index, bool):
            raise ValueError(f"token_index must be an int or None, got {_kind(token_index)}")
        if not 0 <= token_index < len(content):
            raise LogprobsError(
                "invalid_logprobs",
                f"token_index {token_index} is out of range for logprobs.content of length {len(content)}",
            )

    # Validate candidate presence and structure on every step within the 4096-token bound BEFORE
    # classifying multi-token, whitespace-only or oversized completions as `unmatched_token`, retaining
    # only the single decision step's candidates in memory.
    chosen_step: tuple[list[tuple[str, float]], str | None] | None = None
    non_ws_count = 0
    for idx, step in enumerate(content):
        parsed_step = _extract_step_candidates(step, require_step_token=True)
        if token_index is not None:
            if idx == token_index:
                chosen_step = parsed_step
            continue
        assert parsed_step[1] is not None
        if parsed_step[1].strip():
            non_ws_count += 1
            if non_ws_count == 1:
                chosen_step = parsed_step
            else:
                chosen_step = None

    if token_index is not None:
        assert chosen_step is not None
        return chosen_step
    if len(content) > MAX_COMPLETION_TOKENS:
        raise LogprobsError(
            "unmatched_token",
            f"logprobs.content has more than {MAX_COMPLETION_TOKENS} tokens; constrain max_tokens or pass token_index",
        )
    if non_ws_count == 0:
        raise LogprobsError("unmatched_token", "completion contains only whitespace tokens")
    if non_ws_count > 1:
        raise LogprobsError(
            "unmatched_token",
            f"completion contains {non_ws_count} non-whitespace tokens; expected 1 decision token or an explicit token_index",
        )
    assert chosen_step is not None
    return chosen_step


def record_from_chat_completion(
    completion: Any,
    *,
    item_id: str,
    question: QuestionModel | Mapping[str, Any] | None = None,
    question_id: str | None = None,
    primitive: str | None = None,
    options: Sequence[str] | None = None,
    levels: int | Sequence[int] | None = None,
    model_requested: str,
    model_served: str | None = None,
    aliases: Mapping[Any, Sequence[str]] | None = None,
    min_mass: float = 0.5,
    case_sensitive: bool = False,
    token_index: int | None = None,
    on_unmatched: str = "raise",
    dataset: str | None = "default",
    split: str | None = None,
    label: Any = _UNSET,
    latency_ms: float | None = None,
    trace_id: str | None = None,
    state: StateValue | None = None,
    state_sha256: str | None = None,
) -> dict[str, Any]:
    """Build one validated `s1-record/1` row from an OpenAI-compatible chat completion response.

    `completion` may be a `dict` (from HTTP JSON, vLLM, LiteLLM or an OpenAI Batch API `response.body`)
    or an `openai.types.chat.ChatCompletion` object. When `model_served` is omitted, `completion.model`
    is used. When `on_unmatched='error_record'`, model-level output failures (`refusal`,
    `content_filter`, `unmatched_token`, `low_mass`) produce a failed-call `s1-record/1` row
    (`model_served=None`, `error_code=...`) instead of raising; missing or malformed `logprobs` still
    raise `LogprobsError` so a misconfigured API call is not silently recorded as runtime failures.
    """
    if on_unmatched not in ("raise", "error_record"):
        raise ValueError("on_unmatched must be 'raise' or 'error_record'")
    if token_index is not None and (not isinstance(token_index, int) or isinstance(token_index, bool) or token_index < 0):
        raise ValueError(f"token_index must be a non-negative int or None, got {_kind(token_index)}")

    checked_min_mass = _check_min_mass(min_mass)
    resolved_primitive, classes, token_to_class, parsed_q = _resolve_targets(
        question=question,
        primitive=primitive,
        options=options,
        levels=levels,
        aliases=aliases,
        case_sensitive=case_sensitive,
    )
    if parsed_q is not None:
        derived_qid = _compute_question_id(parsed_q)
        if question_id is not None and question_id != derived_qid:
            raise ValueError(f"question_id {question_id!r} does not match question ({derived_qid!r})")
        resolved_qid = derived_qid
    else:
        if not isinstance(question_id, str) or not question_id:
            raise ValueError("pass question or a non-empty question_id string")
        resolved_qid = question_id

    served = model_served
    if served is None:
        raw_model = _get_field(completion, "model", None)
        if not isinstance(raw_model, str) or not MODEL_NAME.fullmatch(raw_model):
            raise ValueError(
                f"completion.model must be a valid model name ({MODEL_NAME.pattern}); pass model_served explicitly if the server reports a local path"
            )
        served = raw_model
    elif not isinstance(served, str) or not MODEL_NAME.fullmatch(served):
        raise ValueError(f"model_served must be a model name ({MODEL_NAME.pattern}), got {_kind(served)}")

    label_kw: dict[str, Any] = {}
    if label is not _UNSET:
        plain_label = str(label) if resolved_primitive == "choice" and isinstance(label, str) else _plain(label)
        if plain_label is not None:
            if not (
                isinstance(plain_label, (bool, str))
                or (isinstance(plain_label, int) and not isinstance(plain_label, bool))
            ):
                raise RecordBuildError(f"label must be a boolean, a string or an integer, got {_kind(plain_label)}")
            prob = label_problem(
                resolved_primitive,
                plain_label,
                () if resolved_primitive == "noul" else classes,
            )
            if prob is not None:
                raise RecordBuildError(prob)
        label_kw["label"] = plain_label
    # Validate caller metadata and latency_ms up front so bad caller fields never hide behind `on_unmatched`.
    if latency_ms is not None:
        plain_lat = _plain(latency_ms)
        try:
            lat_ok = _plain_number(plain_lat) and math.isfinite(float(plain_lat)) and float(plain_lat) >= 0.0
        except OverflowError:
            lat_ok = False
        if not lat_ok:
            raise ValueError(f"latency_ms must be a finite number >= 0, got {_kind(latency_ms)}")

    try:
        candidates, step_token = _select_completion_candidates(completion, token_index=token_index)
        answer = _answer_from_candidates(
            candidates,
            step_token,
            primitive=resolved_primitive,
            classes=classes,
            token_to_class=token_to_class,
            min_mass=checked_min_mass,
            case_sensitive=case_sensitive,
        )
    except LogprobsError as err:
        if on_unmatched == "error_record" and err.error_code in _RUNTIME_UNMATCHED_CODES:
            return build_record(
                item_id=item_id,
                question_id=resolved_qid,
                primitive=resolved_primitive,
                model_requested=model_requested,
                model_served=None,
                error_code=err.error_code,
                dataset=dataset,
                split=split,
                trace_id=trace_id,
                state=state,
                state_sha256=state_sha256,
                **label_kw,
            )
        raise

    return build_record(
        item_id=item_id,
        question_id=resolved_qid,
        primitive=resolved_primitive,
        model_requested=model_requested,
        model_served=served,
        answer=answer,
        dataset=dataset,
        split=split,
        latency_ms=latency_ms,
        trace_id=trace_id,
        state=state,
        state_sha256=state_sha256,
        **label_kw,
    )
