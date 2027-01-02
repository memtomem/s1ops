"""Turn a JSONL log of OpenAI or vLLM chat completions (with `logprobs`) into a workspace `records.jsonl`.

    python examples/from_logprobs.py completions.jsonl s1-data/mine \
        --question "Does the customer ask for a refund?" --model gpt-4o-mini

Each JSONL line may be:
1. A wrapped call row: `{"id": "t-1", "completion": {...}, "label": true, "latency_ms": 85}`
   (`label` and `latency_ms` are optional; yes/no strings `"yes"`/`"no"` are accepted for `noul` too).
2. An OpenAI Batch API row: `{"custom_id": "t-1", "response": {"status_code": 200, "body": {...}}}`.
3. A raw ChatCompletion object: `{"id": "chatcmpl-1", "model": "gpt-4o-mini", "choices": [...]}`.

Run the same command again after adding `label` values to existing rows: `sync_records` fills in
the labels and leaves the predictions unchanged.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import s1ops as s1

NOUL_LABELS: dict[str, bool] = {"true": True, "yes": True, "1": True, "false": False, "no": False, "0": False}
_UNDECODABLE = re.compile("[\udc80-\udcff]")


def _no_duplicate_keys(where: str):
    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise SystemExit(f"{where}: duplicate JSON object key")
            out[key] = value
        return out

    return hook


def _load_question(args: argparse.Namespace) -> s1.QuestionModel:
    if args.questions_file is not None:
        from s1ops.lint.lint import KNOWN_RULES
        from s1ops.lint.loader import parse_question, read_question_entries

        entries, errors = read_question_entries(args.questions_file, Path(args.questions_file).read_bytes())
        if errors:
            raise SystemExit(f"{args.questions_file}: {'; '.join(errors)}")
        parsed: dict[str, s1.QuestionModel] = {}
        for name, raw in entries.items():
            spec = parse_question(name, raw, KNOWN_RULES)
            if spec.errors or spec.question is None:
                raise SystemExit(f"{args.questions_file}: question {name!r}: {'; '.join(spec.errors)}")
            parsed[name] = spec.question
        if args.question_name:
            if args.question_name not in parsed:
                raise SystemExit(f"{args.questions_file}: no question named {args.question_name!r}")
            return parsed[args.question_name]
        if len(parsed) == 1:
            return next(iter(parsed.values()))
        raise SystemExit(f"{args.questions_file}: holds {len(parsed)} questions; pass --question-name")
    return s1.NoulQuestion(instructions=args.question)


def _parse_aliases(question: s1.QuestionModel, items: list[str] | None) -> dict[Any, list[str]] | None:
    if not items:
        return None
    out: dict[Any, list[str]] = {}
    for spec in items:
        target_raw, sep, token = spec.partition("=")
        if not sep or not target_raw.strip() or not token.strip():
            raise SystemExit("each --alias must have the form CLASS=TOKEN")
        key_str = target_raw.strip()
        target: Any
        if isinstance(question, s1.NoulQuestion):
            lowered = key_str.lower()
            if lowered not in NOUL_LABELS:
                raise SystemExit(f"--alias class for noul must be true/false/yes/no/1/0, got {key_str!r}")
            target = NOUL_LABELS[lowered]
        elif isinstance(question, s1.ChoiceQuestion):
            target = key_str
        else:
            try:
                target = int(key_str)
            except ValueError:
                raise SystemExit(f"--alias level for score must be an integer, got {key_str!r}") from None
        out.setdefault(target, []).append(token.strip())
    return out


def _coerce_label(question: s1.QuestionModel, raw: Any, where: str) -> Any:
    if raw is None:
        return None
    if isinstance(question, s1.NoulQuestion):
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str) and raw.strip().lower() in NOUL_LABELS:
            return NOUL_LABELS[raw.strip().lower()]
        raise SystemExit(f"{where}: noul label must be true/false or yes/no")
    if isinstance(question, s1.ChoiceQuestion):
        if not isinstance(raw, str) or raw not in question.criteria:
            raise SystemExit(f"{where}: choice label must be one of {list(question.criteria)}")
        return raw
    if isinstance(raw, bool) or not isinstance(raw, int) or not 0 <= raw < len(question.criteria):
        raise SystemExit(f"{where}: score label must be an integer level in 0..{len(question.criteria) - 1}")
    return raw


def _batch_error_code(status_code: Any, *, has_error: bool) -> str:
    if has_error:
        return "batch_error"
    if isinstance(status_code, int) and not isinstance(status_code, bool) and 100 <= status_code <= 599 and status_code != 200:
        return f"http_{status_code}"
    return "invalid_response"


def rows(
    path: str,
    *,
    question: s1.QuestionModel,
    model_requested: str,
    model_served: str | None,
    dataset: str,
    aliases: dict[Any, list[str]] | None,
    min_mass: float,
    case_sensitive: bool,
    on_unmatched: str,
):
    qid = s1.question_id(question)
    with open(path, encoding="utf-8", errors="surrogateescape") as fh:
        for line_no, text in enumerate(fh, start=1):
            where = f"{path}, line {line_no}"
            if _UNDECODABLE.search(text):
                raise SystemExit(f"{where}: not valid UTF-8")
            if not text.strip():
                continue
            try:
                obj = json.loads(text, object_pairs_hook=_no_duplicate_keys(where))
            except (ValueError, RecursionError):
                raise SystemExit(f"{where}: not valid JSON") from None
            if not isinstance(obj, dict):
                raise SystemExit(f"{where}: expected a JSON object")

            label_kw: dict[str, Any] = {}
            latency_ms: Any = None
            if "response" in obj and "custom_id" in obj and "choices" not in obj:
                item_id = obj["custom_id"]
                if not isinstance(item_id, str) or not item_id:
                    raise SystemExit(f"{where}: custom_id must be a non-empty string")
                if "label" in obj:
                    label_kw["label"] = _coerce_label(question, obj["label"], where)
                resp = obj.get("response")
                status = resp.get("status_code") if isinstance(resp, dict) else None
                body = resp.get("body") if isinstance(resp, dict) else None
                ok_status = isinstance(status, int) and not isinstance(status, bool) and status == 200
                if obj.get("error") is not None or not ok_status or not isinstance(body, dict):
                    if on_unmatched != "error_record":
                        shown_status = str(status) if isinstance(status, int) and not isinstance(status, bool) else "invalid"
                        raise SystemExit(f"{where}: batch request did not succeed (status {shown_status})")
                    try:
                        yield s1.build_record(
                            dataset=dataset,
                            item_id=item_id,
                            question_id=qid,
                            primitive=question.type,
                            model_requested=model_requested,
                            model_served=None,
                            error_code=_batch_error_code(status, has_error=obj.get("error") is not None),
                            **label_kw,
                        )
                    except ValueError as problem:
                        raise SystemExit(f"{where}: {problem}") from None
                    continue
                completion = body
            elif "completion" in obj and "choices" not in obj:
                id_keys = [k for k in ("id", "item_id", "request_id") if k in obj]
                if len(id_keys) != 1:
                    raise SystemExit(f"{where}: wrapped row needs exactly one of 'id', 'item_id' or 'request_id'")
                item_id = obj[id_keys[0]]
                completion = obj["completion"]
                if "label" in obj:
                    label_kw["label"] = _coerce_label(question, obj["label"], where)
                latency_ms = obj.get("latency_ms")
            else:
                item_id = obj.get("id")
                completion = obj
                if "label" in obj:
                    label_kw["label"] = _coerce_label(question, obj["label"], where)
                latency_ms = obj.get("latency_ms")

            if not isinstance(item_id, str) or not item_id:
                raise SystemExit(f"{where}: row is missing a non-empty string id")
            try:
                yield s1.record_from_chat_completion(
                    completion,
                    dataset=dataset,
                    item_id=item_id,
                    question=question,
                    model_requested=model_requested,
                    model_served=model_served,
                    aliases=aliases,
                    min_mass=min_mass,
                    case_sensitive=case_sensitive,
                    on_unmatched=on_unmatched,
                    latency_ms=latency_ms,
                    **label_kw,
                )
            except ValueError as problem:
                raise SystemExit(f"{where}: {problem}") from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("jsonl", help="JSONL file of chat completions with logprobs")
    parser.add_argument("workspace", help="folder to write records.jsonl into")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--question", help="the yes/no question every item was asked, without any item's own text")
    group.add_argument("--questions-file", help="questions JSON file (for noul, choice or score questions)")
    parser.add_argument("--question-name", default=None, help="question name inside --questions-file when it holds several")
    parser.add_argument("--model", required=True, help="requested model name, such as gpt-4o-mini or qwen2.5-7b")
    parser.add_argument("--served-model", default=None, help="override model_served when the server reports a local path")
    parser.add_argument("--dataset", default="default", help="a name for this set of items")
    parser.add_argument("--alias", action="append", default=None, help="token alias mapping CLASS=TOKEN (repeatable)")
    parser.add_argument("--min-mass", type=float, default=0.5, help="minimum probability mass on matched decision tokens (default: 0.5)")
    parser.add_argument("--case-sensitive", action="store_true", help="keep letter case when matching tokens")
    parser.add_argument(
        "--on-unmatched",
        choices=("raise", "error-record"),
        default="raise",
        help="whether to abort or write a failed-call record when a completion is refused, unmatched or below --min-mass",
    )
    args = parser.parse_args()
    if args.question_name and not args.questions_file:
        raise SystemExit("--question-name requires --questions-file")
    question = _load_question(args)
    aliases = _parse_aliases(question, args.alias)
    batch = list(
        rows(
            args.jsonl,
            question=question,
            model_requested=args.model,
            model_served=args.served_model,
            dataset=args.dataset,
            aliases=aliases,
            min_mass=args.min_mass,
            case_sensitive=args.case_sensitive,
            on_unmatched=args.on_unmatched.replace("-", "_"),
        )
    )
    try:
        print(s1.sync_records(Path(args.workspace) / "records.jsonl", batch))
    except ValueError as problem:
        raise SystemExit(f"{args.jsonl}: {problem}") from None
