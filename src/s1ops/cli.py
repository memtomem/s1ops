"""Unified CLI for s1ops (`s1` and `s1ops` commands).

Provides offline-first System 1 evaluation, calibration, policy compilation,
slice & blind label audit, shadow comparison, judge agreement, Langfuse/Phoenix
safe-v1 exporters, ledger management, and the local Web Workbench.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import functools
import hashlib
import inspect
import io
import json
import math
import os
import re
import shutil
import stat
import sys
import unicodedata
import warnings
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from s1ops import __version__
from s1ops.bridges.langfuse import export_langfuse_file
from s1ops.bridges.openinference import export_openinference_jsonl
from s1ops.contracts._validation import UNDECODABLE, require_posix, reworded
from s1ops.contracts.questions import question_id
from s1ops.contracts.records import MODEL_NAME, PRIMITIVES, Group, GroupKey, Record, Selection, read_records, read_records_hashed, select, surrogate_problem
from s1ops.contracts.schemas import PolicyEntry, load_policies, policies_text, save_policies
from s1ops.eval.audit import audit_group
from s1ops.eval.compare import compare_records
from s1ops.eval.judge import agreement as judge_agreement
from s1ops.eval.judge import by_criterion as judge_by_criterion
from s1ops.eval.judge import grade_row_problem
from s1ops.eval.metrics import routed_confidence
from s1ops.improve.calibrate import (
    AppliedFits,
    Fit,
    FitApplyError,
    apply_fits,
    fit_for,
    fit_group,
    load_fits,
    save_fits,
    transform,
)
from s1ops.improve.holdout import POLICY_CHECK_SCHEMA, HeldOutItemError, check_policies, read_tuned_on
from s1ops.improve.labelaudit import (
    LabelAuditInputError,
    SheetInputError,
    build_sheet,
    check_key,
    default_balance,
    estimate,
    rank_with_skips,
    score_sheet,
    LabelPatchError,
    UnverifiedSheetError,
    patch_labels,
    pull_labels,
)
from s1ops.improve.combiner import FIT_SHARE, CombineError, apply_combined, combine_records, jsonl
from s1ops.improve.combiner import check_option as check_combine_option
from s1ops.improve.compiler import MIN_LABELS, CompileError, check_option, compile_question
from s1ops.improve.livecheck import MAX_REVIEWED, MIN_ALPHA, SampleKeyError, estimate_accepted, plan, sample_accepted
from s1ops.improve.policy import (
    CERTIFY_METHODS,
    CERTIFY_MIN_BUDGET,
    CalibInputError,
    threshold_curve,
    tuned_fit_sha256,
    tuned_rows,
)
from s1ops.improve.promotion import PROMOTION_SCHEMA
from s1ops.improve.slices import FeatureKey, mine_error_slices, parse_feature_rows, slice_inputs_by_group, slice_report
from s1ops.improve.tune import NoCutoffError, compile_policy
from s1ops.improve.trainrun import (
    TrainRuns,
    build_trainrun,
    load_trainrun,
    load_trainruns,
    read_scalars,
    read_steps,
    save_trainrun,
)
from s1ops.improve.trainset import (
    Trained,
    TrainedItemError,
    build_manifest,
    check_not_trained,
    load_manifest,
    load_manifest_hashed,
    load_trained,
    manifest_bytes,
    save_manifest,
)
from s1ops.ledger.journal import (
    BudgetExceeded,
    Ledger,
    lock_path,
    migrate as ledger_migrate,
    read as ledger_read,
    recover as ledger_recover,
)
from s1ops.lint.lint import KNOWN_RULES, ProbeInputError, audit_probe_records, format_text, lint_path
from s1ops.lint.loader import parse_question, read_question_entries
from s1ops.lint.rules import RULES
from s1ops.monitor.drift import audit_drift
from s1ops.monitor.backends import CompiledBackend, HttpSystemOneBackend, OpenAIDecisionsBackend
from s1ops.monitor.runner import (
    DeterministicMockBackend,
    check_backend_states,
    check_fan_out,
    check_labels,
    check_questions,
    check_reservation,
    check_states,
    probe_tasks,
    run_batch,
)
from s1ops.runtime.combined import combined_bytes, load_combined
from s1ops.runtime.gate import DecisionGate, ModelServedMismatchError, PolicyIntegrityError

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_IN_SAMPLE = 2
EXIT_MODEL_MISMATCH = 3
EXIT_DRIFT_CRITICAL = 4
EXIT_OVER_BUDGET = 5
# The SDK's advice (`_validation.advised`) in the words of the commands, by its key.
_ADVICE = {
    "method": ", or select a question this method fits with --question",
    "in_sample": "; pass --allow-in-sample to override",
    "unlisted_data": "; --training-manifest would not refuse them, so export the manifest from every row the trainer read",
    "policy_needs_calib": (
        "; run `s1 apply` first (`--pass-through-unfitted` keeps records of models it has no fit for), "
        "or pass `s1 drift` or `s1 export` a `--fit` with a fit for this group"
    ),
    "drift_needs_calib": (
        "; run `s1 apply` on both files, pass a `--fit` with a fit for this record's group, or compare raw probabilities"
    ),
    "legacy_ledger": "`s1 ledger migrate {path} <journal> --acknowledge-lost-reservations`",
}
_PROMOTE_ADVICE = {**_ADVICE, "method": ""}  # `s1 promote` fits every question and has no --question
_FIT_APPLY_EXIT = {"in_sample": EXIT_IN_SAMPLE, "model_mismatch": EXIT_MODEL_MISMATCH, "other": EXIT_ERROR}


class CliError(Exception):
    """A user-facing failure: printed as one `s1: <message>` line (escaped by `_one_line`), no
    traceback."""

    def __init__(self, message: str, code: int = EXIT_ERROR) -> None:
        super().__init__(message)
        self.code = code


def _one_line(message: str) -> str:
    """`message` with every non-printable character escaped (`\\n`, `\\x1b`, `\\u202e`, ...), so an
    error line stays one line, and cannot recolor or reorder the terminal, whatever ids or paths
    it interpolates. Printable text, non-ASCII included, and backslashes are kept as they are."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in message)


def _fail(message: str, code: int = EXIT_ERROR) -> int:
    print(f"s1: {_one_line(message)}", file=sys.stderr)
    return code


# From Python 3.14 on argparse colors help by default and decides by asking a stream (`fileno()`,
# `isatty()`): `sys.stdout` in 3.14, the stream it writes to in 3.15, which is `sys.stdout` unless
# given; on every version, `HelpFormatter.__init__` also calls `shutil.get_terminal_size()`, which
# queries `sys.__stdout__.fileno()` unless `COLUMNS` and `LINES` are both positive integers. `main` is also a
# library call, so color is off and `_HelpFormatter` derives width from `COLUMNS` or 80 without
# probing either stream; `console_main` measures the terminal once per invocation via `_HELP_COLUMNS`.
_NO_COLOR: dict[str, bool] = {"color": False} if sys.version_info >= (3, 14) else {}
# A parser takes `color` from 3.14 on. A formatter took it in 3.14 only, where it is made colored
# before its parser's setting reaches it; in 3.15 it starts uncolored and has no such argument.
# The signature is asked, not the version, since the argument came and went within two releases.
_FORMATTER_NO_COLOR: dict[str, bool] = (
    _NO_COLOR if "color" in inspect.signature(argparse.HelpFormatter.__init__).parameters else {}
)
_HELP_COLUMNS: ContextVar[int | None] = ContextVar("_HELP_COLUMNS", default=None)


class _Parser(argparse.ArgumentParser):
    """Usage errors exit 1, so exit 2 stays reserved for the in-sample refusal."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **{**_NO_COLOR, **kwargs})

    def error(self, message: str) -> None:  # type: ignore[override]
        self.exit(EXIT_ERROR, f"s1: {_one_line(f'{message}; see {self.prog} -h')}\n")


# Input arguments by dest name: (what it is, the command that produces it).
# Output paths (`-o`, `labelaudit sheet --key`, `probe --ledger`) are deliberately absent.
_INPUTS: dict[str, tuple[str, str | None]] = {
    "records": ("records file", None),
    "reference": ("reference records file", None),
    "current": ("current records file", None),
    "primary": ("primary records file", None),
    "shadow": ("shadow records file", None),
    "questions": ("questions file", None),
    "grades": ("grades file", None),
    "features": ("features file", None),
    "states": ("states file", None),
    "path": ("input file", None),
    "fit": ("fits file", "s1 fit"),
    "policy": ("policy file", "s1 policy tune"),
    "sheet": ("review sheet", "s1 labelaudit sheet"),
    "sample_sheet": ("review sheet", "s1 policy sample"),
    "canary": ("canary records file", None),
    "export": ("Langfuse export", "s1 export langfuse"),
    "scores": ("Langfuse scores file", None),
    "training_manifest": ("training manifest", "s1 trainset export"),
    "parent": ("parent training manifest", "s1 trainset export"),
    "manifest": ("training manifest", "s1 trainset export"),
    "data": ("training data file", None),
    "weights": ("weights file", None),
    "trainer": ("trainer settings file", None),
    "summary": ("summary metrics file", None),
    "steps": ("step metrics file", None),
    "parent_run": ("parent training-run record", "s1 trainset record"),
    "training_run": ("training-run record", "s1 trainset record"),
    "cal": ("candidate calibration records file", None),
    "eval": ("candidate evaluation records file", None),
    "compiled_model": ("compiled model", "s1 compile"),
    "combined": ("combined model", "s1 combine fit"),
    "unlabeled": ("unlabeled states file", None),
    "certify_states": ("states file to certify on", None),
    "teacher": ("teacher's records file", "s1 probe"),
    "tuned_on": ("records file the policy was tuned on", None),
    "db": ("project registry", "s1 project init"),
}


_DARWIN_STD_FDS = {"/dev/stdin": 0, "/dev/stdout": 1, "/dev/stderr": 2}
_DARWIN_DEV_FD = re.compile(r"/dev/fd/([0-9]+)")


def _darwin_direct_fd(normalized: str) -> int | None:
    if normalized in _DARWIN_STD_FDS:
        return _DARWIN_STD_FDS[normalized]
    m = _DARWIN_DEV_FD.fullmatch(normalized)
    if m is not None:
        fd = int(m[1])
        if fd < (1 << 31):
            return fd
    return None


def _has_trailing_dir(raw: str) -> bool:
    return raw.endswith("/") or raw.endswith("/.") or raw.endswith("/..")


def _darwin_fd_target(raw: str) -> tuple[int, bool] | None:
    """`(fd, must_be_dir)` when `raw` names `/dev/std*` or `/dev/fd/N` on macOS (directly or via
    symlinks), resolved component by component without calling `stat` or `lstat` on `/dev/fd/N`."""
    if not raw:
        return None
    must_be_dir = _has_trailing_dir(raw)
    raw_parts = raw.split("/")
    if raw.startswith("/dev/") and ".." not in raw_parts:
        fd = _darwin_direct_fd(os.path.normpath(raw))
        if fd is not None:
            return fd, must_be_dir
    trimmed = raw.rstrip("/")
    base = trimmed.rsplit("/", 1)[-1]
    if ".." not in raw_parts and not base.isdigit() and not os.path.islink(trimmed or "/"):
        return None
    start = raw if os.path.isabs(raw) else os.path.join(os.getcwd(), raw)
    parts = [p for p in start.split("/") if p and p != "."]
    resolved = "/"
    hops = 0
    while parts:
        part = parts.pop(0)
        if part == "..":
            resolved = os.path.dirname(resolved)
            continue
        candidate = os.path.join(resolved, part)
        if candidate == "/dev/fd":
            resolved = candidate
            continue
        fd = _darwin_direct_fd(candidate)
        if fd is not None:
            return (fd, must_be_dir) if not parts else None
        try:
            st = os.lstat(candidate)
        except OSError:
            return None
        if stat.S_ISLNK(st.st_mode):
            hops += 1
            if hops > 40:
                return None
            try:
                target = os.readlink(candidate)
            except OSError:
                return None
            if not parts and _has_trailing_dir(target):
                must_be_dir = True
            if os.path.isabs(target):
                resolved = "/"
            parts = [p for p in target.split("/") if p and p != "."] + parts
            continue
        if parts and not stat.S_ISDIR(st.st_mode):
            return None
        resolved = candidate
    fd = _darwin_direct_fd(resolved)
    return (fd, must_be_dir) if fd is not None else None


def _stat_path(path: str | Path) -> os.stat_result:
    """`os.stat(path)`, inspecting `/dev/fd/N` and `/dev/std*` on macOS via `os.fstat(N)`.

    In XNU (`devfs_fdesc_support.c` / `vn_stat_noauth`), `/dev/fd/N` shares one global `fdesc` vnode
    across every process on the system and mutates `vp->v_type` without locking; concurrent `/dev/fd/N`
    lookups or releases reset `vp->v_type` to `VNON`, causing `stat` to fail intermittently with `EBADF`
    (#397), and `devfs` overwrites `st_dev` so `samestat` misses the backing regular file or pipe.
    """
    if sys.platform == "darwin":
        raw = os.fspath(path)
        found_fd = _darwin_fd_target(raw)
        if found_fd is not None:
            fd, must_be_dir = found_fd
            try:
                st = os.fstat(fd)
            except OSError as e:
                e.filename = raw
                e.filename2 = None
                raise
            if must_be_dir:
                raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), raw)
            return st
    return os.stat(path)


def _require_file(value: str, what: str, hint: str | None) -> os.stat_result:
    """Refuse a missing input, a directory, or one that cannot be inspected, naming why. Other
    non-regular files (a FIFO from `<(...)` process substitution) are accepted."""
    p = Path(value)
    try:
        st = _stat_path(p)
    except (FileNotFoundError, NotADirectoryError):
        try:
            os.lstat(p)
        except OSError:
            raise CliError(f"{what} not found: {p}" + (f" ({hint})" if hint else "")) from None
        raise CliError(f"{what} is a dangling symbolic link: {p}") from None
    except OSError as e:  # a symlink loop, no search permission on a parent, or a closed /dev/fd/N
        raise CliError(f"{what} cannot be read: {p}: {e.strerror or e}") from None
    if stat.S_ISDIR(st.st_mode):
        raise CliError(f"{what} is a directory: {p}")
    return st


def _file_replaced(args: argparse.Namespace) -> os.stat_result | None:
    """The file or pipe `--output` would write over, for a command that replaces one that exists.
    Not a terminal, which can be both `/dev/stdin` and `/dev/stdout`."""
    output = getattr(args, "output", None)
    if output is None or getattr(args, "la_cmd", None) == "sheet" or getattr(args, "policy_cmd", None) == "sample":
        return None  # a review sheet is always a new file (`_refuse_existing`)
    try:
        st = _stat_path(Path(output))  # as the command opens it
    except OSError:
        return None
    return st if stat.S_ISREG(st.st_mode) or stat.S_ISFIFO(st.st_mode) else None


def _check_inputs(args: argparse.Namespace) -> None:
    if getattr(args, "lint_cmd", None) == "check":
        # lint reports an unreadable questions file as a JL000 finding in its own (--format json) report.
        return
    if getattr(args, "func", None) is _cmd_web:
        # Which workbench is asked for comes first: a refused combination is said before a missing file is.
        _check_web_args(args)
    fifos: dict[tuple[int, int], tuple[str, str]] = {}
    replaced = _file_replaced(args)
    inputs = dict(_INPUTS)
    # `labelaudit sheet` and `policy sample` write their --key.
    if getattr(args, "la_cmd", None) in ("estimate", "patch") or getattr(args, "policy_cmd", None) == "estimate":
        inputs["key"] = ("secret key", None)
    for dest, (what, producer) in inputs.items():
        hint = f"run `{producer}` first" if producer else None
        if dest == "key":
            # Never the command that writes one: another key does not fit a finished sheet, and not every
            # wrong pair can be told.
            use = "patching" if getattr(args, "la_cmd", None) == "patch" else "scoring"
            hint = f"{use} needs the key written with this sheet"
        value = getattr(args, dest, None)
        for one in value if isinstance(value, list) else [value] if value is not None else []:
            st = _require_file(one, what, hint)
            # `path` (a journal, a questions file) is left to its command, which replaces no file.
            if replaced is not None and dest != "path" and os.path.samestat(replaced, st):
                raise CliError(f"--output {Path(args.output)} is the same file as {one}")
            if not stat.S_ISFIFO(st.st_mode):
                continue
            seen = fifos.get((st.st_dev, st.st_ino))
            fifos[st.st_dev, st.st_ino] = (dest, what)
            # `s1 policy check` refuses its records given as --tuned-on itself, whatever the file is.
            if seen is not None and {seen[0], dest} != {"records", "tuned_on"}:
                raise CliError(f"{one} is given as the {seen[1]} and as the {what}, and a pipe can be read only once")


def _selected(args: argparse.Namespace, sel: Selection) -> list[Group]:
    """The groups `--question`, `--model` and, where the command takes it, `--primitive` leave."""
    primitive = getattr(args, "primitive", None)
    return [
        grp
        for grp in sel.groups
        if not (args.question and grp.question_id != args.question) and not (args.model and grp.model_served != args.model)
        and not (primitive and grp.primitive != primitive)
    ]


def _trained(args: argparse.Namespace, records: list[Record]) -> Trained:
    """What `--training-manifest` says each checkpoint trained on, bound to the whole input file."""
    paths = args.training_manifest or []
    return load_trained(paths, [r.model_served for r in records], args.records) if paths else {}


def _refuse_trained(args: argparse.Namespace, groups: list[Group], trained: Trained) -> None:
    for grp in groups:
        check_not_trained(grp.key, grp.items, trained, args.records, dict(zip(grp.items, grp.lines)))


def _trainruns(args: argparse.Namespace, records: list[Record]) -> TrainRuns:
    """The `--training-run` records by checkpoint, bound to the whole input file as `_trained` is."""
    paths = args.training_run or []
    return load_trainruns(paths, [r.model_served for r in records], args.records) if paths else {}


def _trainrun_id(runs: TrainRuns, model_served: str) -> str | None:
    run = runs.get(model_served)
    return None if run is None else run.trainrun_id


def _trainrun_shown(args: argparse.Namespace, runs: TrainRuns, model_served: str) -> dict[str, str | None]:
    """The `trainrun_id` key a printed row gains under `--training-run`: the run that produced its
    model, null when no record names it. Without the option the row is as it was."""
    if not args.training_run:
        return {}
    return {"trainrun_id": _trainrun_id(runs, model_served)}


def _tuned_fit_sha256(path: str, grp: Group, rows: list[Record]) -> str | None:
    """`tuned_fit_sha256`, with a refusal naming the records file it was found in."""
    try:
        return tuned_fit_sha256(grp, rows)
    except CalibInputError as e:
        raise CliError(f"{path}: {e}") from None


def _no_groups(args: argparse.Namespace, sel: Selection, records_path: str) -> CliError:
    filters = [
        f"--{name} {value}"
        for name, value in (
            ("question", getattr(args, "question", None)),
            ("model", getattr(args, "model", None)),
            ("primitive", getattr(args, "primitive", None)),
            ("split", getattr(args, "split", None)),
        )
        if value
    ]
    where = f" matching {' '.join(filters)}" if filters else ""
    skipped = (
        f"{len(sel.groups)} group(s) before filters; skipped {sel.no_response} without a response, "
        f"{sel.unlabeled} unlabeled, {sel.other_split} in other splits"
    )
    return CliError(f"no labeled groups{where} in {records_path} ({skipped})")


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise CliError(f"{path}: not valid UTF-8: {e}") from None


def _no_duplicate_keys(where: str):
    """`object_pairs_hook` rejecting duplicate object keys without quoting any key name
    (`safe-v1`: a nested object in a states file may hold raw item `state`)."""

    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise CliError(f"{where}: duplicate object key")
            out[key] = value
        return out

    return hook


def _decode_json(text: str, where: str, *, reject_duplicate_keys: bool = False) -> Any:
    """The JSON value in `text`; a failure is one error line starting with `where` (a path, or a path
    and line). Besides a syntax error, the decoder refuses an integer past Python's digit limit with a
    plain `ValueError` and overflows the stack on deep nesting, which would otherwise escape as a
    message without the file or as a traceback (`read_json_file`'s wording for both)."""
    hook = _no_duplicate_keys(where) if reject_duplicate_keys else None
    try:
        return json.loads(text, object_pairs_hook=hook)
    except ValueError as e:  # JSONDecodeError, or the integer-digit limit
        raise CliError(f"{where}: not valid JSON: {e}") from None
    except RecursionError:
        raise CliError(f"{where}: not valid JSON: nested too deeply") from None


def _read_json(path: Path) -> Any:
    return _decode_json(_read_text(path), str(path))


def _load_jsonl_dicts(path: Path, *, reject_duplicate_keys: bool = False) -> list[dict[str, Any]]:
    """Read a JSONL file, or a JSON array of objects; every row must be an object."""
    return _jsonl_dicts(path.read_text(encoding="utf-8", errors="surrogateescape"), path, reject_duplicate_keys=reject_duplicate_keys)


def _load_jsonl_dicts_hashed(path: Path, *, reject_duplicate_keys: bool = False) -> tuple[list[dict[str, Any]], str]:
    """`_load_jsonl_dicts`, plus the SHA-256 of the bytes it parsed, from one read: a FIFO has only one."""
    data = path.read_bytes()
    text = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors="surrogateescape").read()  # its newlines, as `read_text`
    return _jsonl_dicts(text, path, reject_duplicate_keys=reject_duplicate_keys), hashlib.sha256(data).hexdigest()


def _jsonl_dicts(text: str, path: Path, *, reject_duplicate_keys: bool) -> list[dict[str, Any]]:
    if not text.strip():
        return []
    if text.lstrip().startswith("["):
        # Decode the text already read: a FIFO (`<(cat rows.json)`) has only the one read.
        bad = UNDECODABLE.search(text)
        if bad:
            line = text.count("\n", 0, bad.start()) + 1
            raise CliError(f"{path}: line {line}: not valid UTF-8")
        rows = _decode_json(text, str(path), reject_duplicate_keys=reject_duplicate_keys)
        if not isinstance(rows, list):
            raise CliError(f"{path}: expected a JSON array of objects")
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise CliError(f"{path}: element {i}: expected a JSON object")
        return rows
    out: list[dict[str, Any]] = []
    # read_text already turned \r\n and \r into \n; str.splitlines would also split on \x0b, \x1c
    # or U+2028, which a JSON string may hold raw, and count lines the file does not have.
    for n, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        if UNDECODABLE.search(line):
            raise CliError(f"{path}: line {n}: not valid UTF-8")
        row = _decode_json(line, f"{path}: line {n}", reject_duplicate_keys=reject_duplicate_keys)
        if not isinstance(row, dict):
            raise CliError(f"{path}: line {n}: expected a JSON object")
        out.append(row)
    return out


def _cmd_lint(args: argparse.Namespace) -> int:
    if args.lint_cmd == "rules":
        rows = [
            {
                "id": r.id,
                "title": r.title,
                "severity": r.severity,
                "fix": r.fix,
                "evidence": r.evidence,
            }
            for r in RULES.values()
        ]
        print(json.dumps(rows, indent=2))
        return 0

    if args.lint_cmd == "probe-audit":
        try:
            report = audit_probe_records(args.records)
        except ProbeInputError as e:
            raise CliError(f"{args.records}: {e}") from None
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    ignore = frozenset(args.ignore or [])
    result = lint_path(args.path, ignore=ignore)
    if args.format == "json":
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print(format_text(result))
    return result.exit_code(strict=args.strict)


def _cmd_audit(args: argparse.Namespace) -> int:
    records = read_records(args.records)
    fits = load_fits(args.fit) if args.fit else []
    trained = _trained(args, records)
    sel = select(records, split=args.split, allow_model_mismatch=True)
    selected = _selected(args, sel)
    _refuse_trained(args, selected, trained)
    reports = []
    for grp in selected:
        fit = fit_for(fits, grp.key)
        after_P = (
            transform(fit.method, fit.primitive, fit.params, grp.P)
            if fit is not None
            else None
        )
        rep = audit_group(
            grp,
            bins=args.bins,
            reps=args.boot,
            seed=args.seed,
            after=after_P,
        )
        reports.append(rep)
    if not reports:
        raise _no_groups(args, sel, args.records)
    print(json.dumps({"groups": reports}, indent=2, sort_keys=True))
    return EXIT_OK


def _cmd_fit(args: argparse.Namespace) -> int:
    print(json.dumps(_fit(args), indent=2, sort_keys=True))
    return 0


def _fit(args: argparse.Namespace) -> dict[str, Any]:
    """Fit and write `args.output`; the summary `s1 fit` prints."""
    records, src_sha = read_records_hashed(args.records)
    trained = _trained(args, records)
    sel = select(records, split=args.split, allow_model_mismatch=True)
    selected = _selected(args, sel)
    _refuse_trained(args, selected, trained)
    fits: list[Fit] = []
    for grp in selected:
        f = fit_group(
            grp,
            method=args.method,
            split=args.split or "cal",
            source_sha256=src_sha,
            min_n=args.min_n,
        )
        fits.append(f)

    if not fits:
        raise _no_groups(args, sel, args.records)
    save_fits(fits, args.output)
    return {
        "output": str(args.output),
        "n_fits": len(fits),
        "groups": [
            {
                "question_id": f.question_id,
                "model_served": f.model_served,
                "primitive": f.primitive,
                "method": f.method,
                "n": f.n,
                "nll_before": f.nll_before,
                "nll_after": f.nll_after,
            }
            for f in fits
        ],
    }


def _cmd_apply(args: argparse.Namespace) -> int:
    summary = _apply(args)
    if len(summary) > 1:
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _apply(args: argparse.Namespace) -> dict[str, Any]:
    """Calibrate into `args.output`; the summary `s1 apply` prints when it has more than `calibrated`."""
    records = read_records(args.records, require_answer=True)
    fits = load_fits(args.fit)
    # `safe-v1`: no row is written with its item `state`.
    state_dropped = sum(1 for rec in records if "state" in rec.raw)
    applied = apply_fits(records, fits, allow_in_sample=args.allow_in_sample, pass_through_unfitted=args.pass_through_unfitted)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for line in applied.lines:
            fh.write(line + "\n")
    summary: dict[str, Any] = {"calibrated": applied.calibrated}
    if args.pass_through_unfitted:
        summary["passed_through"] = applied.passed_through
    if state_dropped:
        summary["state_dropped"] = state_dropped
    return summary


def _check_policy_args(args: argparse.Namespace) -> None:
    """Refuse an out-of-range number before any group is read, whichever primitive the groups turn out to be."""
    for flag, value in (("--cost-s1", args.cost_s1), ("--cost-sys2", args.cost_sys2)):
        if not (math.isfinite(value) and value >= 0.0):
            raise CliError(f"{flag} must be a finite non-negative number, got {value!r}")
    if args.policy_cmd != "tune":
        return
    if args.max_escalation is not None and not (math.isfinite(args.max_escalation) and 0.0 <= args.max_escalation <= 1.0):
        raise CliError(f"--max-escalation must be a number in [0, 1], got {args.max_escalation!r}")
    if args.use_cp_upper and not (math.isfinite(args.cp_alpha) and 0.0 < args.cp_alpha < 1.0):
        raise CliError(f"--cp-alpha must be in (0, 1), got {args.cp_alpha!r}")
    # Checked even when no selected group uses it (only noul groups under --max-false-pass).
    if args.error_budget is not None and not (math.isfinite(args.error_budget) and 0.0 <= args.error_budget <= 1.0):
        raise CliError(f"--error-budget must be a number in [0, 1], got {args.error_budget!r}")
    if args.max_false_pass is not None and not (math.isfinite(args.max_false_pass) and 0.0 <= args.max_false_pass < 1.0):
        raise CliError(f"--max-false-pass must be a number in [0, 1), got {args.max_false_pass!r}")
    if args.certify is None and args.certify_method is not None:
        raise CliError("--certify-method says how --certify chooses the threshold; add --certify LEVEL")
    if args.certify is not None:
        if not (math.isfinite(args.certify) and 0.5 <= args.certify < 1.0):
            raise CliError(f"--certify must be a confidence level in [0.5, 1), such as 0.95, got {args.certify!r}")
        if args.error_budget is not None and not CERTIFY_MIN_BUDGET <= args.error_budget < 1.0:
            raise CliError(f"--certify needs an --error-budget in [{CERTIFY_MIN_BUDGET:g}, 1), got {args.error_budget!r}")
        for flag, given in (("--use-cp-upper", args.use_cp_upper), ("--max-false-pass", args.max_false_pass is not None), ("--band", args.band is not None)):
            if given:
                raise CliError(f"--certify chooses the --error-budget threshold itself and does not cover {flag}; pass one of them")
    if args.band is not None:
        lo, hi = args.band
        if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo <= hi <= 1.0):
            raise CliError(f"--band needs 0 <= LO <= HI <= 1, got {lo!r} {hi!r}")
        if args.max_escalation is not None:
            raise CliError("--max-escalation sizes the F1 band, which --band replaces; pass one of them")
        if args.max_false_pass is not None:
            raise CliError("--max-false-pass and --band each replace the F1 band; pass one of them")
        if args.noul_routing == "threshold":
            raise CliError("--noul-routing threshold and --band each replace the F1 band; pass one of them")
        if not (args.question and args.model):
            raise CliError("--band applies to one noul group; name it with --question and --model")


def _cmd_policy(args: argparse.Namespace) -> int:
    # None of the three takes the tuning options `_policy` reads first.
    own = {"check": _policy_check, "sample": _policy_sample, "estimate": _policy_estimate}
    report = own.get(args.policy_cmd, _policy)(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.policy_cmd == "check" and args.require_budget:
        failed = [f"{row['question_id']} ({row['model_served']}): {_budget_problem(row)}"
                  for row in report["policies"] if row["meets_budget"] is not True]
        if failed:
            return _fail("not shown to meet its error budget: " + "; ".join(failed), EXIT_OVER_BUDGET)
    return EXIT_OK


def _budget_problem(row: dict[str, Any]) -> str:
    """Why a row of `s1 policy check` does not have `meets_budget: true`, first cause first."""
    if row["error_budget"] is None:
        return "the policy has no error budget"
    if not row["n"]:
        return "no labeled record here"
    if not row["accepted"]:
        return f"none of {row['n']} records accepted"
    return (f"{row['errors']} of {row['accepted']} accepted are wrong, upper bound {row['accepted_error_upper']:.6g}, "
            f"budget {row['error_budget']:g}")


def _policy(args: argparse.Namespace) -> dict[str, Any]:
    """What `s1 policy curve` or `tune` prints; `tune` has written `args.output` by then."""
    _check_policy_args(args)
    records, src_sha = read_records_hashed(args.records, use_calib=args.use_calib)
    trained = _trained(args, records)
    runs = _trainruns(args, records)
    sel = select(records, allow_model_mismatch=True)
    selected = _selected(args, sel)
    _refuse_trained(args, selected, trained)
    tuned = tuned_rows(records) if args.use_calib else {}
    if args.policy_cmd == "curve":
        curves: list[dict[str, Any]] = []
        for grp in selected:
            if args.use_calib:
                _tuned_fit_sha256(args.records, grp, tuned[grp.key])
            # A point counts what an `error_budget` policy at its threshold routes.
            conf, correct, escalated = routed_confidence(grp.primitive, grp.P, grp.y)
            curves.append(
                {
                    "question_id": grp.question_id,
                    "model_served": grp.model_served,
                    "primitive": grp.primitive,
                    **_trainrun_shown(args, runs, grp.model_served),
                    "curve": threshold_curve(
                        conf,
                        correct,
                        c_s1=args.cost_s1,
                        c_delegate=args.cost_sys2,
                        always_escalated=escalated,
                    ),
                }
            )
        if not curves:
            raise _no_groups(args, sel, args.records)
        return {"groups": curves}

    false_pass = args.max_false_pass
    if false_pass is not None and args.max_escalation is not None:
        raise CliError("--max-escalation sizes the F1 band, which --max-false-pass replaces; pass one of them")
    by_threshold = args.noul_routing == "threshold"
    if by_threshold and args.max_escalation is not None:
        raise CliError("--max-escalation sizes the F1 band, which --noul-routing threshold replaces; pass one of them")
    if by_threshold and false_pass is not None:
        raise CliError("--noul-routing threshold and --max-false-pass each replace the F1 band; pass one of them")
    if false_pass is not None and selected and not any(grp.primitive == "noul" for grp in selected):
        raise CliError("--max-false-pass applies to noul groups, and none is selected")
    if by_threshold and selected and not any(grp.primitive == "noul" for grp in selected):
        raise CliError("--noul-routing applies to noul groups, and none is selected")
    if args.certify is not None:
        if not by_threshold and any(grp.primitive == "noul" for grp in selected):
            raise CliError("--certify covers a threshold, and a noul group is routed by the F1 band; add --noul-routing threshold")
        _check_certifiable_calib(args.records, selected, tuned)
    if args.band is not None:
        if not selected:
            raise _no_groups(args, sel, args.records)
        if len(selected) > 1:
            hint = "; add --primitive noul" if any(grp.primitive == "noul" for grp in selected) else ", none of them noul"
            raise CliError(f"--band applies to one noul group, and {args.question} ({args.model}) names {len(selected)} groups in {args.records}{hint}")
        if selected[0].primitive != "noul":
            raise CliError(f"--band applies to a noul group, and {args.question} ({args.model}) is {selected[0].primitive}")
    policies: list[PolicyEntry] = []
    for grp in selected:
        noul = grp.primitive == "noul"
        name = f"{args.records}: {grp.question_id} ({grp.model_served})"
        try:
            policy = compile_policy(
                grp,
                error_budget=args.error_budget,
                use_cp_upper=args.use_cp_upper,
                cp_alpha=args.cp_alpha,
                cost_s1=args.cost_s1,
                cost_sys2=args.cost_sys2,
                max_escalation=args.max_escalation,
                # For noul groups only: a choice or score group of the same file keeps its threshold.
                max_false_pass=false_pass if noul else None,
                noul_routing="threshold" if by_threshold else "band",
                band=None if args.band is None else tuple(args.band),
                certify=args.certify,
                certify_method=args.certify_method,
                calibrated=args.use_calib,
                # Read where it always was: after the threshold, band or cutoff, before the metrics.
                fit_of=(lambda grp=grp: _tuned_fit_sha256(args.records, grp, tuned[grp.key])) if args.use_calib else (lambda: None),
                source_sha256=src_sha,
                trainrun_id=_trainrun_id(runs, grp.model_served),
            )
        except NoCutoffError as e:
            bound = f"the Clopper-Pearson upper bound (alpha {e.cp_alpha:g})" if e.use_cp_upper else "the false-pass rate"
            raise CliError(
                f"{name}: no cutoff keeps {bound} at or under {e.max_false_pass:g} with {e.n_false} "
                "label-false items; more label-false items, a larger --max-false-pass or a larger --cp-alpha may help"
            ) from None
        except ValueError as e:
            if false_pass is None or not noul:
                raise
            raise CliError(f"{name}: {e}") from None
        policies.append(policy)

    if not policies:
        raise _no_groups(args, sel, args.records)
    save_policies(policies, args.output)
    return {
        "output": str(args.output),
        "n_policies": len(policies),
        # The file's rows, plus a null `trainrun_id` for a policy whose model no record names.
        "policies": [{**p.to_dict(), **_trainrun_shown(args, runs, p.model_served)} for p in policies],
    }


def _check_certifiable_calib(path: str, groups: list[Group], tuned: dict[GroupKey, list[Record]]) -> None:
    """Refuse a calibration a certificate cannot stand on. One fitted on an item has seen its label, so
    the item is no independent evidence of the error rate (`s1 apply --allow-in-sample` marks such
    records). One that names no fit gives a policy the gate runs with any fit, certified or not."""
    for grp in groups:
        rows = tuned.get(grp.key, [])
        if rows and _tuned_fit_sha256(path, grp, rows) is None:
            raise CliError(
                f"{path}: {grp.question_id} ({grp.model_served}): --certify needs calibrated records that name their fit (calib.fit_sha256); run `s1 apply` again"
            )
        for r in rows:
            if r.raw["calib"].get("in_fit_sample"):
                raise CliError(
                    f"{path}: line {r.line}: --certify needs records the calibration was not fitted on, and item {r.item} was (calib.in_fit_sample)",
                    EXIT_IN_SAMPLE,
                )


def _same_file(a: str, b: str) -> bool:
    """Whether two arguments name one file, each spelled as it is opened (`Path` drops a trailing `/` or `/.`)."""
    try:
        return os.path.samestat(_stat_path(Path(a)), _stat_path(Path(b)))
    except OSError:
        return False


def _policy_check(args: argparse.Namespace) -> dict[str, Any]:
    """What `s1 policy check` prints: each selected policy on the records given, which it was not
    tuned on (`--tuned-on`) and its fit was not fitted on (`--fit`). Each input is read once."""
    if not (math.isfinite(args.alpha) and 0.0 < args.alpha < 1.0):
        raise CliError(f"--alpha must be in (0, 1), got {args.alpha!r}")
    # Said before either is opened: one FIFO given twice would be waited on forever.
    if _same_file(args.records, args.tuned_on):
        raise CliError(
            f"{args.records} is the file given as --tuned-on: a policy is checked on records it was not tuned on",
            EXIT_IN_SAMPLE,
        )
    records, src_sha = read_records_hashed(args.records)
    policies = load_policies(args.policy)
    trained = _trained(args, records)
    sel = select(records, allow_model_mismatch=True)
    groups = _selected(args, sel)
    chosen = [
        p
        for p in policies
        if not (args.question and p.question_id != args.question) and not (args.model and p.model_served != args.model)
    ]
    filters = [f"--{name} {value}" for name, value in (("question", args.question), ("model", args.model)) if value]
    where = f" matching {' '.join(filters)}" if filters else ""
    if not chosen:
        raise CliError(f"no policy{where} in {args.policy}")
    calibrated = [p for p in chosen if p.calibrated]
    if calibrated and not args.fit:
        first = calibrated[0]
        raise CliError(
            f"{args.policy}: the policy for {first.question_id} ({first.model_served}) was tuned on calibrated "
            "probabilities; pass --fit with the fits.json it was tuned through"
        )
    if args.fit and not calibrated:
        raise CliError(f"--fit calibrates the records of a policy tuned on calibrated probabilities, and none{where} in {args.policy} is")
    fits = load_fits(args.fit) if args.fit else []
    tuned, tuned_sha = read_tuned_on(args.tuned_on, chosen)
    keys = {(p.question_id, p.model_served, p.primitive) for p in chosen}
    # Only what is scored: a trained item in a group no selected policy covers is not counted.
    _refuse_trained(args, [grp for grp in groups if grp.key in keys], trained)
    kept = {grp.key for grp in groups}
    try:
        report = check_policies([r for r in records if r.key in kept], chosen, tuned, fits=fits, alpha=args.alpha)
    except FitApplyError as e:
        if e.kind != "in_sample":
            raise
        # `apply_fits` words it for `s1 apply`, naming an override this command does not have.
        where = f"line {e.line}" if e.path is None else f"{e.path}: line {e.line}"
        raise CliError(
            f"{where}: the fit given for this record's group was fitted on its item; "
            "a policy is checked on records its fit was not fitted on",
            EXIT_IN_SAMPLE,
        ) from None
    if not any(row["n"] for row in report["policies"]):
        skipped = f"skipped {sel.no_response} without a response, {sel.unlabeled} unlabeled"
        raise CliError(f"no labeled records in {args.records} for any policy{where} in {args.policy} ({skipped})")
    return {"schema": POLICY_CHECK_SCHEMA, "records_sha256": src_sha, "tuned_on_sha256": tuned_sha, **report}


def _write_new(files: list[tuple[str, str]]) -> None:
    """Write each `(path, text)` as a new file only its owner can read. When one cannot be written,
    the cleanup tries each path on its own, removing it where it is seen to name the file this call
    made there still; a path it cannot inspect or remove is left, and an interrupt ends it.

    Nothing that exists is replaced, whatever name it is reached by: an input, the other output under
    another name, or the key of a sheet that is still with a reviewer. Nor is it removed: a path that
    names another file by then (its folder was replaced, a link was put there) is left, and so is the
    file this call made under it, which no path it was given names any more."""
    made: list[tuple[str, os.stat_result]] = []
    try:
        for path, text in files:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # a symbolic link is refused too
            made.append((path, os.fstat(fd)))  # before anything else can fail, so the cleanup knows of it
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
    except BaseException as e:
        for done, mine in made:
            try:
                if os.path.samestat(os.lstat(done), mine):
                    os.unlink(done)
            except OSError:
                pass  # gone, or not to be inspected or removed: the error that ended the write is the one raised
        if isinstance(e, FileExistsError):
            raise _exists(path) from None
        raise


def _refuse_existing(*paths: str) -> None:
    """Refuse an output that exists before any input is read; `_write_new` is what enforces it."""
    for path in paths:
        if os.path.lexists(path):
            raise _exists(path)


def _exists(path: str) -> CliError:
    return CliError(f"{path} already exists or is the other output; the sheet and its key are written as two new files")


def _policy_sample(args: argparse.Namespace) -> dict[str, Any]:
    """What `s1 policy sample` prints, after writing the sheet and its key: how many live decisions
    the policy accepted, and what a review of the drawn ones can show."""
    if not MIN_ALPHA <= args.alpha < 1.0:
        raise CliError(f"--alpha must be at least {MIN_ALPHA} and under 1, got {args.alpha!r}")
    if not 1 <= args.size <= MAX_REVIEWED:
        raise CliError(f"--size must be from 1 to {MAX_REVIEWED}, got {args.size}")
    _refuse_existing(args.output, args.key)
    records, src_sha = read_records_hashed(args.records)
    chosen = [
        p
        for p in load_policies(args.policy)
        if not (args.question and p.question_id != args.question) and not (args.model and p.model_served != args.model)
    ]
    if not chosen:
        raise CliError(f"no policy in {args.policy} matches --question / --model")
    if len(chosen) > 1:
        shown = ", ".join(f"{p.question_id} ({p.model_served})" for p in chosen[:5]) + (", ..." if len(chosen) > 5 else "")
        raise CliError(f"{args.policy} holds {len(chosen)} policies ({shown}); a sample is of one: pass --question and --model")
    policy = chosen[0]
    key = (policy.question_id, policy.model_served, policy.primitive)
    if policy.calibrated and not args.fit:
        raise CliError(
            f"{args.policy}: the policy for {policy.question_id} ({policy.model_served}) was tuned on calibrated "
            "probabilities; pass --fit with the fits.json it was tuned through"
        )
    if args.fit and not policy.calibrated:
        raise CliError(f"--fit is for a policy tuned on calibrated probabilities, and the one in {args.policy} is not")
    fit = next((x for x in load_fits(args.fit) if x.key == key), None) if args.fit else None
    if args.fit and fit is None:
        raise CliError(f"{args.fit}: no fit for {key}")
    states = _load_jsonl_dicts(Path(args.states), reject_duplicate_keys=True)
    try:
        check_states(states)
    except ValueError as e:
        raise CliError(f"{args.states}: {e}") from None
    question = _question_from_file(args.questions, policy.question_id) if args.questions else None
    try:
        sample = sample_accepted(
            records,
            policy,
            # Keyed as `s1 probe` keys the records it writes from these rows: no `dataset` is "default".
            {(row.get("dataset", "default"), str(row["item_id"])): row["state"] for row in states},
            args.size,
            fit=fit,
            question=question,
            alpha=args.alpha,
            seed=args.seed,
        )
    except SheetInputError as e:
        if os.environ.get("S1_DEBUG"):
            raise
        raise CliError(f"{ {'question': args.questions, 'states': args.states}.get(e.source, args.records)}: {e}") from None
    except FitApplyError as e:
        if e.kind != "in_sample":
            raise
        # `apply_fits` words it for `s1 apply`, naming an override this command does not have.
        raise CliError(f"{args.records}: line {e.line}: the fit given was fitted on this record's item", EXIT_IN_SAMPLE) from None
    sheet_key = {**sample.key, "records_sha256": src_sha}
    shown_plan = plan(sheet_key)
    same_question = [r for r in records if r.question_id == policy.question_id and r.primitive == policy.primitive]
    others = Counter(r.model_served for r in same_question if r.model_served not in (None, policy.model_served))
    _write_new([(args.key, json.dumps(sheet_key, indent=2) + "\n"), (args.output, sample.form)])
    return {
        "sheet": str(args.output),
        "key": str(args.key),
        "question_id": policy.question_id,
        "model_served": policy.model_served,
        "answered": sheet_key["answered"],
        "accepted": sheet_key["accepted"],
        "size": args.size,
        "seed": sheet_key["seed"],
        "alpha": args.alpha,
        "error_budget": policy.error_budget,
        **shown_plan,
        "question_shown": question is not None,
        # Decisions of the same question that this policy does not decide, so the sample says nothing about them.
        "not_covered": {
            "no_response": sum(r.model_served is None for r in same_question),
            "other_models": dict(sorted(others.items())),
        },
    }


def _policy_estimate(args: argparse.Namespace) -> dict[str, Any]:
    form = _read_text(Path(args.sample_sheet))
    key = _read_json(Path(args.key))
    try:
        return estimate_accepted(form, key, allow_unverified=args.allow_unverified_sheet)
    except SampleKeyError as e:
        raise CliError(f"{args.key}: {e}") from None
    except UnverifiedSheetError as e:
        if os.environ.get("S1_DEBUG"):
            raise
        raise _unverified(args.sample_sheet, e) from None
    except ValueError as e:
        if os.environ.get("S1_DEBUG"):
            raise
        raise CliError(f"{args.sample_sheet}: {e}") from None


def _cmd_slice(args: argparse.Namespace) -> int:
    records = read_records(args.records, use_calib=True)
    features_by_item: dict[FeatureKey, dict] = {}
    slice_by_item: dict[FeatureKey, str] = {}
    if getattr(args, "features", None):
        try:
            features_by_item, slice_by_item = parse_feature_rows(_load_jsonl_dicts(Path(args.features)))
        except ValueError as e:
            raise CliError(f"{args.features}: {e}") from None

    # Refuses a repeated item or differing classes in any group, before the filters, as `s1 audit`.
    sel = select(records, allow_model_mismatch=True)
    groups = slice_inputs_by_group(
        records,
        features_by_item,
        slice_by_item,
        question_id=args.question,
        model_served=args.model,
        raw=not args.use_calib,
    )
    if not groups:
        raise _no_groups(args, sel, args.records)
    if args.use_calib:
        # What `s1 policy tune --use-calib` refuses, in the groups reported: a record that would be
        # sliced on its raw distribution, or a group calibrated through more than one fit.
        by_key = {g.key: g for g in sel.groups}
        tuned = tuned_rows(records)
        for g in groups:
            _tuned_fit_sha256(args.records, by_key[g.key], tuned[g.key])

    if args.slice_cmd == "answerable":
        out = [{**g.header(), "slices": [s.as_dict() for s in slice_report(g.items, min_n=args.min_n)]} for g in groups]
    else:
        out = [
            {
                **g.header(),
                "error_slices": [
                    e.as_dict() for e in mine_error_slices(g.rows, min_support=args.min_support, fdr_q=args.fdr_q)
                ],
            }
            for g in groups
        ]
    distribution = "calibrated" if args.use_calib else "raw"
    print(json.dumps({"distribution": distribution, "groups": out}, indent=2, sort_keys=True))
    return 0


def _filtered_records(args: argparse.Namespace) -> list:
    """`args.records` narrowed by `--question` / `--model`. A filter that keeps nothing, or keeps
    only records that cannot be ranked, is an error naming what the file holds."""
    records = read_records(args.records)
    for value, attr, name in ((args.question, "question_id", "question_id"), (args.model, "model_served", "model_served")):
        if value is None:
            continue
        present = sorted({str(getattr(r, attr)) for r in records})
        records = [r for r in records if getattr(r, attr) == value]
        if not records:
            shown = ", ".join(present[:5]) + (", ..." if len(present) > 5 else "")
            raise CliError(f"{args.records}: no record has {name} {value!r}; the records hold {shown or 'none'}")
    if args.question is not None or args.model is not None:
        if not any(r.model_served is not None and r.label is not None for r in records):
            unanswered = sum(r.model_served is None for r in records)
            raise CliError(
                f"{args.records}: nothing to rank for the selection: {unanswered} unanswered and "
                f"{len(records) - unanswered} unlabeled record(s)"
            )
    return records


def _question_entries(path: str) -> dict[str, Any]:
    """A questions file's raw entries, as `s1 lint check` reads them. A read failure is `main()`'s to report."""
    entries, errors = read_question_entries(path, Path(path).read_bytes())
    if errors:
        raise CliError(f"{path}: {'; '.join(errors)}")
    return entries


def _question_from_file(path: str, question_id: str):
    """The question with `question_id` in a questions file."""
    found = None
    for name, raw in _question_entries(path).items():  # every entry is checked, wherever the match is
        spec = parse_question(name, raw, KNOWN_RULES)
        if spec.errors:
            raise CliError(f"{path}: question {name!r}: {'; '.join(spec.errors)}")
        if found is None and spec.qid == question_id:
            found = spec.question
    if found is None:
        raise CliError(f"{path}: no question has question_id {question_id}")
    return found


def _fit_refused(args: argparse.Namespace, error: LabelAuditInputError) -> CliError:
    """A records file and a `--fit` file that do not go together: the error is about the pair."""
    return CliError(f"{args.records} with --fit {args.fit}: {error}")


def _unverified(sheet: str, error: UnverifiedSheetError) -> CliError:
    return CliError(f"{sheet}: {error}; if you know that it was, pass --allow-unverified-sheet")


def _cmd_labelaudit(args: argparse.Namespace) -> int:
    if args.la_cmd == "estimate":
        form_text = _read_text(Path(args.sheet))
        key_doc = _read_json(Path(args.key))
        try:
            check_key(key_doc)
        except ValueError as e:
            raise CliError(f"{args.key}: {e}") from None
        try:
            scored = score_sheet(form_text, key_doc, allow_unverified=args.allow_unverified_sheet)
        except UnverifiedSheetError as e:
            if os.environ.get("S1_DEBUG"):
                raise
            raise _unverified(args.sheet, e) from None
        except ValueError as e:
            if os.environ.get("S1_DEBUG"):
                raise
            raise CliError(f"{args.sheet}: {e}") from None
        est = estimate(
            scored["flag"]["reviewer_disagrees_with_label"],
            scored["flag"]["n"],
            scored["control"]["reviewer_disagrees_with_label"],
            scored["control"]["n"],
        )
        print(
            json.dumps(
                {"scored": scored, "estimate": est.as_dict()},
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.la_cmd == "patch":
        return _labelaudit_patch(args)
    if args.la_cmd == "pull":
        return _labelaudit_pull(args)

    if args.la_cmd == "sheet":
        _refuse_existing(args.output, args.key)
    records = _filtered_records(args)
    # `--fit` given means calibrate, even when the file holds no fits: every record is then refused.
    fits = load_fits(args.fit) if getattr(args, "fit", None) else None
    if args.la_cmd == "rank":
        balance = default_balance(records) if args.balance is None else args.balance
        try:
            flags, skipped = rank_with_skips([r.raw for r in records], temperature=fits, balance=balance)
        except LabelAuditInputError as e:
            if os.environ.get("S1_DEBUG"):
                raise
            raise _fit_refused(args, e) from None
        payload = {
            "n_candidates": len(flags),
            "balance": balance,
            "skipped": {"no_response": skipped.no_response, "unlabeled": skipped.unlabeled},
            "top": [
                {
                    "rank": i + 1,
                    **f.as_dict(),
                }
                for i, f in enumerate(flags[: args.top])
            ],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    states_rows = _load_jsonl_dicts(Path(args.states), reject_duplicate_keys=True)
    try:
        check_states(states_rows)
    except ValueError as e:
        raise CliError(f"{args.states}: {e}") from None
    # Keyed as `s1 probe` keys the records it writes from these rows: no `dataset` is "default".
    states_map = {(row.get("dataset", "default"), str(row["item_id"])): row["state"] for row in states_rows}

    # The questions file is read only to find the records' one question; build_sheet checks the
    # rest (one question, options, the question's primitive and classes).
    question_ids = {r.question_id for r in records if r.model_served is not None and r.label is not None}
    question = _question_from_file(args.questions, next(iter(question_ids))) if args.questions and len(question_ids) == 1 else None
    try:
        sheet = build_sheet(
            records,
            states_map,
            args.top,
            args.controls,
            options=args.options.split(",") if args.options is not None else None,
            question=question,
            fit=fits,
            seed=args.seed,
            balance=args.balance,
        )
    except LabelAuditInputError as e:
        if os.environ.get("S1_DEBUG"):
            raise
        raise _fit_refused(args, e) from None
    except SheetInputError as e:
        if os.environ.get("S1_DEBUG"):
            raise
        where = {"question": args.questions, "states": args.states}.get(e.source, args.records)
        raise CliError(f"{where}: {e}" + (": pass --question" if e.many_questions else "")) from None
    question_id, options = sheet.key["question_id"], sheet.key["options"]
    _write_new([(args.key, json.dumps(sheet.key, indent=2) + "\n"), (args.output, sheet.form)])
    print(
        json.dumps(
            {
                "sheet": str(args.output),
                "key": str(args.key),
                "n_items": len(sheet.key["items"]),
                "question_id": question_id,
                "options": options,
                # The wording is shown only from a questions file; say so rather than print a note
                # on stderr, which carries error lines.
                "question_shown": question is not None,
            },
            indent=2,
        )
    )
    return 0


def _labelaudit_patch(args: argparse.Namespace) -> int:
    output = Path(args.output)
    form_text = _read_text(Path(args.sheet))
    key_doc = _read_json(Path(args.key))
    records = read_records(args.records)
    try:
        patch = patch_labels(records, form_text, key_doc, allow_unverified=args.allow_unverified_sheet)
    except UnverifiedSheetError as e:
        if os.environ.get("S1_DEBUG"):
            raise
        raise _unverified(args.sheet, e) from None
    except LabelPatchError as e:
        if os.environ.get("S1_DEBUG"):
            raise
        where = {"key": args.key, "sheet": args.sheet}.get(e.source, args.records)
        raise CliError(f"{where}: {e}") from None
    # Encoded before the file is opened, so a refusal leaves the old file in place. Rows as `s1 apply` writes them.
    data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in patch.rows).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    summary: dict[str, Any] = {
        "output": str(output),
        "question_id": key_doc["question_id"],
        "reviewed": patch.reviewed,
        "corrected": len(patch.corrections),
        "records_patched": patch.records_patched,
        "records_already": patch.records_already,
        "corrections": [c.as_dict() for c in patch.corrections],
    }
    state_dropped = sum(1 for r in records if "state" in r.raw)
    if state_dropped:
        summary["state_dropped"] = state_dropped
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _labelaudit_pull(args: argparse.Namespace) -> int:
    output = Path(args.output)
    export_doc = _read_json(Path(args.export))
    scores_doc = _read_json(Path(args.scores))
    records = read_records(args.records)
    try:
        pull = pull_labels(records, export_doc, scores_doc)
    except LabelPatchError as e:
        if os.environ.get("S1_DEBUG"):
            raise
        where = {"export": args.export, "scores": args.scores}.get(e.source, args.records)
        raise CliError(f"{where}: {e}") from None
    # Encoded before the file is opened, so a refusal leaves the old file in place. Rows as `s1 apply` writes them.
    data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in pull.rows).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    summary: dict[str, Any] = {
        "output": str(output),
        "scores": pull.scores,
        "scores_elsewhere": pull.scores_elsewhere,
        "reviewed": pull.reviewed,
        "corrected": len(pull.corrections),
        "records_patched": pull.records_patched,
        "records_already": pull.records_already,
        "corrections": [c.as_dict() for c in pull.corrections],
    }
    state_dropped = sum(1 for r in records if "state" in r.raw)
    if state_dropped:
        summary["state_dropped"] = state_dropped
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    print(json.dumps(_compare(args), indent=2, sort_keys=True))
    return 0


def _compare(args: argparse.Namespace) -> dict[str, Any]:
    return compare_records(
        args.primary,
        args.shadow,
        training_manifests=args.training_manifest or (),
        training_runs=args.training_run or (),
    )


_PROMOTE_FILES = {
    "fits": "fits.json",
    "calibrated": "candidate_eval_calibrated.jsonl",
    "policy": "policy.json",
    "report": "promotion.json",
}


def _promote_step(name: str, run, skeleton: list[str], **values: Any) -> dict[str, Any]:
    """Run one command of the sequence as its own parser would have it: `skeleton` gives the
    subcommand its defaults, `values` are set over them. A refusal keeps its exit code and says
    which step it came from."""
    step = build_parser().parse_args(skeleton)
    for dest, value in values.items():
        setattr(step, dest, value)
    try:
        return run(step)
    except Exception as e:
        failure = _failure(e, _PROMOTE_ADVICE)
        if failure is None or (os.environ.get("S1_DEBUG") and not isinstance(e, CliError)):
            raise
        message, code = failure
        # `s1 apply` names an override that `promote` does not have.
        if isinstance(e, FitApplyError) and e.kind == "in_sample":
            message = f"{e.path}: line {e.line}: {e.item} was used to fit this question's calibration; evaluate on items that --cal does not hold for it"
        raise CliError(f"promote: {name}: {message}", code) from None


def _refuse_promoted(out_dir: Path) -> None:
    """A promotion is written as new files, so no run replaces an earlier one, an input or a policy in
    use, and none is refused half-way with its files beside another run's."""
    for name in _PROMOTE_FILES.values():
        if os.path.lexists(out_dir / name):
            raise CliError(f"--output {out_dir} already holds {name}; a promotion is written as new files, so give it a new directory")


def _items_by_question(rows: Sequence[Record]) -> tuple[dict[str, set], dict[str, set]]:
    """The items asked and the items answered, per question. A failed call leaves a row without an
    answer, so an item that was asked and one that never was are told apart."""
    asked: dict[str, set] = defaultdict(set)
    answered: dict[str, set] = defaultdict(set)
    for r in rows:
        asked[r.question_id].add(r.item)
        if r.model_served is not None:
            answered[r.question_id].add(r.item)
    return asked, answered


def _cmd_promote(args: argparse.Namespace) -> int:
    """README's promotion check for one fine-tuned candidate, with its manifest on every step that takes one."""
    inputs = [args.current, args.cal, args.eval, *args.training_manifest, *(args.training_run or [])]
    for path in inputs:
        if not stat.S_ISREG(_stat_path(path).st_mode):
            raise CliError(f"{path}: more than one step reads each input, so it must be a regular file")
    out_dir = Path(args.output)
    if out_dir.exists() and not out_dir.is_dir():
        raise CliError(f"--output {out_dir} is not a directory; the promotion's files are written into it")
    out = {key: out_dir / name for key, name in _PROMOTE_FILES.items()}
    _refuse_promoted(out_dir)

    records = {path: read_records(path) for path in (args.current, args.cal, args.eval)}
    answered = {path: [r for r in rows if r.model_served is not None] for path, rows in records.items()}
    served = {path: {r.model_served for r in answered[path]} for path in (args.cal, args.eval)}
    for path, names in served.items():
        if not names:
            raise CliError(f"{path}: no record holds an answer of the candidate")
        if len(names) != 1:
            raise CliError(f"{path}: a candidate's records are answered by one model, and these name {sorted(names)}")
    (candidate,) = served[args.cal]
    if served[args.eval] != {candidate}:
        raise CliError(f"{args.eval}: answered by {sorted(served[args.eval])}, and {args.cal} by {candidate!r}; both are the candidate's")
    current_models = {r.model_served for r in answered[args.current]}
    if candidate in current_models:
        raise CliError(f"{args.current}: holds answers of the candidate {candidate!r}; it is the model in place that is compared with it")
    # Each step refuses a manifest or record whose checkpoint answered nothing in its input, so the
    # candidate-only steps get the candidate's and `compare`, which reads both models, gets them all.
    manifests = {path: load_manifest(path).checkpoint for path in args.training_manifest}
    mine = [path for path, checkpoint in manifests.items() if checkpoint == candidate]
    if not mine:
        raise CliError(
            f"no --training-manifest is for {candidate!r}, the model of {args.cal} and {args.eval} "
            f"(given: {sorted(set(manifests.values()))}); without it no step knows what the candidate trained on"
        )
    runs = {path: load_trainrun(path) for path in args.training_run or []}
    my_runs = [path for path, run in runs.items() if run.checkpoint == candidate]

    compared = _promote_step(
        "compare", _compare, ["compare", "-", "-"],
        primary=args.current, shadow=args.eval, training_manifest=list(manifests), training_run=list(runs) or None,
    )  # fmt: skip
    if not compared["shared_pairs"]:
        raise CliError(f"promote: compare: no item was answered for the same question in both {args.current} and {args.eval}; nothing would be compared")
    # `compare` reports the questions both files answered and names none of the rest, and `policy tune`
    # skips a question without labels: `replaceable` would speak for a question it says nothing of.
    compared_ids = {q["question_id"] for q in compared["questions"]}
    uncompared = sorted({r.question_id for path in (args.current, args.eval) for r in records[path]} - compared_ids)
    if uncompared:
        first = uncompared[0]
        unanswered = [path for path in (args.current, args.eval) if all(r.question_id != first for r in answered[path])]
        why = f"{' and '.join(unanswered)}: no answer to it" if unanswered else f"no item of it is answered in both {args.current} and {args.eval}"
        raise CliError(f"promote: compare: {len(uncompared)} question(s) were not compared, first {first} ({why}); a promotion covers every question of both files")
    # Another sample is not the model in place on these items: one shared item would speak for all of
    # them. Calls that failed are no reason to refuse; the report says how many there were.
    in_place, by_current = _items_by_question(records[args.current])
    asked, by_candidate = _items_by_question(records[args.eval])
    coverage = []
    for qid in sorted(compared_ids):
        if missing := len(asked[qid] - in_place[qid]):
            raise CliError(
                f"promote: compare: {missing} of the {len(asked[qid])} items of {args.eval} for question {qid} are not in {args.current}; "
                "the model in place must be asked every evaluation item (a call that failed counts as asked)"
            )
        coverage.append(
            {
                "question_id": qid,
                "items": len(asked[qid]),
                "compared": len(by_candidate[qid] & by_current[qid]),
                "candidate_unanswered": len(asked[qid] - by_candidate[qid]),
                "current_unanswered": len(asked[qid] - by_current[qid]),
            }
        )
    unlabeled = sorted(compared_ids - {r.question_id for r in answered[args.eval] if r.label is not None})
    if unlabeled:
        raise CliError(f"promote: policy tune: {len(unlabeled)} question(s) of {args.eval} have no labeled answer, first {unlabeled[0]}; no policy can be tuned for it")
    drift = _promote_step("drift", _drift, ["drift", "-", "-"], reference=args.current, current=args.eval)
    # Nothing is written before this line; a step that fails after it leaves the files of the steps before it.
    out_dir.mkdir(parents=True, exist_ok=True)
    _refuse_promoted(out_dir)  # again: a path through a folder that did not exist can name another one now
    fitted = _promote_step(
        "fit", _fit, ["fit", "-", "-o", "-"],
        records=args.cal, output=str(out["fits"]), training_manifest=mine, method=args.method, min_n=args.min_n,
    )  # fmt: skip
    applied = _promote_step("apply", _apply, ["apply", "-", "--fit", "-", "-o", "-"], records=args.eval, fit=str(out["fits"]), output=str(out["calibrated"]))
    tuned = _promote_step(
        "policy tune", _policy, ["policy", "tune", "-", "-o", "-", "--use-calib"],
        records=str(out["calibrated"]), output=str(out["policy"]), training_manifest=mine, training_run=my_runs or None,
        **{dest: getattr(args, dest) for dest in _TUNE_OPTIONS},
    )  # fmt: skip

    report: dict[str, Any] = {
        "schema": PROMOTION_SCHEMA,
        "checkpoint": candidate,
        "current_models": sorted(current_models),
        "replaceable": all(q["replaceable"] for q in compared["questions"]),
        "output": {key: str(path) for key, path in out.items()},
        "coverage": coverage,
        "compare": compared,
        "drift": drift,
        "fit": fitted,
        "apply": applied,
        "policy": tuned,
    }
    if my_runs:
        report["trainrun_id"] = runs[my_runs[0]].trainrun_id
    text = json.dumps(report, indent=2, sort_keys=True)
    out["report"].write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def _cmd_trainset(args: argparse.Namespace) -> int:
    records, src_sha = read_records_hashed(args.records)
    parent = load_manifest(args.parent) if args.parent else None
    built = build_manifest(records, split=args.split, checkpoint=args.checkpoint, source_sha256=src_sha, parent=parent, source=args.records)
    output = Path(args.output)
    save_manifest(built.manifest, output)
    summary: dict[str, Any] = {
        "output": str(output),
        "checkpoint": built.manifest.checkpoint,
        "split": built.manifest.split,
        "source_sha256": built.manifest.source_sha256,
        "items": len(built.manifest.items),
        "questions": len({i.question_id for i in built.manifest.items}),
        "inherited_items": len(built.manifest.inherited_items),
        "skipped": {"no_response": built.no_response, "unlabeled": built.unlabeled, "other_split": built.other_split},
    }
    if built.also_in_other_splits:
        summary["also_in_other_splits"] = {"n": len(built.also_in_other_splits), "first": list(built.also_in_other_splits[0])}
    if built.answered_as_checkpoint:
        summary["answered_as_checkpoint"] = built.answered_as_checkpoint
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_trainset_record(args: argparse.Namespace) -> int:
    output = Path(args.output)
    manifest, manifest_sha = load_manifest_hashed(args.manifest)
    run = build_trainrun(
        manifest,
        manifest_sha256=manifest_sha,
        data=args.data,
        weights=args.weights,
        trainer=read_scalars(args.trainer, "trainer setting") if args.trainer else None,
        summary=read_scalars(args.summary, "summary metric") if args.summary else None,
        steps=read_steps(args.steps) if args.steps else (),
        parent=load_trainrun(args.parent_run) if args.parent_run else None,
    )
    save_trainrun(run, output)
    doc = run.doc
    summary: dict[str, Any] = {
        "output": str(output),
        "trainrun_id": run.trainrun_id,
        "checkpoint": run.checkpoint,
        "data": doc["data"],
        "manifest_items": len(manifest.items),
        "weights": sorted(doc["weights_sha256"]),  # type: ignore[call-overload]
        "steps": len(doc["steps"]),  # type: ignore[arg-type]
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    outputs = {"--output": args.output, "--policy-output": args.policy_output, "--manifest-output": args.manifest_output, "--records-output": args.records_output}
    given = {flag: path for flag, path in outputs.items() if path is not None}
    for option in ("error_budget", "certify", "certify_share", "refuse_share", "seed"):
        if option == "seed" and args.seed is None:
            continue
        try:
            check_option(option, getattr(args, option))
        except CompileError as e:
            raise CliError(f"--{option.replace('_', '-')}{str(e)[len(option):]}") from None
    inputs = [args.questions, args.states, *(p for p in (args.certify_states, args.unlabeled, args.teacher) if p)]
    for flag, path in given.items():
        _check_output(flag, path)
        _refuse_regular_fd_output(flag, path, path)
    require_posix("s1 compile")
    _refuse_shared_outputs(given, inputs)
    input_inodes = _kept_input_inodes(inputs)
    try:
        tasks = probe_tasks(_question_entries(args.questions), probe_mode=False)
    except ValueError as e:
        raise CliError(f"{args.questions}: {e}") from None
    named = {t.name: t.question for t in tasks}
    chosen = [name for name, q in named.items() if args.question in (None, name, question_id(q))]
    if not chosen:
        raise CliError(f"{args.questions}: no question has the name or question_id {args.question!r}")
    if len(chosen) > 1:
        raise CliError(f"{args.questions} holds {len(named)} questions, and a model answers one: pass --question with one of {', '.join(chosen[:5])}{', ...' if len(chosen) > 5 else ''}")
    name = chosen[0]
    states, source_sha = _load_jsonl_dicts_hashed(Path(args.states), reject_duplicate_keys=True)
    unlabeled = _load_jsonl_dicts(Path(args.unlabeled), reject_duplicate_keys=True) if args.unlabeled else []
    taught = [r for r in read_records(args.teacher) if r.question_id == question_id(named[name])] if args.teacher else []
    if args.teacher and not taught:
        raise CliError(f"{args.teacher}: no record is of the question {name!r}")
    live = _load_jsonl_dicts(Path(args.certify_states), reject_duplicate_keys=True) if args.certify_states else []
    if args.certify_states and not live:
        raise CliError(f"{args.certify_states}: holds no state rows to certify on")
    for path, rows, labeled in ((args.states, states, True), (args.certify_states, live, True), (args.unlabeled, unlabeled, False)):
        try:
            check_states(rows)
            if labeled:
                check_labels(rows, tasks)
        except ValueError as e:
            raise CliError(f"{path}: {e}") from None
    rows = [r for r in states if args.split is None or r.get("split") == args.split]
    if args.split is not None and not rows:
        raise CliError(f"{args.states}: no row has split {args.split!r}")
    # A row that leaves this question out was not labeled for it, and one of --unlabeled is not read for a label.
    def asked(r: dict[str, Any]) -> bool:
        return r.get("questions") is None or name in r["questions"]

    numbers = [i for i, r in enumerate(live, start=1) if asked(r)]
    rows, live = [r for r in rows if asked(r)], [r for r in live if asked(r)]
    if args.certify_states and not live:  # else the certificate would quietly come from --states
        raise CliError(f"{args.certify_states}: no row asks the question {name!r}")
    try:
        made = compile_question(
            named[name],
            [_compile_row(r, name) for r in rows],
            unlabeled=[{k: r[k] for k in ("dataset", "item_id", "state") if k in r} for r in unlabeled],
            teacher=taught,
            certify_rows=[_compile_row(r, name) for r in live] if args.certify_states else None,
            error_budget=args.error_budget,
            certify=args.certify,
            certify_share=args.certify_share,
            refuse_share=args.refuse_share,
            seed=args.seed,
            source_sha256=source_sha,
        )
    except ValueError as e:
        if os.environ.get("S1_DEBUG"):
            raise
        where = {"unlabeled": args.unlabeled, "certify_rows": args.certify_states, "teacher": args.teacher}
        source, _, rest = str(e).partition(": ")
        if source == "certify_rows":  # its number in the file, not among the rows of this question
            rest = re.sub(r"^row (\d+)", lambda m: f"row {numbers[int(m[1]) - 1]}", rest)
        raise CliError(f"{where[source]}: {rest}" if where.get(source) else f"{args.states}: {e}") from None
    to_write: list[tuple[str, str, bytes]] = []
    if args.policy_output:
        to_write.append(("--policy-output", args.policy_output, policies_text([made.policy]).encode("utf-8")))
    if args.manifest_output:
        to_write.append(("--manifest-output", args.manifest_output, manifest_bytes(made.manifest)))
    if args.records_output:
        to_write.append(("--records-output", args.records_output, made.records_jsonl.encode("utf-8")))  # the bytes the policy's hash is of
    to_write.append(("--output", args.output, made.data))
    _write_outputs(to_write, inputs=inputs, input_inodes=input_inodes)
    print(json.dumps({"written": {flag[2:]: path for flag, path in given.items()}, "question": name, **made.summary}, indent=2, sort_keys=True))
    return 0


def _compile_row(row: dict[str, Any], name: str) -> dict[str, Any]:
    """A states row with the one label of the question `name`, by the rule `s1 probe` labels records with."""
    out = {k: row[k] for k in ("dataset", "item_id", "state") if k in row}
    out["label"] = row["label"] if "label" in row else (row.get("labels") or {}).get(name)
    return out


def _cmd_combine(args: argparse.Namespace) -> int:
    report = {"fit": _combine_fit, "apply": _combine_apply}[args.combine_cmd](args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _combine_fit(args: argparse.Namespace) -> dict[str, Any]:
    """What `s1 combine fit` prints, after writing the merged model, its policy and the records it was certified on."""
    for option in ("error_budget", "certify", "fit_share", "seed"):
        if option == "seed" and args.seed is None:
            continue
        try:
            check_combine_option(option, getattr(args, option))
        except CombineError as e:
            raise CliError(f"--{option.replace('_', '-')}{str(e)[len(option):]}") from None
    outputs = {"--output": args.output, "--policy-output": args.policy_output, "--records-output": args.records_output}
    given = {flag: path for flag, path in outputs.items() if path is not None}
    inputs = [*args.records, *(args.training_manifest or [])]
    for flag, path in given.items():
        _check_output(flag, path)
        _refuse_regular_fd_output(flag, path, path)
    require_posix("s1 combine fit")
    _refuse_shared_outputs(given, inputs)
    input_inodes = _kept_input_inodes(inputs)
    records = [r for path in args.records for r in read_records(path)]
    made = combine_records(
        records,
        error_budget=args.error_budget,
        certify=args.certify,
        certify_method=args.certify_method,
        fit_share=args.fit_share,
        seed=args.seed,
        question_id=args.question,
        training_manifests=(load_manifest(path) for path in args.training_manifest or []),
        source=" and ".join(args.records),
    )
    to_write: list[tuple[str, str, bytes]] = [("--policy-output", args.policy_output, policies_text([made.policy]).encode("utf-8"))]
    if args.records_output:
        to_write.append(("--records-output", args.records_output, made.records_jsonl.encode("utf-8")))  # the bytes the policy's hash is of
    to_write.append(("--output", args.output, combined_bytes(made.model)))
    _write_outputs(to_write, inputs=inputs, input_inodes=input_inodes)
    return {"written": {flag[2:]: path for flag, path in given.items()}, **made.summary}


def _combine_apply(args: argparse.Namespace) -> dict[str, Any]:
    """What `s1 combine apply` prints, after writing one merged record for each item."""
    _check_output("--output", args.output)
    model = load_combined(args.combined)
    done = apply_combined([r for path in args.records for r in read_records(path)], model)
    Path(args.output).write_bytes(jsonl(done.records).encode("utf-8"))
    report: dict[str, Any] = {
        "output": str(args.output),
        "model": model.name,
        "items": len(done.records),
        "merged": len(done.records) - sum(done.unanswered.values()),
        "unanswered": done.unanswered,
    }
    if done.other_questions:
        report["other_questions"] = done.other_questions
    return report


_FD_OUTPUT = re.compile(r"/(?:dev/(?:fd/[0-9]+|stdin|stdout|stderr)|proc/(?:self|[0-9]+)/fd/[0-9]+)")


def _is_fd_path(path: str) -> bool:
    return _FD_OUTPUT.fullmatch(os.path.normpath(os.path.abspath(path))) is not None


def _refuse_regular_fd_output(flag: str, shown: str, candidate: str) -> None:
    if not _is_fd_path(candidate):
        return
    try:
        st = _stat_path(candidate)
    except OSError:
        return
    if stat.S_ISREG(st.st_mode):
        raise CliError(f"{flag} {shown} names an open file descriptor to a regular file; pass the file's path instead")


def _check_output(flag: str, path: str) -> None:
    """Refuse the usual mistakes in an output path before the training: a folder, a folder that is not there, and
    standard output, where the summary goes. Anything else, a link that leads nowhere included, fails at the write."""
    if path in ("/dev/stdout", "/dev/fd/1"):
        raise CliError(f"{flag} {path} is the standard output, which the summary is printed to")
    if os.path.isdir(path):
        raise CliError(f"{flag} {path} is a directory")
    folder = os.path.dirname(path) or "."
    if not os.path.lexists(path) and not os.path.lexists(folder):
        raise CliError(f"{flag} {path}: the folder {folder} does not exist")


def _kept_input_inodes(inputs: Sequence[str]) -> dict[tuple[int, int], str]:
    """The `(st_dev, st_ino)` of every existing regular-file or FIFO input, mapped to its first argument."""
    out: dict[tuple[int, int], str] = {}
    for path in inputs:
        try:
            st = _stat_path(Path(path))
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) or stat.S_ISFIFO(st.st_mode):
            out.setdefault((st.st_dev, st.st_ino), path)
    return out


def _named_os_error(e: OSError, path: str) -> OSError:
    e.filename = path
    e.filename2 = None
    return e


def _direct_expected_stat(path: str, found: os.stat_result) -> os.stat_result:
    """The descriptor identity expected when `path` is opened: on macOS `/dev/fd/N`'s `stat` reports
    `fdesc`, while `os.open` yields the underlying pipe or device descriptor."""
    m = re.fullmatch(r"/dev/fd/([0-9]+)", path)
    if m is not None:
        with contextlib.suppress(OSError):
            st = os.fstat(int(m[1]))
            if not stat.S_ISREG(st.st_mode) and not stat.S_ISDIR(st.st_mode):
                return st
    return found


def _resolve_output(path: str, flag: str = "--output") -> tuple[str | None, os.stat_result | None]:
    """`(target, None)` for a regular-file entry (existing or to be created), or `(None, expected_stat)`
    when `path` positively names an existing non-regular destination (a pipe, `/dev/fd/N`, `/dev/null`)."""
    try:
        found = _stat_path(path)
    except FileNotFoundError:
        found = None
    except OSError as e:
        raise _named_os_error(e, path) from None
    else:
        if stat.S_ISDIR(found.st_mode):
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
        if not stat.S_ISREG(found.st_mode):
            return None, _direct_expected_stat(path, found)

    target = path
    for _ in range(40):
        if found is not None:
            _refuse_regular_fd_output(flag, path, target)
        if os.path.basename(target) in ("", ".", ".."):
            break
        try:
            st = os.lstat(target)
        except FileNotFoundError:
            if found is not None:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path) from None
            return target, None
        except OSError as e:
            raise _named_os_error(e, path) from None
        if not stat.S_ISLNK(st.st_mode):
            if stat.S_ISDIR(st.st_mode):
                raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
            if not stat.S_ISREG(st.st_mode) or (found is not None and not os.path.samestat(st, found)):
                raise OSError(errno.EAGAIN, "output target changed during resolution", path)
            return target, None
        try:
            target = os.path.join(os.path.dirname(target), os.readlink(target))
        except OSError as e:
            raise _named_os_error(e, path) from None
    try:
        _stat_path(path)
    except OSError as e:
        raise _named_os_error(e, path) from None
    raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)


@functools.lru_cache(maxsize=1)
def _darwin_acl():
    import ctypes

    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    libc.acl_init.argtypes = [ctypes.c_int]
    libc.acl_init.restype = ctypes.c_void_p
    libc.acl_get_link_np.argtypes = [ctypes.c_char_p, ctypes.c_int]
    libc.acl_get_link_np.restype = ctypes.c_void_p
    libc.acl_set_fd_np.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    libc.acl_set_fd_np.restype = ctypes.c_int
    libc.acl_to_text.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ssize_t)]
    libc.acl_to_text.restype = ctypes.c_void_p
    libc.acl_free.argtypes = [ctypes.c_void_p]
    libc.acl_free.restype = ctypes.c_int
    return ctypes, libc


@dataclass(frozen=True)
class _StageDir:
    key: tuple[int, int]
    dir_str: str
    real_dir: str
    rep_path: str
    parent_fd: int
    parent_st: os.stat_result
    stage_name: str
    stage_fd: int

    def active_dir(self) -> str:
        with contextlib.suppress(OSError):
            if os.path.samestat(os.stat(self.dir_str), self.parent_st):
                return self.dir_str
        return self.real_dir

    def shown_stage_entry(self, name: str) -> str:
        return os.path.join(self.active_dir(), self.stage_name, name)

    def shown_parent_entry(self, name: str) -> str:
        return os.path.join(self.active_dir(), name)


def _acquire_stage_dir(dir_str: str, path: str, stages_by_dir: dict[tuple[int, int], _StageDir]) -> _StageDir:
    """Pin `dir_str` with an open directory descriptor and create one private `0o700` staging folder in it."""
    try:
        parent_fd = os.open(dir_str, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError as e:
        raise _named_os_error(e, path) from None
    added = False
    stage_name: str | None = None
    stage_fd = -1
    try:
        parent_st = os.fstat(parent_fd)
        if not stat.S_ISDIR(parent_st.st_mode):
            raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), path)
        key = (parent_st.st_dev, parent_st.st_ino)
        existing = stages_by_dir.get(key)
        if existing is not None:
            return existing
        real_dir = os.path.realpath(dir_str)
        while True:
            candidate = f".s1-stage-{os.urandom(8).hex()}"
            try:
                os.mkdir(candidate, 0o700, dir_fd=parent_fd)
                stage_name = candidate
                break
            except FileExistsError:
                continue
        stage_fd = os.open(
            stage_name,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=parent_fd,
        )
        if not stat.S_ISDIR(os.fstat(stage_fd).st_mode):
            raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), path)
        inherited_setgid = os.stat(stage_name, dir_fd=parent_fd, follow_symlinks=False).st_mode & stat.S_ISGID
        os.chmod(stage_fd, 0o700 | inherited_setgid)
        stage = _StageDir(key, dir_str, real_dir, path, parent_fd, parent_st, stage_name, stage_fd)
        stages_by_dir[key] = stage
        added = True
        return stage
    except BaseException as e:
        if not added:
            if stage_fd >= 0:
                sfd, stage_fd = stage_fd, -1
                with contextlib.suppress(OSError):
                    os.close(sfd)
            if stage_name is not None and parent_fd >= 0:
                with contextlib.suppress(OSError):
                    os.rmdir(stage_name, dir_fd=parent_fd)
            if parent_fd >= 0:
                pfd, parent_fd = parent_fd, -1
                with contextlib.suppress(OSError):
                    os.close(pfd)
        if isinstance(e, OSError):
            raise _named_os_error(e, path) from None
        raise
    finally:
        if not added and parent_fd >= 0:
            pfd, parent_fd = parent_fd, -1
            with contextlib.suppress(OSError):
                os.close(pfd)


@contextlib.contextmanager
def _lock_stage_dirs(stages_by_dir: Mapping[tuple[int, int], _StageDir]):
    """Lock the pinned parent directory descriptors in `(st_dev, st_ino)` order."""
    import fcntl

    locked: list[int] = []
    try:
        for key in sorted(stages_by_dir):
            stage = stages_by_dir[key]
            try:
                fcntl.flock(stage.parent_fd, fcntl.LOCK_EX)
            except OSError as e:
                raise _named_os_error(e, stage.rep_path) from None
            locked.append(stage.parent_fd)
        yield
    finally:
        for fd in reversed(locked):
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)


def _open_temp(stage: _StageDir, mode: int, path: str, prefix: str = ".s1-tmp-") -> tuple[int, str]:
    while True:
        name = f"{prefix}{os.urandom(8).hex()}"
        try:
            fd = os.open(
                name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                mode,
                dir_fd=stage.stage_fd,
            )
            return fd, name
        except FileExistsError:
            continue
        except OSError as e:
            raise _named_os_error(e, path) from None


def _acl_snapshot(target: str, path: str) -> bytes | None:
    """A canonical snapshot of `target`'s access ACL, or `None` when none is present."""
    no_acl = {
        errno.ENOENT, errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOSYS,
        getattr(errno, "ENODATA", errno.ENOENT), getattr(errno, "ENOATTR", errno.ENOENT),
    }
    if hasattr(os, "getxattr") and hasattr(os, "setxattr"):
        parts: list[bytes] = []
        for attr in ("system.posix_acl_access", "system.nfs4_acl", "system.cifs_acl", "system.ntfs_acl"):
            try:
                raw = os.getxattr(target, attr, follow_symlinks=False)
            except OSError as e:
                if e.errno in no_acl:
                    continue
                raise _named_os_error(e, path) from None
            parts.append(attr.encode("utf-8") + b"\x00" + raw)
        return b"\x01".join(parts) if parts else None
    if sys.platform == "darwin":
        ctypes, libc = _darwin_acl()
        ctypes.set_errno(0)
        acl = libc.acl_get_link_np(os.fsencode(target), 0x100)
        if not acl:
            err = ctypes.get_errno()
            if err in no_acl or err == errno.EINVAL:
                return None
            raise OSError(err, os.strerror(err), path)
        try:
            length = ctypes.c_ssize_t()
            ctypes.set_errno(0)
            txt = libc.acl_to_text(acl, ctypes.byref(length))
            if not txt:
                err = ctypes.get_errno() or errno.ENOMEM
                raise OSError(err, os.strerror(err), path)
            try:
                return ctypes.string_at(txt, length.value)
            finally:
                libc.acl_free(txt)
        finally:
            libc.acl_free(acl)
    return None


def _sync_acl(target: str, fd: int, mode: int, path: str) -> bool:
    """Install `target`'s access ACL on `0o600` `fd` before widening mode bits (or clear any inherited
    directory ACL while `fd` is `0o600`), and return True when `target` had an ACL."""
    no_acl = {
        errno.ENOENT, errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOSYS,
        getattr(errno, "ENODATA", errno.ENOENT), getattr(errno, "ENOATTR", errno.ENOENT),
    }
    if hasattr(os, "getxattr") and hasattr(os, "setxattr"):
        found: dict[str, bytes] = {}
        for attr in ("system.posix_acl_access", "system.nfs4_acl", "system.cifs_acl", "system.ntfs_acl"):
            try:
                found[attr] = os.getxattr(target, attr, follow_symlinks=False)
            except OSError as e:
                if e.errno not in no_acl:
                    raise _named_os_error(e, path) from None
                if hasattr(os, "removexattr"):
                    try:
                        os.removexattr(fd, attr)
                    except OSError as rem_err:
                        if rem_err.errno not in no_acl:
                            raise _named_os_error(rem_err, path) from None
        for attr, raw in found.items():
            if attr != "system.posix_acl_access":
                try:
                    os.setxattr(fd, attr, raw)
                except OSError as e:
                    raise _named_os_error(e, path) from None
        if "system.posix_acl_access" in found:
            # Installing `system.posix_acl_access` atomically sets the mode/mask bits from the ACL
            # itself, so `fd` stays `0o600` until the restrictive ACL entries are in place.
            try:
                os.setxattr(fd, "system.posix_acl_access", found["system.posix_acl_access"])
            except OSError as e:
                raise _named_os_error(e, path) from None
        else:
            os.fchmod(fd, mode)
        return bool(found)
    if sys.platform == "darwin":
        ctypes, libc = _darwin_acl()
        acl_extended = 0x100  # ACL_TYPE_EXTENDED in <sys/acl.h>
        ctypes.set_errno(0)
        acl = libc.acl_get_link_np(os.fsencode(target), acl_extended)
        if not acl:
            err = ctypes.get_errno()
            if err not in no_acl and err != errno.EINVAL:
                raise OSError(err, os.strerror(err), path)
            ctypes.set_errno(0)
            empty = libc.acl_init(0)
            if not empty:
                err = ctypes.get_errno() or errno.ENOMEM
                raise OSError(err, os.strerror(err), path)
            try:
                ctypes.set_errno(0)
                if libc.acl_set_fd_np(fd, empty, acl_extended) != 0:
                    err = ctypes.get_errno()
                    if err not in no_acl and err != errno.EINVAL:
                        raise OSError(err or errno.EPERM, os.strerror(err or errno.EPERM), path)
            finally:
                libc.acl_free(empty)
            os.fchmod(fd, mode)
            return False
        try:
            ctypes.set_errno(0)
            if libc.acl_set_fd_np(fd, acl, acl_extended) != 0:
                err = ctypes.get_errno() or errno.EPERM
                raise OSError(err, os.strerror(err), path)
            os.fchmod(fd, mode)
            return True
        finally:
            libc.acl_free(acl)
    os.fchmod(fd, mode)
    return False


def _preserve_access(fd: int, target: str, st: os.stat_result, path: str) -> None:
    """Match an existing file's owner, group, permissions and access ACL on `fd`, or refuse before replacing it."""
    mode = st.st_mode & 0o777
    cur = os.fstat(fd)
    if (cur.st_uid, cur.st_gid) != (st.st_uid, st.st_gid) and hasattr(os, "fchown"):
        uid = -1 if cur.st_uid == st.st_uid else st.st_uid
        gid = -1 if cur.st_gid == st.st_gid else st.st_gid
        with contextlib.suppress(OSError):
            os.fchown(fd, uid, gid)
        cur = os.fstat(fd)
    if cur.st_uid != st.st_uid or (cur.st_gid != st.st_gid and ((mode >> 3) & 0o7) != (mode & 0o7)):
        raise PermissionError(errno.EPERM, "cannot preserve file ownership and permissions", path)
    if _sync_acl(target, fd, mode, path) and cur.st_gid != st.st_gid:
        raise PermissionError(errno.EPERM, "cannot preserve file group for access ACL", path)


def _pin_inode(entry_name: str, expected: os.stat_result, path: str, *, dir_fd: int, readable: bool = False) -> int:
    """Hold an open descriptor on `entry_name` in `dir_fd` so `expected`'s inode cannot be reused before
    cleanup; `readable=True` opens `O_RDONLY` while `0o600` so write-only outputs can still be verified on rollback."""
    base = os.O_RDONLY if readable else getattr(os, "O_PATH", getattr(os, "O_EVTONLY", os.O_RDONLY))
    flag = base | getattr(os, "O_NOFOLLOW", 0)
    try:
        pfd = os.open(entry_name, flag, dir_fd=dir_fd)
    except OSError as e:
        raise _named_os_error(e, path) from None
    ok = False
    try:
        if not os.path.samestat(os.fstat(pfd), expected):
            raise OSError(errno.EAGAIN, "staged file changed before commit", path)
        ok = True
        return pfd
    except OSError as e:
        raise _named_os_error(e, path) from None
    finally:
        if not ok:
            with contextlib.suppress(OSError):
                os.close(pfd)


def _backup_existing(
    target_name: str,
    target_for_acl: str,
    st: os.stat_result,
    stage: _StageDir,
    path: str,
    scratch: list[tuple[_StageDir, str]],
    pin_fds: list[int],
) -> tuple[str, os.stat_result]:
    """Keep a pinned backup of `target_name` inside `0o700` `stage`: a hard link when supported, else a streamed copy."""
    while True:
        bak_name = f".s1-bak-{os.urandom(8).hex()}"
        try:
            os.link(
                target_name,
                bak_name,
                src_dir_fd=stage.parent_fd,
                dst_dir_fd=stage.stage_fd,
                follow_symlinks=False,
            )
            scratch.append((stage, bak_name))
            pin_fds.append(_pin_inode(bak_name, st, path, dir_fd=stage.stage_fd))
            return bak_name, st
        except FileExistsError:
            continue
        except OSError:
            break
    fd, bak_name = _open_temp(stage, 0o600, path, prefix=".s1-bak-")
    scratch.append((stage, bak_name))
    src_fd = -1
    try:
        with os.fdopen(fd, "wb") as f:
            fd = -1
            src_fd = os.open(target_name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=stage.parent_fd)
            if not os.path.samestat(os.fstat(src_fd), st):
                raise OSError(errno.EAGAIN, "output target changed during backup", path)
            with os.fdopen(src_fd, "rb") as src:
                src_fd = -1
                shutil.copyfileobj(src, f, 65536)
            f.flush()
            _preserve_access(f.fileno(), target_for_acl, st, path)
            os.fsync(f.fileno())
            bak_st = os.fstat(f.fileno())
            pin_fds.append(_pin_inode(bak_name, bak_st, path, dir_fd=stage.stage_fd))
    except OSError as e:
        raise _named_os_error(e, path) from None
    finally:
        if src_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(src_fd)
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
    return bak_name, bak_st


def _default_file_mode(stage: _StageDir, path: str) -> int:
    """The mode the kernel gives a newly created `0o666` file in `stage`, without mutating `os.umask`."""
    fd, probe_name = _open_temp(stage, 0o666, path)
    try:
        return os.fstat(fd).st_mode & 0o777
    except OSError as e:
        raise _named_os_error(e, path) from None
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(probe_name, dir_fd=stage.stage_fd)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def _inspect_locked_target(
    path: str,
    target: str,
    flag: str = "--output",
    *,
    stage: _StageDir | None = None,
    target_name: str | None = None,
) -> os.stat_result | None:
    """Check `target` (and its pinned parent `stage` when given) and verify an existing destination is a writable regular file."""
    resolved, _ = _resolve_output(path, flag)
    if resolved != target:
        raise OSError(errno.EAGAIN, "output target changed during write", path)
    if stage is not None:
        assert target_name is not None
        try:
            live_parent = os.stat(os.path.dirname(resolved) or ".")
        except OSError as e:
            raise _named_os_error(e, path) from None
        if not os.path.samestat(live_parent, stage.parent_st):
            raise OSError(errno.EAGAIN, "output directory changed during write", path)
        try:
            st = os.stat(target_name, dir_fd=stage.parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            return None
        except OSError as e:
            raise _named_os_error(e, path) from None
        if stat.S_ISDIR(st.st_mode):
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EAGAIN, "output target changed during write", path)
        try:
            os.close(os.open(target_name, os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=stage.parent_fd))
        except OSError as e:
            raise _named_os_error(e, path) from None
        return st
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return None
    except OSError as e:
        raise _named_os_error(e, path) from None
    if stat.S_ISDIR(st.st_mode):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
    if not stat.S_ISREG(st.st_mode):
        raise OSError(errno.EAGAIN, "output target changed during write", path)
    try:
        os.close(os.open(target, os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)))
    except OSError as e:
        raise _named_os_error(e, path) from None
    return st


def _write_direct(path: str, expected: os.stat_result, data: bytes) -> None:
    """Write `data` to a non-regular destination without `O_CREAT` or `O_TRUNC`, refusing any change of target."""
    try:
        fd = os.open(path, os.O_WRONLY)
    except OSError as e:
        raise _named_os_error(e, path) from None
    ok = False
    try:
        live = os.fstat(fd)
        if stat.S_ISREG(live.st_mode) or stat.S_ISDIR(live.st_mode) or not os.path.samestat(live, expected):
            raise OSError(errno.EAGAIN, "output target changed during write", path)
        ok = True
    except OSError as e:
        raise _named_os_error(e, path) from None
    finally:
        if not ok:
            with contextlib.suppress(OSError):
                os.close(fd)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
    except OSError as e:
        raise _named_os_error(e, path) from None


# Kept in cli.py so the SDK-only PyPI wheel excludes it (pyproject.toml excludes /src/s1ops/cli.py).
@dataclass(frozen=True)
class _StagedOutput:
    flag: str
    path: str
    stage: _StageDir
    tmp_name: str
    target: str
    target_name: str
    size: int
    sha256: bytes
    read_fd: int
    orig_st: os.stat_result | None
    orig_acl: bytes | None
    mine: os.stat_result
    backup_name: str | None
    bak_st: os.stat_result | None


def _restore_verified_backup(done: _StagedOutput) -> str | None:
    """Restore `done.backup_name` onto `done.target_name` via pinned directory descriptors."""
    assert done.backup_name is not None and done.bak_st is not None
    shown = done.stage.shown_stage_entry(done.backup_name)
    try:
        now_bak = os.stat(done.backup_name, dir_fd=done.stage.stage_fd, follow_symlinks=False)
    except OSError:
        return f"original missing or unreadable at {shown}"
    if not os.path.samestat(now_bak, done.bak_st) or now_bak.st_size != done.bak_st.st_size:
        return f"backup changed; inspect {shown}"
    try:
        os.replace(
            done.backup_name,
            done.target_name,
            src_dir_fd=done.stage.stage_fd,
            dst_dir_fd=done.stage.parent_fd,
        )
    except OSError:
        return f"original kept at {shown}"
    return None


def _published_content_unchanged(entry: _StagedOutput, now: os.stat_result) -> bool:
    """Whether `entry.target_name` in `entry.stage.parent_fd` still holds `entry.mine` and `entry.sha256`."""
    if not stat.S_ISREG(now.st_mode) or now.st_size != entry.size:
        return False
    try:
        live = os.fstat(entry.read_fd)
        if not os.path.samestat(live, entry.mine) or live.st_size != entry.size:
            return False
        os.lseek(entry.read_fd, 0, os.SEEK_SET)
        digest = hashlib.sha256()
        total = 0
        while chunk := os.read(entry.read_fd, 65536):
            total += len(chunk)
            if total > entry.size:
                return False
            digest.update(chunk)
        return total == entry.size and digest.digest() == entry.sha256
    except OSError:
        return False


def _verify_target_unchanged(entry: _StagedOutput) -> None:
    """Re-resolve `entry.path` and confirm `entry.target`'s parent directory, writability, identity,
    mode, owners and ACL have not changed since backup preparation."""
    cur = _inspect_locked_target(entry.path, entry.target, entry.flag, stage=entry.stage, target_name=entry.target_name)
    if (cur is None) != (entry.orig_st is None):
        raise OSError(errno.EAGAIN, "output target changed before commit", entry.path)
    if cur is not None and entry.orig_st is not None:
        same_meta = (
            os.path.samestat(cur, entry.orig_st)
            and (cur.st_mode, cur.st_uid, cur.st_gid) == (entry.orig_st.st_mode, entry.orig_st.st_uid, entry.orig_st.st_gid)
            and _acl_snapshot(entry.target, entry.path) == entry.orig_acl
        )
        if not same_meta:
            raise OSError(errno.EAGAIN, "output target changed before commit", entry.path)


def _write_outputs(
    files: list[tuple[str, bytes]] | list[tuple[str, str, bytes]],
    *,
    inputs: Sequence[str] = (),
    input_inodes: Mapping[tuple[int, int], str] | None = None,
) -> None:
    """Stage every regular output inside a private `0o700` folder pinned by directory descriptors on
    its target filesystem, write non-regular streams outside directory locks, then lock the pinned
    parent directories in `(st_dev, st_ino)` order to revalidate inputs and outputs, back up, replace,
    and roll back unmodified replacements on any handled failure (reporting retained backups otherwise)."""
    require_posix("writing command outputs")
    forbidden = dict(input_inodes or {})
    for k, v in _kept_input_inodes(inputs).items():
        forbidden.setdefault(k, v)
    normalized: list[tuple[str, str, bytes]] = [
        (item[0], item[1], item[2]) if len(item) == 3 else ("--output", item[0], item[1])  # type: ignore[misc]
        for item in files
    ]
    resolved_regular: list[tuple[str, str, str, bytes]] = []
    direct: list[tuple[str, str, os.stat_result, bytes]] = []
    seen_fifos: dict[tuple[int, int], str] = {}
    for flag, path, data in normalized:
        target, direct_st = _resolve_output(path, flag)
        if target is None:
            assert direct_st is not None
            inode = (direct_st.st_dev, direct_st.st_ino)
            if inode in forbidden:
                raise CliError(f"{flag} {path} is the same file as {forbidden[inode]}")
            if stat.S_ISFIFO(direct_st.st_mode):
                if inode in seen_fifos:
                    raise CliError(f"{flag} {path} is the same file as {seen_fifos[inode]}")
                seen_fifos[inode] = flag
            direct.append((flag, path, direct_st, data))
        else:
            st_pre = _inspect_locked_target(path, target, flag)
            if st_pre is not None and (st_pre.st_dev, st_pre.st_ino) in forbidden:
                raise CliError(f"{flag} {path} is the same file as {forbidden[(st_pre.st_dev, st_pre.st_ino)]}")
            resolved_regular.append((flag, path, target, data))

    stages_by_dir: dict[tuple[int, int], _StageDir] = {}
    scratch: list[tuple[_StageDir, str]] = []
    kept_scratch: set[tuple[tuple[int, int], str]] = set()
    open_fds: dict[tuple[int, str], int] = {}
    pin_fds: list[int] = []
    try:
        written_regular: list[tuple[str, str, str, str, _StageDir, str, int, bytes]] = []
        for flag, path, target, data in resolved_regular:
            directory = os.path.dirname(target) or "."
            target_name = os.path.basename(target)
            stage = _acquire_stage_dir(directory, path, stages_by_dir)
            # Confirm `path` still lands in the pinned `stage` right after opening it.
            _inspect_locked_target(path, target, flag, stage=stage, target_name=target_name)
            fd, tmp_name = _open_temp(stage, 0o600, path)
            scratch.append((stage, tmp_name))
            open_fds[(stage.stage_fd, tmp_name)] = fd
            try:
                _write_all(fd, data)
                os.fsync(fd)
            except OSError as e:
                raise _named_os_error(e, path) from None
            written_regular.append(
                (flag, path, target, target_name, stage, tmp_name, len(data), hashlib.sha256(data).digest())
            )

        for flag, path, expected, data in direct:
            _write_direct(path, expected, data)

        with _lock_stage_dirs(stages_by_dir):
            for k, v in _kept_input_inodes(inputs).items():
                forbidden.setdefault(k, v)
            staged: list[_StagedOutput] = []
            seen_inodes: dict[tuple[int, int], str] = {}
            seen_new: dict[tuple[int, int, str], str] = {}
            for flag, path, target, target_name, stage, tmp_name, size, sha256 in written_regular:
                st = _inspect_locked_target(path, target, flag, stage=stage, target_name=target_name)
                if st is not None:
                    inode = (st.st_dev, st.st_ino)
                    if inode in forbidden:
                        raise CliError(f"{flag} {path} is the same file as {forbidden[inode]}")
                    if inode in seen_inodes:
                        raise CliError(f"{flag} {path} is the same file as {seen_inodes[inode]}")
                    seen_inodes[inode] = flag
                else:
                    folded = unicodedata.normalize("NFC", target_name).casefold()
                    new_key = (stage.key[0], stage.key[1], folded)
                    if new_key in seen_new:
                        raise CliError(f"{flag} {path} is the same file as {seen_new[new_key]}")
                    seen_new[new_key] = flag
                fd_key = (stage.stage_fd, tmp_name)
                fd = open_fds[fd_key]
                orig_acl = _acl_snapshot(target, path) if st is not None else None
                try:
                    read_fd = _pin_inode(tmp_name, os.fstat(fd), path, dir_fd=stage.stage_fd, readable=True)
                    pin_fds.append(read_fd)
                    if st is not None:
                        _preserve_access(fd, target, st, path)
                        if _acl_snapshot(stage.shown_stage_entry(tmp_name), path) != orig_acl:
                            raise OSError(errno.EAGAIN, "output target ACL changed during staging", path)
                    else:
                        os.fchmod(fd, _default_file_mode(stage, path))
                    os.fsync(fd)
                    mine = os.fstat(fd)
                    if not os.path.samestat(os.stat(tmp_name, dir_fd=stage.stage_fd, follow_symlinks=False), mine):
                        raise OSError(errno.EAGAIN, "staged file changed before commit", path)
                    open_fds.pop(fd_key)
                    os.close(fd)
                except OSError as e:
                    raise _named_os_error(e, path) from None
                if st is not None:
                    backup_name, bak_st = _backup_existing(target_name, target, st, stage, path, scratch, pin_fds)
                else:
                    backup_name, bak_st = None, None
                staged.append(
                    _StagedOutput(
                        flag, path, stage, tmp_name, target, target_name, size, sha256, read_fd, st, orig_acl, mine, backup_name, bak_st
                    )
                )

            attempted: list[_StagedOutput] = []
            try:
                for entry in staged:
                    try:
                        now_tmp = os.stat(entry.tmp_name, dir_fd=entry.stage.stage_fd, follow_symlinks=False)
                    except OSError as e:
                        raise _named_os_error(e, entry.path) from None
                    if not os.path.samestat(now_tmp, entry.mine):
                        raise OSError(errno.EAGAIN, "staged output changed before commit", entry.path)
                    _verify_target_unchanged(entry)
                    if entry.backup_name is not None:
                        kept_scratch.add((entry.stage.key, entry.backup_name))
                    attempted.append(entry)
                    try:
                        os.replace(
                            entry.tmp_name,
                            entry.target_name,
                            src_dir_fd=entry.stage.stage_fd,
                            dst_dir_fd=entry.stage.parent_fd,
                        )
                    except OSError as e:
                        raise _named_os_error(e, entry.path) from None
                kept_scratch.clear()
            except BaseException as err:
                unrestored: list[str] = []
                rollback_interrupt: BaseException | None = None
                for done in reversed(attempted):
                    bak_entry = (done.stage.key, done.backup_name) if done.backup_name is not None else None
                    try:
                        try:
                            now = os.stat(done.target_name, dir_fd=done.stage.parent_fd, follow_symlinks=False)
                        except FileNotFoundError:
                            if done.orig_st is None:
                                if bak_entry is not None:
                                    kept_scratch.discard(bak_entry)
                                continue  # replacement never completed
                            if bak_entry is not None and done.bak_st is not None:
                                problem = _restore_verified_backup(done)
                                if problem is None:
                                    kept_scratch.discard(bak_entry)
                                else:
                                    unrestored.append(f"{done.path} ({problem})")
                            continue
                        except OSError:
                            if done.backup_name is not None:
                                unrestored.append(f"{done.path} (original kept at {done.stage.shown_stage_entry(done.backup_name)})")
                            else:
                                unrestored.append(f"{done.path} (new file left at {done.stage.shown_parent_entry(done.target_name)})")
                            continue
                        if done.orig_st is not None and os.path.samestat(now, done.orig_st):
                            if bak_entry is not None:
                                kept_scratch.discard(bak_entry)
                            continue  # replacement never completed; original inode is still in place
                        if not os.path.samestat(now, done.mine) or not _published_content_unchanged(done, now):
                            if done.backup_name is not None:
                                unrestored.append(
                                    f"{done.path} (changed meanwhile; original kept at {done.stage.shown_stage_entry(done.backup_name)})"
                                )
                            elif os.path.samestat(now, done.mine):
                                unrestored.append(
                                    f"{done.path} (changed meanwhile; new file left at {done.stage.shown_parent_entry(done.target_name)})"
                                )
                            continue
                        if bak_entry is not None and done.bak_st is not None:
                            problem = _restore_verified_backup(done)
                            if problem is None:
                                kept_scratch.discard(bak_entry)
                            else:
                                unrestored.append(f"{done.path} ({problem})")
                        else:
                            try:
                                os.unlink(done.target_name, dir_fd=done.stage.parent_fd)
                            except OSError:
                                unrestored.append(f"{done.path} (new file left at {done.stage.shown_parent_entry(done.target_name)})")
                    except KeyboardInterrupt as intr:
                        if rollback_interrupt is None:
                            rollback_interrupt = intr
                        if done.backup_name is not None:
                            unrestored.append(
                                f"{done.path} (interrupted; original kept at {done.stage.shown_stage_entry(done.backup_name)})"
                            )
                        else:
                            unrestored.append(
                                f"{done.path} (interrupted; check {done.stage.shown_parent_entry(done.target_name)})"
                            )
                if unrestored:
                    details = f"rollback failed for {', '.join(unrestored)}"
                    if isinstance(err, OSError) and rollback_interrupt is None:
                        raise CliError(f"{_os_error_message(err)}; {details}") from err
                    _fail(f"interrupted during output update; {details}")
                if rollback_interrupt is not None:
                    raise rollback_interrupt
                raise
    finally:
        for fd in open_fds.values():
            with contextlib.suppress(OSError):
                os.close(fd)
        kept_stages = {key for key, _ in kept_scratch}
        for stage, tmp_name in scratch:
            if (stage.key, tmp_name) not in kept_scratch:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name, dir_fd=stage.stage_fd)
        for pfd in pin_fds:
            with contextlib.suppress(OSError):
                os.close(pfd)
        for stage in stages_by_dir.values():
            with contextlib.suppress(OSError):
                os.close(stage.stage_fd)
            if stage.key not in kept_stages:
                with contextlib.suppress(OSError):
                    os.rmdir(stage.stage_name, dir_fd=stage.parent_fd)
            with contextlib.suppress(OSError):
                os.close(stage.parent_fd)


def _refuse_shared_outputs(outputs: dict[str, str], inputs: list[str]) -> None:
    """Refuse, before anything is read, two outputs that are one file or pipe and an output that is an input.
    Paths are compared as they are opened, through `Path`, which drops a `/.` at the end."""
    def same(a: str, b: str) -> bool:
        try:
            return os.path.samestat(_stat_path(Path(a)), _stat_path(Path(b)))
        except OSError:
            return os.path.realpath(Path(a)) == os.path.realpath(Path(b))

    def alike(a: str, b: str) -> bool:
        """Two new names some file systems take for one: they differ in letter case, or in how an accent is written."""
        a, b = (unicodedata.normalize("NFC", os.path.realpath(Path(p))).casefold() for p in (a, b))
        return a == b

    def exists(path: str) -> bool:
        try:
            _stat_path(Path(path))
            return True
        except OSError:
            return False

    def kept(path: str) -> bool:  # not a terminal or /dev/null, which can be both or take several
        try:
            mode = _stat_path(Path(path)).st_mode
        except OSError:
            return True
        return stat.S_ISREG(mode) or stat.S_ISFIFO(mode)

    flags = list(outputs)
    for i, flag in enumerate(flags):
        for other in inputs:
            if kept(other) and same(outputs[flag], other):
                raise CliError(f"{flag} {outputs[flag]} is the same file as {other}")
        for before in flags[:i]:
            if kept(outputs[flag]) and same(outputs[flag], outputs[before]):
                raise CliError(f"{flag} {outputs[flag]} is the same file as {before}")
            if not exists(outputs[flag]) and not exists(outputs[before]) and alike(outputs[flag], outputs[before]):
                raise CliError(f"{flag} {outputs[flag]} and {before} {outputs[before]} differ only in letter case, which can be one file")


def _cmd_judge(args: argparse.Namespace) -> int:
    rows = _load_jsonl_dicts(Path(args.grades))
    if not rows:
        raise CliError(f"no grade rows in {args.grades}")
    for i, r in enumerate(rows, start=1):
        if "judge" not in r or "human" not in r:
            raise CliError(f"{args.grades}: row {i} is missing 'judge' or 'human'")
        problem = grade_row_problem(r)
        if problem is not None:
            raise CliError(f"{args.grades}: row {i}: {problem}")
    j_vals = [r["judge"] for r in rows]
    h_vals = [r["human"] for r in rows]
    levels = max(max(j_vals), max(h_vals)) + 1
    if levels < 2:
        raise CliError(f"{args.grades}: every grade is 0; agreement needs grades on at least two levels")
    crit_tuples = [
        (r.get("criterion", "default"), r["judge"], r["human"])
        for r in rows
    ]
    overall = judge_agreement(j_vals, h_vals, levels=levels, pass_level=args.pass_level)
    by_crit = judge_by_criterion(crit_tuples, levels=levels, pass_level=args.pass_level)
    out = {
        "overall": overall.as_dict(),
        "by_criterion": {k: v.as_dict() for k, v in by_crit.items()},
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _check_fit_args(args: argparse.Namespace) -> None:
    if args.allow_in_sample and not args.fit:
        raise CliError("--allow-in-sample applies only with --fit")


def _applied_in_memory(path: str, fits: list[Fit], args: argparse.Namespace) -> AppliedFits:
    """`path` as `s1 apply <path> --fit ... --pass-through-unfitted` would write it."""
    return apply_fits(read_records(path), fits, allow_in_sample=args.allow_in_sample, pass_through_unfitted=True)


def _cmd_export(args: argparse.Namespace) -> int:
    _check_fit_args(args)
    policies: list[PolicyEntry] | None = None
    if args.policy:
        policies = load_policies(args.policy)
    applied = _applied_in_memory(args.records, load_fits(args.fit), args) if args.fit else None
    records = applied.records if applied else read_records(args.records)
    fit_info = {"fit": applied.summary()} if applied else {}

    if args.export_cmd == "langfuse":
        runs = _trainruns(args, records)
        payload = export_langfuse_file(
            args.output,
            records,
            run_name=args.run_name,
            policies=policies,
            training_runs=list(runs.values()),
        )
        print(json.dumps({**payload["summary"], **fit_info}, indent=2, sort_keys=True))
        return 0

    spans = export_openinference_jsonl(
        args.output,
        records,
        run_name=args.run_name,
        policies=policies,
    )
    print(
        json.dumps(
            {"output": str(args.output), "n_spans": len(spans), "redaction": "safe-v1", **fit_info},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cmd_ledger(args: argparse.Namespace) -> int:
    if args.ledger_cmd == "status":
        st = ledger_read(args.path)
        print(
            json.dumps(
                {
                    "format": st.format,
                    "opening_usd": st.opening_usd,
                    "spent_usd": st.spent_usd,
                    "outstanding_usd": st.outstanding_usd,
                    "n_settlements": len(st.settlements),
                    "n_outstanding": len(st.outstanding),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.ledger_cmd == "migrate":
        st = ledger_migrate(
            args.path,
            args.output,
            acknowledge_lost_reservations=args.acknowledge_lost_reservations,
        )
        print(
            json.dumps(
                {"format": st.format, "opening_usd": st.opening_usd, "spent_usd": st.spent_usd},
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    out = ledger_recover(args.path, args.output)
    print(json.dumps({"recovered": str(out)}, indent=2, sort_keys=True))
    return 0


def _cmd_project(args: argparse.Namespace) -> int:
    from s1ops import registry

    if args.project_cmd == "init":
        registry.init_registry(args.new_db)
        out: dict[str, Any] = {"created": args.new_db, "projects": 0}
    elif args.project_cmd == "list":
        out = {"projects": [p.as_dict() for p in registry.list_projects(args.db)]}
    elif args.project_cmd == "add":
        out = {"added": registry.add_project(args.db, args.slug, args.workspace, args.name).as_dict()}
    elif args.project_cmd == "rename":
        out = {"renamed": registry.rename_project(args.db, args.name, slug=args.slug).as_dict()}
    else:
        # The registration goes; the workspace directory and its files stay where they are.
        out = {"removed": registry.remove_project(args.db, slug=args.slug).as_dict(), "workspace_kept": True}
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _cmd_drift(args: argparse.Namespace) -> int:
    rep = _drift(args)
    print(json.dumps(rep, indent=2, sort_keys=True))
    if args.fail_on_critical and rep["summary"]["critical"] > 0:
        return EXIT_DRIFT_CRITICAL
    return EXIT_OK


def _drift(args: argparse.Namespace) -> dict[str, Any]:
    """The report `s1 drift` prints."""
    _check_fit_args(args)
    if args.fit and not (args.policy or args.calibrated):
        raise CliError(
            "--fit does not change a raw comparison without a policy: "
            "pass --calibrated to compare calibrated probabilities, or --policy to route them"
        )
    policies = load_policies(args.policy) if args.policy else None
    reference, current, fit_info = args.reference, args.current, {}
    if args.fit:
        fits = load_fits(args.fit)
        applied_ref, applied_cur = _applied_in_memory(reference, fits, args), _applied_in_memory(current, fits, args)
        reference, current = applied_ref.records, applied_cur.records
        fit_info = {"fit": {"reference": applied_ref.summary(), "current": applied_cur.summary()}}
    rep = audit_drift(
        reference,
        current,
        policies=policies,
        bins=args.bins,
        use_calib=args.calibrated,
    )
    return {**rep, **fit_info}


_MOCK_MODEL = "jev-1.13.0"


def _probe_backend(args: argparse.Namespace):
    # The name is written into every record. Argument bytes that are not UTF-8 arrive as lone surrogates.
    problem = surrogate_problem("--model", args.model) if args.model else None
    if problem is not None:
        raise CliError(problem)
    if args.backend == "mock":
        if not args.model:
            raise CliError("--model must not be empty")
        served = args.served_model or args.model
        if not MODEL_NAME.fullmatch(served):
            # The mock reports this name, and a record holds only a model name.
            flag = "--served-model" if args.served_model else "--model"
            raise CliError(f"{flag} must be a model name for --backend mock (letters, digits and ._:/@+-, starting with a letter or digit, at most 128 characters)")
        return DeterministicMockBackend(served_model=served)
    if args.served_model is not None:
        raise CliError("--served-model applies only to --backend mock")
    if args.backend == "compiled":
        if args.compiled_model is None:
            raise CliError("--backend compiled needs --compiled-model, a file from `s1 compile`")
        for flag, value in (("--usd-per-input-token", args.usd_per_input_token), ("--base-url", args.base_url), ("--timeout", args.timeout)):
            if value is not None:
                raise CliError(f"{flag} is for a live backend, and --backend compiled sends nothing")
        backend = CompiledBackend(args.compiled_model)
        if args.model is None:
            args.model = backend.model.name
        elif args.model != backend.model.name:
            raise CliError(f"--model {args.model} is not the model in {args.compiled_model}, which is {backend.model.name}")
        return backend
    if not args.model:
        raise CliError(f"--backend {args.backend} needs --model: there is no default, since a server that echoes the request would report it as the model that answered")
    if args.usd_per_input_token is None:
        raise CliError(f"--backend {args.backend} needs --usd-per-input-token: the API reports tokens, not dollars")
    try:
        live = HttpSystemOneBackend if args.backend == "systemone" else OpenAIDecisionsBackend
        return live(
            usd_per_input_token=args.usd_per_input_token,
            base_url=args.base_url,
            timeout=args.timeout,
        )
    except ImportError as e:
        raise CliError(str(e)) from None


def _close_backend(backend: Any) -> Exception | None:
    """Close `backend` and return what `close()` raised, so that it cannot replace the command's own result."""
    close = getattr(backend, "close", None)
    if close is None:
        return None
    try:
        close()
    except Exception as e:
        return e
    return None


def _open_output_apart(path: Path, others: list[Path]):
    """Open `path` for writing, refusing if it is the same file as any of `others`.

    Compares file identity, not names: a symlink, a hard link or a case-insensitive filesystem can
    make two names one file. Nothing is truncated: the caller truncates when the first record
    arrives, so a run that fails before any request keeps the previous output.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        created = True
    except FileExistsError:
        fd = os.open(path, os.O_WRONLY)
        created = False
    try:
        st = os.fstat(fd)
        for other in others:
            try:
                ost = _stat_path(other)
            except FileNotFoundError:
                continue
            if (ost.st_dev, ost.st_ino) == (st.st_dev, st.st_ino):
                if created:
                    os.unlink(path)
                raise CliError(f"--output {path} is the same file as {other}")
    except BaseException:
        os.close(fd)
        raise
    return os.fdopen(fd, "w", encoding="utf-8")


def _os_error_message(e: OSError) -> str:
    return f"{e.filename}: {e.strerror}" if e.filename else str(e)


def _cmd_probe(args: argparse.Namespace) -> int:
    if args.compiled_model is not None and args.backend != "compiled":
        raise CliError("--compiled-model needs --backend compiled")
    if args.fan_out and args.backend == "compiled":
        raise CliError("--fan-out asks several questions in one request, and a compiled model answers one question")
    if args.fan_out and not args.no_expand_probes:
        raise CliError("--fan-out asks each question as written: add --no-expand-probes")
    # Before the states are read: one FIFO given as both would leave the ledger waiting for a writer.
    for path in (Path(args.ledger), lock_path(args.ledger)):
        if path.exists() and not path.is_file():
            raise CliError(f"--ledger {args.ledger}: {path} must be a regular file")
    q_map = _question_entries(args.questions)
    # Every question, its extension and the backend's refusals are checked before the ledger or
    # the output is opened; run_batch repeats the same deterministic expansion.
    try:
        tasks = probe_tasks(q_map, probe_mode=not args.no_expand_probes)
    except ValueError as e:
        raise CliError(f"{args.questions}: {e}") from None
    if args.max_retries < 0:
        raise CliError("--max-retries must be >= 0")
    # None takes the backend's measured default inside run_batch; check an explicit value up front.
    check_reservation(args.worst_usd_per_token, args.reserve_overhead_tokens or 0.0)

    states = _load_jsonl_dicts(Path(args.states), reject_duplicate_keys=True)
    if not states:
        # Before the backend, the ledger or the output is touched: a run that sends nothing would
        # leave an empty output that the next command refuses, one step away from the cause.
        raise CliError(f"{args.states}: holds no state rows, so the probe would send nothing")
    try:
        check_states(states)
        check_labels(states, tasks)
    except ValueError as e:
        raise CliError(f"{args.states}: {e}") from None
    if args.model is None and args.backend == "mock":
        args.model = _MOCK_MODEL
    backend = _probe_backend(args)
    out_path = Path(args.output)
    ledger_path = Path(args.ledger)
    written = 0
    failed = 0
    requests = 0
    lost = False
    try:
        try:  # inside the `finally` that closes the backend, before the ledger or output is opened
            check_questions(tasks, backend)
        except ValueError as e:
            expanded = args.backend == "compiled" and any(t.role in ("twin", "inverse") for t in tasks)
            hint = "; add --no-expand-probes, since a compiled model answers no twin or inverse" if expanded else ""
            raise CliError(f"{args.questions}: {e}{hint}") from None
        try:
            check_backend_states(states, backend)
        except ValueError as e:
            raise CliError(f"{args.states}: {e}") from None
        if args.fan_out:
            try:
                check_fan_out(states, tasks, backend)
            except ValueError as e:
                raise CliError(f"--fan-out: {args.states}: {e}") from None
        with Ledger(ledger_path, cap_usd=args.cap_usd) as ledger:
            others = [ledger_path, lock_path(ledger_path), Path(args.states), Path(args.questions)]
            others += [Path(args.compiled_model)] if args.compiled_model else []
            with _open_output_apart(out_path, others) as fh:

                def write(rec: dict[str, Any]) -> None:
                    nonlocal written, failed, lost
                    try:
                        if not written:
                            fh.truncate(0)
                        fh.write(json.dumps(rec, sort_keys=True) + "\n")
                        fh.flush()
                    except OSError:
                        lost = True
                        raise
                    written += 1
                    failed += rec["model_served"] is None

                def attempted() -> None:
                    nonlocal requests
                    requests += 1

                run_batch(
                    states,
                    q_map,
                    backend=backend,
                    ledger=ledger,
                    model_requested=args.model,
                    worst_usd_per_token=args.worst_usd_per_token,
                    reserve_overhead_tokens=args.reserve_overhead_tokens,
                    probe_mode=not args.no_expand_probes,
                    max_retries=args.max_retries,
                    on_record=write,
                    fan_out=args.fan_out,
                    on_attempt=attempted,
                )
                if not written:
                    fh.truncate(0)
    # Outside both `with` blocks, so a second failure while closing the output cannot replace this message.
    except (BudgetExceeded, ValueError, OSError) as e:
        if os.environ.get("S1_DEBUG") or not (written or lost):
            raise
        message = _os_error_message(e) if isinstance(e, OSError) else str(e)
        if lost:
            message += f"; the record of an already settled request was not written to {out_path}"
        raise CliError(f"{message}; {written} records kept in {out_path}") from None
    finally:
        close_error = _close_backend(backend)

    # Reached only when the run finished. The type alone: an SDK's text may repeat what a server sent.
    if close_error is not None:
        if os.environ.get("S1_DEBUG"):
            raise close_error
        raise CliError(f"closing the backend failed ({type(close_error).__name__}) after the run finished; {written} records kept in {out_path}, {failed} of them failed")

    st = ledger_read(args.ledger)
    summary: dict[str, Any] = {
        "output": str(out_path),
        "n_records": written,
        "n_failed": failed,
        "spent_usd": round(st.spent_usd, 8),
        "cap_usd": args.cap_usd,
    }
    if args.fan_out:
        summary["n_requests"] = requests
    if args.backend == "compiled":
        summary["traffic"] = _traffic_shown(backend)
    print(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _traffic_shown(backend: CompiledBackend) -> dict[str, Any]:
    """Whether the batch still looks like the texts the model's policy was certified on."""
    seen = backend.traffic()
    shown: dict[str, Any] = {"alarm": seen.alarm, "texts": seen.texts, "alpha": seen.alpha, "seed": seen.seed}
    if seen.alarm:
        shown["signal"] = seen.signal
        shown["note"] = (
            "These texts do not look like the ones the model's policy was certified on, so its error budget is not "
            "shown to hold for them. Escalate all of them, and compile again on labels drawn from texts like these."
        )
    return shown


def _gate_probs(text: str) -> dict:
    def pairs(items: list[tuple[str, Any]]) -> dict:
        keys = [k for k, _ in items]
        repeated = sorted({k for k in keys if keys.count(k) > 1})
        if repeated:
            raise CliError(f"--probs repeats {repeated}")
        return dict(items)

    def constant(name: str) -> float:
        raise CliError(f"--probs: non-finite number {name} is not valid JSON")

    try:
        probs = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except json.JSONDecodeError as e:
        raise CliError(f"--probs is not valid JSON: {e}") from None
    if not isinstance(probs, dict):
        raise CliError(f"--probs must be a JSON object of label to probability, got {text!r}")
    return probs


def _cmd_gate(args: argparse.Namespace) -> int:
    gate = DecisionGate.from_files(args.policy, args.fit)
    primitive = gate.primitive_of(args.question)
    common = {
        "question_id": args.question,
        "model_served": args.model,
        "expected_policy_sha256": args.expected_sha256,
    }
    try:
        if args.p is not None:
            if primitive in ("choice", "score"):
                raise CliError(f"{args.question} is a {primitive} question; pass --probs, not --p")
            dec = gate.evaluate_noul(p_raw=args.p, **common)
        else:
            probs = _gate_probs(args.probs)
            if primitive == "noul":
                raise CliError(f"{args.question} is a noul question; pass --p, not --probs")
            if primitive == "score":
                dec = gate.evaluate_score(probs_raw=probs, **common)
            else:
                dec = gate.evaluate_choice(probs_raw=probs, **common)
    except KeyError as e:
        raise CliError(f"{e.args[0]} in {args.policy}") from None
    print(json.dumps(dec.as_dict(), indent=2, sort_keys=True))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    # Only a new or empty directory: the generated names include fits.json and policy.json,
    # which a real workspace also holds, so nothing is ever overwritten.
    out = Path(args.out_dir)
    if out.exists() and not out.is_dir():
        raise CliError(f"demo target is not a directory: {out}")
    if out.is_dir() and any(out.iterdir()):
        raise CliError(f"demo target is not empty: {out} (remove it or choose a new directory)")

    from s1ops.demo import generate_workspace

    paths = generate_workspace(out, seed=args.seed)
    print(json.dumps(paths, indent=2, sort_keys=True))
    return 0


SHEET_HOSTS = ("127.0.0.1", "localhost")


WEB_FILE_FLAGS = ("records", "fit", "policy", "canary")
"""`s1 web`'s flags that name one of the workspace's files, each also its dest and its `_INPUTS` key."""


def _check_web_args(args: argparse.Namespace) -> None:
    """Check the selected launch mode before looking at any files."""
    if args.port is None:
        args.port = 0 if args.demo else 8765
    if not 0 <= args.port <= 65535:
        raise CliError("--port must be between 0 and 65535 (0 chooses an available port)")
    if args.monitor and (not args.bridge_key_file or args.workspace is None or args.db is not None
                         or args.sharing_config is not None or args.sheet is not None or args.demo
                         or any(getattr(args, flag) is not None for flag in WEB_FILE_FLAGS)):
        raise CliError("--monitor requires a dedicated writable --workspace and --bridge-key-file only")
    if args.sharing_config is not None and (args.bridge_key_file is None or args.workspace is None or args.db is not None):
        raise CliError("--sharing-config requires an authenticated bridge with one --workspace")
    if args.bridge_key_file is not None:
        if args.demo or args.host != "0.0.0.0" or (args.db is None and args.workspace is None):
            raise CliError("--bridge-key-file requires --host 0.0.0.0 and --workspace or --db, without --demo")
        from s1ops.web.bridge import within_data
        for flag in ("workspace", "sheet", *WEB_FILE_FLAGS):
            value = getattr(args, flag)
            if value is not None and not within_data(value):
                raise CliError(f"--{flag} must be mounted under /data in bridge mode")
    if args.demo:
        for flag in ("workspace", "db", "sheet", *WEB_FILE_FLAGS):
            if getattr(args, flag) is not None:
                raise CliError(f"--demo uses temporary synthetic data and cannot be combined with --{flag}")
        if args.host not in SHEET_HOSTS:
            raise CliError("--demo runs on this computer only: --host must be 127.0.0.1 or localhost")
        return
    if args.db is None:
        return
    if args.workspace is not None:
        raise CliError("--db serves the projects of a registry, each from its own directory: it does not take --workspace")
    if args.sheet is not None:
        raise CliError("--db does not take --sheet: a review sheet is served with one workspace (`s1 web --workspace DIR --sheet PATH`)")
    for flag in WEB_FILE_FLAGS:
        if getattr(args, flag) is not None:
            raise CliError(f"--db does not take --{flag}: a file given by name is served with one workspace (`s1 web --workspace DIR --{flag} PATH`)")
    if args.host not in SHEET_HOSTS and args.bridge_key_file is None:
        # The list holds absolute paths, and every request that is not this computer's is refused anyway.
        raise CliError(f"--db serves a registry's paths to this computer only: --host must be {' or '.join(SHEET_HOSTS)}, not {args.host!r}")


def _demo_sheet(root: Path) -> Path:
    """Seed a disposable workspace and a blind exercise. Never write the answer key."""
    from s1ops.demo import generate_workspace

    paths = generate_workspace(root)
    records = read_records(paths["records"])
    states = _load_jsonl_dicts(Path(paths["states_local"]), reject_duplicate_keys=True)
    sheet = build_sheet(
        records,
        {(row.get("dataset", "default"), str(row["item_id"])): row["state"] for row in states},
        6, 6,
        question=_question_from_file(paths["questions"], records[0].question_id),
        fit=load_fits(paths["fits"]),
    )
    path = root / "demo_review.md"
    path.write_text(sheet.form, encoding="utf-8")
    return path


def _cmd_share(args: argparse.Namespace) -> int:
    from s1ops.bridges.sharing import Quality, Sharing

    client = Sharing(args.origin, args.org, args.project)
    if args.action in ("preview", "send"):
        if not args.source:
            raise CliError("Provide the records JSONL path")
        summary = Quality.summarize(read_records(args.source))
        if args.action == "preview":
            print(json.dumps(client.preview(summary), indent=2))
            return 0
        if not args.approve:
            raise CliError("Use share preview first and supply its --approve value to share this report")
    elif args.source or args.approve:
        raise CliError("Status and revocation take no records or approval")
    if not args.token_file:
        raise CliError("Provide a private access token with --token-file")
    path = Path(args.token_file)
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077 or path.stat().st_size > 260:
        raise CliError("Use a private token file (mode 0600)")
    try:
        token = path.read_text(encoding="ascii").strip()
    except UnicodeError:
        raise CliError("Invalid access token file") from None
    if args.action == "send":
        client.send(summary, approval=args.approve, token=token)
        print("Shared one aggregate report. Future records will not be sent automatically.")
    elif args.action == "revoke":
        client.revoke(token=token)
        print("Sharing revoked and the current report removed.")
    else:
        print(json.dumps(client.status(token=token), indent=2))
    return 0


def _cmd_store(args: argparse.Namespace) -> int:
    from .contracts.snapshots import StoreError
    from .contracts.store import DecisionStore

    try:
        if args.store_action == "backup":
            print(DecisionStore.backup(args.store_source, args.store_destination))
        elif args.store_action == "verify":
            print(json.dumps(DecisionStore.verify_backup(args.store_source)))
        else:
            print(DecisionStore.restore(args.store_source, args.store_destination))
    except StoreError as exc:
        if exc.kind == "other_writer":
            raise CliError(str(exc)) from exc
        raise CliError("Cannot read or copy the monitor database. Check integrity, locks and disk space.") from exc
    return EXIT_OK


def _in_container() -> bool:
    """Whether this process runs in a Docker or Podman container (their marker files)."""
    return os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv")


def _web_notes(host: str, workspace: str | None, records: str | None, in_container: bool, bridge: bool = False) -> list[str]:
    """Lines `s1 web` writes to stderr before serving, for the first-run cases that otherwise start
    without a word: an address whose name is refused, a loopback bind inside a container, which a published port cannot reach,
    and a workspace without records, which opens on an empty overview."""
    notes = []
    if not in_container and not bridge and workspace is not None and host not in SHEET_HOSTS:
        notes.append(f"s1 web: listening on {host}, but only a request that names 127.0.0.1 or localhost is answered; "
                     "start it with --host 127.0.0.1")
    if in_container and host in SHEET_HOSTS:
        notes.append(f"s1 web: listening on {host} inside a container, which a published port cannot reach; "
                     "add --host 0.0.0.0 and publish the port on 127.0.0.1 (-p 127.0.0.1:PORT:8765)")
    if workspace is not None and records is None and not os.path.lexists(os.path.join(workspace, "records.jsonl")):
        where = os.path.abspath(workspace)
        notes.append(f"s1 web: no records.jsonl in {where}; the overview will be empty. "
                     "Under Docker, check that -v names the host folder that holds your records")
    return notes


def _cmd_web(args: argparse.Namespace) -> int:
    bridge_key = None
    if args.bridge_key_file is not None:
        from s1ops.web.bridge import read_key
        try:
            bridge_key = read_key(args.bridge_key_file)
        except ValueError as error:
            raise CliError(str(error)) from None

    def serve(app, workspace=None):
        import uvicorn

        for note in _web_notes(args.host, workspace, getattr(args, "records", None), _in_container(), bridge_key is not None):
            print(_one_line(note), file=sys.stderr, flush=True)
        if bridge_key is None:
            uvicorn.run(app, host=args.host, port=args.port)
            return
        from s1ops.web.bridge import BridgeAuth
        from s1ops.web.security import SecurityHeaders

        print("Authenticated container. Publish only to 127.0.0.1. Sign in as s1ops with your key file's contents.",
              file=sys.stderr, flush=True)
        uvicorn.run(SecurityHeaders(BridgeAuth(app, bridge_key)), host=args.host, port=args.port,
                    proxy_headers=False, access_log=False)

    if args.demo:
        from tempfile import TemporaryDirectory

        import uvicorn

        from s1ops.web.app import create_app
        from s1ops.web.security import LocalAuthority, SecurityHeaders

        with TemporaryDirectory(prefix="s1ops-demo-") as directory:
            root = Path(directory)
            sheet = _demo_sheet(root)
            app = create_app(root, sheet_path=sheet, temporary_demo=True)
            print("Temporary synthetic workspace. Open the local URL below. Stop with Ctrl+C to remove the workspace.",
                  file=sys.stderr, flush=True)
            # Bind once, on IPv4 loopback. With port 0 Uvicorn prints the port assigned by the OS.
            uvicorn.run(SecurityHeaders(LocalAuthority(app)), host="127.0.0.1", port=args.port)
        return 0

    if args.db is not None:
        from s1ops import registry
        from s1ops.web.projects import create_projects_app

        projects_app = create_projects_app(args.db)
        # A file that is not a usable registry is one line here, not a page of error cards.
        registry.check_registry(args.db)
        serve(projects_app)
        return 0

    workspace = "." if args.workspace is None else args.workspace
    if not Path(workspace).is_dir():
        raise CliError(f"workspace directory not found: {workspace}")

    if args.monitor:
        from s1ops.contracts.snapshots import StoreError
        from s1ops.web.monitor import create_monitor

        try:
            app = create_monitor(Path(workspace))
        except StoreError as exc:
            # Only these two say what to do next.
            why = f": {exc}" if exc.kind in ("busy", "other_writer") else ""
            raise CliError(f"Cannot open the local decision store{why}") from None
        serve(app)
        return 0

    from s1ops.web.app import create_app
    from s1ops.web.security import LocalAuthority, SecurityHeaders

    if args.sheet is not None:
        # The sheet holds state text, which `/api/sheet` serves to loopback requests only; any other
        # address would start a server whose Review view refuses every request.
        if args.host not in SHEET_HOSTS and bridge_key is None:
            raise CliError(f"--sheet serves state text to this computer only: --host must be {' or '.join(SHEET_HOSTS)}, not {args.host!r}")
        if not stat.S_ISREG(_stat_path(args.sheet).st_mode):
            raise CliError(f"review sheet is not a regular file: {args.sheet} (the workbench reads it again on every request)")
    for flag in WEB_FILE_FLAGS:
        path = getattr(args, flag)
        if path is not None and not stat.S_ISREG(_stat_path(path).st_mode):
            raise CliError(f"{_INPUTS[flag][0]} is not a regular file: {path} (the workbench reads it again on every request)")
    app = create_app(
        workspace_dir=workspace,
        sharing_config=Path(args.sharing_config) if args.sharing_config else None,
        sheet_path=args.sheet,
        records_path=args.records,
        fits_path=args.fit,
        policy_path=args.policy,
        canary_records_path=args.canary,
    )
    # Outermost, so a 500, which is written outside every middleware, carries the headers too.
    serve(SecurityHeaders(app if bridge_key is not None else LocalAuthority(app)), workspace)
    return 0


def _help_width() -> int:
    """Column budget for argparse help without querying `sys.__stdout__`: the width measured by
    `console_main` when set, else positive `COLUMNS`, else 80, minus argparse's 2-column margin."""
    columns = _HELP_COLUMNS.get()
    if columns is None:
        try:
            columns = int(os.environ["COLUMNS"])
        except (KeyError, ValueError):
            columns = 0
        if columns <= 0:
            columns = 80
    return columns - 2


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Show `(default: ...)` only when the default says something; argparse passes this per subparser."""

    def __init__(
        self,
        prog: str,
        indent_increment: int = 2,
        max_help_position: int = 24,
        width: int | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        # Made before the parser's own color setting is applied to it: uncolored from the start, and
        # where the standard formatter takes `color` (3.14), unless a caller gives it, by keyword or
        # as the fifth positional argument.
        if width is None:
            width = _help_width()
        super().__init__(
            prog,
            indent_increment,
            max_help_position,
            width,
            *args,
            **({**_FORMATTER_NO_COLOR, **kwargs} if not args else kwargs),
        )

    def _get_help_string(self, action: argparse.Action) -> str | None:
        if action.default in (None, False, argparse.SUPPRESS):
            return action.help
        return super()._get_help_string(action)


_FMT: dict[str, Any] = {"formatter_class": _HelpFormatter}  # typed loosely: it is unpacked into add_parser

_H_QUESTION = "only the group with this question_id"
_H_MODEL = "only the group with this model_served"
_H_UNVERIFIED = "take a sheet without a `Review ID:` block, as s1ops 0.30.0 and earlier printed it: only when you know that it was written with this key"
_H_RECORDS = "decision records (jev-record/1 or s1-record/1 JSONL)"
_H_OUTPUT = "output path"
_H_FIT_IN = "fits.json from `s1 fit`"
_H_POLICY_IN = "policy.json from `s1 policy tune`"
_H_FIT_IN_MEMORY = "fits.json from `s1 fit`; calibrates each input file in memory first, as `s1 apply --pass-through-unfitted` writes it: a record with a fit gets its `calib`, replacing a stored one, and any other keeps what it carries"
_H_ALLOW_IN_SAMPLE = "with --fit, calibrate items the fit was trained on rather than exiting 2"
_H_TRAINING_MANIFEST = (
    "training manifest from `s1 trainset export`, repeatable: refuse (exit 2) a selected group whose model trained on any of its items"
)
_H_TRAINING_RUN = (
    "(beta) training-run record from `s1 trainset record`, repeatable: the printed report gains the `trainrun_id` of the run "
    "that produced each model it names (null when no record names it). A record whose checkpoint answered no input record exits 1"
)
_H_USE_CALIB = "use the calibrated probabilities written by `s1 apply` instead of the raw ones"
_H_BALANCE = "let the given labels take turns, so that no label crowds out the others, or (--no-balance) rank by score alone (default: turns only when no question ranked has more than two options)"
_H_USE_CALIB_SLICE = (
    "predict from the calibrated probabilities written by `s1 apply` instead of the raw ones; every "
    "labeled record of a reported group must carry them, from one fit"
)
_H_COST_S1 = "USD cost of one System 1 call"
_H_COST_SYS2 = "USD cost of escalating one item to System 2 (LLM or human)"


_TUNE_OPTIONS = ("error_budget", "use_cp_upper", "cp_alpha", "cost_s1", "cost_sys2", "max_escalation", "max_false_pass", "noul_routing", "certify", "certify_method")


def _add_tune_options(p: argparse.ArgumentParser) -> None:
    """The options that decide what `s1 policy tune` compiles; `s1 promote` takes the same ones."""
    p.add_argument("--error-budget", type=float, default=None, help="maximum error rate among auto-accepted items (default: 0.1; none for a band given by hand, which it does not bound: `s1 policy check` judges that band only against a budget given here); the threshold is the lowest tie-safe one that meets it. A noul group is routed by the F1 band instead, which this does not bound (metrics_on_split.accepted_error says what it does), unless --noul-routing threshold (choice and score groups only under --max-false-pass)")
    p.add_argument("--use-cp-upper", action="store_true", help="judge the budget (or --max-false-pass) against the Clopper-Pearson upper bound instead of the point estimate, at each candidate threshold on its own: that does not bound the one chosen, which `s1 policy check` does on held-out records")
    p.add_argument("--cp-alpha", type=float, default=0.05, help="significance level of the Clopper-Pearson bound")
    p.add_argument("--cost-s1", type=float, default=0.00004, help=_H_COST_S1)
    p.add_argument("--cost-sys2", type=float, default=0.004, help=_H_COST_SYS2)
    p.add_argument("--max-escalation", type=float, default=None, help="largest fraction of items the noul escalation band may send to System 2 (default: 0.35). At 0 the band is empty, one cutoff that accepts every item, not the threshold")
    p.add_argument(
        "--max-false-pass",
        type=float,
        default=None,
        help="for noul groups, in place of the F1 band: the smallest cutoff at which the share of label-false items that pass (p >= cutoff), computed as a floating-point rate, is at most this; written as a band with band_lo == band_hi",
    )
    p.add_argument(
        "--noul-routing",
        choices=("band", "threshold"),
        default=None,
        help="what routes a noul group: band (the default) is the F1 escalation band under --max-escalation; threshold writes mode error_budget, accepting when max(p, 1 - p) reaches the --error-budget threshold, so the budget bounds accepted_error on the split",
    )
    p.add_argument(
        "--certify",
        type=float,
        metavar="LEVEL",
        default=None,
        help="choose the lowest threshold whose true accepted error is shown to be within --error-budget at this confidence level (such as 0.95), counting that many thresholds were tried; if none can be, the policy escalates everything and metrics_on_split.certificate.nearest estimates how many labeled records a new sample needs, when any threshold is near. Per policy, for independent records like those it will route. A noul group needs --noul-routing threshold; not with --use-cp-upper or --max-false-pass",
    )
    p.add_argument(
        "--certify-method",
        choices=CERTIFY_METHODS,
        default=None,
        help="with --certify, how the tries are counted: shares (the default) splits the allowed chance of error over the thresholds in advance; count spends all of it from the first threshold that accepts enough answers and stops at the first that fails, which usually accepts more. The promise is the same; choose before you see either result",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="s1",
        description="s1ops: Dedicated System 1 LLMOps CLI & Workbench",
        **_FMT,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # lint
    p_lint = sub.add_parser("lint", help="Static question lint & probe coherence", **_FMT)
    sub_lint = p_lint.add_subparsers(dest="lint_cmd", required=True)
    p_lc = sub_lint.add_parser("check", help="Lint a question specification file", **_FMT)
    p_lc.add_argument("path", help="questions JSON file")
    p_lc.add_argument("--format", choices=["text", "json"], default="text", help="report format")
    p_lc.add_argument("--strict", action="store_true", help="exit 1 on warnings as well as errors")
    p_lc.add_argument("--ignore", action="append", help="rule id to suppress (repeatable); JL000/JL001/JL003/JL020 cannot be suppressed")
    sub_lint.add_parser("rules", help="List JL000-JL060 rules", **_FMT)
    p_lp = sub_lint.add_parser("probe-audit", help="Audit Noul/Choice twin & inverse coherence", **_FMT)
    p_lp.add_argument("records", help="probe records JSONL from `s1 probe`")
    p_lint.set_defaults(func=_cmd_lint)

    # audit
    p_aud = sub.add_parser("audit", help="Calibration & noise floor audit per group", **_FMT)
    p_aud.add_argument("records", help=_H_RECORDS)
    p_aud.add_argument("--fit", default=None, help=f"{_H_FIT_IN}; adds an after-calibration report")
    p_aud.add_argument("--question", default=None, help=_H_QUESTION)
    p_aud.add_argument("--model", default=None, help=_H_MODEL)
    p_aud.add_argument("--split", default=None, help="only records whose `split` field equals this")
    p_aud.add_argument("--bins", type=int, default=10, help="reliability/ECE bins")
    p_aud.add_argument("--boot", type=int, default=200, help="Monte Carlo replicates for the ECE noise floor and bootstrap CIs")
    p_aud.add_argument("--seed", type=int, default=0, help="random seed")
    p_aud.add_argument("--training-manifest", action="append", help=_H_TRAINING_MANIFEST)
    p_aud.set_defaults(func=_cmd_audit)

    # fit
    p_fit = sub.add_parser("fit", help="Fit per-group post-hoc calibration (temp/platt/isotonic)", **_FMT)
    p_fit.add_argument("records", help=f"calibration-fold {_H_RECORDS}")
    p_fit.add_argument("-o", "--output", required=True, help="fits.json to write")
    p_fit.add_argument(
        "--method",
        choices=["temperature", "platt", "isotonic"],
        default="temperature",
        help="calibration map; platt and isotonic are noul-only",
    )
    p_fit.add_argument("--question", default=None, help=_H_QUESTION)
    p_fit.add_argument("--model", default=None, help=_H_MODEL)
    p_fit.add_argument("--split", default=None, help="only records whose `split` field equals this; the fit is tagged `cal` when unset")
    p_fit.add_argument("--min-n", type=int, default=30, help="groups with fewer labeled records are still fitted but get a small-sample warning")
    p_fit.add_argument("--training-manifest", action="append", help=_H_TRAINING_MANIFEST)
    p_fit.set_defaults(func=_cmd_fit)

    # apply
    p_app = sub.add_parser("apply", help="Apply calibration fit to held-out records", **_FMT)
    p_app.add_argument("records", help=f"held-out {_H_RECORDS}")
    p_app.add_argument("--fit", required=True, help=_H_FIT_IN)
    p_app.add_argument("-o", "--output", required=True, help="calibrated records JSONL to write; item `state` is never written (safe-v1), and a JSON summary with `state_dropped` is printed when any input record had one")
    p_app.add_argument("--allow-in-sample", action="store_true", help="apply even to items the fit was trained on (otherwise exit 2); they are marked in_fit_sample")
    p_app.add_argument("--pass-through-unfitted", action="store_true", help="write records the fit file has no fit for (another model, question or primitive) unchanged except for `state`, without adding or replacing `calib`, instead of exiting 3 or 1; prints a JSON summary of what was calibrated and passed through")
    p_app.set_defaults(func=_cmd_apply)

    # policy
    p_pol = sub.add_parser("policy", help="Threshold tuning & System 1->2 escalation compiler", **_FMT)
    sub_pol = p_pol.add_subparsers(dest="policy_cmd", required=True)
    p_pt = sub_pol.add_parser("tune", help="Compile error-budget & escalation policy.json", **_FMT)
    p_pt.add_argument("records", help=_H_RECORDS)
    p_pt.add_argument("-o", "--output", required=True, help="policy.json to write")
    p_pt.add_argument("--question", default=None, help=_H_QUESTION)
    p_pt.add_argument("--model", default=None, help=_H_MODEL)
    p_pt.add_argument("--primitive", choices=PRIMITIVES, default=None, help="only groups of this primitive, for a question id and model that groups of more than one share")
    _add_tune_options(p_pt)
    # Not a tune option: `s1 promote` tunes every group, and a band is one group's.
    p_pt.add_argument(
        "--band",
        type=float,
        nargs=2,
        metavar=("LO", "HI"),
        default=None,
        help="write this escalation band (escalate when LO <= p < HI) for the one noul group --question and --model select, in place of the F1 band; 0 <= LO <= HI <= 1. The policy records an error budget only if --error-budget is given. Not with --max-escalation, --max-false-pass, --certify or --noul-routing threshold",
    )
    p_pt.add_argument("--use-calib", action="store_true", help=_H_USE_CALIB)
    p_pt.add_argument("--training-manifest", action="append", help=_H_TRAINING_MANIFEST)
    p_pt.add_argument("--training-run", action="append", help=f"{_H_TRAINING_RUN}. policy.json records it too, on each policy whose model a record names; s1ops 0.11.1 and earlier refuse a policy file with that field")
    p_pc = sub_pol.add_parser("curve", help="Generate threshold operating curve: each point counts what an error_budget policy at its threshold accepts (for noul, what `policy tune --noul-routing threshold` writes, not the F1 band; a choice or score tie at the top is always escalated)", **_FMT)
    p_pc.add_argument("records", help=_H_RECORDS)
    p_pc.add_argument("--question", default=None, help=_H_QUESTION)
    p_pc.add_argument("--model", default=None, help=_H_MODEL)
    p_pc.add_argument("--cost-s1", type=float, default=0.00004, help=_H_COST_S1)
    p_pc.add_argument("--cost-sys2", type=float, default=0.004, help=_H_COST_SYS2)
    p_pc.add_argument("--use-calib", action="store_true", help=_H_USE_CALIB)
    p_pc.add_argument("--training-manifest", action="append", help=_H_TRAINING_MANIFEST)
    p_pc.add_argument("--training-run", action="append", help=_H_TRAINING_RUN)
    p_pk = sub_pol.add_parser("check", help="(beta) Check a compiled policy on labeled records it was not tuned on: what it accepts and gets wrong there, by the routing rule the gate applies, with an exact upper bound on the accepted error", **_FMT)
    p_pk.add_argument("records", help=f"held-out, labeled {_H_RECORDS}; a `calib` they carry is not read")
    p_pk.add_argument("--policy", required=True, help=_H_POLICY_IN)
    p_pk.add_argument("--tuned-on", required=True, help="the records file `s1 policy tune` was given for these policies (each names it by source_sha256); a held-out record whose item is among the answered, labeled records of its policy's group in this file is refused (exit 2)")
    p_pk.add_argument("--fit", default=None, help=f"{_H_FIT_IN}, needed for a policy tuned with --use-calib: its records are calibrated in memory from their raw probabilities, as `s1 apply` would, and an item the fit was fitted on is refused (exit 2)")
    p_pk.add_argument("--question", default=None, help="only the policy and the records of this question_id")
    p_pk.add_argument("--model", default=None, help="only the policy and the records of this model_served")
    p_pk.add_argument("--alpha", type=float, default=0.05, help="each upper bound is a one-sided Clopper-Pearson bound at confidence 1 - alpha, per policy")
    p_pk.add_argument("--require-budget", action="store_true", help="for CI: print the report, then exit 5 unless `meets_budget` is true for every policy checked; one with no error budget, no labeled record here or nothing accepted fails too")
    p_pk.add_argument("--training-manifest", action="append", help="training manifest from `s1 trainset export`, repeatable: refuse (exit 2) a checked group whose model trained on any of its items")
    p_ps = sub_pol.add_parser("sample", help="(beta) Draw a random sample of the live decisions a policy accepts, as a blind review sheet: the records need no labels", **_FMT)
    p_ps.add_argument("records", help=f"live {_H_RECORDS}; labels are optional and not used, and a `calib` they carry is not read")
    p_ps.add_argument("--policy", required=True, help="policy.json from `s1 policy tune`")
    p_ps.add_argument("--fit", default=None, help="fits.json from `s1 fit`, needed for a policy tuned with --use-calib: the records are calibrated in memory from their raw probabilities, and an item the fit was fitted on is refused (exit 2)")
    p_ps.add_argument("--states", required=True, help="local-only states JSONL, as for `s1 labelaudit sheet`; it must hold every accepted item, not only the sampled ones, so that the draw does not depend on which have a state")
    p_ps.add_argument("--questions", default=None, help="questions JSON file, to print the question's wording and option criteria on the sheet")
    p_ps.add_argument("--question", default=None, help="the policy of this question_id, when the file holds several")
    p_ps.add_argument("--model", default=None, help="the policy of this model_served, when the file holds several")
    p_ps.add_argument("--size", type=int, default=100, help="accepted decisions to review")
    p_ps.add_argument("--alpha", type=float, default=0.05, help="the bound `s1 policy estimate` reports is at confidence 1 - alpha; written into the key, so it is chosen before the answers are known")
    p_ps.add_argument("--seed", type=int, default=None, help="repeat the draw of an earlier key's seed; without it a fresh one is drawn and written into the key")
    p_ps.add_argument("-o", "--output", required=True, help="markdown review sheet to write, a new file")
    p_ps.add_argument("-k", "--key", required=True, help="secret key JSON to write, a new file; it holds System 1's answers, so keep it away from reviewers")
    p_pe = sub_pol.add_parser("estimate", help="(beta) Bound how many of the accepted live decisions are wrong, from a finished `s1 policy sample` sheet", **_FMT)
    p_pe.add_argument("sample_sheet", metavar="sheet", help="review sheet completed by the reviewer")
    p_pe.add_argument("--key", required=True, help="secret key JSON from `s1 policy sample`")
    p_pe.add_argument("--allow-unverified-sheet", action="store_true", help=_H_UNVERIFIED)
    p_pol.set_defaults(func=_cmd_policy)

    # slice
    p_sl = sub.add_parser("slice", help="Answerability decomposition & BH-FDR error slice mining", **_FMT)
    sub_sl = p_sl.add_subparsers(dest="slice_cmd", required=True)
    p_sa = sub_sl.add_parser("answerable", help="Slice metrics vs majority & blind null, per (question, model, primitive) group", **_FMT)
    p_sa.add_argument("records", help=_H_RECORDS)
    p_sa.add_argument("--features", default=None, help="features JSONL tagging each item with a `slice`; untagged items fall in `default`")
    p_sa.add_argument("--question", default=None, help=_H_QUESTION)
    p_sa.add_argument("--model", default=None, help=_H_MODEL)
    p_sa.add_argument("--min-n", type=int, default=10, help="slices with fewer items are reported but never marked answerable")
    p_sa.add_argument("--use-calib", action="store_true", help=_H_USE_CALIB_SLICE)
    p_sm = sub_sl.add_parser("mine", help="Mine high-error feature slices with BH-FDR control, per (question, model, primitive) group", **_FMT)
    p_sm.add_argument("records", help=_H_RECORDS)
    p_sm.add_argument("--features", required=True, help="features JSONL with pre-declared per-item feature tags")
    p_sm.add_argument("--question", default=None, help=_H_QUESTION)
    p_sm.add_argument("--model", default=None, help=_H_MODEL)
    p_sm.add_argument("--fdr-q", type=float, default=0.10, help="Benjamini-Hochberg false discovery rate")
    p_sm.add_argument("--min-support", type=int, default=5, help="minimum items in a feature slice to test it")
    p_sm.add_argument("--use-calib", action="store_true", help=_H_USE_CALIB_SLICE)
    p_sl.set_defaults(func=_cmd_slice)

    # labelaudit
    p_la = sub.add_parser("labelaudit", help="Out-of-fold label disagreement & blind review sheets", **_FMT)
    sub_la = p_la.add_subparsers(dest="la_cmd", required=True)
    p_lar = sub_la.add_parser("rank", help="Rank candidate label errors: labels the model disagrees with, the less likely it finds them the higher their score", **_FMT)
    p_lar.add_argument("records", help=_H_RECORDS)
    p_lar.add_argument("--fit", default=None, help=f"{_H_FIT_IN}; each record is ranked on its own group's calibrated distribution (temperature, platt or isotonic), and a record whose group has no fit is refused")
    p_lar.add_argument("--top", type=int, default=20, help="candidates to print")
    p_lar.add_argument("--balance", action=argparse.BooleanOptionalAction, default=None, help=_H_BALANCE)
    p_lar.add_argument("--question", default=None, help=_H_QUESTION)
    p_lar.add_argument("--model", default=None, help=_H_MODEL)
    p_las = sub_la.add_parser("sheet", help="Generate blinded markdown review sheet + secret key", **_FMT)
    p_las.add_argument("records", help=_H_RECORDS)
    p_las.add_argument("--states", required=True, help="local-only states JSONL (`dataset`, `item_id`, `state`; no `dataset` means \"default\", as for `s1 probe`) to show reviewers; never written to records")
    p_las.add_argument("--fit", default=None, help=f"{_H_FIT_IN}; each record is ranked on its own group's calibrated distribution (temperature, platt or isotonic), and a record whose group has no fit is refused")
    p_las.add_argument("-o", "--output", required=True, help="markdown review sheet to write, a new file")
    p_las.add_argument("-k", "--key", required=True, help="secret answer key JSON to write, a new file; keep it away from reviewers")
    p_las.add_argument("--top", type=int, default=10, help="flagged candidates on the sheet")
    p_las.add_argument("--controls", type=int, default=5, help="control items drawn at random from the items not flagged, to measure how often the reviewer disagrees with those labels")
    p_las.add_argument("--balance", action=argparse.BooleanOptionalAction, default=None, help=_H_BALANCE)
    p_las.add_argument("--options", default=None, help="comma-separated answer options shown to reviewers, in this order (default: the question's classes, `True,False` for noul); they must be exactly those classes")
    p_las.add_argument("--question", default=None, help=f"{_H_QUESTION}; required when the records hold more than one question, since a sheet asks one")
    p_las.add_argument("--model", default=None, help=_H_MODEL)
    p_las.add_argument("--questions", default=None, help="questions JSON file, as `s1 probe` reads it, to print the question's wording and option criteria on the sheet")
    p_las.add_argument("--seed", type=int, default=0, help="shuffle seed")
    p_lae = sub_la.add_parser("estimate", help="Score completed blind sheet against secret key", **_FMT)
    p_lae.add_argument("sheet", help="review sheet completed by the reviewer")
    p_lae.add_argument("--key", required=True, help="secret key JSON from `s1 labelaudit sheet`")
    p_lae.add_argument("--allow-unverified-sheet", action="store_true", help=_H_UNVERIFIED)
    p_lap = sub_la.add_parser(
        "patch",
        help="Apply a finished blind review to the records' labels: where the reviewer answered otherwise than the label, the item's labeled records take the answer",
        **_FMT,
    )
    p_lap.add_argument("records", help=f"the records the sheet was built from: {_H_RECORDS}")
    p_lap.add_argument("--sheet", required=True, help="review sheet completed by the reviewer")
    p_lap.add_argument("--key", required=True, help="secret key JSON from `s1 labelaudit sheet`")
    p_lap.add_argument("--allow-unverified-sheet", action="store_true", help=_H_UNVERIFIED)
    p_lap.add_argument(
        "-o",
        "--output",
        required=True,
        help="records JSONL to write, every input row with corrected labels; item `state` is never written (safe-v1). Fits and policies made from the old labels are not changed, nor is a row's `calib`: after a new `s1 fit`, run `s1 apply` with it before `s1 policy tune --use-calib`",
    )
    _h = (
        "(beta) Apply reviews made in a Langfuse annotation queue to the records' labels: a score `s1.<question_id>.label` "
        "on an exported observation is the reviewer's answer. Reads files only; fetching the scores is yours"
    )
    p_lal = sub_la.add_parser("pull", help=_h, description=_h, **_FMT)
    p_lal.add_argument("records", help=f"the records the export was made from: {_H_RECORDS}")
    p_lal.add_argument("--export", required=True, help="the `s1 export langfuse` file whose observations were reviewed")
    p_lal.add_argument(
        "--scores",
        required=True,
        help="Langfuse scores: a Scores API v3 response (GET /api/public/v3/scores?name=s1.<question_id>.label&fields=subject) or a JSON list of its rows, pages joined. Scores of other names, and label scores on observations the export does not hold, are left out",
    )
    p_lal.add_argument(
        "-o",
        "--output",
        required=True,
        help="records JSONL to write, every input row with corrected labels; item `state` is never written (safe-v1). Fits and policies made from the old labels are not changed, nor is a row's `calib`: after a new `s1 fit`, run `s1 apply` with it before `s1 policy tune --use-calib`",
    )
    p_la.set_defaults(func=_cmd_labelaudit)

    # compare
    p_cmp = sub.add_parser("compare", help="Multi-backend shadow comparison (McNemar-Holm)", **_FMT)
    p_cmp.add_argument("primary", help=f"primary backend {_H_RECORDS}")
    p_cmp.add_argument("shadow", help=f"shadow backend {_H_RECORDS} on the same items")
    p_cmp.add_argument(
        "--training-manifest",
        action="append",
        help="training manifest from `s1 trainset export`, repeatable: refuse (exit 2) a compared pair in which a side's model trained on the item",
    )
    p_cmp.add_argument(
        "--training-run",
        action="append",
        help="(beta) training-run record from `s1 trainset record`, repeatable: each question's report gains `primary_trainrun_id` and "
        "`shadow_trainrun_id`, the run that produced that side's model (null when no record names it). A record whose checkpoint answered no record in either file exits 1",
    )
    p_cmp.set_defaults(func=_cmd_compare)

    # promote
    p_pro = sub.add_parser(
        "promote",
        help="Promotion check for a fine-tuned candidate: compare, drift, fit, apply and policy tune in one run, with its training manifest on every step that takes one",
        **_FMT,
    )
    p_pro.add_argument("--current", required=True, help=f"the model in place, answering the candidate's evaluation items: {_H_RECORDS}")
    p_pro.add_argument("--cal", required=True, help=f"the candidate's calibration fold, which the fit is fitted on: {_H_RECORDS}")
    p_pro.add_argument("--eval", required=True, help=f"the candidate's evaluation fold, which is compared, calibrated and tuned on: {_H_RECORDS}")
    p_pro.add_argument(
        "--training-manifest",
        action="append",
        required=True,
        help="training manifest from `s1 trainset export`, repeatable; one must be for the candidate. A step exits 2 on an item its model trained on",
    )
    p_pro.add_argument("--training-run", action="append", help="(beta) training-run record from `s1 trainset record`, repeatable: its `trainrun_id` goes into the report and policy.json, as `s1 compare` and `s1 policy tune` write it")
    p_pro.add_argument(
        "-o",
        "--output",
        required=True,
        help="directory to write fits.json, candidate_eval_calibrated.jsonl, policy.json and promotion.json (the printed report) into, each a new file; created if missing",
    )
    p_pro.add_argument("--method", choices=["temperature", "platt", "isotonic"], default="temperature", help="calibration map for `s1 fit`; platt and isotonic are noul-only")
    p_pro.add_argument("--min-n", type=int, default=30, help="as `s1 fit --min-n`: smaller groups are fitted with a small-sample warning")
    _add_tune_options(p_pro)
    p_pro.set_defaults(func=_cmd_promote)

    # trainset
    _h = "(beta) Training sets for an external trainer, which these commands never start"
    p_ts = sub.add_parser("trainset", help=_h, description=_h, **_FMT)
    sub_ts = p_ts.add_subparsers(dest="trainset_cmd", required=True)
    p_tse = sub_ts.add_parser("export", help="Write the items and labels a checkpoint will train on (ids only, no state or wording)", **_FMT)
    p_tse.add_argument("records", help=_H_RECORDS)
    p_tse.add_argument("-o", "--output", required=True, help="training manifest to write")
    p_tse.add_argument("--split", required=True, help="the `split` to train on; the other splits stay for fitting and evaluation")
    p_tse.add_argument("--checkpoint", required=True, help="the name the new checkpoint will answer under in `s1 probe --model`; unique per checkpoint")
    p_tse.add_argument("--parent", default=None, help="manifest of the checkpoint this one starts from, whose trained items it inherits")
    p_tse.set_defaults(func=_cmd_trainset)
    p_tsr = sub_ts.add_parser(
        "record",
        help="Record a finished training run: digests, a data-vs-manifest check and the trainer's numbers (no state, labels or wording)",
        **_FMT,
    )
    p_tsr.add_argument("manifest", help="training manifest from `s1 trainset export` that the run trained on")
    p_tsr.add_argument("-o", "--output", required=True, help="s1-trainrun/1 record to write")
    p_tsr.add_argument(
        "--data",
        required=True,
        help="JSONL file the trainer read; each row names its item by `item_id` (and `dataset`). Exit 2 if it holds an item the manifest does not list, 1 if a listed item has no row",
    )
    p_tsr.add_argument("--weights", action="append", required=True, help="a weights file the run wrote (adapter, head, model), recorded by name and SHA-256; repeatable")
    p_tsr.add_argument("--trainer", default=None, help="JSON object of trainer settings (strings, numbers, booleans, null; flatten nested ones); none may be named `state`, and keep paths and text out")
    p_tsr.add_argument("--summary", default=None, help="JSON object of summary metrics, such as wall_seconds, peak memory or a temperature the trainer kept; none may be named `state`")
    p_tsr.add_argument("--steps", default=None, help="JSONL of per-step metrics: an increasing integer `step` and other finite numbers (`epoch`, `loss`, ...)")
    p_tsr.add_argument("--parent-run", default=None, help="record of the run this checkpoint started from, from `s1 trainset record`")
    p_tsr.set_defaults(func=_cmd_trainset_record)

    # judge
    p_jdg = sub.add_parser("judge", help="Rubric judge agreement & weighted kappa audit", **_FMT)
    sub_jdg = p_jdg.add_subparsers(dest="judge_cmd", required=True)
    p_ja = sub_jdg.add_parser("audit", help="Compute exact, within-1, weighted kappa, and bias", **_FMT)
    p_ja.add_argument("grades", help="JSONL rows with integer `judge` and `human` grades from 0 to 1000 and an optional string `criterion`")
    p_ja.add_argument("--pass-level", type=int, default=3, help="grade at or above which an item counts as passing, for pass/fail agreement")
    p_jdg.set_defaults(func=_cmd_judge)

    # drift
    p_drf = sub.add_parser("drift", help="Score distribution (PSI, Kolmogorov-Smirnov), quantile, and model_served drift detector", **_FMT)
    p_drf.add_argument("reference", help=f"baseline {_H_RECORDS}; its labels, if any, are read for `accuracy_drop` alone, which changes no status")
    p_drf.add_argument("current", help=f"current/canary {_H_RECORDS}")
    p_drf.add_argument("--policy", default=None, help=f"{_H_POLICY_IN}; enables escalation-rate drift")
    p_drf.add_argument("--bins", type=int, default=10, help="histogram bins for PSI and Jensen-Shannon; the Kolmogorov-Smirnov test uses none")
    p_drf_dist = p_drf.add_mutually_exclusive_group()
    p_drf_dist.add_argument("--calibrated", action="store_true", help="compare calibrated probabilities (PSI, Kolmogorov-Smirnov, JS divergence, quantiles, entropy) and report each side's expected accuracy (`expected_accuracy_ref` / `expected_accuracy_cur`, null without this option); every answered record in both files must carry `calib` from `s1 apply`, made by one fit per (question, model) group (or by none, for records applied before s1ops recorded it). The escalation rate always routes what each policy was tuned on")
    p_drf_dist.add_argument("--raw-only", action="store_true", help="compare raw probabilities; the default, kept for scripts written for s1ops 0.1.0")
    p_drf.add_argument("--fit", default=None, help=f"{_H_FIT_IN_MEMORY}; needs --policy or --calibrated, and the report gains a `fit` block saying what was calibrated")
    p_drf.add_argument("--allow-in-sample", action="store_true", help=_H_ALLOW_IN_SAMPLE)
    p_drf.add_argument("--fail-on-critical", action="store_true", help="exit 4 if any question is CRITICAL")
    p_drf.set_defaults(func=_cmd_drift)

    # compile
    p_cmp = sub.add_parser("compile", help="Train one question into a small model file that runs offline on a CPU (beta)", **_FMT)
    p_cmp.add_argument("questions", help="questions JSON file, as `s1 probe` reads it")
    p_cmp.add_argument("--states", required=True, help=f"local-only labeled states JSONL, as `s1 probe` reads it (`item_id`, `state`, `label` or `labels`), at least {MIN_LABELS} labeled rows; no state is written to any output")
    p_cmp.add_argument("-o", "--output", required=True, help="compiled model to write (.s1c); it holds the policy too")
    p_cmp.add_argument("--question", default=None, help="which question to compile, by its name in the questions file or its question_id; needed when the file holds several")
    p_cmp.add_argument("--split", default=None, help="use only the --states rows with this split")
    p_cmp.add_argument("--certify-states", default=None, help="labeled states JSONL drawn at random from live traffic, every row labeled: the policy is certified on them, and none is trained on. Without it, part of --states is kept for that, and the certificate holds only for texts drawn as those were")
    p_cmp.add_argument("--unlabeled", default=None, help="more states JSONL, whose labels are not read: they help to weigh features and to know a familiar text")
    p_cmp.add_argument("--teacher", default=None, help="another model's records of this question (from `s1 probe`) on rows without a label: the new model learns from its probabilities too, and is still judged on your labels alone. Check that the other model's terms allow training on its answers")
    p_cmp.add_argument("--error-budget", type=float, default=0.05, help="largest share of accepted answers that may be wrong")
    p_cmp.add_argument("--certify", type=float, default=0.95, metavar="LEVEL", help="confidence level, from 0.5 to under 1, at which the kept labels must show the error budget holds; when they cannot, the policy escalates every answer and labels_needed says how many labels to plan for in --certify-states")
    p_cmp.add_argument("--certify-share", type=float, default=0.4, help="without --certify-states, share of the labeled --states rows kept out of training for the certificate, up to 150 / --error-budget rows (at least 2,000)")
    p_cmp.add_argument("--refuse-share", type=float, default=0.01, help="about this share of ordinary texts is refused as unfamiliar rather than answered; 0 refuses only a text with nothing to read, or far longer than any seen, and a pair of records without a field to compare")
    p_cmp.add_argument("--seed", type=int, default=None, help="repeat an earlier file, whose summary shows its seed; without it a fresh one is drawn, which the certificate relies on")
    p_cmp.add_argument("--policy-output", default=None, help="also write the policy as policy.json, for `s1 gate`, `s1 policy check` and `s1 export`")
    p_cmp.add_argument("--manifest-output", default=None, help="also write the training manifest of every item used, for --training-manifest")
    p_cmp.add_argument("--records-output", default=None, help="also write the model's records of the rows kept for the certificate, for `s1 policy check --tuned-on`")
    p_cmp.set_defaults(func=_cmd_compile)

    # combine
    p_cmb = sub.add_parser("combine", help="(beta) Merge several models' answers to one question into one answer, and certify a policy for it", **_FMT)
    sub_cmb = p_cmb.add_subparsers(dest="combine_cmd", required=True)
    p_cf = sub_cmb.add_parser("fit", help="(beta) Learn from labeled records of two or more models how to merge their answers; a random part of the items is kept out of that and certifies the policy", **_FMT)
    p_cf.add_argument("records", nargs="+", help=f"{_H_RECORDS} of two or more models on the same labeled items, in one file or several")
    p_cf.add_argument("-o", "--output", required=True, help="combined model to write (s1-combined/1 JSON)")
    p_cf.add_argument("--policy-output", required=True, help="policy.json to write for the merged model; it escalates everything when no threshold can be certified")
    p_cf.add_argument("--records-output", default=None, help="also write the merged records of the items kept for the certificate, for `s1 policy check --tuned-on`")
    p_cf.add_argument("--question", default=None, help="which question to combine, by its question_id; needed when the records hold several")
    p_cf.add_argument("--error-budget", type=float, default=0.05, help="largest share of accepted answers that may be wrong")
    p_cf.add_argument("--certify", type=float, default=0.95, metavar="LEVEL", help="confidence level, from 0.5 to under 1, at which the kept items must show the error budget holds; when they cannot, labels_needed says how many labeled items to plan for")
    p_cf.add_argument("--certify-method", choices=CERTIFY_METHODS, default="count", help="how the threshold is chosen, as in `s1 policy tune --certify-method`; decide before you look at the result")
    p_cf.add_argument("--fit-share", type=float, default=FIT_SHARE, help="share of the labeled items to learn the merge from; the rest gives the certificate")
    p_cf.add_argument("--seed", type=int, default=None, help="repeat an earlier file, whose summary shows its seed; without it a fresh one is drawn, which the certificate relies on")
    p_cf.add_argument("--training-manifest", action="append", default=None, help="training manifest of a source model, repeatable: refuse (exit 2) labeled items that model was trained on")
    p_cf.set_defaults(func=_cmd_combine)
    p_ca = sub_cmb.add_parser("apply", help="(beta) Merge the source models' records into one record for each item, which every other command reads as one model's", **_FMT)
    p_ca.add_argument("records", nargs="+", help=f"{_H_RECORDS} of the source models, in one file or several; an item the merge was learned on exits 2, a model that is no source exits 3")
    p_ca.add_argument("--combined", required=True, help="combined model from `s1 combine fit`")
    p_ca.add_argument("-o", "--output", required=True, help="merged records to write; an item without an answer from every model the merge needs is a failed record (source_missing)")
    p_ca.set_defaults(func=_cmd_combine)

    # probe
    p_prb = sub.add_parser("probe", help="Budget-guarded System 1 probe & batch runner", **_FMT)
    p_prb.add_argument("questions", help="questions JSON file")
    p_prb.add_argument("--states", required=True, help="local-only states JSONL; only state_sha256 reaches the output")
    p_prb.add_argument("-o", "--output", required=True, help="probe records JSONL to write")
    p_prb.add_argument("--ledger", required=True, help="budget journal; created if absent")
    p_prb.add_argument("--cap-usd", type=float, default=1.00, help="hard spend cap; the run stops before a call whose worst-case cost would exceed it")
    p_prb.add_argument("--model", default=None, help="model_requested sent to the backend; required for a live backend (the mock defaults to jev-1.13.0, a compiled model to its own name)")
    p_prb.add_argument("--backend", choices=["mock", "systemone", "openai", "compiled"], default="mock", help="mock: offline deterministic answers; compiled: a model file from `s1 compile`, offline and free (needs --compiled-model); systemone: live POST /v1/systemone (typesafe extra, TYPESAFE_API_KEY); openai: live POST /v1/decisions (openai extra, OPENAI_API_KEY)")
    p_prb.add_argument("--compiled-model", default=None, help="with --backend compiled, the model file from `s1 compile`; it answers only the question it was compiled for, so add --no-expand-probes for a noul. A text unlike its training texts is a failed item with the error code unfamiliar_input")
    p_prb.add_argument("--served-model", default=None, help="model_served the mock backend reports (defaults to --model); set it differently to simulate a silent upgrade")
    p_prb.add_argument("--usd-per-input-token", type=float, default=None, help="price per billable input token; required for a live backend, which reports tokens, not dollars")
    p_prb.add_argument("--base-url", default=None, help="live API root (defaults to TYPESAFE_BASE_URL or OPENAI_BASE_URL, then the SDK default)")
    p_prb.add_argument("--timeout", type=float, default=None, help="per-request timeout in seconds (defaults to the SDK's)")
    p_prb.add_argument("--max-retries", type=int, default=2, help="retries after a timeout, connection error, 408, 429 or 5xx; each attempt reserves and settles on its own")
    p_prb.add_argument("--worst-usd-per-token", type=float, default=2e-6, help="price used for each attempt's worst-case reservation")
    p_prb.add_argument("--reserve-overhead-tokens", type=float, default=None, help="tokens added to each reservation for server-side prompt overhead (default: 300 systemone, 200 openai, 0 mock; measured per request); a measured cost above the reservation stops the run")
    p_prb.add_argument("--no-expand-probes", action="store_true", help="send only the questions as written, without twin and inverse probes")
    p_prb.add_argument("--fan-out", action="store_true", help="ask each state's questions in one request (systemone: up to 32, openai: up to 400 per request), reserved and settled once per request; needs --no-expand-probes. Answers asked together can differ slightly from answers asked alone, so probe the way production asks")
    p_prb.set_defaults(func=_cmd_probe)

    # gate
    p_gte = sub.add_parser("gate", help="Evaluate runtime DecisionGate on a live System 1 output", **_FMT)
    p_gte.add_argument("policy", help=_H_POLICY_IN)
    p_gte.add_argument("--fit", default=None, help=f"{_H_FIT_IN}; calibrates --p or --probs; required when the policy was compiled with --use-calib, and must be the fit it was tuned through")
    p_gte.add_argument("--question", required=True, help="question_id of the live call")
    p_gte.add_argument("--model", required=True, help="model_served of the live call; a mismatch with the policy exits 3")
    p_gte_answer = p_gte.add_mutually_exclusive_group(required=True)
    p_gte_answer.add_argument("--p", type=float, default=None, help="raw noul probability returned by the model")
    p_gte_answer.add_argument(
        "--probs",
        default=None,
        help='raw choice or score probabilities as a JSON object, e.g. \'{"A": 0.7, "B": 0.3}\' or \'{"0": 0.1, "1": 0.9}\'',
    )
    p_gte.add_argument("--expected-sha256", default=None, help="expected policy_sha256; a mismatch exits 1")
    p_gte.set_defaults(func=_cmd_gate)

    # export
    p_exp = sub.add_parser("export", help="Safe-v1 exporters for Langfuse and Arize Phoenix", **_FMT)
    sub_exp = p_exp.add_subparsers(dest="export_cmd", required=True)
    p_el = sub_exp.add_parser("langfuse", help="Export safe-v1 Langfuse Dataset Run & Scores", **_FMT)
    p_el.add_argument("records", help=_H_RECORDS)
    p_el.add_argument("-o", "--output", required=True, help="Langfuse export JSON to write")
    p_el.add_argument("--policy", default=None, help=f"{_H_POLICY_IN}; routes each record with the compiled threshold or band instead of a fixed 0.5")
    p_el.add_argument("--fit", default=None, help=f"{_H_FIT_IN_MEMORY}; the printed summary gains a `fit` block saying what was calibrated")
    p_el.add_argument("--allow-in-sample", action="store_true", help=_H_ALLOW_IN_SAMPLE)
    p_el.add_argument("--run-name", default="s1ops-eval", help="dataset run name")
    p_el.add_argument(
        "--training-run",
        action="append",
        help="(beta) training-run record from `s1 trainset record`, repeatable: the export gains `training_runs`, each record as written "
        "(digests, counts, trainer settings and metrics), and `metadata.trainrun_id` on every observation its checkpoint answered. "
        "A record whose checkpoint answered no input record exits 1",
    )
    p_ep = sub_exp.add_parser("phoenix", help="Export safe-v1 OpenInference spans JSONL", **_FMT)
    p_ep.add_argument("records", help=_H_RECORDS)
    p_ep.add_argument("-o", "--output", required=True, help="OpenInference spans JSONL to write")
    p_ep.add_argument("--policy", default=None, help=f"{_H_POLICY_IN}; routes with the compiled threshold or band and adds s1.policy_sha256, s1.threshold, s1.band_lo, s1.band_hi")
    p_ep.add_argument("--fit", default=None, help=f"{_H_FIT_IN_MEMORY}; the printed summary gains a `fit` block saying what was calibrated")
    p_ep.add_argument("--allow-in-sample", action="store_true", help=_H_ALLOW_IN_SAMPLE)
    p_ep.add_argument("--run-name", default="s1ops-eval", help="run name attribute")
    p_exp.set_defaults(func=_cmd_export)

    # ledger
    p_led = sub.add_parser("ledger", help="Reserve-then-settle budget ledger operations", **_FMT)
    sub_led = p_led.add_subparsers(dest="ledger_cmd", required=True)
    p_ls = sub_led.add_parser("status", help="Inspect ledger USD balances", **_FMT)
    p_ls.add_argument("path", help="ledger journal")
    p_lm = sub_led.add_parser("migrate", help="Migrate legacy ledger to reserve/settle journal", **_FMT)
    p_lm.add_argument("path", help="legacy ledger")
    p_lm.add_argument("-o", "--output", required=True, help="new journal to create; must not exist")
    p_lm.add_argument("--acknowledge-lost-reservations", action="store_true", help="required: a legacy ledger cannot show reservations lost before migration")
    p_lr = sub_led.add_parser("recover", help="Recover journal from trailing partial write", **_FMT)
    p_lr.add_argument("path", help="journal with a partial trailing write")
    p_lr.add_argument("-o", "--output", required=True, help="recovered journal to write")
    p_led.set_defaults(func=_cmd_ledger)

    # project
    _h = "(beta) Keep a registry of projects: named workspace directories"
    p_proj = sub.add_parser("project", help=_h, description=_h, **_FMT)
    sub_proj = p_proj.add_subparsers(dest="project_cmd", required=True)
    db_help = "project registry made by `s1 project init`"
    p_pi = sub_proj.add_parser("init", help="Create an empty project registry", **_FMT)
    p_pi.add_argument("new_db", metavar="FILE", help="registry file to create; must not exist")
    p_pa = sub_proj.add_parser("add", help="Register a workspace directory as a project", **_FMT)
    p_pa.add_argument("slug", help="the project's id on the command line: 1-63 of a-z, 0-9 and '-', starting with a letter or digit")
    p_pa.add_argument("--workspace", required=True, help="the project's workspace directory (stored as an absolute path)")
    p_pa.add_argument("--name", default=None, help="display name: 1-80 characters, no leading or trailing space, no control, bidirectional-control or line-separator character (default: the slug)")
    p_pa.add_argument("--db", required=True, help=db_help)
    p_pl = sub_proj.add_parser("list", help="List the registered projects", **_FMT)
    p_pl.add_argument("--db", required=True, help=db_help)
    p_pr = sub_proj.add_parser("rename", help="Change a project's display name (its slug and directory stay)", **_FMT)
    p_pr.add_argument("slug", help="the project to rename")
    p_pr.add_argument("name", help="the new display name, by the same rule as `add --name`")
    p_pr.add_argument("--db", required=True, help=db_help)
    p_prm = sub_proj.add_parser("remove", help="Remove a project's registration; its directory is not touched", **_FMT)
    p_prm.add_argument("slug", help="the project to remove")
    p_prm.add_argument("--db", required=True, help=db_help)
    p_proj.set_defaults(func=_cmd_project)

    # demo
    p_demo = sub.add_parser("demo", help="Write a seeded synthetic demo workspace", **_FMT)
    p_demo.add_argument("out_dir", help="directory to create, or an existing empty one")
    p_demo.add_argument("--seed", type=int, default=42, help="random seed for the generated data")
    p_demo.set_defaults(func=_cmd_demo)

    share = sub.add_parser("share", help="(beta) preview or explicitly share one aggregate quality report", **_FMT)
    share.add_argument("action", choices=["preview", "send", "status", "revoke"], help="preview offline, send one approved report, check status or revoke")
    share.add_argument("source", nargs="?", help="records JSONL for preview or send")
    share.add_argument("--origin", required=True, help="trusted service HTTPS origin")
    share.add_argument("--org", required=True, help="destination organization slug")
    share.add_argument("--project", required=True, help="destination project slug")
    share.add_argument("--approve", help="approval fingerprint from the reviewed preview")
    share.add_argument("--token-file", help="separate access token file, never a command-line token")
    share.set_defaults(func=_cmd_share)

    recovery = sub.add_parser("store", help="Back up, verify or restore a live monitor database", **_FMT)
    actions = recovery.add_subparsers(dest="store_action", required=True)
    for action, help_text in (
        ("backup", "Snapshot an existing store without upgrading it"),
        ("verify", "Check a named snapshot and show its revision and record count"),
        ("restore", "Restore a verified snapshot into a new directory"),
    ):
        command = actions.add_parser(action, help=help_text, description=help_text, **_FMT)
        command.add_argument("store_source", metavar="STORE_DIR" if action == "backup" else "SNAPSHOT",
                             help="existing monitor directory" if action == "backup" else "snapshot with its original filename")
        if action != "verify":
            command.add_argument("store_destination", metavar="BACKUP_DIR" if action == "backup" else "NEW_DIR",
                                 help="local backup directory" if action == "backup" else "new directory to create")
        command.set_defaults(func=_cmd_store)

    # web
    _h = "(beta) Launch local System 1 LLMOps Web Workbench (127.0.0.1)"
    p_web = sub.add_parser("web", help=_h, description=_h, **_FMT)
    p_web.add_argument("--workspace", default=None, help="directory holding records.jsonl, fits.json, policy.json, ... (default: .)")
    p_web.add_argument("--demo", action="store_true", help="try a temporary synthetic workspace and review sheet on loopback, removed on exit (no file or registry arguments)")
    p_web.add_argument("--monitor", action="store_true", help="run the live monitor (CSV/JSONL imports and reports) in a dedicated writable authenticated workspace")
    p_web.add_argument("--sharing-config", help="owner-only reporting config for one authenticated bridge workspace. No automatic consent.")
    p_web.add_argument("--bridge-key-file", help="Docker only: protect every route with a mounted key outside /data. "
                       "Requires --host 0.0.0.0. Publish the port to 127.0.0.1 only.")
    p_web.add_argument("--host", default="127.0.0.1", help="bind address")
    p_web.add_argument("--port", type=int, help="bind port (default: 8765, or 0 for --demo). Use 0 to choose an available port")
    p_web.add_argument(
        "--sheet",
        default=None,
        help="review sheet from `s1 labelaudit sheet` to answer in the Review view; it holds state text, so it is served "
        "locally (loopback or authenticated Docker bridge), and never looked for in the workspace",
    )
    p_web.add_argument(
        "--db",
        default=None,
        help="project registry made by `s1 project init`: serve every registered project under /p/<id>/ instead of one "
        "workspace, and a list that adds, renames and removes projects, locally (loopback or authenticated Docker bridge); takes neither --workspace, --sheet nor a file flag (--records, --fit, --policy, --canary)",
    )
    _relative = "relative to the current directory, not --workspace"
    p_web.add_argument("--records", default=None, help=f"records file to serve instead of the workspace's records.jsonl ({_relative})")
    p_web.add_argument("--fit", default=None, help=f"fits file to serve instead of the workspace's fits.json ({_relative})")
    p_web.add_argument("--policy", default=None, help=f"policy file to serve instead of the workspace's policy.json ({_relative})")
    p_web.add_argument(
        "--canary",
        default=None,
        help=f"current records for the Drift view instead of the workspace's records_canary.jsonl ({_relative})",
    )
    p_web.set_defaults(func=_cmd_web)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    debug = bool(os.environ.get("S1_DEBUG"))
    try:
        _check_inputs(args)
        return int(args.func(args))
    except Exception as e:
        failure = _failure(e)
        if failure is None or (debug and not isinstance(e, CliError)):
            raise
        return _fail(*failure)


def command_words(e: Exception, message: str | None = None) -> str:
    """The message of a library exception (or its end, `message`) with its advice in the commands' words."""
    return reworded(str(e) if message is None else message, e, _ADVICE)


def _failure(e: Exception, advice: Mapping[str, str] = _ADVICE) -> tuple[str, int] | None:
    """The message and exit code of an exception a command may raise; `None` for any other, which is a bug.
    `advice` words what the SDK's message says to do."""
    if isinstance(e, CliError):
        return str(e), e.code
    if isinstance(e, ModelServedMismatchError):
        return str(e), EXIT_MODEL_MISMATCH
    if isinstance(e, FitApplyError):
        return reworded(str(e), e, advice), _FIT_APPLY_EXIT[e.kind]
    if isinstance(e, (TrainedItemError, HeldOutItemError)):  # each a ValueError: before that branch
        return reworded(str(e), e, advice), EXIT_IN_SAMPLE
    if isinstance(e, OSError):
        return _os_error_message(e), EXIT_ERROR
    # ValueError covers RecordError, FitError, LedgerCorrupt and json.JSONDecodeError.
    if isinstance(e, (ValueError, PolicyIntegrityError, BudgetExceeded)):
        return reworded(str(e), e, advice), EXIT_ERROR
    return None


def _silence_stdout() -> None:
    """Close and drop the stream, so neither shutdown nor its finalizer has a flush left to fail on."""
    stream, sys.stdout = sys.stdout, None
    try:
        stream.close()
    except (OSError, ValueError):  # the failed flush, once more; the stream is closed regardless
        pass


def _flushed(code: int) -> int:
    """Write what was printed while the exit code can still be chosen. The first failure stands."""
    try:
        if sys.stdout is not None:
            sys.stdout.flush()
    except BrokenPipeError:  # the reader left early, as `| head` does: not this command's failure
        _silence_stdout()
    except OSError as e:
        _silence_stdout()
        if code == EXIT_OK:
            return _fail(_os_error_message(e))
    return code


def console_main() -> None:
    """The `s1` and `s1ops` commands: `main`, plus what only a process's owner may do to its stdout and warnings."""
    # `drift.ks_test`: SciPy says so when it approximates a p, and stderr carries error lines only.
    warnings.filterwarnings("ignore", message="ks_2samp: Exact calculation unsuccessful", category=RuntimeWarning)
    token = _HELP_COLUMNS.set(shutil.get_terminal_size().columns)
    try:
        try:
            code = main()
        except SystemExit as e:  # argparse: `-h`, `--version`, or a usage error
            code = int(e.code or EXIT_OK)
        except BaseException:  # a traceback is still exit 1, not 120
            _flushed(EXIT_ERROR)
            raise
        sys.exit(_flushed(code))
    finally:
        _HELP_COLUMNS.reset(token)


if __name__ == "__main__":
    console_main()

