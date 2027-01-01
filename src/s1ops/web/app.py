"""FastAPI Local Web Workbench for s1ops.

Serves an interactive System 1 LLMOps console on `127.0.0.1`, an Overview and eight views:
1. Calibration & Noise Floor Explorer (Reliability SVG + ECE Floor + Tie-Mass)
2. Threshold & Escalation Band Simulator (Interactive band_lo / band_hi sliders + Pareto)
3. Question Lint & Probe Coherence Inspector (JL000-JL060 + Noul/Choice & Inverse gap)
4. Slice & Blind Label Audit Studio (BH-FDR error slices + Disagreement ranker)
5. Multi-Backend Shadow Compare & Judge Audit (McNemar-Holm + Weighted Kappa)
6. Distribution & Model Drift Monitor (PSI + JSD + silent `model_served` upgrade)
7. Checkpoints & Training Runs (manifests, `s1-trainrun/1` records, trained items among the records)
8. Review (answering a blind review sheet from `s1 labelaudit sheet`, given as `s1 web --sheet`)

`GET /api/sheet` is the one response that carries state text, so file-backed sheets require loopback or the authenticated bridge. The container demo serves only a synthetic snapshot.
"""

from __future__ import annotations

import errno
import fnmatch
import hashlib
import inspect
import json
import os
import re
import shlex
import stat
import sys
from pathlib import Path
from collections.abc import Sequence
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request

from s1ops.web.bridge import authenticated
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.requests import HTTPConnection

from s1ops import __version__
from s1ops.contracts._validation import UNDECODABLE
from s1ops.contracts.records import GroupKey, Record, _row_surrogate_problem, has_calib, read_records, select, surrogate_problem
from s1ops.contracts.schemas import PolicyEntry, load_policies
from s1ops.eval.audit import audit_group
from s1ops.eval.compare import CompareInputError, compare_records
from s1ops.eval.judge import agreement as judge_agreement
from s1ops.eval.judge import by_criterion as judge_by_criterion
from s1ops.eval.judge import grade_row_problem
from s1ops.eval.metrics import reliability_counts, reliability_points, routed_confidence
from s1ops.improve.calibrate import fit_for, fitted_items, load_fits, transform
from s1ops.improve.checkpoints import checkpoints_report
from s1ops.improve.labelaudit import LabelAuditInputError, default_balance, rank_with_skips, read_sheet
from s1ops.improve.policy import (
    Band,
    CalibInputError,
    DevRecord,
    Prices,
    choose,
    evaluate as evaluate_band,
    grid as band_grid,
    pareto,
    select_threshold,
    sweep,
    threshold_curve,
    tuned_fit_sha256,
    tuned_rows,
)
from s1ops.improve.promotion import load_promotion
from s1ops.improve.slices import mine_error_slices, parse_feature_rows, slice_inputs_by_group, slice_report, wilson
from s1ops.improve.trainrun import TrainRunError, load_trainrun, runs_by_checkpoint
from s1ops.improve.trainset import load_manifest_hashed
from s1ops.improve.tune import ERROR_BUDGET
from s1ops.lint.lint import ProbeInputError, audit_probe, lint_path
from s1ops.lint.rules import RULES
from s1ops.monitor.drift import DriftInputError, audit_drift, score_histograms
from s1ops.runtime.routing import RoutingInputError
from s1ops.web.page import page_response
from s1ops.web.security import SecurityHeaders


STATIC_DIR = Path(__file__).parent / "static"
SLICE_MIN_N = 10
"""Slices with fewer items are reported but never answerable (`/api/slices`, `s1 slice answerable --min-n`'s default is 10 too)."""

SLICE_MIN_SUPPORT = 5
"""A feature carried by fewer items is not tested (`/api/slices`, `s1 slice mine --min-support`'s default is 5 too)."""

JUDGE_PASS_LEVEL = 3
"""The grade from which a judged item passes (`/api/compare`'s pass/fail agreement; the page's caption states it)."""
CURVE_COST_ERROR = float(inspect.signature(threshold_curve).parameters["c_error"].default)
CURVE_DELEGATE_ACCURACY = float(inspect.signature(threshold_curve).parameters["delegate_accuracy"].default)
"""`threshold_curve`'s own error cost and System 2 accuracy: the simulator passes them and serves them
(`display.costs`), so the page states the numbers `cost_per_1k_usd` was computed with."""
MANIFEST_PATTERN = "training_manifest*.json"
TRAINRUN_PATTERN = "trainrun*.json"
"""The workspace files the checkpoint view reads: README's `training_manifest.json` and `trainrun.json`,
and, for more than one checkpoint, any name that starts and ends the same (`trainrun-tickets-r2.json`)."""
PROMOTION_PATTERN = "promotion*.json"
PROMOTION_DIR_PATTERN = "promotion*"
"""The `s1 promote` reports the checkpoint view reads: a file named like `promotion.json` in the
workspace folder, or the `promotion.json` that `s1 promote -o promotion/` (README's example) writes
into a folder named like `promotion` (`promotion-tickets-r2/`)."""

LOOPBACK_CLIENTS = ("127.0.0.1", "::1")
_LOOPBACK_HOST = re.compile(r"(?:127\.0\.0\.1|localhost)(?::([0-9]{1,5}))?", re.ASCII | re.IGNORECASE)
SHEET_REFUSED = (
    "the review sheet is served to this computer only: a loopback client address, a Host of "
    "127.0.0.1 or localhost, and no proxy headers"
)
NO_STORE = {"Cache-Control": "no-store"}


def _proxied(name: str) -> bool:
    return name in ("forwarded", "via", "x-real-ip") or name.startswith("x-forwarded-")


def loopback_request_allowed(request: HTTPConnection) -> bool:
    """Whether a request is this computer's own: from a loopback address, with exactly one Host header
    naming 127.0.0.1 or localhost (a DNS-rebound name does not; an IPv6 authority is refused too), and
    no header a proxy adds. It guards the review sheet, which holds state text, and everything `s1 web
    --db` serves (`web/projects.py`). A local proxy that strips every such header and rewrites Host
    cannot be told from a local client: the app has no authentication."""
    if request.client is None or request.client.host not in LOOPBACK_CLIENTS:
        return False
    return _local_authority(request)


def _local_authority(request: HTTPConnection) -> bool:
    hosts = request.headers.getlist("host")
    if len(hosts) != 1:
        return False
    found = _LOOPBACK_HOST.fullmatch(hosts[0])
    if found is None or (found.group(1) is not None and not 1 <= int(found.group(1)) <= 65535):
        return False
    return not any(_proxied(name.lower()) for name in request.headers.keys())


sheet_request_allowed = loopback_request_allowed
"""The rule under the name it had while the sheet was its only user."""


def _decoded(raw: bytes) -> str:
    """A review sheet's bytes as `Path.read_text(encoding="utf-8")` reads them (the CLI's reader):
    universal newlines, and invalid UTF-8 a `ValueError` with the CLI's wording. A leading byte-order
    mark, which an editor may add on saving, is dropped: `estimate` reads past it (its answers are
    under `## <n>`), while the title must be the sheet's first line."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"not valid UTF-8: {e}") from None
    return text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


COMMUNITY_IMAGE = "ghcr.io/memtomem/s1ops-community"
CONTAINER_MOUNT = "/data"


def _in_container() -> bool:
    """Whether this process runs in a Docker or Podman container (their marker files)."""
    return os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv")


def _absolute(path: str | Path) -> str:
    """`path` as an absolute path a shell opens as the server does. `os.path.abspath` and `cd` both
    drop a `..` as text; after a symbolic link that is another folder, so there the links are followed."""
    folded = os.path.abspath(path)
    if ".." not in Path(path).parts:
        return folded
    try:
        if os.path.samefile(folded, path):
            return folded
    except OSError:
        pass
    return os.path.realpath(path)


def _under_mount(path: str | Path) -> bool:
    """Whether `path` is under `/data` as it is written, which is how the new container opens it, and
    with its links followed, since one that leaves the mount leads nowhere there."""
    written = os.path.commonpath([_absolute(path), CONTAINER_MOUNT]) == CONTAINER_MOUNT
    real = os.path.realpath(CONTAINER_MOUNT)
    return written and os.path.commonpath([os.path.realpath(path), real]) == real


def container_tune_command(command: str | None, workspace: str | Path, records: str | Path | None = None) -> str | None:
    """`command` (a `tune_command`) as one `docker run` line for the host's POSIX shell, for a server
    that runs in a container with its workspace, and its records file when one is named, at or under
    `/data`, where the guides mount it; `None` anywhere else, since the host folder of another mount
    point cannot be named. Also `None` for a command holding a control character (a model name may):
    quoting keeps one from the shell that parses the line, not from the terminal it is pasted into.
    The line is run from the host folder mounted at `/data`, mounts it writable (the command writes
    a policy file) with no network, and names this version's public image."""
    if command is None or not _in_container() or not _under_mount(workspace):
        return None
    if records is not None and not _under_mount(records):
        return None
    if any(not ch.isprintable() for ch in command):
        return None
    return (
        'docker run --rm --network none --user "$(id -u):$(id -g)" '
        f'-v "$PWD:{CONTAINER_MOUNT}" {_public_image()} sh -c {shlex.quote(command)}'
    )


def _public_image() -> str:
    return f"{COMMUNITY_IMAGE}:{__version__}"


def container_shell_command(workspace: str | Path) -> str | None:
    """One line for the host's shell that opens a shell of this version's image in `workspace`, for a
    server that runs in a container with it at or under `/data`; `None` anywhere else, or when the
    path holds a control character (see `container_tune_command`). Run from the folder mounted there."""
    where = _absolute(workspace)
    if not _in_container() or not _under_mount(where) or not where.isprintable():
        return None
    return (
        'docker run --rm -it --network none --user "$(id -u):$(id -g)" '
        f'-v "$PWD:{CONTAINER_MOUNT}" -w {shlex.quote(where)} {_public_image()} sh'
    )


def setup_display(workspace: str | Path) -> dict[str, str | None]:
    """What the overview's setup guide names: this version on PyPI, its public image, and, in a
    container, the host lines for a shell in the workspace, a sample workspace that is kept and a temporary one.
    They follow the running build, so the page holds no version a release would have to edit."""
    demo = (
        'docker run --rm --network none --user "$(id -u):$(id -g)" '
        f'-v "$PWD:{CONTAINER_MOUNT}" {_public_image()} s1 demo s1-demo'
    )
    return {
        "package": f"s1ops=={__version__}",
        "image": _public_image(),
        "shell_command": container_shell_command(workspace),
        "demo_command": demo if _in_container() else None,
        "try_command": f"docker run --rm -p 127.0.0.1:28765:8765 {_public_image()}" if _in_container() else None,
    }


def tuned_policy_name(question_id: str, model_served: str, primitive: str | None = None) -> str:
    """The file `tune_command` writes a group's policy to, and the one the simulator looks for.
    Both names come from a record and may be any string. One that has to be changed to be a file's
    name, or shortened, gets a hash of the two as they are, so no two groups write one file
    (`a/b` and `a:b`) and neither name can reach another folder. So does a question id with a dot,
    which would not say where it ends (`a.b` with `c`, `a` with `b.c`). The hash follows a `+`,
    which no name without one holds. `primitive` is given for a group
    that shares both names with one of another primitive, and is hashed with them."""
    names = (question_id, model_served) if primitive is None else (question_id, model_served, primitive)
    qid, model = (re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:100] for name in names[:2])
    if (qid, model) == names and "." not in qid and ".." not in model:
        return f"policy.{qid}.{model}.json"
    digest = hashlib.sha256(json.dumps(names).encode("ascii")).hexdigest()[:12]
    return f"policy.{qid}.{model}+{digest}.json"


def tune_command(
    workspace: str | Path,
    records: str | Path,
    group: GroupKey,
    *,
    band: tuple[float, float] | None,
    use_calib: bool,
    error_budget: float | None,
    cost_s1: float,
    cost_sys2: float,
    name_primitive: bool = False,
) -> str | None:
    """The `s1 policy tune` command, for a POSIX shell, that writes the policy the simulator shows for
    `group`: its band (noul) or its error-budget threshold (choice, score), on the same distribution
    and costs; an `error_budget` of `None` names none. It runs in the workspace, names the records file relative to it when the file is
    inside, and writes `policy.<question_id>.<model>.json` there, never the workbench's `policy.json`.
    `name_primitive` is for a group whose question id and model another primitive's group has too:
    the command then selects by `--primitive` as well, and the file is the group's own.
    Every value is quoted, so a name the shell would read as syntax stays one argument, and none
    can be taken for an option. `None` when the command would hold a character that is not printable
    (a model name, a question id or a path may hold a newline or an escape): quoting keeps one from
    the shell that parses the line, not from the terminal the line is pasted into."""
    qid, model, primitive = group
    ws = _absolute(workspace)
    rec = _absolute(records)
    inside = os.path.commonpath([ws, rec]) == ws
    out = tuned_policy_name(qid, model, primitive if name_primitive else None)
    rel = os.path.relpath(rec, ws) if inside else rec
    # A name the parser would read as an option is not one: `./` before a file, `=` after a flag.
    argv = ["s1", "policy", "tune", "./" + rel if rel.startswith("-") else rel, f"--question={qid}", f"--model={model}"]
    if name_primitive:
        argv.append(f"--primitive={primitive}")
    if band is not None:
        argv += ["--band", repr(band[0]), repr(band[1])]
    if use_calib:
        argv.append("--use-calib")
    if error_budget is not None:
        argv += ["--error-budget", repr(error_budget)]
    argv += ["--cost-s1", repr(cost_s1), "--cost-sys2", repr(cost_sys2), "-o", out]
    command = f"cd {shlex.quote(ws)} && " + " ".join(shlex.quote(a) for a in argv)
    return command if command.isprintable() else None


def tune_python(
    workspace: str | Path,
    records: str | Path,
    group: GroupKey,
    *,
    band: tuple[float, float] | None,
    use_calib: bool,
    error_budget: float | None,
    cost_s1: float,
    cost_sys2: float,
    name_primitive: bool = False,
) -> str | None:
    """`tune_command` as Python for the pip package, which has no CLI: the same policy, written to the
    same file. The paths are absolute, but for a server in a container, whose paths are not those of
    the computer the package is on: there they are relative to the folder mounted at `/data`, with
    their links followed, and `None` when that folder does not hold both, or when the written file is
    a link, which may lead to another file on the host. `None` too when the written file is the records
    file, which the code would replace (`s1 policy tune` refuses it). Every value is a literal
    (`repr`), so no name is read as code."""
    qid, model, primitive = group
    name = tuned_policy_name(qid, model, primitive if name_primitive else None)
    folder, rec = _absolute(workspace), _absolute(records)
    try:
        if os.path.samefile(os.path.join(folder, name), rec):
            return None
    except OSError:  # nothing is there yet
        pass
    if _in_container():
        if not (_under_mount(folder) and _under_mount(rec)) or os.path.islink(os.path.join(folder, name)):
            return None
        mount = os.path.realpath(CONTAINER_MOUNT)
        folder, rec = (os.path.relpath(os.path.realpath(path), mount) for path in (folder, rec))
    out = os.path.normpath(os.path.join(folder, name))
    lines = ["import s1"]
    if use_calib:
        lines.append("from s1ops.improve.policy import tuned_fit_sha256, tuned_rows")
    lines += [
        "",
        f"records, source = s1.read_records_hashed({rec!r}{', use_calib=True' if use_calib else ''})",
        f"key = {(qid, model, primitive)!r}",
        "group = next(g for g in s1.select(records, allow_model_mismatch=True).groups if g.key == key)",
        "policy = s1.tune_policy(",
        "    group,",
    ]
    if band is not None:
        lines.append(f"    band={(band[0], band[1])!r},")
    if error_budget is not None:
        lines.append(f"    error_budget={error_budget!r},")
    lines += [f"    cost_s1={cost_s1!r},", f"    cost_sys2={cost_sys2!r},"]
    if use_calib:
        lines += ["    calibrated=True,", "    fit_sha256=tuned_fit_sha256(group, tuned_rows(records)[key]),"]
    lines += ["    source_sha256=source,", ")", f"s1.save_policies([policy], {out!r})"]
    return "\n".join(lines) + "\n"


def _load_or_400(what: str | Path, fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Run one input-reading or input-validation call; a malformed or unreadable input becomes
    HTTP 400 naming `what`.

    Malformed content is a ValueError (RecordError, FitError, JSONDecodeError, load_policies), and
    a file that exists but cannot be read (a directory, no read permission) is an OSError. A message
    that already starts with `what` (the policy and fit loaders name their file) is not prefixed
    again. Wrap only the read of one file, never a computation, so a server bug stays a 500.
    """
    try:
        return fn(*args, **kwargs)
    except ValueError as e:
        message = str(e)
    except OSError as e:
        message = f"cannot read: {e.strerror or e}"
    prefix = f"{what}: "
    raise HTTPException(status_code=400, detail=message if message.startswith(prefix) else prefix + message) from None


def _optional(path: Path, load: Any, role: str) -> tuple[Any, dict[str, str] | None]:
    """Read a file a view can be computed without: `(value, None)` for one that was read,
    `(None, None)` for nothing at the path, and `(None, problem)` where `_present` or
    `_load_or_400` refuses it, `problem` being what a response lists under `unread_files`.

    `detail` is the refused request's own sentence. Only those two calls are inside the `try`, and
    only a 400 is taken (a loader's own other status is its answer): a computation is never passed here.
    """
    try:
        if not _present(path):
            return None, None
        return _load_or_400(path, load, path), None
    except HTTPException as e:
        if e.status_code != 400:
            raise
        return None, {"role": role, "file": str(path), "detail": str(e.detail)}


def _listed(path: Path) -> bool:
    """`_present`, but a path it refuses is there too: its read (`_read_each`) says why it is not read."""
    try:
        return _present(path)
    except HTTPException:
        return True


def _read_each(paths: Sequence[Path], load: Any, role: str) -> tuple[list[Any], list[Path], list[dict[str, str]]]:
    """Every file of one kind through `_optional`: the values, the files they came from, and a
    problem for each other file. One gone since it was found is a problem too, never left out."""
    values, read, problems = [], [], []
    for path in paths:
        value, problem = _optional(path, load, role)
        if problem is None and value is None:
            problem = {"role": role, "file": str(path), "detail": f"{path}: cannot read: {os.strerror(errno.ENOENT)}"}
        if problem is not None:
            problems.append(problem)
        else:
            values.append(value)
            read.append(path)
    return values, read, problems


def _entry(policies: Sequence[PolicyEntry] | None, key: GroupKey) -> PolicyEntry | None:
    return next((e for e in policies or () if (e.question_id, e.model_served, e.primitive) == key), None)


def _record_health(records: list[Record]) -> dict[str, Any]:
    """Describe one answered group, even before a fit or any labels exist."""
    labeled = correct = 0
    durations = []
    for rec in records:
        if rec.label is not None:
            labeled += 1
            top = max(range(len(rec.probs)), key=rec.probs.__getitem__)
            correct += int(rec.classes[top] == rec.label)
        # Legacy files can carry arbitrary metadata. Never return its raw values.
        ms = rec.raw.get("latency_ms")
        if type(ms) in (int, float) and 0 <= ms <= sys.float_info.max:
            durations.append(ms)
    durations.sort()
    return {
        "labeled": labeled, "correct": correct, "measured": len(durations),
        "p95_ms": durations[(95 * len(durations) - 1) // 100] if durations else None,
    }


def _present(path: Path) -> bool:
    """Whether a workspace file is there to read: `False` only when nothing is at `path`.

    A path that cannot be inspected (no search permission on a parent, a symlink loop), a dangling
    symbolic link, or something other than a regular file or a directory (a FIFO would block the
    request, and can be read once) is HTTP 400 naming it. `Path.exists()` is not used: it is
    `False` for a loop or a dangling link, and a permission error makes it raise on Python 3.11-3.13
    (a 500) and return `False` on 3.14. A directory counts as present: its read is the 400.
    """
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as e:
        raise HTTPException(status_code=400, detail=f"{path}: cannot read: {e.strerror or e}") from None
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        raise HTTPException(status_code=400, detail=f"{path}: cannot read: dangling symbolic link") from None
    except OSError as e:
        raise HTTPException(status_code=400, detail=f"{path}: cannot read: {e.strerror or e}") from None
    if not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
        raise HTTPException(status_code=400, detail=f"{path}: not a regular file")
    return True


def _occupied(path: Path) -> bool:
    """Whether anything is at `path`, or it cannot be told (`_resolve` keeps such a path, so `_present`
    reports it per request instead of a fallback file being read in its place)."""
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True
    return True


def _reliability_ci(primitive: str, P: Any, y: Any, bins: int) -> dict[str, list[dict[str, Any]]]:
    """Per strategy, each non-empty bin's `n`, its successes (the 0/1 targets of
    `reliability_points`: the label for noul, a correct argmax otherwise) and their 95% Wilson
    interval, in the order of the audit's reliability table."""
    score, target = reliability_points(primitive, P, y)
    return {
        strategy: [
            {"n": n, "successes": k, "ci": list(wilson(k, n))}
            for n, k in reliability_counts(score, target, bins, strategy)
        ]
        for strategy in ("width", "mass")
    }


_ONE_LEVEL = "every grade is 0; agreement needs grades on at least two levels"


# UTF-8 text holds a surrogate only as an escape, so rows are walked only where one is possible (looked
# for in each JSONL line, or once in a whole array): this also matches an escaped pair and U+D000 to
# U+D7FF, which are characters.
_SURROGATE_ESCAPE = re.compile(r"\\u[dD]")


def _load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    """Rows of a JSONL file or JSON array; a missing or empty file is no rows, a non-object row is an error.

    So is a row holding a lone surrogate in any key or value, the rule `read_records` has for a line: a
    response could not be encoded with one, and which strings it serves is the routes' business.
    """
    if not _present(path):
        return []
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return []
    if text.lstrip().startswith("["):
        try:
            data = json.loads(text)
        except RecursionError:
            raise ValueError("not valid JSON: nested too deeply") from None
        rows = data if isinstance(data, list) else []
        escaped = _SURROGATE_ESCAPE.search(text) is not None
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"element {i}: expected a JSON object")
            if escaped and (problem := _row_surrogate_problem(row)) is not None:
                raise ValueError(f"element {i}: {problem}")
        return rows
    out: list[dict[str, Any]] = []
    # read_text already turned \r\n and \r into \n; str.splitlines would also split on \x0b, \x1c
    # or U+2028, which a JSON string may hold raw, and count lines the file does not have.
    for n, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"line {n}: not valid JSON: {e}") from None
        except RecursionError:
            raise ValueError(f"line {n}: not valid JSON: nested too deeply") from None
        if not isinstance(row, dict):
            raise ValueError(f"line {n}: expected a JSON object")
        if _SURROGATE_ESCAPE.search(line) and (problem := _row_surrogate_problem(row)) is not None:
            raise ValueError(f"line {n}: {problem}")
        out.append(row)
    return out


def create_app(
    workspace_dir: str | Path | None = None,
    *,
    records_path: str | Path | None = None,
    compare_records_path: str | Path | None = None,
    fits_path: str | Path | None = None,
    questions_path: str | Path | None = None,
    probe_records_path: str | Path | None = None,
    features_path: str | Path | None = None,
    judge_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    canary_records_path: str | Path | None = None,
    training_manifest_paths: Sequence[str | Path] | None = None,
    training_run_paths: Sequence[str | Path] | None = None,
    promotion_paths: Sequence[str | Path] | None = None,
    sheet_path: str | Path | None = None,
    temporary_demo: bool = False,
    synthetic_review: bytes | None = None,
    sharing_config: Path | None = None,
) -> FastAPI:
    """Create the s1ops FastAPI application bound to a local workspace.

    Each `*_path` replaces one of the workspace's file names (`records_path` for `records.jsonl`,
    `policy_path` for `policy.json`, `canary_records_path` for `records_canary.jsonl`, ...); a path
    given is used as it is, never looked for under the workspace or `examples/data`.

    `sheet_path` is a review sheet from `s1 labelaudit sheet` for the Review view; it is never looked
    for in the workspace, since the sheet holds state text. `GET /api/sheet` answers only loopback
    requests or requests authenticated by the opt-in bridge."""
    named = {"records_path": records_path, "fits_path": fits_path, "policy_path": policy_path, "canary_records_path": canary_records_path}
    for kwarg, path in named.items():
        # `s1 web`'s file flags: /api/overview and the Checkpoints view put the path in a response,
        # which cannot hold half a character.
        if path is None:
            continue
        text = os.fspath(path)
        if "\x00" in text:
            # `os.lstat` raises ValueError on one, which no request could answer but with a 500.
            raise ValueError(f"{kwarg} holds a NUL character, which no file name can")
        problem = surrogate_problem(kwarg, text)
        if problem:
            raise ValueError(f"{problem} (a file name that is not UTF-8)")
    base = Path(workspace_dir) if workspace_dir else Path.cwd()
    if not base.is_dir():
        raise FileNotFoundError(f"workspace directory not found: {base}")

    def _resolve(explicit: str | Path | None, default_rel: str) -> Path:
        if explicit is not None:
            return Path(explicit)
        candidate = base / default_rel
        if _occupied(candidate):
            return candidate
        alt = base / "examples" / "data" / default_rel
        # A fallback that cannot be inspected is kept too, so `_present` names it per request.
        return alt if _occupied(alt) else candidate

    rec_file = _resolve(records_path, "records.jsonl")
    cmp_file = _resolve(compare_records_path, "records_kev.jsonl")
    fit_file = _resolve(fits_path, "fits.json")
    q_file = _resolve(questions_path, "questions.json")
    probe_file = _resolve(probe_records_path, "probe_records.jsonl")
    feat_file = _resolve(features_path, "features.jsonl")
    judge_file = _resolve(judge_path, "judge_grades.jsonl")

    def _policy_file() -> Path:
        # Per request, as before: a policy.json written since the server started is read on Refresh.
        return _resolve(policy_path, "policy.json")

    def _canary_file() -> Path:
        return _resolve(canary_records_path, "records_canary.jsonl")

    if synthetic_review is not None and (not temporary_demo or sheet_path is not None):
        raise ValueError("A synthetic review requires an isolated demo without a sheet path")
    sheet_file = Path(sheet_path) if sheet_path is not None else None

    def _matching(explicit: Sequence[str | Path] | None, pattern: str) -> list[Path]:
        """The files of one kind there are to read, per request, so a file written since the server
        started shows on Refresh: the paths given, else the workspace's names matching `pattern`
        (sorted), else those of `examples/data`, the fallback `_resolve` has. A name the
        folder lists is one of them whatever is at it by now, for its read (`_read_each`) to name."""
        if explicit is not None:
            return [Path(p) for p in explicit if _listed(Path(p))]
        for folder in (base, base / "examples" / "data"):
            try:
                names = sorted(n for n in os.listdir(folder) if fnmatch.fnmatchcase(n, pattern))
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError as e:
                raise HTTPException(status_code=400, detail=f"{folder}: cannot read: {e.strerror or e}") from None
            if any(not n.isascii() and UNDECODABLE.search(n) for n in names):
                # Listed with surrogateescape: neither the response nor an error could name it.
                raise HTTPException(status_code=400, detail=f"{folder}: a file matching {pattern} has a name that is not UTF-8")
            if names:
                return [folder / n for n in names]
        return []

    def _promotions(explicit: Sequence[str | Path] | None) -> list[Path]:
        """The `s1 promote` reports there are to read, per request: the paths given, else the
        workspace's files named like `promotion.json` and the `promotion.json` of each folder named
        like `promotion` (sorted by path), else those of `examples/data`, as `_matching` looks. A name
        that is gone or cannot be inspected is one of them: whether it was a report or a folder is unknown."""
        if explicit is not None:
            return [Path(p) for p in explicit if _listed(Path(p))]
        for folder in (base, base / "examples" / "data"):
            try:
                names = sorted(n for n in os.listdir(folder) if fnmatch.fnmatchcase(n, PROMOTION_DIR_PATTERN))
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError as e:
                raise HTTPException(status_code=400, detail=f"{folder}: cannot read: {e.strerror or e}") from None
            if any(not n.isascii() and UNDECODABLE.search(n) for n in names):
                raise HTTPException(status_code=400, detail=f"{folder}: a name matching {PROMOTION_DIR_PATTERN} is not UTF-8")
            candidates = []
            for n in names:
                path = folder / n
                try:
                    mode = os.stat(path).st_mode
                except OSError:
                    candidates.append(path)
                    continue
                if stat.S_ISDIR(mode):
                    if _listed(path / "promotion.json"):
                        candidates.append(path / "promotion.json")
                elif fnmatch.fnmatchcase(n, PROMOTION_PATTERN) or not stat.S_ISREG(mode):
                    candidates.append(path)
            if candidates:
                return sorted(candidates, key=str)
        return []

    # No generated API pages: FastAPI's /docs and /redoc load scripts from a CDN, which would run on the
    # workbench's origin, where `/api/sheet` serves state text to a loopback browser.
    reports = None
    if sharing_config is not None:
        from s1ops.web.sharing import Reports

        if temporary_demo:
            raise ValueError("Sharing is disabled for temporary demos")
        reports = Reports(sharing_config, rec_file)
    app = FastAPI(
        lifespan=reports.lifespan if reports else None,
        title="s1ops Workbench",
        description="System 1 Typed Decision Model LLMOps Workbench",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    # Every answer a route writes; `s1 web` also wraps the app in it, which covers a 500 as well.
    app.add_middleware(SecurityHeaders)
    if reports:
        app.add_api_route("/api/sharing", reports.endpoint, methods=["POST"])

    def _get_records(use_calib: bool = False) -> list[Record]:
        if not _present(rec_file):
            return []
        return _load_or_400(rec_file, read_records, rec_file, use_calib=use_calib)

    def _select(records: list[Record]) -> Any:
        # Duplicate (dataset, item_id) rows pass the per-line parser and fail here.
        return _load_or_400(rec_file, select, records, allow_model_mismatch=True)

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> Response:
        return page_response(STATIC_DIR / "index.html", request.headers.get("accept-encoding"), request.headers.get("if-none-match"), sharing=reports is not None)

    @app.get("/api/groups")
    def api_groups() -> dict[str, Any]:
        """The labeled groups the policy simulator can run on, from records.jsonl alone."""
        records = _get_records()
        if not records:
            return {"groups": []}
        return {
            "groups": [
                {"question_id": g.question_id, "model_served": g.model_served, "primitive": g.primitive, "n": g.n}
                for g in _select(records).groups
            ]
        }

    @app.get("/api/overview")
    def api_overview() -> dict[str, Any]:
        """What the workspace holds. Every file but the records is optional: one that cannot be read
        is listed under `unread_files`, keeps its path in `files` (it is there, so it is not among
        `missing_files`), and an unread fit file makes each group's `has_fit` null, not false. Only
        the fit file's contents are read; of the others, whether there is a file to read."""
        records = _get_records()
        fits, fits_unread = _optional(fit_file, load_fits, "fits")
        fit_keys: set[GroupKey] = {f.key for f in fits or []}
        optional_files = {
            "records": rec_file,
            "compare_records": cmp_file,
            "fits": fit_file,
            "questions": q_file,
            "probe_records": probe_file,
            "features": feat_file,
            "judge_grades": judge_file,
            "records_canary": _canary_file(),
            "policy": _policy_file(),
        }
        groups_map: dict[GroupKey, list[Record]] = {}
        calibrated_count = 0
        for r in records:
            if r.model_served is None:
                continue
            groups_map.setdefault(r.key, []).append(r)
            if isinstance(r.raw.get("calib"), dict):
                calibrated_count += 1

        groups = [
            {
                "question_id": qid,
                "model_served": model,
                "primitive": prim,
                "n_records": len(rows),
                **_record_health(rows),
                "has_fit": (qid, model, prim) in fit_keys if fits_unread is None else None,
            }
            for (qid, model, prim), rows in sorted(groups_map.items())
        ]
        present: dict[str, bool] = {}
        unread: list[dict[str, str]] = []
        for name, path in optional_files.items():
            # `_get_records` has already refused a records file that cannot be read.
            if name == "fits":
                found, problem = fits is not None, fits_unread
            else:
                seen, problem = _optional(path, lambda p: p, name)
                found = seen is not None
            if problem is not None:
                unread.append(problem)
            present[name] = found or problem is not None
        return {
            **({"temporary_demo": True} if temporary_demo else {}),
            "workspace": str(base),
            "files": {name: str(path) if present[name] else None for name, path in optional_files.items()},
            "missing_files": [path.name for name, path in optional_files.items() if not present[name]],
            "n_records": len(records),
            "n_calibrated_records": calibrated_count,
            "n_groups": len(groups),
            "groups": groups,
            "version": __version__,
            "display": setup_display(base),
            **({"unread_files": unread} if unread else {}),
        }

    @app.get("/api/audit")
    def api_audit(
        question_id: str | None = Query(default=None),
        model_served: str | None = Query(default=None),
        primitive: str | None = Query(default=None),
        n_boot: int = Query(default=200, ge=20, le=2000),
    ) -> dict[str, Any]:
        records = _get_records(use_calib=False)
        if not records:
            return {"groups": []}
        fits, unread = _optional(fit_file, load_fits, "fits")
        sel = _select(records)
        results: list[dict[str, Any]] = []
        for grp in sel.groups:
            if question_id and grp.question_id != question_id:
                continue
            if model_served and grp.model_served != model_served:
                continue
            if primitive and grp.primitive != primitive:
                continue
            fit = fit_for(fits or [], grp.key)
            after_P = (
                transform(fit.method, fit.primitive, fit.params, grp.P)
                if fit is not None
                else None
            )
            # A plain dictionary of its own: the page's entry holds two keys an `AuditReport` does not.
            report: dict[str, Any] = dict(audit_group(
                grp,
                bins=10,
                reps=n_boot,
                seed=0,
                after=after_P,
            ))
            # For the page only (`s1 audit` reports no `display`): each reliability bin's Wilson
            # interval, aligned with `reliability` / `reliability_after`.
            report["display"] = {
                "reliability_ci": {
                    side: _reliability_ci(grp.primitive, P, grp.y, report["bins"])
                    for side, P in (("before", grp.P), ("after", after_P))
                    if P is not None
                }
            }
            if fit is not None:
                in_sample = fitted_items([fit])[fit.key]
                report["fit"] = {
                    "method": fit.method,
                    "params": fit.params,
                    "nll_before": fit.nll_before,
                    "nll_after": fit.nll_after,
                    "n_in_sample": sum(item in in_sample for item in grp.items),
                }
            results.append(report)
        return {"groups": results, **({"unread_files": [unread]} if unread is not None else {})}

    @app.get("/api/simulate-policy")
    def api_simulate_policy(
        question_id: str | None = Query(default=None),
        model_served: str | None = Query(default=None),
        primitive: str | None = Query(default=None),
        tau_low: float = Query(default=0.25, ge=0.0, le=1.0),
        tau_high: float = Query(default=0.75, ge=0.0, le=1.0),
        cost_s1: float = Query(default=0.00004, ge=0.0, le=1e6, allow_inf_nan=False),
        cost_sys2: float = Query(default=0.004, ge=0.0, le=1e6, allow_inf_nan=False),
        error_budget: float = Query(default=ERROR_BUDGET, ge=0.0, le=1.0),
        use_calib: bool | None = Query(default=None),
    ) -> dict[str, Any]:
        # Unset (auto): calibrated when any record tuned into the chosen group carries `calib`, raw
        # when none does. Auto reads calibrated, so a group without any `calib` parses to its raw
        # distribution already; explicit false reads raw, as before auto existed.
        records = _get_records(use_calib=use_calib is not False)
        filtered = question_id is not None or model_served is not None or primitive is not None
        sel = _select(records) if records else None
        if not filtered and (sel is None or not sel.groups):
            # A workspace without a labeled group yet is an empty view, as in the other tabs.
            return {"group": None}
        if sel is None:
            raise HTTPException(status_code=404, detail="No records loaded")

        matching = [
            grp
            for grp in sel.groups
            if (question_id is None or grp.question_id == question_id)
            and (model_served is None or grp.model_served == model_served)
            and (primitive is None or grp.primitive == primitive)
        ]
        if not matching:
            raise HTTPException(status_code=404, detail="No matching labeled group found")
        # With no filter, open on a noul group, the only kind the band simulation applies to.
        chosen_grp = matching[0] if filtered else next((g for g in matching if g.primitive == "noul"), matching[0])
        # The command below selects by question id and model, which another primitive's group may share.
        name_primitive = any(g.key[:2] == chosen_grp.key[:2] and g.key != chosen_grp.key for g in sel.groups)
        if use_calib is None:
            tuned = tuned_rows(records)[chosen_grp.key]
            use_calib = any(has_calib(r.raw, chosen_grp.primitive) for r in tuned)
        group_fit = None
        if use_calib:
            # What `s1 policy tune --use-calib` refuses: a record tuned on its raw distribution, or a
            # group calibrated through more than one fit.
            try:
                group_fit = tuned_fit_sha256(chosen_grp, tuned_rows(records)[chosen_grp.key])
            except CalibInputError as e:
                raise HTTPException(status_code=400, detail=f"{rec_file.name}: {e}") from None
        # The policy file the workbench reads, as the drift and checkpoint views do: a missing one
        # leaves `current_policy` null, and so does one that cannot be read, which the response
        # lists under `unread_files`. Where it holds none for this group, the file the copied
        # command below writes is read. Only here: a policy tried out must not start routing the
        # drift report, which would refuse records it cannot route.
        pol_file = _policy_file()
        policies, unread = _optional(pol_file, load_policies, "policy")
        entry = _entry(policies, chosen_grp.key)
        # Whether running that command and asking again would show its policy.
        read_next = entry is None and policy_path is None
        # The file that command writes is not an optional input: one that cannot be read is a 400.
        # It is looked at whenever the policy file was not read, an explicit one too (which may be
        # this very file), and nothing of it is shown then: no answer that was a 400 for the file
        # the command writes becomes a 200 offering that command.
        if read_next or unread is not None:
            own_file = base / tuned_policy_name(*chosen_grp.key[:2], chosen_grp.primitive if name_primitive else None)
            if _present(own_file):
                own = _load_or_400(own_file, load_policies, own_file)
                if unread is None:
                    entry = _entry(own, chosen_grp.key)
                    if entry is not None or policies is None:  # edited to hold another group's: named as read
                        pol_file, policies = own_file, own
        # Unknown while the policy file is unread: it may hold this group's policy.
        read_next = read_next and unread is None

        # The threshold counts what an `error_budget` policy routes, as `s1 policy tune` tunes it
        # (`--noul-routing threshold` for noul; a choice or score tie at the top escalates).
        conf, correct, escalated = routed_confidence(chosen_grp.primitive, chosen_grp.P, chosen_grp.y)
        tau = select_threshold(conf, correct, budget=error_budget)
        curve = threshold_curve(
            conf,
            correct,
            c_s1=cost_s1,
            c_delegate=cost_sys2,
            c_error=CURVE_COST_ERROR,
            delegate_accuracy=CURVE_DELEGATE_ACCURACY,
            always_escalated=escalated,
        )
        # A band is held to a budget only when one was chosen, which the starting value is not.
        policy_budget = None if chosen_grp.primitive == "noul" and error_budget == ERROR_BUDGET else error_budget
        written: dict[str, Any] = {
            "band": (min(tau_low, tau_high), max(tau_low, tau_high)) if chosen_grp.primitive == "noul" else None,
            "use_calib": bool(use_calib),
            "error_budget": policy_budget,
            "cost_s1": cost_s1,
            "cost_sys2": cost_sys2,
            "name_primitive": name_primitive,
        }
        command = tune_command(base, rec_file, chosen_grp.key, **written)
        out: dict[str, Any] = {
            "group": {
                "question_id": chosen_grp.question_id,
                "model_served": chosen_grp.model_served,
                "primitive": chosen_grp.primitive,
                "n": chosen_grp.n,
            },
            "distribution": "calibrated" if use_calib else "raw",
            "band_supported": chosen_grp.primitive == "noul",
            "active_band": None,
            "tuned_threshold": {
                "threshold": tau,
                "error_budget": error_budget,
            },
            "recommended_band_under_35pct_esc": None,
            "pareto_frontier": None,
            "threshold_curve": curve,
            # For the page only: the costs every number above was computed with, and (noul) every
            # band the sweep evaluated, of which `pareto_frontier` is the frontier.
            "display": {
                "costs": {
                    "cost_s1": cost_s1,
                    "cost_sys2": cost_sys2,
                    "c_error": CURVE_COST_ERROR,
                    "delegate_accuracy": CURVE_DELEGATE_ACCURACY,
                },
                "swept_bands": None,
                # Copied by the page: what writes this simulation's policy from the shell.
                "tune_command": command,
                # The same policy from the pip package. Null with the command, and where a container's
                # paths cannot be named on the host.
                "tune_python": None if command is None else tune_python(base, rec_file, chosen_grp.key, **written),
                # Whether the paths in `tune_python` are relative to the folder mounted at `/data`.
                "python_in_mount": _in_container(),
                # The budget the policy both write records, null for none.
                "policy_budget": policy_budget,
            },
        }
        out["display"]["tuned_policy_is_read"] = read_next and out["display"]["tune_command"] is not None
        # The same command as one line for the host's shell, when this server runs in a container
        # (null otherwise): `s1` is not installed outside the image.
        out["display"]["container_command"] = container_tune_command(out["display"]["tune_command"], base, rec_file)
        current = None
        if policies is not None:
            current = {
                "file": pol_file.name,
                "policy": entry.to_dict() if entry is not None else None,
                # Whether the policy routes the distribution simulated here: the same choice of raw
                # or calibrated, and, for a policy that names its fit, that fit (what the gate and
                # the reports require of a record).
                "same_distribution": None
                if entry is None
                else entry.calibrated == use_calib and (not entry.calibrated or entry.fit_sha256 is None or entry.fit_sha256 == group_fit),
                "group_fit_sha256": group_fit,
                # The policy's own band under this response's costs (noul band policies routing this
                # distribution only), counted as `active_band` is.
                "band": None,
            }
        out["current_policy"] = current
        if unread is not None:
            out["unread_files"] = [unread]
        if chosen_grp.primitive != "noul":
            # An escalation band is a noul rule (`policy tune` compiles none for choice or score):
            # binarizing a choice or score label here would report metrics of no policy.
            return out

        # Build DevRecords for hybrid escalation band evaluation
        low = min(tau_low, tau_high)
        high = max(tau_low, tau_high)
        dev_records: list[DevRecord] = []
        for idx, (_, item_id) in enumerate(chosen_grp.items):
            lbl = bool(chosen_grp.y[idx] == 1)
            dev_records.append(
                DevRecord(
                    id=item_id,
                    p_jev=float(chosen_grp.P[idx, 1]),
                    label=lbl,
                    llm=lbl,
                    jev_cost_usd=cost_s1,
                    llm_cost_usd=cost_sys2,
                )
            )

        prices = Prices(jev_usd=cost_s1, llm_usd=cost_sys2)
        active_res = evaluate_band(dev_records, Band(low, high), prices)
        swept = sweep(dev_records, band_grid(0.10), prices)
        recommended = choose(swept, metric="f1", max_escalation_rate=0.35)
        out["active_band"] = active_res.as_row() if active_res else None
        cur = current["policy"] if current is not None else None
        if cur is not None and current["same_distribution"] and cur["mode"] == "escalation_band":
            cur_res = evaluate_band(dev_records, Band(cur["band_lo"], cur["band_hi"]), prices)
            current["band"] = cur_res.as_row() if cur_res else None
        out["recommended_band_under_35pct_esc"] = recommended.as_row() if recommended else None
        out["pareto_frontier"] = [r.as_row() for r in pareto(swept, metric="f1")]
        out["display"]["swept_bands"] = [r.as_row() for r in swept]
        return out

    @app.get("/api/lint")
    def api_lint() -> dict[str, Any]:
        lint_dict: dict[str, Any] = {"findings": [], "counts": {}}
        has_questions = _present(q_file)
        if has_questions:
            # lint_path reports an unreadable or malformed questions file as findings, not exceptions.
            res = lint_path(q_file)
            lint_dict = res.as_dict()

        # The findings do not read the probe file, so one that cannot be read, or holds probes that
        # cannot be paired, is listed under `unread_files` and leaves them as they are. The audit
        # runs outside `_optional`: only its own input error is the file's, a bug stays a 500.
        probe_out: list[dict[str, Any]] = []
        probe_records, unread = _optional(probe_file, read_records, "probe_records")
        if probe_records is not None:
            try:
                probe_out = audit_probe(probe_records)
            except ProbeInputError as e:
                unread = {"role": "probe_records", "file": str(probe_file), "detail": f"{probe_file}: {e}"}

        rules_catalog = [
            {
                "id": r.id,
                "title": r.title,
                "severity": r.severity,
                "fix": r.fix,
            }
            for r in RULES.values()
        ]
        return {
            "questions_file": str(q_file) if has_questions else None,
            "n_findings": len(lint_dict.get("findings", [])),
            "counts": lint_dict.get("counts", {}),
            "findings": lint_dict.get("findings", []),
            "probe_audit": probe_out,
            "rules": rules_catalog,
            **({"unread_files": [unread]} if unread is not None else {}),
        }

    @app.get("/api/slices")
    def api_slices(
        question_id: str | None = Query(default=None),
        model_served: str | None = Query(default=None),
        primitive: str | None = Query(default=None),
        fdr_q: float = Query(default=0.10, ge=0.001, le=0.50),
        use_calib: bool = Query(default=False),
    ) -> dict[str, Any]:
        # Read with use_calib in both modes, as `s1 slice`, so a malformed stored calib is a 400.
        records = _get_records(use_calib=True)
        # A features file that cannot be read (`unread_files` says so) is read as absent: each
        # group's records are then one slice, "default", and no feature is tested.
        features, unread = _optional(feat_file, lambda path: parse_feature_rows(_load_json_or_jsonl(path)), "features")
        features_by_item, slice_by_item = features if features is not None else ({}, {})
        not_read = {"unread_files": [unread]} if unread is not None else {}

        distribution = "calibrated" if use_calib else "raw"
        if not records:
            return {"distribution": distribution, "min_n": SLICE_MIN_N, "groups": [], **not_read}
        # Refuses a repeated item or differing classes in any group (400), before the filters.
        sel = _select(records)
        groups = slice_inputs_by_group(
            records,
            features_by_item,
            slice_by_item,
            question_id=question_id,
            model_served=model_served,
            raw=not use_calib,
        )
        if primitive:
            groups = [g for g in groups if g.key[2] == primitive]
        if use_calib:
            # What `s1 slice --use-calib` refuses in the groups reported (`s1 policy tune --use-calib`'s rule).
            by_key = {g.key: g for g in sel.groups}
            tuned = tuned_rows(records)
            for g in groups:
                try:
                    tuned_fit_sha256(by_key[g.key], tuned[g.key])
                except CalibInputError as e:
                    raise HTTPException(status_code=400, detail=f"{rec_file.name}: {e}") from None
        return {
            "distribution": distribution,
            "min_n": SLICE_MIN_N,
            "groups": [
                {
                    **g.header(),
                    "answerability": [s.as_dict() for s in slice_report(g.items, min_n=SLICE_MIN_N)],
                    "error_slices": [e.as_dict() for e in mine_error_slices(g.rows, min_support=SLICE_MIN_SUPPORT, fdr_q=fdr_q)],
                }
                for g in groups
            ],
            **not_read,
        }

    @app.get("/api/labelaudit")
    def api_labelaudit(
        top_k: int = Query(default=15, ge=1, le=100),
        question_id: str | None = Query(default=None),
        model_served: str | None = Query(default=None),
        primitive: str | None = Query(default=None),
    ) -> dict[str, Any]:
        records = _get_records(use_calib=False)
        if not records:
            return {"top_flags": [], "skipped": {}}
        # One group's records, chosen before ranking, as `s1 labelaudit rank --question --model`
        # does: the ranking, whether its labels take turns, the top k and the skip counts are all the group's.
        # An empty value is no filter, as for /api/audit. A served-model filter drops unanswered
        # records, which have no model.
        records = [
            r for r in records
            if (not question_id or r.question_id == question_id)
            and (not model_served or r.model_served == model_served)
            and (not primitive or r.primitive == primitive)
        ]
        # A fits.json that was read means calibrate, even with no fits in it; a missing one, or one
        # that cannot be read (`unread_files` says so), ranks raw.
        fits, unread = _optional(fit_file, load_fits, "fits")
        raw_rows, balance = [r.raw for r in records], default_balance(records)
        try:
            flags, skipped = rank_with_skips(raw_rows, temperature=fits, balance=balance)
        except LabelAuditInputError as e:
            raise HTTPException(status_code=400, detail=f"{rec_file.name} vs {fit_file.name}: {e}") from None
        return {
            "n_total_candidates": len(flags),
            "skipped": {"no_response": skipped.no_response, "unlabeled": skipped.unlabeled},
            # What the scores were computed from: the fit file's fits, or, with no fit file, the
            # records' own probabilities.
            "distribution": "calibrated" if fits is not None else "raw",
            # Whether the given labels take turns, so that rank is not score order.
            "balance": balance,
            "top_flags": [
                {
                    "rank": i + 1,
                    **f.as_dict(),
                }
                for i, f in enumerate(flags[:top_k])
            ],
            **({"unread_files": [unread]} if unread is not None else {}),
        }

    @app.get("/api/compare")
    def api_compare() -> dict[str, Any]:
        """The shadow comparison and the judge audit, two reports over different files: one whose file
        cannot be read is answered as without the file, which `unread_files` names, and the other as
        ever. A pair of record files that cannot be compared is a 400, since either can be the cause."""
        unread: list[dict[str, str]] = []
        shadow_out: dict[str, Any] = {"questions": []}
        if _present(rec_file):
            shadow, problem = _optional(cmp_file, read_records, "compare_records")
            if shadow is not None or problem is not None:
                # Read beside a refused shadow too: a broken records file is a 400 whatever the other is.
                primary = [r.raw for r in _get_records()]
            if problem is not None:
                unread.append(problem)
            elif shadow is not None:
                try:
                    shadow_out = compare_records(primary, [r.raw for r in shadow])
                except CompareInputError as e:
                    raise HTTPException(status_code=400, detail=f"{rec_file.name} vs {cmp_file.name}: {e}") from None

        # The judge file is optional: missing or empty means "judge": null, not an error.
        judge_rows, problem = _optional(judge_file, _load_json_or_jsonl, "judge_grades")
        judge_out: dict[str, Any] | None = None
        if judge_rows:
            # Outside the read: a reason these checks give is the file's, an exception out of them a bug.
            reasons = ((i, grade_row_problem(r)) for i, r in enumerate(judge_rows, start=1))
            reason = next((f"row {i}: {why}" for i, why in reasons if why is not None), None)
            if reason is None:
                j_vals = [r["judge"] for r in judge_rows]
                h_vals = [r["human"] for r in judge_rows]
                levels = max(max(j_vals), max(h_vals)) + 1
                if levels < 2:
                    reason = _ONE_LEVEL
            if reason is not None:
                problem = {"role": "judge_grades", "file": str(judge_file), "detail": f"{judge_file}: {reason}"}
        if problem is not None:
            unread.append(problem)
        elif judge_rows:
            crit_tuples = [
                (r.get("criterion", "default"), r["judge"], r["human"])
                for r in judge_rows
            ]
            overall = judge_agreement(j_vals, h_vals, levels=levels, pass_level=JUDGE_PASS_LEVEL)
            by_crit = judge_by_criterion(crit_tuples, levels=levels, pass_level=JUDGE_PASS_LEVEL)
            judge_out = {
                "overall": overall.as_dict(),
                "by_criterion": {k: v.as_dict() for k, v in by_crit.items()},
            }

        return {
            "shadow": shadow_out,
            "judge": judge_out,
            **({"unread_files": unread} if unread else {}),
        }

    def _drift_inputs(unread: list[dict[str, str]] | None = None) -> tuple[list[Record], list[Record], Any, Path] | None:
        """Both record files and the policies, read as the drift report needs them, and the
        canary's path (errors name it); None when either record file is missing. A policy file
        that cannot be read is a 400, or, given `unread`, is added to it and read as absent."""
        canary_file = _canary_file()
        pol_file = _policy_file()
        if not _present(rec_file) or not _present(canary_file):
            return None
        if unread is None:
            policies = _load_or_400(pol_file, load_policies, pol_file) if _present(pol_file) else None
        else:
            policies, problem = _optional(pol_file, load_policies, "policy")
            if problem is not None:
                unread.append(problem)
        # Read with use_calib so a malformed stored calib is a 400 naming its file; the report
        # still compares raw probabilities, re-parsed by audit_drift.
        refs = _load_or_400(rec_file, read_records, rec_file, require_answer=True, use_calib=True)
        curs = _load_or_400(canary_file, read_records, canary_file, require_answer=True, use_calib=True)
        return refs, curs, policies, canary_file

    def _drift_400(e: RoutingInputError | DriftInputError, canary_file: Path) -> HTTPException:
        from s1ops.cli import command_words  # the CLI imports this module when it serves, so not at the top

        path = rec_file if e.side == "reference" else canary_file
        return HTTPException(status_code=400, detail=f"{path.name}: line {e.line}: {command_words(e, e.message)}")

    def _drift_report(inputs: tuple[list[Record], list[Record], Any, Path] | None) -> dict[str, Any]:
        if inputs is None:
            return audit_drift([], [])
        refs, curs, policies, canary_file = inputs
        try:
            return audit_drift(refs, curs, policies=policies)
        except (RoutingInputError, DriftInputError) as e:
            raise _drift_400(e, canary_file) from None

    @app.get("/api/drift")
    def api_drift() -> dict[str, Any]:
        return _drift_report(_drift_inputs())

    @app.get("/api/drift/histograms")
    def api_drift_histograms() -> dict[str, Any]:
        """The drift report (what /api/drift answers) and its binned scores, from one read of the
        files, so the page never pairs a report with another version's distributions. Where the
        policy file cannot be read, /api/drift is a 400 and this is the report without a policy,
        the file listed under `unread_files`."""
        unread: list[dict[str, str]] = []
        inputs = _drift_inputs(unread)
        report = _drift_report(inputs)
        if inputs is None:
            return {"report": report, "histograms": {"schema": "s1-drift-histograms/1", "distribution": "raw", "bins": 10, "questions": []}}
        refs, curs, _, canary_file = inputs
        try:
            histograms = score_histograms(refs, curs)
        except DriftInputError as e:
            raise _drift_400(e, canary_file) from None
        return {"report": report, "histograms": histograms, **({"unread_files": unread} if unread else {})}

    @app.get("/api/checkpoints")
    def api_checkpoints() -> dict[str, Any]:
        """Every checkpoint the workspace names: in a training manifest, in a training-run record, or
        as the `model_served` of a record. Nothing here refuses a trained item; it counts them. A
        manifest, run record, policy file or promotion report that cannot be read is listed under
        `unread_files`, and what it could overturn is null, never 0 or false; the record files, and two
        run records that were read and name one checkpoint for two runs, are a 400."""
        manifest_files = _matching(training_manifest_paths, MANIFEST_PATTERN)
        run_files = _matching(training_run_paths, TRAINRUN_PATTERN)
        manifests, manifest_files, no_manifest = _read_each(manifest_files, load_manifest_hashed, "training_manifest")
        loaded, run_files, no_run = _read_each(run_files, load_trainrun, "training_run")
        try:
            # The CLI's rule for the records taken (one run per checkpoint, each re-checked), without
            # its refusal of a checkpoint that answered nothing: the view shows that one as it is.
            runs = runs_by_checkpoint(loaded, [run.checkpoint for run in loaded], "the workspace")
        except TrainRunError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        pol_file = _policy_file()
        record_files = [f for f in (rec_file, cmp_file, _canary_file()) if _present(f)]
        # One entry per file, named by the first path to it: two of the record files may be one file, under
        # one spelling or two (`--canary` relative to the current directory, the default under the workspace).
        by_file: dict[tuple[int, int], Path] = {}
        for f in record_files:
            st = os.stat(f)
            by_file.setdefault((st.st_dev, st.st_ino), f)
        records = {str(f): _load_or_400(f, read_records, f) for f in by_file.values()}
        policies, no_policy = _optional(pol_file, load_policies, "policy")
        promotions, promotion_files, no_promotion = _read_each(_promotions(promotion_paths), load_promotion, "promotion")
        unread = [*no_manifest, *no_run, *([no_policy] if no_policy is not None else []), *no_promotion]
        return {
            **checkpoints_report(
                manifests, runs, records, policies or [], promotions, manifests_complete=not no_manifest, runs_complete=not no_run
            ),
            # None of these is among the files read, below.
            **({"unread_files": unread} if unread else {}),
            # For the page only: what was read, and the names the workspace is searched for.
            "display": {
                "files": {
                    "training_manifests": [str(f) for f in manifest_files],
                    "training_runs": [str(f) for f in run_files],
                    "records": list(records),
                    "policy": str(pol_file) if policies is not None else None,
                    "promotions": [str(f) for f in promotion_files],
                },
                "patterns": {
                    "training_manifests": MANIFEST_PATTERN,
                    "training_runs": TRAINRUN_PATTERN,
                    "promotions": f"{PROMOTION_PATTERN}, {PROMOTION_DIR_PATTERN}/promotion.json",
                },
            },
        }

    @app.get("/api/sheet")
    def api_sheet(request: Request) -> JSONResponse:
        """The review sheet to answer, as `read_sheet` reads it: its items' state text, the options, and
        the pieces the page joins with the answers into the completed sheet (`SheetForm.fill`). The
        secret key is never read, so nothing here says which items are flags or what they are labeled."""
        # Docker forwards a bridge address. Only the in-memory exercise generated at
        # startup can cross the bridge. Never open a file on this path.
        if synthetic_review is not None and _local_authority(request):
            raw = synthetic_review
            source = Path("demo_review.md")
        else:
            if not (authenticated(request.scope) or loopback_request_allowed(request)):
                raise HTTPException(status_code=403, detail=SHEET_REFUSED, headers=NO_STORE)
            if sheet_file is None:
                return JSONResponse({"sheet": None}, headers=NO_STORE)
            if not _present(sheet_file):
                raise HTTPException(status_code=400, detail=f"{sheet_file}: not found", headers=NO_STORE)
            source = sheet_file
            raw = _load_or_400(source, source.read_bytes)
        form = _load_or_400(source, read_sheet, _load_or_400(source, _decoded, raw))
        return JSONResponse(
            {
                "sheet": {
                    **({"temporary_demo": True} if temporary_demo else {}),
                    **({"memory_only": True} if authenticated(request.scope) else {}),
                    "file_name": source.name,
                    "sheet_sha256": hashlib.sha256(raw).hexdigest(),
                    "question_id": form.question_id,
                    "header": form.header,
                    "options": list(form.options),
                    "items": [{"n": it.n, "state": it.state, "answer": it.answer} for it in form.items],
                    "pieces": list(form.pieces),
                }
            },
            headers=NO_STORE,
        )

    return app

