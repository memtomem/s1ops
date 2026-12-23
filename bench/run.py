"""Run one part of the benchmark, print its table and say what was measured.

From the repository root, with the interpreter of an environment that holds the rivals:

    PYTHONPATH="$PWD/src" python -m bench.run labels --data FILE --source checkout
    python -m bench.run labels --data FILE --source other

`--source` says whether the run must have imported this checkout's s1ops or another copy, and it
is checked in this process and in every worker before anything is measured: an installed release
and a checkout can carry the same version number.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib import metadata
from pathlib import Path

import numpy as np

from bench.common import BenchInputError, Source, data_file, load_case, load_sources
from bench.parts import labels

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("checkout", "other")
# Rivals report usage unless told not to, and the records are not ours to send anywhere. Set before
# any rival is imported; a worker inherits them. NannyML reads the first, Evidently the second.
NO_USAGE_REPORTS = {"NML_DISABLE_USAGE_LOGGING": "1", "DO_NOT_TRACK": "1"}
VERSIONS_OF = ("numpy", "scipy", "scikit-learn", "pandas", "cleanlab", "mapie", "evidently", "nannyml")


def imported_s1ops() -> dict:
    import s1ops

    return {"s1ops_file": str(Path(s1ops.__file__).resolve()), "s1ops_version": s1ops.__version__}


def source_problem(expected: str, imported: str) -> str | None:
    """Why the imported s1ops is not the one `--source` names, or None. `checkout` is exactly this
    checkout's package; `other` is any other copy, such as a release an environment installed, and
    which copy it is stays for the reader of the path the run prints: nothing here tells a release
    from another source tree."""
    checkout = ROOT / "src" / "s1ops" / "__init__.py"
    if expected == "checkout" and Path(imported) != checkout:
        return f'--source checkout needs s1ops from {checkout}, but {imported} was imported; run with PYTHONPATH="{ROOT / "src"}"'
    if expected == "other" and Path(imported) == checkout:
        return f"--source other, but this checkout's s1ops was imported ({imported}); run without PYTHONPATH"
    return None


def write_new(path: str, text: str) -> None:
    """Write `text` as a new file only its owner can read. Nothing that exists is replaced, whatever
    name it is reached by (an input of the run, a link to one, an earlier result): the path is
    created or the write is refused, with no comparison of files to get wrong."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # a symbolic link is refused too
    except FileExistsError:
        raise BenchInputError(f"--out {path} already exists; a result is written as a new file") from None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
    except BaseException:
        os.unlink(path)  # the file this call made: a partial result would block the next run
        raise


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def measured(source: str, workers: list[dict]) -> dict:
    """What a result file needs to be compared with another: which s1ops the command and each
    worker imported, which harness, which rivals."""
    status = _git("status", "--porcelain")
    return {
        "source": source,
        **imported_s1ops(),
        "workers": workers,
        # Of the checkout this harness runs from, which under `--source other` is not the s1ops measured.
        "harness_commit": _git("rev-parse", "HEAD"),
        "harness_dirty": None if status is None else bool(status),
        "python": platform.python_version(),
        "versions": {name: _version(name) for name in VERSIONS_OF},
    }


def _labels_job(job: tuple[Source, str, int, bool, str]) -> dict:
    """One case and kind, in a worker. Nothing is read or measured unless this process imported the
    s1ops `--source` names and has the rivals' usage reporting switched off."""
    source, kind, repeats, rivals, expected = job
    about = imported_s1ops()
    about["no_usage_reports"] = all(os.environ.get(k) == v for k, v in NO_USAGE_REPORTS.items())
    problem = source_problem(expected, about["s1ops_file"])
    if problem:
        raise BenchInputError(f"a worker: {problem}")
    if not about["no_usage_reports"]:
        raise BenchInputError("a worker would run without the rivals' usage reporting switched off")
    about["rows"] = labels.measure(load_case(source), kind, repeats=repeats, rivals=rivals)
    return about


def run_labels(sources: list[Source], *, flips: list[str], repeats: int, rivals: bool, jobs: int, source: str) -> tuple[list[dict], list[dict]]:
    work = [(s, kind, repeats, rivals, source) for kind in flips for s in sources]
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return worker_rows(list(pool.map(_labels_job, work)), source, imported_s1ops()["s1ops_file"])


def worker_rows(done: list[dict], source: str, parent: str) -> tuple[list[dict], list[dict]]:
    """Every worker's rows, in order, and the s1ops the workers imported; refused unless each worker
    imported the copy the command did (`parent`), which is the one `--source` names, and ran with
    usage reporting switched off."""
    rows, workers = [], []
    for result in done:
        problem = source_problem(source, result["s1ops_file"])
        if problem:
            raise BenchInputError(f"a worker: {problem}")
        if result["s1ops_file"] != parent:
            raise BenchInputError(f"a worker imported s1ops from {result['s1ops_file']}, the command from {parent}")
        if not result["no_usage_reports"]:
            raise BenchInputError("a worker ran without the rivals' usage reporting switched off")
        seen = {"s1ops_file": result["s1ops_file"], "s1ops_version": result["s1ops_version"]}
        if seen not in workers:
            workers.append(seen)
        rows.extend(result["rows"])
    return rows, workers


def labels_table(rows: list[dict], kind: str) -> str:
    """The rows of one kind of flip as text, one line per case and rate, then the mean of the lines."""
    mine = [r for r in rows if r["flips"] == kind]
    columns = list(dict.fromkeys(r["column"] for r in mine))
    lines: dict[tuple[str, float], dict[str, float]] = {}
    for r in mine:
        lines.setdefault((r["case"], r["rate"]), {})[r["column"]] = r["precision"]
    width = max([len("mean"), *(len(case) for case, _ in lines)])
    repeats = len(mine[0]["hits"]) if mine else 0
    out = [
        f"{kind} flips: precision % among the top k = labels flipped, mean of {repeats}",
        f"{'':{width}} {'rate':>5} " + " ".join(f"{c:>13}" for c in columns),
    ]
    for (case, rate), values in lines.items():
        out.append(f"{case:{width}} {rate:5} " + " ".join(f"{values[c]:13.1f}" for c in columns))
    if lines:
        means = np.mean([[values[c] for c in columns] for values in lines.values()], 0)
        out.append(f"{'mean':{width}} {'':5} " + " ".join(f"{v:13.1f}" for v in means))
    return "\n".join(out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bench.run", description="Run one part of the benchmark (bench/README.md).")
    parts = parser.add_subparsers(dest="part", required=True)
    part = parts.add_parser("labels", help="part C: label errors, against cleanlab")
    part.add_argument("--data", help="the JSON file listing the records files (default: $S1_BENCH_DATA)")
    part.add_argument("--source", required=True, choices=SOURCES, help="the s1ops this run must import: this checkout's, or any other copy")
    part.add_argument("--flips", nargs="+", choices=labels.FLIPS, default=list(labels.FLIPS), help="how a wrong label is chosen")
    part.add_argument("--repeats", type=int, default=labels.REPEATS, help="repeats per rate (the protocol's is the default)")
    part.add_argument("--no-rivals", action="store_true", help="measure the s1ops columns only; cleanlab is not imported")
    part.add_argument("--jobs", type=int, default=1, help="worker processes")
    part.add_argument("--out", help="also write the unrounded rows and what was measured to this new JSON file")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ.update(NO_USAGE_REPORTS)
    try:
        problem = source_problem(args.source, imported_s1ops()["s1ops_file"])
        if problem:
            raise BenchInputError(problem)
        if args.repeats < 1 or args.jobs < 1:
            raise BenchInputError("--repeats and --jobs must be at least 1")
        if len(set(args.flips)) != len(args.flips):
            raise BenchInputError("--flips names a kind twice")
        if args.out == "":
            raise BenchInputError("--out needs a path")
        data = data_file(args.data)
        sources = load_sources(data)
        if args.out is not None and os.path.lexists(args.out):
            # Said before the run rather than after it; `write_new` is what refuses.
            raise BenchInputError(f"--out {args.out} already exists; a result is written as a new file, and nothing was measured")
        rows, workers = run_labels(sources, flips=args.flips, repeats=args.repeats, rivals=not args.no_rivals, jobs=args.jobs, source=args.source)
        about = measured(args.source, workers)
        if args.out is not None:
            write_new(args.out, json.dumps({"part": args.part, "measured": about, "rows": rows}, indent=1) + "\n")
    except ModuleNotFoundError as error:
        print(f"bench: {error.name} is not installed here: use an environment from bench/requirements-*.txt, or --no-rivals", file=sys.stderr)
        return 1
    except ImportError as error:
        print(f"bench: a rival could not be imported ({error}): use an environment from bench/requirements-*.txt, or --no-rivals", file=sys.stderr)
        return 1
    except (BenchInputError, OSError, ValueError) as error:
        print(f"bench: {error}", file=sys.stderr)
        return 1
    print(f"s1ops {about['s1ops_version']} ({about['source']}: {about['s1ops_file']}); harness commit {about['harness_commit']}, with changes: {about['harness_dirty']}")
    for kind in args.flips:
        print()
        print(labels_table(rows, kind))
    return 0


if __name__ == "__main__":
    sys.exit(main())
