"""Run one part of the benchmark, print its table and say what was measured.

From the repository root, with the interpreter of an environment that holds the rivals:

    PYTHONPATH="$PWD/src" python -m bench.run labels --data FILE --source checkout
    python -m bench.run labels --data FILE --source installed

`--source` is what the run must have imported, and it is checked in this process and in every
worker: the installed release and a checkout can carry the same version number.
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
SOURCES = ("checkout", "installed")
# Rivals report usage unless told not to, and the records are not ours to send anywhere. Set before
# any rival is imported; a worker inherits them. NannyML reads the first, Evidently the second.
NO_USAGE_REPORTS = {"NML_DISABLE_USAGE_LOGGING": "1", "DO_NOT_TRACK": "1"}
VERSIONS_OF = ("numpy", "scipy", "scikit-learn", "pandas", "cleanlab", "mapie", "evidently", "nannyml")


def imported_s1ops() -> str:
    import s1ops

    return str(Path(s1ops.__file__).resolve())


def source_problem(expected: str, imported: str) -> str | None:
    """Why the imported s1ops is not the one `--source` names, or None."""
    if expected == "checkout":
        wanted = ROOT / "src" / "s1ops" / "__init__.py"
        hint = f'run with PYTHONPATH="{ROOT / "src"}"'
    else:
        # An editable install has no such file in its environment, so it is refused here too.
        try:
            wanted = Path(metadata.distribution("s1ops").locate_file("s1ops/__init__.py")).resolve()
        except metadata.PackageNotFoundError:
            return "--source installed, but this environment has no s1ops installed"
        hint = "run without PYTHONPATH, in an environment with the release installed (not an editable install)"
    if Path(imported) != wanted:
        return f"--source {expected} needs s1ops from {wanted}, but {imported} was imported; {hint}"
    return None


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


def measured(source: str) -> dict:
    """What a result file needs to be compared with another: which s1ops, which harness, which rivals."""
    import s1ops

    status = _git("status", "--porcelain")
    return {
        "source": source,
        "s1ops_file": imported_s1ops(),
        "s1ops_version": s1ops.__version__,
        "commit": _git("rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
        "python": platform.python_version(),
        "versions": {name: _version(name) for name in VERSIONS_OF},
    }


def _labels_job(job: tuple[Source, str, int, bool]) -> dict:
    source, kind, repeats, rivals = job
    return {
        "s1ops_file": imported_s1ops(),
        "no_usage_reports": all(os.environ.get(k) == v for k, v in NO_USAGE_REPORTS.items()),
        "rows": labels.measure(load_case(source), kind, repeats=repeats, rivals=rivals),
    }


def run_labels(sources: list[Source], *, flips: list[str], repeats: int, rivals: bool, jobs: int, source: str) -> list[dict]:
    work = [(s, kind, repeats, rivals) for kind in flips for s in sources]
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return worker_rows(list(pool.map(_labels_job, work)), source)


def worker_rows(done: list[dict], source: str) -> list[dict]:
    """Every worker's rows, in order; refused unless each worker imported the s1ops `--source` names
    and ran with the rivals' usage reporting switched off."""
    rows = []
    for result in done:
        problem = source_problem(source, result["s1ops_file"])
        if problem:
            raise BenchInputError(f"a worker: {problem}")
        if not result["no_usage_reports"]:
            raise BenchInputError("a worker ran without the rivals' usage reporting switched off")
        rows.extend(result["rows"])
    return rows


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
    part.add_argument("--source", required=True, choices=SOURCES, help="the s1ops this run must measure")
    part.add_argument("--flips", nargs="+", choices=labels.FLIPS, default=list(labels.FLIPS), help="how a wrong label is chosen")
    part.add_argument("--repeats", type=int, default=labels.REPEATS, help="repeats per rate (the protocol's is the default)")
    part.add_argument("--no-rivals", action="store_true", help="measure the s1ops columns only; no rival is imported")
    part.add_argument("--jobs", type=int, default=1, help="worker processes")
    part.add_argument("--out", help="also write the unrounded rows and what was measured to this JSON file")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ.update(NO_USAGE_REPORTS)
    try:
        problem = source_problem(args.source, imported_s1ops())
        if problem:
            raise BenchInputError(problem)
        if args.repeats < 1 or args.jobs < 1:
            raise BenchInputError("--repeats and --jobs must be at least 1")
        sources = load_sources(data_file(args.data))
        rows = run_labels(sources, flips=args.flips, repeats=args.repeats, rivals=not args.no_rivals, jobs=args.jobs, source=args.source)
    except ModuleNotFoundError as error:
        print(f"bench: {error.name} is not installed here: use an environment from bench/requirements-*.txt, or --no-rivals", file=sys.stderr)
        return 1
    except (BenchInputError, OSError, ValueError) as error:
        print(f"bench: {error}", file=sys.stderr)
        return 1
    about = measured(args.source)
    print(f"s1ops {about['s1ops_version']} ({about['source']}: {about['s1ops_file']}), commit {about['commit']}, dirty: {about['dirty']}")
    for kind in args.flips:
        print()
        print(labels_table(rows, kind))
    if args.out:
        Path(args.out).write_text(json.dumps({"part": args.part, "measured": about, "rows": rows}, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
