"""Run one part of the benchmark, print its table and say what was measured.

From the repository root, with the interpreter of an environment that holds the rivals:

    PYTHONPATH="$PWD/src" python -m bench.run labels --data FILE --source checkout
    python -m bench.run labels --data FILE --source other
    PYTHONPATH="$PWD/src" python -m bench.run drift --data FILE --source checkout --rival nannyml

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
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from importlib import metadata
from pathlib import Path

import numpy as np

from bench.common import BenchInputError, Source, data_file, load_case, load_sources
from bench.parts import accuracy, drift, labels, thresholds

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


def _checked_worker(expected: str) -> dict:
    """What a worker imported. Every job starts here: nothing is read or measured unless this
    process imported the s1ops `--source` names and has the rivals' usage reporting switched off."""
    about = imported_s1ops()
    about["no_usage_reports"] = all(os.environ.get(k) == v for k, v in NO_USAGE_REPORTS.items())
    problem = source_problem(expected, about["s1ops_file"])
    if problem:
        raise BenchInputError(f"a worker: {problem}")
    if not about["no_usage_reports"]:
        raise BenchInputError("a worker would run without the rivals' usage reporting switched off")
    return about


def _labels_job(job: tuple[Source, str, int, bool, str]) -> dict:
    """One case and kind, in a worker."""
    source, kind, repeats, rivals, expected = job
    about = _checked_worker(expected)
    about["rows"] = labels.measure(load_case(source), kind, repeats=repeats, rivals=rivals)
    return about


def _drift_job(job: tuple[Source, int, int, str | None, str]) -> dict:
    """One case and size, in a worker."""
    source, n, repeats, rival, expected = job
    about = _checked_worker(expected)
    about["rows"] = drift.measure(load_case(source), sizes=(n,), repeats=repeats, rival=rival)
    return about


def _thresholds_job(job: tuple[Source, float, int, int, bool, str]) -> dict:
    """One case, budget and size, in a worker."""
    source, budget, n, repeats, rivals, expected = job
    about = _checked_worker(expected)
    about["rows"] = thresholds.measure(load_case(source), budgets=(budget,), sizes=(n,), repeats=repeats, rivals=rivals)
    return about


def _accuracy_job(job: tuple[Source, str, int, bool, str]) -> dict:
    """One case and shift, in a worker."""
    source, shift, repeats, rivals, expected = job
    about = _checked_worker(expected)
    about["rows"] = accuracy.measure(load_case(source), shifts=(shift,), repeats=repeats, rivals=rivals)
    return about


def _run(job: Callable[[tuple], dict], work: list[tuple], jobs: int, source: str) -> tuple[list[dict], list[dict]]:
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return worker_rows(list(pool.map(job, work)), source, imported_s1ops()["s1ops_file"])


def run_labels(sources: list[Source], *, flips: list[str], repeats: int, rivals: bool, jobs: int, source: str) -> tuple[list[dict], list[dict]]:
    return _run(_labels_job, [(s, kind, repeats, rivals, source) for kind in flips for s in sources], jobs, source)


def run_drift(sources: list[Source], *, sizes: list[int], repeats: int, rival: str | None, jobs: int, source: str) -> tuple[list[dict], list[dict]]:
    return _run(_drift_job, [(s, n, repeats, rival, source) for n in sizes for s in sources], jobs, source)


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


def run_thresholds(
    sources: list[Source], *, budgets: list[float], sizes: list[int], repeats: int, rivals: bool, jobs: int, source: str
) -> tuple[list[dict], list[dict]]:
    work = [(s, budget, n, repeats, rivals, source) for budget in budgets for n in sizes for s in sources]
    return _run(_thresholds_job, work, jobs, source)


def run_accuracy(sources: list[Source], *, repeats: int, rivals: bool, jobs: int, source: str) -> tuple[list[dict], list[dict]]:
    return _run(_accuracy_job, [(s, shift, repeats, rivals, source) for shift in accuracy.SHIFTS for s in sources], jobs, source)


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


def drift_table(rows: list[dict], shift: str) -> str:
    """The rows of one shift as text: for each size, one line per case, then the mean of the lines."""
    mine = [r for r in rows if r["shift"] == shift]
    columns = list(dict.fromkeys(r["column"] for r in mine))
    lines: dict[int, dict[str, dict[str, float]]] = {}
    for r in mine:
        lines.setdefault(r["n"], {}).setdefault(r["case"], {})[r["column"]] = r["rate"]
    width = max([len("mean"), *(len(r["case"]) for r in mine)])
    repeats = len(mine[0]["alerts"]) if mine else 0
    what = "no shift: false alarms" if shift == "none" else f"{shift} shift: detected"
    out = [f"{what}, % of {repeats} repeats", f"{'':{width}} {'n':>5} " + " ".join(f"{c:>14}" for c in columns)]
    for n, cases in lines.items():
        table = [(case, [values[c] for c in columns]) for case, values in cases.items()]
        for case, values in [*table, ("mean", np.mean([v for _, v in table], 0))]:
            out.append(f"{case:{width}} {n:5} " + " ".join(f"{v:14.1f}" for v in values))
    return "\n".join(out)


def thresholds_table(rows: list[dict], measure: str) -> str:
    """One measure as text: one line per case, budget and size, then what the column comes to."""
    columns = list(dict.fromkeys(r["column"] for r in rows))
    lines: dict[tuple[str, float, int], dict[str, float]] = {}
    for r in rows:
        lines.setdefault((r["case"], r["budget"], r["n"]), {})[r["column"]] = r[measure]
    width = max([len("mean"), *(len(case) for case, _, _ in lines)])
    title = {"over_budget": "truly over the budget", "wrote": "a threshold was written", "coverage": "mean coverage"}[measure]
    repeats = len(rows[0]["thresholds"]) if rows else 0
    out = [f"{title}, % of {repeats} repeats", f"{'':{width}} {'budget':>6} {'n':>5} " + " ".join(f"{c:>14}" for c in columns)]
    for (case, budget, n), values in lines.items():
        out.append(f"{case:{width}} {budget:6} {n:5} " + " ".join(f"{values[c]:14.1f}" for c in columns))
    return "\n".join(out)


def thresholds_summary(rows: list[dict]) -> str:
    """One line per rule over every case, budget and size: the promise first, then the coverage."""
    allowed = 100 * (1 - Fraction(str(thresholds.LEVEL)))
    out = [f"{'':14} {'worst over %':>13} {f'over {float(allowed):g}% in':>13} {'wrote %':>9} {'coverage %':>11}  promise"]
    for column in dict.fromkeys(r["column"] for r in rows):
        mine = [r for r in rows if r["column"] == column]
        # Counted, not compared as percents: 50 of 1,000 is the promise kept, whatever 100 * 0.05 is.
        broken = sum(Fraction(round(r["over_budget"] * len(r["thresholds"]) / 100), len(r["thresholds"])) * 100 > allowed for r in mine)
        promise = "none" if column not in thresholds.PROMISES else "broken" if broken else "kept"
        wrote, coverage = (np.mean([r[m] for r in mine]) for m in ("wrote", "coverage"))
        out.append(f"{column:14} {max(r['over_budget'] for r in mine):13.1f} {f'{broken} of {len(mine)}':>13} {wrote:9.1f} {coverage:11.2f}  {promise}")
    return "\n".join(out)


def accuracy_table(rows: list[dict], shift: str) -> str:
    """The rows of one shift as text: one line per case, then the mean of the lines and of the signed errors."""
    mine = [r for r in rows if r["shift"] == shift]
    columns = list(dict.fromkeys(r["column"] for r in mine))
    lines: dict[str, dict[str, dict]] = {}
    for r in mine:
        lines.setdefault(r["case"], {})[r["column"]] = r
    width = max([len("mean signed"), *(len(case) for case in lines)])
    repeats = len(mine[0]["errors"]) if mine else 0
    what = "no shift" if shift == "none" else f"{shift} shift"
    out = [f"{what}: mean absolute error of the estimated accuracy, points, {repeats} chunks of {accuracy.CHUNK}", f"{'':{width}} " + " ".join(f"{c:>13}" for c in columns)]
    table = [(case, [values[c]["mae"] for c in columns]) for case, values in lines.items()]
    means = [(name, np.mean([[values[c][key] for c in columns] for values in lines.values()], 0)) for name, key in (("mean", "mae"), ("mean signed", "bias"))]
    for name, values in [*table, *means]:
        out.append(f"{name:{width}} " + " ".join(f"{v:13.1f}" for v in values))
    return "\n".join(out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bench.run", description="Run one part of the benchmark (bench/README.md).")
    parts = parser.add_subparsers(dest="part", required=True)
    every = argparse.ArgumentParser(add_help=False)
    every.add_argument("--data", help="the JSON file listing the records files (default: $S1_BENCH_DATA)")
    every.add_argument("--source", required=True, choices=SOURCES, help="the s1ops this run must import: this checkout's, or any other copy")
    every.add_argument("--jobs", type=int, default=1, help="worker processes")
    every.add_argument("--out", help="also write the unrounded rows and what was measured to this new JSON file")
    part = parts.add_parser("thresholds", parents=[every], help="part A: a threshold under an error budget, against MAPIE")
    part.add_argument("--no-rivals", action="store_true", help="measure the s1ops columns only; MAPIE is not imported")
    part.add_argument("--budgets", nargs="+", type=float, default=list(thresholds.BUDGETS), help="error budgets (the protocol's are the default)")
    part.add_argument("--sizes", nargs="+", type=int, default=list(thresholds.SIZES), help="records per sample (the protocol's are the default)")
    part.add_argument("--repeats", type=int, default=thresholds.REPEATS, help="repeats per budget and size (the protocol's is the default)")
    part = parts.add_parser("labels", parents=[every], help="part C: label errors, against cleanlab")
    part.add_argument("--no-rivals", action="store_true", help="measure the s1ops columns only; cleanlab is not imported")
    part.add_argument("--flips", nargs="+", choices=labels.FLIPS, default=list(labels.FLIPS), help="how a wrong label is chosen")
    part.add_argument("--repeats", type=int, default=labels.REPEATS, help="repeats per rate (the protocol's is the default)")
    part = parts.add_parser("drift", parents=[every], help="part D: drift, against Evidently or NannyML")
    rival = part.add_mutually_exclusive_group()
    rival.add_argument("--rival", choices=list(drift.RIVALS), default="evidently", help="the tool beside s1ops; each needs its own environment")
    rival.add_argument("--no-rivals", action="store_true", help="measure the s1ops column only; no rival is imported")
    part.add_argument("--sizes", nargs="+", type=int, default=list(drift.SIZES), help="records per side (the protocol's are the default)")
    part.add_argument("--repeats", type=int, default=drift.REPEATS, help="repeats per size and shift (the protocol's is the default)")
    part = parts.add_parser("accuracy", parents=[every], help="part E: live accuracy without labels, against NannyML's CBPE")
    part.add_argument("--no-rivals", action="store_true", help="measure the columns that need no rival; NannyML is not imported")
    part.add_argument("--repeats", type=int, default=accuracy.REPEATS, help="chunks per shift (the protocol's is the default)")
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
        if args.part == "labels" and len(set(args.flips)) != len(args.flips):
            raise BenchInputError("--flips names a kind twice")
        if args.part in ("thresholds", "drift") and (min(args.sizes) < 1 or len(set(args.sizes)) != len(args.sizes)):
            raise BenchInputError("--sizes needs different numbers, each at least 1")
        if args.part == "thresholds" and len(set(args.budgets)) != len(args.budgets):
            raise BenchInputError("--budgets names a budget twice")
        if args.out == "":
            raise BenchInputError("--out needs a path")
        data = data_file(args.data)
        sources = load_sources(data)
        if args.out is not None and os.path.lexists(args.out):
            # Said before the run rather than after it; `write_new` is what refuses.
            raise BenchInputError(f"--out {args.out} already exists; a result is written as a new file, and nothing was measured")
        if args.part == "labels":
            rows, workers = run_labels(sources, flips=args.flips, repeats=args.repeats, rivals=not args.no_rivals, jobs=args.jobs, source=args.source)
            tables = [labels_table(rows, kind) for kind in args.flips]
        elif args.part == "thresholds":
            rows, workers = run_thresholds(
                sources, budgets=args.budgets, sizes=args.sizes, repeats=args.repeats, rivals=not args.no_rivals, jobs=args.jobs, source=args.source
            )
            tables = [*(thresholds_table(rows, m) for m in thresholds.MEASURES), thresholds_summary(rows)]
        elif args.part == "accuracy":
            rows, workers = run_accuracy(sources, repeats=args.repeats, rivals=not args.no_rivals, jobs=args.jobs, source=args.source)
            tables = [accuracy_table(rows, shift) for shift in accuracy.SHIFTS]
        else:
            rival = None if args.no_rivals else args.rival
            rows, workers = run_drift(sources, sizes=args.sizes, repeats=args.repeats, rival=rival, jobs=args.jobs, source=args.source)
            tables = [drift_table(rows, shift) for shift in drift.SHIFTS]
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
    for table in tables:
        print()
        print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
