# Benchmark against other tools

A repeatable measurement of what s1ops claims to do, beside the tools a reader could use instead:
[the protocol](PROTOCOL.md) was written before any result, with one dated addition made after part C
was seen and marked so; [the results](RESULTS.md) hold each part's mean rows, losses included. A change to a statistical rule is judged by the rows it moves.

It is not part of the package, the Docker image or the test suite's dependencies: the rivals are
installed in environments of their own, and `tests/test_bench_smoke.py` runs the s1ops side on the
demo's records without them.

## Parts

| Part | Question | Rival | Command |
|---|---|---|---|
| C | Which labels are wrong? | cleanlab | `python -m bench.run labels ...`, as under [Run](#run) |

Parts A (thresholds), B (calibration), D (drift) and E (live accuracy) were run once by scripts
that are not here yet; their rows in the results are from that run.

## Data

The records are not in the repository. `--data FILE` (or `S1_BENCH_DATA`) names a JSON file listing
records files of your own:

```json
{"sources": [
  {"name": "klue-ynat model-a", "path": "/data/records/model-a.jsonl"},
  {"name": "klue-ynat model-b", "path": "/data/records/model-b.jsonl", "fit_split": "cal", "score_split": "eval"}
]}
```

A relative `path` is read from that file's folder. Each records file holds one group, which is one
question answered by one model, in two splits: `fit_split` (default `val`) to fit a temperature on
and `score_split` (default `test`) to score on. A file is refused when a split holds another number
of groups than one, when the two splits differ in group or classes, or when an item is in both.
Keep the records outside the checkout. `bench/*.local.json` is ignored by Git: the data file and
the result files can stay there, since they name your records and their paths.

## Run

From the repository root, with the interpreter of an environment that holds the rivals:

```bash
uv venv --python 3.12 --seed /tmp/bench-main
uv pip install --python /tmp/bench-main/bin/python -r bench/requirements-main.txt

# this checkout
PYTHONPATH="$PWD/src" /tmp/bench-main/bin/python -m bench.run labels --data bench/data.local.json --source checkout --jobs 8 --out bench/labels.local.json
# the release that environment installed
/tmp/bench-main/bin/python -m bench.run labels --data bench/data.local.json --source other --jobs 8
```

`--source` is required and checked in the command's process and in each worker, before anything
is measured: the checkout and an installed release can carry one version number, so the version
proves nothing. `checkout` is exactly this checkout's `src/s1ops`. `other` is any other copy: the
command prints the path it imported, and whether that is the release you meant is yours to read
from it. `--out` writes the unrounded rows, each repeat's count included, with the path of the
s1ops the command and its workers imported, the commit, whether the tree had changes, and the
version of every rival. It is written as a new file: a path that exists, under any name, is
refused before anything is measured and never replaced. `--no-rivals` measures the s1ops columns
alone and imports no rival.

For a pull request that changes a rule, run the command on the base commit and on the head, with
one data file and one environment, and give the `mean` line of each table. The case names and the
paths in a result file are your own: leave them out of what you publish.

## Usage reporting

NannyML and Evidently report usage unless told not to. `bench.run` sets
`NML_DISABLE_USAGE_LOGGING` and `DO_NOT_TRACK` before any rival is imported and refuses a worker
that does not have them. cleanlab 2.9.0, the only rival imported so far, has no usage reporting:
its package imports no network library.

## Limits

Simulated label errors and i.i.d. resamples of a few record files say how a rule ranks under those
conditions, not how it does on your data. Only a label the benchmark replaced is a hit: one that
was wrong before is unknown to it, so a tool that finds it is charged a miss.
