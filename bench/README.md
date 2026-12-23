# Benchmark against other tools

A measurement of what s1ops claims to do, beside the tools a reader could use instead.
[The protocol](PROTOCOL.md) was written before any result, with one dated addition made after part C
was seen and marked so; [the results](RESULTS.md) summarize the first run of all five parts, losses
included.

What can be rerun from here is part C (label errors, against cleanlab) and part D (drift, against
Evidently and NannyML), on records of your own: the records of the first run are not in the
repository. A change to the label ranking is judged by the rows of part C it moves, a change to
the drift alerts by those of part D.

The harness is not part of the package or the Docker image, and the suite does not need a rival:
each is installed in an environment of its own, and `tests/test_bench_smoke.py` runs the s1ops side
on the demo's records without them.

## Parts

| Part | Question | Rival | Command |
|---|---|---|---|
| C | Which labels are wrong? | cleanlab | `python -m bench.run labels ...`, as under [Run](#run) |
| D | Did the answers change? | Evidently | `python -m bench.run drift ...` |
| D | The same | NannyML | `python -m bench.run drift --rival nannyml ...` |

Parts A (thresholds), B (calibration) and E (live accuracy) were run once by scripts that are not
here yet; their rows in the results are from that run.

## How part C counts

- Each records file is one case. In its scored split, `k = round(rate * n)` labels are replaced by
  another class, for the rates 0.05 and 0.10, 50 times each.
- `random`: the new label is any other class, with equal chance. `confusable`: a class drawn in
  proportion to the mean probability the model gives it on records of the old label, plus 1e-6, so
  a class the model never predicts can still be drawn, rarely.
- Each tool orders the records and its first `k` are its answer. A hit is a record whose label was
  replaced; a label that was wrong before is unknown to the benchmark, so finding it is charged a
  miss, to every tool.
- s1ops' default order takes the labels in turn (the labels as given, so after the replacement, in
  string order), each label giving its most suspect record left. Once a label has no suspect
  left, its turns go to records that agree with it. `nobal` is the order by score
  alone (`balance=False`, `--no-balance`).
- A line of the table is the mean of the 50 repeats of one case and rate. The `mean` line is the
  mean of the lines, so each case and rate weighs the same whatever its size.

## How part D counts

- Each records file is one case. Both sides of a comparison are `n` records drawn with replacement
  from its scored split, for `n` = 100, 300 and 1000, 500 times each. The reference is drawn evenly.
- `none`: the current side is drawn evenly too, so every alert is a false alarm. `low-conf`:
  records under the median top probability are three times as likely. `errors`: wrongly answered
  records are twice as likely, so accuracy falls. An alert under a shift is a detection.
- Every tool judges the same draws through its public API. s1ops alerts when `audit_drift` gives a
  status of `WARN` or `CRITICAL`; Evidently when the test of `ValueDrift` fails (it picks the test by
  the data: Kolmogorov-Smirnov up to 1,000 records with more than five distinct scores); NannyML when any
  chunk of the current side has an alert. NannyML's default is ten chunks a side at the protocol's
  sizes (a size ten does not divide makes more, 15 records 15) and an alert only above the mean + 3
  std of the reference chunks' distances, never below the mean - 3 std the protocol also names.
  `nannyml JS>0.1` is the current side as one chunk against that constant.
- A wrong answer is one whose top class is not the label, the first class on a tie.
- The rivals are given one number per record, the one s1ops compares: the top probability for choice
  and score, `p` for noul. The protocol names the top probability only, since the first run had only
  choice questions; `p` is this harness's addition.
- Detection is worth reading only beside the false alarms: a tool that always alerts detects
  everything.
- The `mean` line of a size is the mean of its cases.

## Data

`--data FILE` (or `S1_BENCH_DATA`) names a JSON file listing records files
([the record format](../docs/PYTHON.md#bring-your-own-records)):

```json
{"sources": [
  {"name": "klue-ynat model-a", "path": "/data/records/model-a.jsonl"},
  {"name": "klue-ynat model-b", "path": "/data/records/model-b.jsonl", "fit_split": "cal", "score_split": "eval"}
]}
```

A relative `path` is read from that file's folder. Each records file holds one group, which is one
question answered by one model, in two splits: `fit_split` (default `val`) to fit a temperature on
and `score_split` (default `test`) to score on.

- Rows without an answer, without a label, or answered by another model than the one requested are
  left out, as `s1ops.select` leaves them out.
- A file is refused when a split holds another number of groups than one, when the two splits
  differ in group or classes, or when an item is in both.
- For part C, the fit split needs labels of at least two classes, and the scored split enough
  records for the smaller rate to replace a label: 10 records round to none and are refused.
- For part D, the scored split needs a right and a wrong answer, and a record under its median top
  probability: without them a shift would change nothing, and the file is refused.

Keep the data file, the records and the result files outside the checkout: they name your records
and their paths. `bench/*.local.json` is ignored by Git as a net, but only on a commit that has
this folder.

## Run

From the repository root, with the interpreter of an environment that holds the rival. Each has its
own: Evidently 0.7.23 cannot be imported beside the pandas 3 of `requirements-main.txt`, though that
file lists it.

| Part | Environment |
|---|---|
| C | `bench/requirements-main.txt` |
| D, Evidently | `bench/requirements-evidently.txt` |
| D, NannyML | `bench/requirements-nannyml.txt` |

```bash
uv venv --python 3.12 --seed /tmp/bench-main
uv pip install --python /tmp/bench-main/bin/python -r bench/requirements-main.txt

# this checkout
PYTHONPATH="$PWD/src" /tmp/bench-main/bin/python -m bench.run labels --data ~/bench/data.json --source checkout --jobs 8 --out ~/bench/labels-head.json
# another copy of s1ops: here the release that environment installed
/tmp/bench-main/bin/python -m bench.run labels --data ~/bench/data.json --source other --jobs 8 --out ~/bench/labels-release.json
```

Part D takes `--data`, `--source`, `--repeats`, `--no-rivals`, `--jobs` and `--out` too, `--sizes`
in place of `--flips`, and `--rival`:

```bash
uv venv --python 3.12 --seed /tmp/bench-evidently
uv pip install --python /tmp/bench-evidently/bin/python -r bench/requirements-evidently.txt
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 /tmp/bench-evidently/bin/python -m bench.run drift --data ~/bench/data.json --source checkout --jobs 8 --out ~/bench/drift-head.json

uv venv --python 3.12 --seed /tmp/bench-nannyml
uv pip install --python /tmp/bench-nannyml/bin/python -r bench/requirements-nannyml.txt
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 /tmp/bench-nannyml/bin/python -m bench.run drift --rival nannyml --data ~/bench/data.json --source checkout --jobs 8 --out ~/bench/drift-head-nannyml.json
```

- `--source` is required and checked in the command's process and in each worker, before anything
  is measured: a checkout and an installed release can carry one version number, so the version
  proves nothing. `checkout` is exactly this checkout's `src/s1ops`. `other` is any other copy:
  the command prints the path it imported, and whether that is the copy you meant is yours to read
  from it. A worker that imported another copy than the command is refused.
- `--out` writes the unrounded rows, each repeat's count included, with the path of the s1ops that
  was imported, the harness's commit and whether its tree had changes, and the version of every
  rival. It is written as a new file: a path that exists, under any name, is refused before
  anything is measured and never replaced, so give each run its own.
- `--no-rivals` measures the s1ops columns alone and imports no rival.

### For a pull request

Run the head as `--source checkout`. Run the base from the same checkout as `--source other`, with
a worktree of the base commit as the copy, so one harness measures both and a base without this
folder can be measured too:

```bash
git worktree add /tmp/s1ops-base <base commit>
PYTHONPATH=/tmp/s1ops-base/src /tmp/bench-main/bin/python -m bench.run labels --data ~/bench/data.json --source other --jobs 8 --out ~/bench/labels-base.json
```

For part D it is the same with `drift` and the Evidently environment. Give the `mean` line of each
table (one per size in part D), base and head. The case names and the paths in a result file
are your own: leave them out of what you publish.

## Usage reporting

NannyML and Evidently report usage unless told not to. `bench.run` sets
`NML_DISABLE_USAGE_LOGGING` and `DO_NOT_TRACK` before any rival is imported and refuses a worker
that does not have them. cleanlab 2.9.0 has no usage reporting: its package imports no network
library.

## Limits

Simulated label errors and shifts on a few record files say how a rule does under those conditions,
not how it does on your data.
