# Benchmark against other tools

A measurement of what s1ops claims to do, beside the tools a reader could use instead.
[The protocol](PROTOCOL.md) was written before any result, with one dated addition made after part C
was seen and marked so; [the results](RESULTS.md) summarize the first run of all five parts, losses
included.

What can be rerun from here is part C (label errors, against cleanlab), on records of your own:
the records of the first run are not in the repository. A change to the label ranking is judged by
the rows of part C it moves.

The harness is not part of the package or the Docker image, and the suite does not need cleanlab:
it is installed in an environment of its own, and `tests/test_bench_smoke.py` runs the s1ops side
on the demo's records without it.

## Parts

| Part | Question | Rival | Command |
|---|---|---|---|
| C | Which labels are wrong? | cleanlab | `python -m bench.run labels ...`, as under [Run](#run) |

Parts A (thresholds), B (calibration), D (drift) and E (live accuracy) were run once by scripts
that are not here yet; their rows in the results are from that run.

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
  string order), each label giving its most suspect record left. With fewer than `k` suspects under
  one label the turn passes to records that agree with their label. `nobal` is the order by score
  alone (`balance=False`, `--no-balance`).
- A line of the table is the mean of the 50 repeats of one case and rate. The `mean` line is the
  mean of the lines, so each case and rate weighs the same whatever its size.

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
- The fit split needs labels of at least two classes, and the scored split enough records for the
  smaller rate to replace a label: 10 records round to none and are refused.

Keep the data file, the records and the result files outside the checkout: they name your records
and their paths. `bench/*.local.json` is ignored by Git as a net, but only on a commit that has
this folder.

## Run

From the repository root, with the interpreter of an environment that holds cleanlab:

```bash
uv venv --python 3.12 --seed /tmp/bench-main
uv pip install --python /tmp/bench-main/bin/python -r bench/requirements-main.txt

# this checkout
PYTHONPATH="$PWD/src" /tmp/bench-main/bin/python -m bench.run labels --data ~/bench/data.json --source checkout --jobs 8 --out ~/bench/labels-head.json
# another copy of s1ops: here the release that environment installed
/tmp/bench-main/bin/python -m bench.run labels --data ~/bench/data.json --source other --jobs 8 --out ~/bench/labels-release.json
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
- `--no-rivals` measures the s1ops columns alone and does not import cleanlab.

### For a pull request

Run the head as `--source checkout`. Run the base from the same checkout as `--source other`, with
a worktree of the base commit as the copy, so one harness measures both and a base without this
folder can be measured too:

```bash
git worktree add /tmp/s1ops-base <base commit>
PYTHONPATH=/tmp/s1ops-base/src /tmp/bench-main/bin/python -m bench.run labels --data ~/bench/data.json --source other --jobs 8 --out ~/bench/labels-base.json
```

Give the `mean` line of each table, base and head. The case names and the paths in a result file
are your own: leave them out of what you publish.

## Usage reporting

NannyML and Evidently report usage unless told not to. `bench.run` sets
`NML_DISABLE_USAGE_LOGGING` and `DO_NOT_TRACK` before any rival is imported and refuses a worker
that does not have them. cleanlab 2.9.0, the only rival imported so far, has no usage reporting:
its package imports no network library.

## Limits

Simulated label errors on a few record files say how a rule ranks under those conditions, not how
it does on your data.
