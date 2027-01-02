# External training and promotion

[Documentation](README.md) / [Repository](../README.md)

Use this guide when your trainer runs outside s1ops. Read the [probe cost guide](PROBES.md)
before using a live server. The [CLI walkthrough](CLI.md) covers calibration without retraining.

## Prepare a checkpoint

**Beta:** `s1 trainset`, its manifest and run record files, `--training-run` and the Checkpoints view can still change; see [Stability](REFERENCE.md#stability). The `--training-manifest` option and `s1 promote` are not beta, but the manifest file they read is, so an upgrade can ask you to export it again.

s1ops starts no training here ([`s1 compile`](COMPILE.md), which trains a small model of its own kind, is the one exception). It writes down what a checkpoint will train on and refuses to fit or evaluate that checkpoint on those items. The trainer is yours; [Kev](https://github.com/jaredpalmer/kev)'s `kev.train --data` takes the rows the recipe below writes.

```bash
# These run as written on the offline mock, which answers the same whatever the name, so its results judge nothing. Against a
# real server, add to every probe: --backend systemone --base-url URL --usd-per-input-token RATE (see PROBES.md).
#
# questions.json holds the one question these labels answer, here {"tickets": {"type": "noul", "instructions": "..."}}. One
# `label` goes onto every question the row selects (all questions when `"questions"` is omitted), so `s1 probe` refuses a
# single `label` that does not suit them all; for mixed-primitive questions in one file, use per-question `"labels"` (and
# optional `"questions"`).

# 1. Give each states row a `split` (train, cal, eval); `s1 probe` copies it into its records, as it does `label`:
#    {"dataset": "tickets", "item_id": "t1", "state": "...", "split": "train", "label": true}
s1 probe questions.json --no-expand-probes --model current-1 --states states_local.jsonl -o current.jsonl --ledger ledger.jsonl

# 2. Name the new checkpoint and write what it trains on. `--parent previous_manifest.json` adds what a checkpoint it
#    starts from trained on.
s1 trainset export current.jsonl --split train --checkpoint tickets-r1 -o training_manifest.json

# 3. Build train.jsonl with the recipe below, train outside s1ops, then serve the checkpoint under that name and probe the
#    held-out items, with the cal and eval rows of the states file in files of their own. Probe the current model on the
#    same eval rows for step 4's drift.
python3 -c 'import json, sys; sys.stdout.writelines(r for r in sys.stdin if r.strip() and json.loads(r).get("split") == sys.argv[1])' cal < states_local.jsonl > states_cal.jsonl
python3 -c 'import json, sys; sys.stdout.writelines(r for r in sys.stdin if r.strip() and json.loads(r).get("split") == sys.argv[1])' eval < states_local.jsonl > states_eval.jsonl
s1 probe questions.json --no-expand-probes --model current-1 --states states_eval.jsonl -o current_eval.jsonl --ledger ledger.jsonl
s1 probe questions.json --no-expand-probes --model tickets-r1 --states states_cal.jsonl -o candidate_cal.jsonl --ledger ledger.jsonl
s1 probe questions.json --no-expand-probes --model tickets-r1 --states states_eval.jsonl -o candidate_eval.jsonl --ledger ledger.jsonl

# 3b. Record the finished run next to its manifest: exit 2 if train.jsonl holds an item the manifest does not list.
s1 trainset record training_manifest.json --data train.jsonl --weights out/adapter_model.safetensors -o trainrun.json

# 4. Promotion check. A new name starts with no fit and no policy: the current model's `s1 apply` exits 3 on it, and `DecisionGate`
#    raises `ModelServedMismatchError`.
#    `--training-run` adds the run's `trainrun_id` to what `compare` and `policy` print, and the record to a Langfuse export.
s1 compare current_eval.jsonl candidate_eval.jsonl --training-manifest training_manifest.json --training-run trainrun.json
s1 fit candidate_cal.jsonl --training-manifest training_manifest.json -o fits.json
s1 apply candidate_eval.jsonl --fit fits.json -o candidate_eval_calibrated.jsonl
s1 policy tune candidate_eval_calibrated.jsonl --use-calib --training-manifest training_manifest.json --training-run trainrun.json -o policy.json
s1 drift current_eval.jsonl candidate_eval.jsonl
s1 export langfuse candidate_eval_calibrated.jsonl --policy policy.json --training-run trainrun.json -o langfuse_export.json
```

## Evaluate a candidate

`s1 promote` runs step 4's compare, drift, fit, apply and policy tune as one command (`s1 export langfuse` stays its own), with the manifest on every step that takes one, so no step can be run without it:

```bash
s1 promote --current current_eval.jsonl --cal candidate_cal.jsonl --eval candidate_eval.jsonl \
    --training-manifest training_manifest.json --training-run trainrun.json -o promotion/
```

It takes records already probed and calls no backend. It writes `fits.json`, `candidate_eval_calibrated.jsonl` and `policy.json` into the directory, the files the commands above write, and prints one `s1-promotion/1` report, also saved as `promotion.json`: each step's own report under `compare`, `drift`, `fit`, `apply` and `policy`, the candidate's name, and `replaceable`, true when `s1 compare` found every question replaceable.

`--current` is the model in place answering the candidate's evaluation items; `--cal` and `--eval` are each answered by the candidate alone, one `--training-manifest` must be for it, and every question found in `--current` or `--eval` must be compared: at least one item of it answered by both models, and a labeled answer in `--eval` to tune its policy on. Since 0.26.0 a run without that is refused with exit 1; up to 0.25.0 it could report `replaceable: true` and leave the question out. To promote a candidate for some questions only, give files that hold only those.

The model in place must have been asked every item of `--eval`, question by question: an item with no row in `--current` is refused with exit 1, since the comparison would then rest on whatever items the two files happen to share (0.30.0 and earlier needed one). A call that failed has a row without an answer and counts as asked. How much was compared is in the report's `coverage`, one entry per question: `items` in `--eval`, `compared` (answered by both models), `candidate_unanswered` and `current_unanswered` (an item can be in both). Read it before you act on `replaceable`, which needs only the one answered pair per question: with many failed calls it rests on the few items both answered. Items only `--current` holds are not compared, but drift reads them.

A manifest for the model in place goes to `s1 compare` only. `--method`, `--min-n` and the options of `s1 policy tune` (`--error-budget`, `--noul-routing`, `--max-false-pass`, ...) mean what they mean there. A step that refuses keeps its exit code and names itself (`s1: promote: fit: ...`, exit 2 for a trained item).

`compare` and `drift` run before anything is written; a later step that fails leaves the files of the steps before it. Since 0.26.0 the directory must hold none of the four files, so give each run a new one, such as `-o promotion-r2/`, also after a refused run that left some; up to 0.25.0 a second run replaced them, and a refused one could leave its `fits.json` beside the earlier `policy.json`. Each input is read by more than one step, so a FIFO is refused. It exits 0 whatever `replaceable` says: read the report.

`s1 drift` across a rename reports each shared question whose answered `model_served` changed as `CRITICAL`, with that alert, and `--fail-on-critical` exits 4, so read its PSI, D and quantiles here rather than its status. Their p-values do not apply: they assume two independent samples, and here two models answer the same items.

A later run against the promoted checkpoint's own records is the monitor. When a dataset spans multiple questions with different labels, a states row can carry per-question `"labels": {"<question name>": <label>}` and an optional `"questions": [names]` filter so one `s1 probe` covers them all.

## Build training rows from the manifest

**The manifest** (`s1-training-manifest/1`) holds `(dataset, item_id)`, `question_id` and label for each row, plus the checkpoint's name, the split and the records file's SHA-256. It holds no `state` text and no question wording, so `s1 probe` and `s1 labelaudit sheet` stay the only readers of a states file. The trainer joins them from its own local files, checking the wording by `question_id`:

```python
import json

from s1ops import question_id
from s1ops.lint.loader import read_question_entries
from s1ops.monitor.runner import probe_tasks

manifest = json.load(open("training_manifest.json", encoding="utf-8"))
entries, errors = read_question_entries("questions.json")  # read as `s1 probe` reads the file
if errors:
    raise SystemExit("; ".join(errors))
tasks = probe_tasks(entries, probe_mode=False)
wording = {question_id(t.question): t.question.wire_dict() for t in tasks}
states = {}
for line in open("states_local.jsonl", encoding="utf-8"):
    row = json.loads(line)
    states[(row.get("dataset", "default"), str(row["item_id"]))] = row["state"]

rows = {}
for item in manifest["items"]:
    key = (item["dataset"], item["item_id"])
    # dataset and item_id let `s1 trainset record` check this file against the manifest
    row = rows.setdefault(key, {"dataset": key[0], "item_id": key[1], "state": states[key], "questions": {}})
    row["questions"][item["question_id"]] = {**wording[item["question_id"]], "label": item["label"]}

with open("train.jsonl", "w", encoding="utf-8") as f:
    for row in rows.values():
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
```

## Record training and check for overlap

### Training records

The training record (`s1-trainrun/1`, from `s1 trainset record`) ties a checkpoint's name to what produced it: the manifest's SHA-256, the data file's SHA-256 with its row and item counts, the SHA-256 of each `--weights` file by name, and, as you pass them, flat trainer settings (`--trainer`), summary metrics (`--summary`) and per-step metrics (`--steps`, JSONL with an increasing integer `step`).

`--parent-run` links the record of the run a checkpoint started from. `trainrun_id` hashes everything but `created_at`, so the same inputs give the same id, and a record whose contents no longer match its id is refused as a parent.

Before writing, it checks that the data file's `(dataset, item_id)` set is the manifest's: an item the manifest does not list exits 2, since the refusal below would not know the checkpoint trained on it; a listed item with no row exits 1; an inherited item may appear (a replay).

Other fields of a data row, `state` and labels among them, are neither read nor kept, and a trainer setting or summary metric named `state` is refused (exit 1), as the ledger refuses that key: `--training-run` copies these values into reports and the Langfuse export. s1ops parses no trainer's log: convert it to these files first.

### Display a run

`--training-run` is repeatable on `s1 compare`, `s1 policy tune`, `s1 policy curve` and `s1 export langfuse`, one record per checkpoint. A model is matched to a record by name: `model_served` equal to the record's `checkpoint`.

`s1 compare` adds `primary_trainrun_id` and `shadow_trainrun_id` to each question's report; `s1 policy curve` adds `trainrun_id` to each group, and `s1 policy tune` to each policy of its printed summary. The value is `null` for a model no record names.

`s1 policy tune` also writes `trainrun_id` into `policy.json`, on each policy whose model a record names and on no other; it says where the policy came from, like `source_sha256`, is no part of `policy_sha256`, and nothing routes on it. s1ops 0.11.1 and earlier refuse a policy file that has the field, so tune without the option for a reader that old; a policy file tuned without it is what it always was.

`s1 export langfuse` writes each record, as it is on disk, into a `training_runs` list ordered by checkpoint, counts them in `summary.n_training_runs`, and puts `metadata.trainrun_id` on every observation that checkpoint answered; a record's settings and metrics are copied as `s1 trainset record` was given them: none can be named `state`, and keeping other text out of `--trainer` and `--summary` is yours to do.

Without the option, every one of these outputs is what it was. A record whose checkpoint answered no record in the input exits 1, as a manifest does, and so do two different records for one checkpoint, a record whose contents no longer match its `trainrun_id`, and, in `s1 export langfuse --policy`, a record of another run than the one that model's policy names (two runs under one name). There, pass the record of the run that answered the records, and a policy tuned on that run's answers: a record holds only the model's name, so the export cannot tell which run answered, and the record you pass is named on every observation of that checkpoint. Export the answers of two runs under one name separately, each with its own new `--run-name`, since the ids of an export do not hold the training run and a review of one could be taken for the other. Leave `--training-run` out when you do not know which run answered.

The option shows a link and checks nothing about leakage: that is `--training-manifest`, which it neither replaces nor is compared with. `s1 export phoenix` does not take it. In the SDK: `compare_records(..., training_runs=[path])` and `build_langfuse_events(..., training_runs=[load_trainrun(path)])`.

### Check for training overlap

`--training-manifest` is repeatable on `s1 fit`, `s1 audit`, `s1 policy tune`, `s1 policy curve`, `s1 policy check` and `s1 compare`. It exits 2 when a group those filters select is served under the manifest's checkpoint and holds an item it trained on; `s1 compare` checks each pair against the model of its side, and a candidate's training item the other file lacks is not compared; `s1 policy check` checks the groups it scores, those a selected policy covers.

An item is its `(dataset, item_id)` across questions, because the model saw the state and rewording a question changes its `question_id`. Another model's answers on those items pass. A manifest whose checkpoint answered no record in the input file exits 1, which catches a misspelled name; it does not promise that the rows selected include that model, so `--model current-1` on a mixed file checks no candidate row.

### From Python

The same steps with the SDK. They start from the files of [Prepare a checkpoint](#prepare-a-checkpoint): `current.jsonl` holds the current model's answers with a `split` in each row. Write the manifest before training:

```python
import s1ops as s1

records, source_sha256 = s1.read_records_hashed("current.jsonl")
built = s1.build_manifest(records, split="train", checkpoint="tickets-r1", source_sha256=source_sha256)
s1.save_manifest(built.manifest, "training_manifest.json")
```

After training you have the data file the trainer read, the weights it wrote, and the new checkpoint's answers to the calibration and evaluation items, each in a file of its own:

```python
import s1ops as s1

manifest, manifest_sha256 = s1.load_manifest_hashed("training_manifest.json")
run = s1.build_trainrun(manifest, manifest_sha256=manifest_sha256, data="train.jsonl", weights=["out/adapter_model.safetensors"])
s1.save_trainrun(run, "trainrun.json")

# Check both files before either is used: an item the checkpoint trained on raises `TrainedItemError`.
cal, cal_sha256 = s1.read_records_hashed("candidate_cal.jsonl")
held_out = s1.read_records("candidate_eval.jsonl")
cal_groups = s1.select(cal, allow_model_mismatch=True).groups
s1.check_training_overlap(cal_groups, [manifest], source="candidate_cal.jsonl")
s1.check_training_overlap(s1.select(held_out, allow_model_mismatch=True).groups, [manifest], source="candidate_eval.jsonl")

# Fit on the calibration items, then tune on the evaluation items calibrated with that fit.
fits = [s1.fit_group(group, "temperature", "cal", source_sha256=cal_sha256) for group in cal_groups]
s1.save_fits(fits, "fits.json")
applied = s1.apply_fits(held_out, fits)  # before the file is opened: a refusal leaves an earlier one as it was
with open("candidate_eval_calibrated.jsonl", "w", encoding="utf-8") as f:
    f.writelines(line + "\n" for line in applied.lines)

calibrated, eval_sha256 = s1.read_records_hashed("candidate_eval_calibrated.jsonl", use_calib=True)
policies = [
    s1.tune_policy(
        group,
        calibrated=True,
        fit_sha256=s1.fit_for(fits, group.key).fit_sha256,
        source_sha256=eval_sha256,
        # `tune_policy` cannot tell which model a run produced, so compare the names first.
        trainrun_id=run.trainrun_id if run.checkpoint == group.model_served else None,
    )
    for group in s1.select(calibrated, allow_model_mismatch=True).groups
]
s1.save_policies(policies, "policy.json")
```

`check_training_overlap(groups, manifests)` is new in 0.28.0. For the same groups it refuses what `s1 fit`, `s1 audit` and `s1 policy` refuse under `--training-manifest`, with the same message, and returns nothing when no group holds an item its model trained on. A group of a model without a manifest is not checked. It raises `ManifestError` where it would check nothing: no manifest, one that lists no item, or one whose checkpoint answered none of the groups. The command looks for that name in the whole file, this function in the groups you pass.

It covers only the groups you pass, so pass the ones you then use. `check_policies` takes records, not groups, and also scores a record whose served model is not the one requested, which `select` leaves out by default. Before it, check the groups a policy covers. Read the records with the default settings of `read_records`: with `require_answer=False` no answer is kept, so `select` leaves the record out, while `check_policies` reads the row again and scores it.

```python
import s1ops as s1

records = s1.read_records("new_records.jsonl")
covered = {(policy.question_id, policy.model_served, policy.primitive) for policy in s1.load_policies("policy.json")}
groups = [group for group in s1.select(records, allow_model_mismatch=True).groups if group.key in covered]
s1.check_training_overlap(groups, [s1.load_manifest("training_manifest.json")], source="new_records.jsonl")
```

To compare two models, give the manifests to `compare_records(..., training_manifests=[path])`: it checks each shared pair, also one without a label, which no group holds.

`sample_accepted` also draws answers without a label, which no group holds, so this check does not cover it; `s1 policy sample` takes no `--training-manifest` either.

### Limits of the check

- The check runs only in a command given the flag, or where your code calls it. `s1 apply`, `s1 drift`, `s1 slice`, `s1 labelaudit` and the workbench do not take it, and `s1 policy tune --use-calib` does not look behind a stored `calib`: an `s1 fit` on trained items without the flag, followed by `s1 apply` on clean items, passes a checked `tune`. `fits.json` does not record that a check ran.
- `s1 trainset record` checks the data file you name, not what the trainer read: pass the file the trainer was given.
- `--parent` covers ancestors exported through s1ops. A released base checkpoint's training set is unknown here.
- Identity is exact. A near-duplicate or another item from a trained source is not refused, though it can inflate a score the same way.
- `--model` is your claim about what answers. A server such as `kev.serve` echoes the requested name without checking it, so name every checkpoint differently: fits, policies and drift's model comparison key on that name and see two checkpoints under one name as one model. A name is 1-128 characters, an ASCII letter or digit and then ASCII letters, digits or `._:/@+-`, the form a live backend accepts as `model_served`. `s1 trainset export` reports `answered_as_checkpoint` when the source file already holds records under the name.
