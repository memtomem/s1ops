# CLI walkthrough

[Documentation](README.md) / [Repository](../README.md)

Open a shell in the [Community image](../README.md#workbench-and-cli-in-docker). The `s1` and `s1ops` commands are provided by Docker starting in 0.20.0. Your
Python SDK installation is independent of this shell. Mount a fresh scratch directory
for the walkthrough. Files created under `/data` persist in that directory.

```bash
mkdir -p s1-scratch
docker run --rm -it --network none --user "$(id -u):$(id -g)" -v "$PWD/s1-scratch:/data" ghcr.io/memtomem/s1ops-community:0.29.0 sh
```

Run the examples in order in a scratch directory. The demo generates synthetic data and the
probe uses the built-in mock. Several commands replace demo fits and policies.
Use a fresh workspace for the [Python walkthrough](PYTHON.md).

If a command exits early, check the [exit code](REFERENCE.md#cli-exit-codes).
Since 0.26.0, a command whose `--output` is one of its own inputs, by the same name or a link, exits 1 before reading anything (`s1 probe` reads its inputs before it refuses its ledger). It does not notice a path through a folder that does not exist yet, such as `new/../records.jsonl`, or a link made while it runs. Give the output another name (`s1 apply` onto its own records too, which worked before and removed every `state`).

For an existing live monitor, see [back up, verify and restore](MONITOR.md#back-up-and-restore) with `s1 store`.

## Create the demo

```bash
s1 demo s1-demo
```

`s1 demo` writes a complete, seeded offline workspace into a new (or empty) directory and refuses anything else, so it never overwrites a real workspace. `--seed N` changes the generated data.
- `questions.json`: Canonical questions + intentional `JL010` / `JL011` / `JL014` / `JL023` lint cases.
- `records_train.jsonl`: 120 calibration-fold records (`jev-1.13.0`).
- `records.jsonl`: 160 held-out evaluation records (`jev-1.13.0`, with calibrated probabilities from `fits.json`, 6 planted gold-label errors, and a concentrated failure slice on `lang=ko_slang`).
- `records_kev.jsonl`: 160 paired shadow records (`kev-1.0`) on the same items.
- `records_canary.jsonl`: 120 production canary records simulating distribution drift (`PSI > 0.25`) + silent backend upgrade on a third of traffic (`jev-1.13.0` → `jev-1.14.0-rc1`). The `jev-1.13.0` records carry `calib` from `fits.json`, as `s1 apply` writes it; the upgraded ones have no fit.
- `records_holdout.jsonl`: 320 labeled records (`jev-1.13.0`, raw) on items that neither `fits.json` nor a policy tuned on `records.jsonl` has seen: the evaluation fold's mixture of slices and languages, without its planted label errors. `s1 policy check` reads it.
- `probe_records.jsonl`: Noul vs Yes/No Choice twin & inverse polarity probes.
- `features.jsonl`: Pre-declared slice tags (`answerable`, `unanswerable`, `adversarial_trap`, `lang`, `has_code`).
- `states_local.jsonl`: Synthetic item states for the blind review sheet and the probe runner.

  One row per item, `{"dataset", "item_id", "state"}`; `state` may be a string, a JSON object, or a JSON array (finite JSON values, string object keys, no lone surrogates, and no duplicate object keys in the file). Both commands check `item_id`, `state`, `dataset` and `split` the same way (`s1 probe` also accepts optional `"questions": [names]` to restrict which questions in the questions file a row is sent with and either `"label"` or per-question `"labels": {"<question name>": <label>}` — never both keys — checking every label and backend-specific `state` limits before reserving anything; `s1 labelaudit sheet` renders structured states as indented UTF-8 JSON preserving key order) and read a row without `dataset` as `dataset: "default"`, the value `s1 probe` writes into its records. To match records that carry no `dataset`, write `"dataset": null`. `s1 probe` refuses a states file with no rows (empty, blank, or `[]`) before it sends anything or opens its output. `state_sha256` (`s1ops.state_sha256`) hashes `state.encode("utf-8")` for string states and `json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")` for JSON objects and arrays (Python `json.dumps` rules with sorted keys, as `trainrun_id`; `question_id` uses compact Python JSON too but keeps the wire order; not RFC 8785 JCS: Unicode code-point key sort and Python `float.__repr__` where `1` and `1.0` differ and `-0.0` stays `-0.0`; any other tool reproducing it must preserve JSON int/float distinction and match those Python rules). Because it is untagged (no type prefix), string `'{"a":1}'` and object `{"a": 1}` share a digest (so Langfuse/Phoenix trace IDs would match if an item changes between string and JSON), even though backends receive text vs JSON. A JSON object or array may expand to at most 2**24 values (`s1ops.contracts.records.STATE_MAX_VALUES`), counting a list or object each time it is reached: a state read from a file is a tree and every one within System One's 32 MiB fits, while an SDK caller's object whose lists share references is refused past that size rather than hashed for hours.
- `judge_grades.jsonl`: 90 paired rubric judge vs human grades across 3 criteria (`faithfulness`, `policy_compliance`, `tone`).
- `fits.json` + `policy.json`: A compiled calibration fit and routing policy.
- `records_categorical_train.jsonl` / `records_categorical.jsonl`: 150 + 150 choice (`support_intent`) and score (`urgency`) records per fold (`jev-1.13.0`, overconfident on purpose), the held-out fold with calibrated probabilities from `fits_categorical.json`.
- `fits_categorical.json` + `policy_categorical.json`: their temperature fits and error-budget policies, tuned on calibrated probabilities. The web workbench opens the noul files; `s1 web --records`, `--fit` and `--policy` open these instead ([Launch the Local Web Workbench](WORKBENCH.md)).

## Check question wording

The demo deliberately includes lint findings. Review the warnings before changing the questions.

```bash
s1 lint rules
s1 lint check s1-demo/questions.json
s1 lint probe-audit s1-demo/probe_records.jsonl
```

## Fit on training records and audit held-out records

```bash
s1 fit s1-demo/records_train.jsonl -o s1-demo/fits.json --method temperature
s1 apply s1-demo/records.jsonl --fit s1-demo/fits.json -o s1-demo/records_calibrated.jsonl
s1 audit s1-demo/records.jsonl --fit s1-demo/fits.json
```

## Tune a routing policy

Try one policy at a time. The first command creates `policy.json` for later steps. The other commands show alternatives.

```bash
s1 policy tune s1-demo/records.jsonl -o s1-demo/policy.json --error-budget 0.10 --use-calib
# For a consumer that acts only on BLOCK: the smallest cutoff at which at most 2 % of label-false items pass
s1 policy tune s1-demo/records.jsonl -o s1-demo/policy_false_pass.json --max-false-pass 0.02 --use-calib
# Route Noul groups by the error-budget threshold, so the budget bounds the accepted answers' error
s1 policy tune s1-demo/records.jsonl -o s1-demo/policy_threshold.json --error-budget 0.10 --noul-routing threshold --use-calib
# The same, but only a threshold whose true error is shown to be within the budget at 95 % confidence.
# The demo's 160 records cannot show that for any threshold, so this policy escalates everything
s1 policy tune s1-demo/records.jsonl -o s1-demo/policy_certified.json --error-budget 0.10 --noul-routing threshold --certify 0.95 --use-calib
# One Noul group's band given by hand (one the web simulator shows, say) in place of the F1 sweep
s1 policy tune s1-demo/records.jsonl -o s1-demo/policy_band.json --question q-30076be2728be682 --model jev-1.13.0 --band 0.2 0.8 --use-calib
s1 policy curve s1-demo/records.jsonl --use-calib
```

## Check a policy on held-out records

A policy file records, in `metrics_on_split`, what the policy does on the records its threshold or band was chosen on. `s1 policy check` counts the same on labeled records it was not tuned on, by the routing rule the gate applies, with an exact upper bound on the accepted error. It checks a policy `s1 policy tune` wrote, so run the commands above first: the demo's own `policy.json` names no tuning file and is refused (exit `1`) until the first of them has replaced it.

```bash
s1 policy check s1-demo/records_holdout.jsonl --policy s1-demo/policy_threshold.json --tuned-on s1-demo/records.jsonl --fit s1-demo/fits.json
s1 policy check s1-demo/records_holdout.jsonl --policy s1-demo/policy_false_pass.json --tuned-on s1-demo/records.jsonl --fit s1-demo/fits.json
```

`--tuned-on` is the records file the policy was tuned on. A held-out record is refused (exit `2`) when its item is among the answered, labeled records of its group there, or among the items the fit was fitted on. `--fit` calibrates the held-out records in memory, which a policy tuned with `--use-calib` needs.

On the demo, the threshold policy accepted 74 of the 160 records it was tuned on and was wrong on 7 (0.095, inside its budget of 0.10). Of the 320 held-out records it accepts 158 and is wrong on 21 (0.133), with a 95% upper bound of 0.186, so `meets_budget` is `false`. The false-pass policy let 1 of 79 label-false records pass where it was tuned (0.013, under its cap of 0.02) and lets 2 of 146 pass here (0.014), with an upper bound of 0.042. See [what the bound says](REFERENCE.md#held-out-policy-check-s1-policy-check).

## Measure the error of live decisions

`s1 policy check` needs labels, and live decisions have none. The ones you do learn are mostly the escalated ones, which say nothing about the decisions System 1 made alone. `s1 policy sample` draws a random sample of the decisions a policy accepts and writes it as a blind review sheet, and `s1 policy estimate` turns the finished sheet into a bound on how many of all the accepted decisions are wrong.

```bash
s1 policy sample s1-demo/records.jsonl --policy s1-demo/policy_threshold.json --fit s1-demo/fits.json \
  --states s1-demo/states_local.jsonl --questions s1-demo/questions.json --size 40 --seed 0 \
  -o s1-demo/live_sheet.md -k s1-demo/live_key.json
```

The demo has no live traffic with states, so this reads `records.jsonl`; its labels are not used. `--seed 0` repeats the draw described here; leave it out for a real review, so that each sample is a fresh one. The policy accepts 74 of the 160 decisions. Before anyone reviews, the summary says what 40 reviews can show: `errors_allowed` is 1, so the budget of 0.10 is shown to be met only if the reviewer finds at most one error, and `smallest_size` is 22, the fewest reviews that could show it with none.

Give the reviewer the sheet only, answered in an editor or in the workbench (`s1 web --sheet`), and keep `live_key.json`, which holds System 1's answers. When every item has an answer:

```console
s1 policy estimate s1-demo/live_sheet.md --key s1-demo/live_key.json
```

A reviewer who answers as the demo's labels do disagrees with 5 of the 40. The report then says that at most 15 of the 74 accepted decisions are wrong at 95% confidence (0.203), so `meets_budget` is `false`, and lists the five by id. See [what the estimate says](REFERENCE.md#live-decision-sample-s1-policy-sample).

## Calibrate choices and scores

```bash
s1 fit s1-demo/records_categorical_train.jsonl -o s1-demo/fits_categorical.json --method temperature
s1 apply s1-demo/records_categorical.jsonl --fit s1-demo/fits_categorical.json -o s1-demo/records_categorical_calibrated.jsonl
s1 audit s1-demo/records_categorical.jsonl --fit s1-demo/fits_categorical.json
s1 policy tune s1-demo/records_categorical.jsonl -o s1-demo/policy_categorical.json --error-budget 0.10 --use-calib
```

## Find error slices

```bash
s1 slice answerable s1-demo/records.jsonl --features s1-demo/features.jsonl
s1 slice mine s1-demo/records.jsonl --features s1-demo/features.jsonl --fdr-q 0.10
s1 slice answerable s1-demo/records.jsonl --features s1-demo/features.jsonl --use-calib
```

## Prepare a blind review

Keep `blind_key.json` private. Give reviewers only the sheet, which can contain raw input text.

Give `s1 labelaudit sheet` new `-o` and `-k` file names each time, also when you run this example again. Up to 0.25.0 it replaces existing files, a finished sheet and its key included. Since 0.26.0 it refuses with exit 1, and only your own user can read the two files it writes.

```bash
s1 labelaudit rank s1-demo/records.jsonl --fit s1-demo/fits.json --top 10
#    (a sheet asks one question: pass --question when the records hold several; its options are the
#    question's classes, and --options may only reorder them; --questions prints the wording)
s1 labelaudit sheet s1-demo/records.jsonl \
  --states s1-demo/states_local.jsonl \
  --questions s1-demo/questions.json \
  --fit s1-demo/fits.json \
  -o s1-demo/blind_sheet.md \
  -k s1-demo/blind_key.json \
  --top 6 --controls 6
```

Both commands rank the same way ([the score](REFERENCE.md#label-ranking-s1-labelaudit)). A question with three or more options is ranked by score, equal scores by the lower label probability; with two, the given labels take turns, unless the ranking also holds a question with more. `--balance` and `--no-balance` choose the order yourself: with turns, `--top 20` over 77 labels shows one record for each of the first 20 labels and none for the rest. When a file holds questions with different numbers of options, pass `--question`: a label's probability is usually lower among more options, so that question can fill the top.

### Collect answers

The reviewer can answer in the workbench instead of an editor (`s1 web --sheet SHEET`, the Blind Sheet Review view; from Docker, start it as in [Review a file](WORKBENCH.md#review-a-file)) and download the completed sheet. When the reviewer has written an answer under every item, `s1 labelaudit estimate SHEET --key KEY` scores the sheet against the key, and `s1 labelaudit patch RECORDS --sheet SHEET --key KEY -o RELABELED.jsonl` applies it: where the reviewer answered otherwise than the label, every labeled record of that item and question takes the answer, whichever model answered it and a failed probe's row as well, as a noul boolean, a choice option or a score level.

Records of other questions, unlabeled records and items that were not on the sheet are copied as they are, without a top-level `state`. The sheet, the key and the records must be of one review. The sheet's `Review ID:` block says which items it asks about, in which order, and the key must have the same ones: two sheets of one question number their items alike, so the answers of one would otherwise become labels of other items. `s1 labelaudit estimate` and `s1 policy estimate` check this too. s1ops 0.30.0 and earlier printed no such block. A sheet without it is refused; when you know that it was written with this key, pass `--allow-unverified-sheet`. Leave the block as it is when you answer. A sheet that asks another question than the key's (its `Question ID:` block), or answers an item the key does not have, exits 1, as does a key that lists one item twice; so does a reviewed item that is missing from the records or carries a label that is neither the reviewed one nor the reviewer's answer.

Nothing is written then. A second run over the patched file changes nothing more (`records_already`). The summary lists each correction by id with its old and new label.

One reviewer's answer becomes the label, so decide from `estimate` whether that reviewer should; a flagged item is not always one the model disagreed with: agreements follow when `--top` is larger than the number of disagreements, and sooner where the labels take turns, since a label takes its turn also when only agreements are left. `estimate` compares how often the reviewer disagrees with the flagged items' labels and with those of a random sample of the other items.

Labels are checked for the reviewed items only: each of their labeled rows must hold the label the review was of or the reviewer's answer, and any other label is refused, not overwritten. Up to 0.26.0 a label that two models' rows disagreed on was refused for any item of the question.

Fits and policies made from the old labels are not changed and no longer describe the file:

- **A policy on raw probabilities:** run `s1 policy tune` again on the corrected records.
- **A calibrated policy:** if the records its fit was fitted on were corrected, run `s1 fit` again. Then run `s1 apply` with the new fit on the records you tune on, which must not hold items it was fitted on, and `s1 policy tune --use-calib` on the result. `patch` keeps each row's `calib`, so without `s1 apply` the policy is tuned on the old fit's probabilities. It then names the old fit, and the gate refuses it with a fit whose `fit_sha256` differs; a policy whose `fit_sha256` is null, from records calibrated before `calib` named its fit, is not caught.

Labels in a states file are not changed either, so a new `s1 probe` from it writes the old ones.

## Compare models and check drift

```bash
s1 compare s1-demo/records.jsonl s1-demo/records_kev.jsonl
s1 judge audit s1-demo/judge_grades.jsonl
```

Each row's `judge` and `human` are integers from 0 to 1000, and its `criterion`, if given, is a string (rows without one are grouped as `default`). Any other value is refused.

Compare the baseline with a canary. The default uses raw probabilities. Use `--calibrated` for records with `calib` on every answer; that comparison also reports each side's [expected accuracy](REFERENCE.md#expected-accuracy-without-labels-s1-drift---calibrated), an estimate that reads no label. With enough labeled baseline answers of a model (300 or more; the demo has fewer), `accuracy_drop` says whether its [accuracy seems to have fallen](REFERENCE.md#accuracy-drop-from-reference-labels-s1-drift) (beta). Avoid mixing fits within a question and model. For a live canary, `--fit s1-demo/fits.json` applies the fit in memory. See [drift and fit checks](REFERENCE.md#safety-and-statistical-guardrails).

```bash
s1 drift s1-demo/records.jsonl s1-demo/records_canary.jsonl --policy s1-demo/policy.json
```

## Run the mock probe and check routing

The final two commands illustrate an accepted choice and an escalated score. See [live probes](PROBES.md) before choosing a remote backend.

```bash
s1 probe s1-demo/questions.json --states s1-demo/states_local.jsonl \
  -o s1-demo/probe_live.jsonl --ledger s1-demo/probe_ledger.jsonl --cap-usd 0.50
s1 gate s1-demo/policy.json --fit s1-demo/fits.json \
  --question q-30076be2728be682 --model jev-1.13.0 --p 0.52
# a choice or score question takes its distribution instead of --p
s1 gate s1-demo/policy_categorical.json --fit s1-demo/fits_categorical.json \
  --question q-a70bd97f0b7f1055 --model jev-1.13.0 \
  --probs '{"billing": 0.97, "technical": 0.02, "account": 0.01}'   # SELECT:billing
s1 gate s1-demo/policy_categorical.json --fit s1-demo/fits_categorical.json \
  --question q-5c05e56162b3eaa0 --model jev-1.13.0 \
  --probs '{"0": 0.1, "1": 0.45, "2": 0.4, "3": 0.05}'   # ESCALATE
```

## Review and export

These commands write files locally. Inspect their contents before sharing them with a service.

```bash
s1 export langfuse s1-demo/records.jsonl -o s1-demo/langfuse_export.json --policy s1-demo/policy.json
s1 export phoenix s1-demo/records.jsonl -o s1-demo/phoenix_spans.jsonl --policy s1-demo/policy.json
s1 export phoenix s1-demo/records_categorical.jsonl -o s1-demo/phoenix_categorical.jsonl --policy s1-demo/policy_categorical.json
```

`s1 export phoenix` writes one JSON object per line with OpenInference attribute names. It has not been
tried against a Phoenix server, and it is not an OTLP file: expect to convert it before a server takes it.

### Review in Langfuse

This feature is [in beta](REFERENCE.md#stability).

A review can also be done in a Langfuse annotation queue over the observations of `s1 export langfuse`. Give the queue a score config named `s1.<question_id>.label` for each question, the reviewer's answer: BOOLEAN for a noul question, CATEGORICAL over the options for a choice question, and NUMERIC (or CATEGORICAL) over the levels for a score question. s1ops makes no network call, so fetch the scores yourself, e.g.

`GET /api/public/v3/scores?name=s1.<question_id>.label&fields=subject` (join the pages into one JSON list, or keep one response), and then run `s1 labelaudit pull RECORDS --export EXPORT.json --scores SCORES.json -o RELABELED.jsonl`.

A score on an exported observation, or on its trace (one trace is one item), reviews that item and question, and the answer is applied as `patch` applies a sheet's, to the same records, taking the item's label in the records as the one the review was of. So, unlike `patch`, it refuses a reviewed item whose answered records are labeled differently.

Scores of other names are not read, and label scores on observations and traces the export does not hold are left out and counted (`scores_elsewhere`); a file with none for this export exits 1. Two scores of one item and question that answer differently exit 1, as does an answer the question cannot take (a NUMERIC on a noul question, an option it does not have), a score without its `subject` and a label score on a session.

An export from 0.23.0 or earlier can hold one id for two items when a dataset or item id has a `:` in it, or when a dataset is named `None` and others have none. `pull` exits 1 for a label score on such an id, naming both items, and reads a file whose shared ids have no label score as any other; 0.23.0 and earlier can silently apply the review to the wrong item. For such items, export again with 0.24.0 or later (0.23.0 gives them one id under any run name) and with a `--run-name` you have not used before, without a `:` and not the part before the first `:` of an earlier one (after `new:1`, not `new`), and review the new observations.

The Langfuse queue shows the model's answer next to the observation, so this review is not blind: there is no control arm, and `estimate` does not apply to it.
