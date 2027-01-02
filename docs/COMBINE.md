# Combine several models into one

[Documentation](README.md) / [Repository](../README.md)

When several models answer the same question, they rarely all make the same mistake. `s1 combine` learns from
labeled items how to merge their answers into one, so that a high probability means more than any single
model's does. A policy can then accept more answers at the same promise about errors, and fewer go on to
a larger model or a person.

The merged answers are records like any other model's. `s1 policy check`, `s1 drift`, `s1 audit` and the
exports read them unchanged.

**Beta:** the commands, their options, the file and the Python names can still change, and a later version may ask
you to combine again; see [Stability](REFERENCE.md#stability).

## When it fits

- You have two or more models whose calls together cost less than the next step, such as a small local model, a
  [compiled model](COMPILE.md) and a hosted one. Every live item needs an answer from each of them.
- They differ. Two versions of one model tend to be wrong together, and merging them adds little. Start with two or
  three different models; more seldom add much.
- You have more than a few hundred labeled items, drawn at random from the ones the models will see. The command needs about 100.

**With about 200 labels or fewer, certifying one model you already know is best is usually as good:** it uses every label for the
certificate ([`s1 policy tune --certify`](REFERENCE.md#certify-a-threshold-before-automating)). At an error budget of 0.05 that can still be so with 400 labels. When one
model is far better than the others, merging gains little and can lose. And a hard question may certify nothing either way.

If any of the models is hosted, check that its terms allow learning from its answers. s1ops does not check.

## Learn the merge

Ask every model the same question about the same labeled items, for example with [`s1 probe`](PROBES.md). Then:

```bash
s1 combine fit small.jsonl compiled.jsonl other.jsonl -o combined.json \
  --policy-output policy.json --records-output kept.jsonl --error-budget 0.05
```

The records can be in one file or several; a model is known by its `model_served`. When they hold several questions, name one with
`--question`. The labeled items are split at random:

- **20% to learn from** (`--fit-share`). They decide a weight for each model and an offset for each answer. With few labels
  the merge stays close to where it starts: an even mix of the models or one of them alone, whichever fits these items better.
- **The rest to certify on.** The finished merge answers them, and the policy's threshold is chosen on those answers as
  `s1 policy tune --certify` does for one model.

The summary says what you got:

| Field | Meaning |
| --- | --- |
| `sources` | The weight of each model. Every model whose weight is not exactly 0 is needed for every item (see below) |
| `accuracy` | The share of right merged answers among the items kept to certify on, before the policy |
| `certified`, `threshold` | Whether a threshold could be certified, and which |
| `accepted_share`, `accepted_error` | How many of the kept items the policy accepts, and the error among those |
| `fit_incomplete`, `unanswered` | Items without an answer from every model that is needed: left out of the learning, and escalated among the kept ones |
| `labels_needed`, `note` | Only when nothing was certified: how many labeled items to plan for in all (with `note` when the plan is too large to be practical), or `null` with `note` explaining why no plan was found |
| `seed` | What the split was drawn with. `--seed` with this number repeats the file |

When no threshold can be certified, the files are written all the same and the policy escalates every answer. Regular output files are staged in a private folder beside their destination, and a directory lock covers revalidation, backup, replacement and rollback on a handled write failure or `KeyboardInterrupt`, so a failed rerun leaves an earlier run's files working together; if rollback itself fails or a published output was modified meanwhile, the retained backup path in `.s1-stage-*` is reported (abrupt termination mid-commit such as `SIGKILL`, or an uncoordinated reader or writer outside the directory lock, can still see a partial update; destination folders must be writable on a local POSIX filesystem — macOS, Linux or WSL2 — and non-regular stream outputs such as pipes are written directly and cannot be rolled back).

**No model is dropped for you.** Even one that adds nothing rarely gets a weight of exactly 0, and with any other weight every live
item needs its answer and is escalated without it. A weight near 0 is a reason to ask whether the model is worth its calls, not proof
that it is not. To go on without it, settle on the remaining models first, set this result aside, and certify once on newly labeled
items: with `s1 combine fit` for two or more models, with `s1 policy tune --certify` for one.

## Merge new records

```bash
s1 combine apply small_new.jsonl compiled_new.jsonl other_new.jsonl --combined combined.json -o merged.jsonl
s1 policy check merged.jsonl --policy policy.json --tuned-on kept.jsonl
s1 drift kept.jsonl merged.jsonl --policy policy.json
```

There is one merged record for each item, with the label if the records have one. Its `model_served` is `combined-` and 12
characters of the file's hash, so another merge is another model everywhere in s1ops.

**An item that a needed model did not answer has no merged answer.** Its record is a failed call with the error code
`source_missing`. s1ops never merges the answers that are left: the weights and the certificate are for all of them together.

From Python, one item at a time:

```python
from s1ops import load_combined, load_policies

model = load_combined("combined.json")
(policy,) = load_policies("policy.json")

d = model.decide({"small-1": {"p": 0.93}, "compiled-0123456789ab": {"p": 0.88}, "other-2": {"p": 0.97}}, policy)
if d.escalated:
    ...  # ask System 2 or a person; d.reason says why
else:
    d.predicted
```

Each answer has the keys a record holds: `p`, or `choice` / `score` with `probabilities` and `confidence`. Give it as the
model gave it, not calibrated. `d.reason` is `source_missing`, `source_invalid` (an answer that cannot be read, or one over other
options) or `unsure` (the policy does not accept the merged answer). `model.answer(...)` gives the merged answer alone and raises
`SourceAnswerError` when there is none. Neither loads any of the code that learns.

## What is certified, and what is not

`--error-budget 0.05 --certify 0.95` means: at most a 5% chance that the policy accepts merged answers of which more
than 5% are wrong. The merge is finished before the kept items are looked at, so this is the same promise as
for a single model ([the proof](CERTIFY_COUNT.md)), under the same conditions:

- **The labeled items are a random draw from the ones the models will see,** and their labels are right. Leave repeated
  texts in: they are part of that traffic. The other
  conditions are under [Certify a threshold](REFERENCE.md#certify-a-threshold-before-automating).
- **No model was trained on the labeled items.** It would be surer of them than of new ones. Pass
  `--training-manifest` for a model you have a manifest of, such as `s1 compile --manifest-output` writes. An overlap
  exits `2`. For the others s1ops cannot tell.
- **It was one try.** Combining again until one passes, with other models, seeds, budgets or shares, is a choice the certificate does not count.
- **The models stay the same.** A new version under a new name is refused. One under the old name is not noticed: watch `s1 drift`.

## What is refused

| Refused | Exit |
| --- | --- |
| `fit`: records of several questions without `--question`, fewer than two models or more than 64, a question of more than 4096 answers | `1` |
| `fit` and `apply`: a model that answers an item twice, records of one item whose labels or `state_sha256` differ, or answers over other options | `1` |
| `fit`: a labeled item in a model's `--training-manifest` | `2` |
| `apply`: an item the merge was learned on. The kept ones are refused by `s1 policy check --tuned-on` | `2` |
| `apply`: a record by a model that is not one of the merge's | `3` |

`apply` leaves out records of other questions and counts them.

There is no training manifest for a merge, because none is needed: `combined.json` lists the items it was learned on, and
`apply` writes no merged record of one, so `s1 audit`, `s1 fit` or `s1 policy` never see such a record. Only
`model.answer` and `model.decide` in Python do not check, since they are not told which item they are given.

## What is in the file

`combined.json` holds the question's id and options, each model's name and weight, the offsets, the seed and size of the split,
and the `[dataset, item_id]` of every item it was learned on, as `fits.json` does. It holds no text of an item. Its hash is
inside, and a file that was edited is refused.

The merge itself: for each answer, add up each model's weight times the logarithm of its probability (at least 0.0001), add the
offset, and turn the sums into probabilities with a softmax, rounded to 6 decimals.

## Learn it from Python

```python
from s1ops import apply_combined, combine_records, read_records, save_policies

made = combine_records([*read_records("small.jsonl"), *read_records("other.jsonl")], error_budget=0.05)
made.save("combined.json")
save_policies([made.policy], "policy.json")
made.summary, made.records

merged = apply_combined(read_records("new.jsonl"), made.model).records
```

The rule is one function, `s1ops.improve.combiner.fit_rule`; its docstring says what it is given and must return.
