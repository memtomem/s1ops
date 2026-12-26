# Compile a question into a small model

[Documentation](README.md) / [Repository](../README.md)

`s1 compile` turns one question and your labeled examples into one small file that answers the
question on a CPU, offline and at no cost per call. The file also holds the policy that says which
of its answers to accept, so you know what to pass on to a larger model or a person.

This is the one place where s1ops trains a model. Everywhere else it only checks models trained
elsewhere ([External training](TRAINING.md)).

**Beta:** the command, its options, the file and the Python names can still change, and a later
version may ask you to compile again; see [Stability](REFERENCE.md#stability).

## When it fits

It works from the words and characters of a text. It does well when they give the answer away:
topics, intents, routing, spam, two records of one person. It does badly when the answer needs
reading between the lines, world knowledge or arithmetic. It will then accept few answers, or none,
and that is the result to act on.

## Compile

You need a questions file and a states file with labels, the two files
[`s1 probe`](PROBES.md) reads. Each states row has an `item_id`, a `state` and a `label`:

```json
{"item_id": "t1", "state": "I was charged twice, please send my money back", "label": true}
```

```bash
s1 compile questions.json --states labeled.jsonl -o refund.s1c \
  --policy-output policy.json --manifest-output manifest.json --records-output kept.jsonl
```

At least 20 labels are needed, and a few hundred before a policy can usually be certified. When the
questions file holds several questions, name one with `--question`. `--split train` uses only the rows
with that `split`.

The summary says what you got:

| Field | Meaning |
| --- | --- |
| `accuracy` | The share of right answers on labels kept out of training, before the policy |
| `certified`, `threshold` | Whether a threshold could be certified, and which |
| `accepted_share`, `accepted_error` | How many of the kept texts the policy accepts, and the error among those |
| `unfamiliar` | Kept texts the model refused to answer. They count as escalated |
| `labels_needed` | Only when nothing was certified: how many labels to plan for in all, or `null` when none came near |
| `answers_never_trained` | Answers without a label to train on. The model hardly ever gives them |

When nothing can be certified, the file is written all the same and its policy escalates every answer.

### Options that help

- `--unlabeled more.jsonl`: texts without labels, drawn like your live ones. They help to weigh words
  and to know what an ordinary text looks like.
- `--teacher answers.jsonl`: another model's records of the same question on those texts, from
  `s1 probe`. The new model learns from its probabilities as well, and is still judged on your labels
  alone. **Check that the other model's terms allow training on its answers.** Many hosted services
  forbid it.
- `--error-budget`, `--certify`: the share of accepted answers that may be wrong (0.05), and how sure
  the kept labels must make you of it (0.95).
- `--certify-share`: how much of the labels is kept out of training for that (0.4).
- `--refuse-share`: about how many ordinary texts may be refused as unfamiliar (0.01).

## Use it

```python
from s1ops import TrafficMonitor, load_compiled

model = load_compiled("refund.s1c")
traffic = TrafficMonitor(model)

d = model.decide("please refund my last order")
if traffic.update(d) or d.escalated:
    ...  # ask System 2 or a person
else:
    d.predicted  # True or False here; an option or a level for the other question types
```

`d.reason` says why an answer was escalated: `unsure` (the policy does not accept it) or `unfamiliar`
(the text is unlike the training texts, so there is no answer at all). `model.answer(state)` gives the
answer alone, under the keys of a record, and raises `UnfamiliarInputError` for such a text.

To check the model on fresh labels, probe it like any other backend and check its policy:

```bash
s1 probe questions.json --states fresh.jsonl -o fresh_records.jsonl --ledger ledger.jsonl \
  --backend compiled --compiled-model refund.s1c --no-expand-probes
s1 policy check fresh_records.jsonl --policy policy.json --tuned-on kept.jsonl --training-manifest manifest.json
```

The model answers only the question it was compiled for, as it was worded then. An unfamiliar text is a
failed item with the error code `unfamiliar_input`. Its `model_served` is `compiled-` and 12 characters
of the file's hash, so another file is another model everywhere in s1ops. With the manifest, `s1 fit`,
`s1 audit`, `s1 policy` and `s1 compare` refuse to judge it on any item it was compiled from.

A state can be text, or a JSON object or array, which is read as its JSON text. When every state is an
object holding two objects, such as `{"a": {...}, "b": {...}}`, the two are also compared field by field.

## What is certified, and what is not

`--error-budget 0.05 --certify 0.95` means: at most a 5% chance that the policy inside the file accepts
answers of which more than 5% are wrong. That holds under these conditions:

- **The labels are drawn at random from the texts the model will see,** and are right. Labels balanced
  by class, or picked because they were hard, make the certificate worthless for live texts whose mix
  is different.
- **It was one try.** Compiling again with other seeds, options or budgets until one passes is a choice
  the certificate does not count. New labels for a new try do not have that problem.
- **The texts stay the same kind.** Two checks watch for that:
  - Each strange text on its own is refused. The rule is the average rarity of its characters and words
    against ordinary texts of its length. It catches another language, gibberish or a far longer text
    well. It catches a text on a neighbouring topic only sometimes.
  - `TrafficMonitor` compares the stream as a whole with the certified texts. While nothing has changed,
    the chance that it ever raises its alarm is at most 1%. `s1 probe --backend compiled` runs the same
    check on its batch and prints it under `traffic`.

**On an alarm, escalate everything** and compile again on labels drawn from the new texts.

Not covered, and not noticed by either check:

- Answers that become wrong while the texts look the same, because a rule or a price changed. Only new
  labels show that: [measure the error of live decisions](CLI.md#measure-the-error-of-live-decisions).
- A slow or small change, which can stay under the alarm for long. No alarm is no proof.
- Texts written to fool the model.

## Speed and size

One decision on one core of a cloud server, NumPy on one thread, by the length of the text:

| Question | File | 60 characters | 1,000 characters | 4,096 characters, the most it reads |
| --- | --- | --- | --- | --- |
| Yes/no | 0.5 MB | 0.13 ms | 0.30 ms | 0.9 ms |
| 7 options | 1.0 MB | 0.16 ms | 0.43 ms | 1.3 ms |
| 77 options | 3.9 MB | 0.36 ms | 0.84 ms | 2.4 ms |

These are medians for models of about 1,100 training texts. A file is at most 10 MB. Of a text over 4,096
characters, the first 3,072 and the last 1,024 are read. Running a model needs none of the training
code. Compiling 2,000 labels takes seconds to a few minutes. If it is slow on a busy machine, set
`OPENBLAS_NUM_THREADS=1`.

## What is in the file

The first line names the format and the SHA-256 of everything after it. The rest is a header in JSON and
a few arrays of numbers. Loading executes nothing and refuses a file that was damaged or edited.

- It holds **no text of your states and no words from them**, only counts and weights under 32-bit
  hashes. A hash is no encryption: someone with the file can test whether a word they guess was common
  in the training texts. Treat it like the model it is, not like public data.
- It holds the question with its options as you wrote them, the policy, how many labels each answer had,
  and one hash of the items it was compiled from. It holds no item ids; those are in the manifest.
- The same rows, options, seed and library versions give the same file, whatever the order of the rows.
  On another machine compiling can give a slightly different file. A file, once written, reads a text the same everywhere; its probabilities are rounded to 6 decimals.

## From Python

```python
from s1ops import compile_question

made = compile_question(question, rows, unlabeled=more, error_budget=0.05)
made.save("refund.s1c")
made.summary, made.policy, made.manifest, made.records
```

`rows` are dictionaries like the lines of the states file. The model is trained by one function,
`s1ops.improve.compiler.train`; its docstring says what it is given and must return.
