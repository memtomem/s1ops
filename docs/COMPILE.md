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

You need a questions file and two states files with labels, in the form [`s1 probe`](PROBES.md) reads:

- `labeled.jsonl`, to train on. Any labels you have will do: old ones, balanced ones, ones picked
  because they were hard.
- `live.jsonl`, to certify on: a **random draw from the texts the model will see**, every one labeled. This
  is what the promise about errors rests on, so spend your care here. 300 is a start, and 2,000 gives a
  policy that accepts about as much as it can.

Each row has an `item_id`, a `state` and a `label`:

```json
{"item_id": "t1", "state": "I was charged twice, please send my money back", "label": true}
```

```bash
s1 compile questions.json --states labeled.jsonl --certify-states live.jsonl -o refund.s1c \
  --policy-output policy.json --manifest-output manifest.json --records-output kept.jsonl
```

Nothing in `live.jsonl` is trained on. A fifth of it, drawn at random, corrects the calibration for the mix
of answers it shows, and the rest gives the certificate. Draw `live.jsonl` at random from the texts the model
will see and leave repeated texts in: they are part of that traffic.

**Without `--certify-states`,** up to 40% of `labeled.jsonl`, drawn at random, is kept out of training for the
certificate. It then holds only for texts drawn as that file was. **If you added copies or variants of texts to
that file, use `--certify-states`:** the kept part holds copies of what the model trained on, so its
certificate promises too much. Another mix of texts goes wrong too. On a set of Korean news titles whose training part had
another mix than its test part, that went wrong: 47% of the accepted answers were wrong where 15% had been
certified. With labels drawn like the test part it was 15%.

At least 20 labels are needed in `--states`. Give a choice's options real descriptions in the questions file:
each one is read as an example of its answer, which helps most while labels are few. When the questions
file holds several questions, name one with `--question`. `--split train` uses only the `--states` rows with
that `split`.

The summary says what you got:

| Field | Meaning |
| --- | --- |
| `accuracy` | The share of right answers on the labels of the certificate, before the policy, among the texts the model answers |
| `certified`, `threshold` | Whether a threshold could be certified, and which |
| `accepted_share`, `accepted_error` | How many of the kept texts the policy accepts, and the error among those |
| `unfamiliar` | Kept texts the model refused to answer. They count as escalated |
| `labels_needed` | Only when nothing was certified: how many labels to plan for in `--certify-states`, the fifth for the calibration and the texts it would not answer included, or `null` when no threshold came near |
| `seed` | What the splits were drawn with. `--seed` with this number repeats the file |
| `answers_never_trained` | Answers without a label to train on. The model hardly ever gives them |

When no threshold can be certified, the file is written all the same and its policy escalates every answer. When
the model finds every kept text unfamiliar, nothing is written and the command says so. Regular output files are staged in a private folder beside their destination, and a directory lock covers revalidation, backup, replacement and rollback on a handled write failure or `KeyboardInterrupt`, so a failed rerun leaves an earlier run's files working together; if rollback itself fails or a published output was modified meanwhile, the retained backup path in `.s1-stage-*` is reported (abrupt termination mid-commit such as `SIGKILL`, or an uncoordinated reader or writer outside the directory lock, can still see a partial update; destination folders must be writable on a local POSIX filesystem — macOS, Linux or WSL2 — and non-regular stream outputs such as pipes are written directly and cannot be rolled back).

### Options that help

- `--unlabeled more.jsonl`: texts without labels, drawn like your live ones. They show which words go
  together, so a label also counts for words it does not hold. That matters up to about 3,000 labels.
  They also show what an ordinary text looks like.
- `--teacher answers.jsonl`: another model's records of the same question on those texts, from
  `s1 probe`. The new model learns from its probabilities as well, and is still judged on your labels
  alone. **Check that the other model's terms allow training on its answers.** Many hosted services
  forbid it, TypeSafe's among them, and s1ops does not check.
- `--error-budget`, `--certify`: the share of accepted answers that may be wrong (0.05), and how sure
  the kept labels must make you of it (0.95).
- `--certify-share`: without `--certify-states`, how much of the labels is kept out of training for that
  (0.4, and never more than 150 divided by the error budget, or 2,000 if that is more).
- `--refuse-share`: about how many ordinary texts may be refused as unfamiliar (0.01). With 0, only
  a text with nothing to read, one far longer than any seen, or a pair of records without a field to compare is refused.
- `--seed`: only to repeat an earlier file. Without it every run draws a fresh one, and the certificate relies on that:
  one number used for every file always keeps the same places of the sorted item ids, which is no random draw
  when ids sort by where a text came from.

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
of the file's hash, so another file is another model everywhere in s1ops. A probe costs nothing but still
reserves a tiny amount per row before it asks, so `--cap-usd 0` stops it. With the manifest, `s1 fit`,
`s1 audit`, `s1 policy` and `s1 compare` refuse to judge it on any item it was compiled from.

A state can be text, or a JSON object or array, which is read as its JSON text. When every state is an
object holding two objects, such as `{"a": {...}, "b": {...}}`, the two are also compared field by field.

## What is certified, and what is not

`--error-budget 0.05 --certify 0.95` means: at most a 5% chance that the policy inside the file accepts
answers of which more than 5% are wrong. That holds under these conditions:

- **The labels are drawn at random from the texts the model will see,** and are right. Labels balanced
  by class, or picked because they were hard, make the certificate worthless for live texts whose mix
  is different.
- **It was one try.** Compiling again until one passes is a choice the certificate does not count, whether with
  other seeds, options or budgets or with new labels: each try can be a wrong certificate with a chance of up to 5%.
  With new labels you can count it: for at most 5% over two tries, use `--certify 0.975` for both.
- **The texts stay the same kind.** Two checks watch for that:
  - Each strange text on its own is refused. The rule is the average rarity of its characters and words
    against ordinary texts of its length. It catches another language, gibberish or a far longer text
    well. It catches a text on a neighbouring topic only sometimes.
  - `TrafficMonitor` compares the stream as a whole with the certified texts. While the certified texts and the
    new ones are **drawn independently from one source**, the chance that a monitor ever raises its alarm is at
    most 1%. This counts both draws and the random numbers that rank equal texts, which each monitor draws
    afresh. Texts that come in groups (one thread, one customer or one hour at a time) are not drawn
    independently: a batch from one group can raise the alarm although the traffic as a whole is the same.
  - `s1 probe --backend compiled` runs the same check on its batch and prints it under `traffic`. A batch near the
    alarm can raise it in one run and not in the next; in Python, `CompiledBackend.traffic(seed=...)` with the
    `seed` printed there repeats the result on the same answers.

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
| Yes/no, 20,000 labels | 0.8 MB | 0.13 ms | 0.32 ms | 0.9 ms |
| 7 options, 20,000 labels | 2.3 MB | 0.16 ms | 0.46 ms | 1.2 ms |
| 77 options, 1,900 labels | 3.9 MB | 0.22 ms | 0.64 ms | 1.7 ms |

These are medians over 150 texts, each at its best of 8 runs. A file is at most 10 MB. Of a text over 4,096
characters, the first 3,072 and the last 1,024 are read. Running a model needs none of the training
code. Compiling takes from a few seconds for 2,000 labels to about a minute and a half for 100,000, on 4 shared
cores.

## What is in the file

The first line names the format and the SHA-256 of everything after it. The rest is a header in JSON and
a few arrays of numbers. Loading executes nothing and refuses a file that was damaged or edited.

- It holds **no text of your states and no words from them**, only counts and weights under 32-bit
  hashes. A hash is no encryption: someone with the file can test whether a word they guess was common
  in the training texts. Treat it like the model it is, not like public data.
- It holds the question with its options as you wrote them, the policy, how many labels each answer had,
  and one hash of the items it was compiled from. It holds no item ids; those are in the manifest. With `--teacher` it also holds that model's name as its records give it, so do not put a
  text or a person's name there.
- The same rows, options, seed and library versions give the same file, whatever the order of the rows.
  On another machine compiling can give a slightly different file.
- A file gives the same probabilities, rounded to 6 decimals, on another machine, but for two cases. Another processor
  or NumPy build can add numbers in another order, so an answer that lies exactly on a rounding step or on the threshold
  can come out on the other side of it. And characters added to Unicode after a Python version's own tables can be
  read differently.

## From Python

```python
from s1ops import compile_question

made = compile_question(question, rows, certify_rows=live, unlabeled=more, error_budget=0.05)
made.save("refund.s1c")
made.summary, made.policy, made.manifest, made.records
```

`rows` are dictionaries like the lines of the states file; pass `name=` when they carry `labels` or
`questions` by question name. `certify_rows` that hold no row of this question are refused. With few labels, `helper=` can add what
you already know about words: a function that takes a list of texts and returns one vector of numbers for
each, such as the mean of its word vectors from a language package you have installed. It is called at most
once, while compiling: not for pairs of records, and not with more than 3,000 labels to train on. The file neither holds it nor needs it. The function sees your texts, so use one that
runs on your machine.

The model is trained by one function, `s1ops.improve.recipe.train`; its docstring says what it is given
and must return.
