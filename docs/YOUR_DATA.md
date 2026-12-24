# Bring your own data

[Documentation](README.md) / [Repository](../README.md) / [한국어](YOUR_DATA_KO.md)

After the [first analysis](../README.md#from-sdk-to-first-analysis) with 300 made-up records, put in
your own model's predictions. This guide is for a model that answers yes or no (`noul`). The commands
are for a macOS or Linux terminal, in the virtual environment where the SDK is installed.

## What you need

| Value | Meaning | Without it |
| --- | --- | --- |
| An identifier | A unique name for one prediction, such as a ticket number or request ID. It must be the same when you run the import again. | You cannot import it. |
| The probability of "yes" | A number from 0 to 1. | You cannot import it. |
| The correct answer | What turned out to be true. | You can import it, but there is no accuracy or calibration until some answers are filled in. |

**The probability is that of "yes", not the confidence in the answer.** If the model says "no, 92%
sure", the value is 0.08, not 0.92.

If your model returns only "yes" or "no", s1ops can show you very little: deciding which answers to
trust needs a different confidence for each. Change the call to return log probabilities or a score
first.

Do not use personal data, such as a customer's name or email address, as an identifier, and do not put
the original text into a record. A records file holds the identifier, the dataset's name, the question
ID, the model's name, the probability, the answer and, if you give it, the response time.

## Import a CSV file

This is the quickest way if you can export predictions as a table. Prepare a CSV with the columns `id`
and `p`. `label` and `latency_ms` are optional.

```csv
id,p,label,latency_ms
t-1,0.91,yes,120
t-2,0.08,no,95
t-3,0.64,,130
```

Write `label` as `true`/`false`, `yes`/`no` or `1`/`0`, and leave it empty while you do not know.

Download [from_csv.py](../examples/from_csv.py) and run it:

```bash
curl -fsSLO https://raw.githubusercontent.com/memtomem/s1ops/v0.25.0/examples/from_csv.py
python from_csv.py predictions.csv s1-data/mine \
  --question "Does the customer ask for a refund?" --model refund-v1
```

- `--question` is the question every prediction answered, without any customer's own text. Another
  wording is another question and is counted separately.
- `--model` is the model's name. It starts with an ASCII letter or digit, then takes letters, digits and
  `._:/@+-`, with no spaces, up to 128 characters.

**Check:** the last line shows how many were added, such as `inserted=3`, and
`s1-data/mine/records.jsonl` exists.

When you learn an answer, fill in its `label` in the same CSV and **run the same command again**. It
reports what it filled in, such as `labels_filled=1`, and leaves the other records as they were.

## Import from your call log

If your log has one JSON object per line, a few lines convert it. This example assumes lines like
`{"request_id": "r-17", "answer": "no", "confidence": 0.92}`. Change the field names to yours.

```python
import json
import s1ops as s1

question = s1.NoulQuestion(instructions="Does the customer ask for a refund?")
rows = []
with open("calls.jsonl", encoding="utf-8") as log:
    for line in log:
        call = json.loads(line)
        confidence = call["confidence"]
        answer = str(call["answer"]).strip().lower()
        if answer not in ("yes", "no"):   # never count an answer like "unknown" as a "no"
            raise SystemExit(f"{call['request_id']}: answer must be yes or no")
        rows.append(s1.build_record(
            dataset="refunds", item_id=call["request_id"],
            question_id=s1.question_id(question), primitive="noul",
            model_requested="refund-v1", model_served="refund-v1",
            answer={"p": confidence if answer == "yes" else 1 - confidence},
        ))
print(s1.sync_records("s1-data/mine/records.jsonl", rows))
```

This log holds no correct answers, and calibration and the simulator need some. When you know one, add
`label=True` or `label=False` to that row's `build_record` call and run the script again: it fills in the
label and leaves the rest as it was.

To add predictions from a running program and their answers later, see
[Sync a batch and add labels later](PYTHON.md#sync-a-batch-and-add-labels-later). For many records or a
constant stream, use the [live monitor](MONITOR.md). For a model that picks one of
several options or a level, see [choice and score questions](PYTHON.md#choice-and-score-questions).

## Open it in the Workbench

Run this in the **same folder** as the import, not inside `s1-data/mine`:

```bash
docker run --rm --user "$(id -u):$(id -g)" -p 127.0.0.1:8775:8765 \
  -v "$PWD/s1-data/mine:/data:ro" \
  ghcr.io/memtomem/s1ops-community:0.25.0 \
  s1 web --workspace /data --host 0.0.0.0 --port 8765
```

Open `http://127.0.0.1:8775/`.

**Check:** the Overview's **Decision quality** card shows the number you imported, and counts those
without a known label as **awaiting labels**.

Calibration needs a few hundred records with known answers before its verdict means much. Under 100 in a
group, it shows a `WARN` about the sample size.

## Common errors

| Message | Cause | What to do |
| --- | --- | --- |
| `p must be in [0, 1], got 91.0` | The probability is a percentage. | Divide by 100. |
| `label must be one of true, yes, 1, false, no, 0 or blank` | The label holds something else. | Use one of the six, or leave it empty. |
| `the header needs the column(s) id` | The first line has no `id` or `p` column. | Name the columns `id` and `p`. |
| `p must be a number` | The `p` cell is empty or not a number. | Put in a number from 0 to 1. |
| `the row does not have the header's 4 cells` | The row has more or fewer cells than the first line, often from a comma in an unquoted value. | Quote the value, or fix the number of cells. |
| `model_served must be a model name` | The model's name has a space or another character that is not allowed. | Use a name like `refund-v1`. |
| `Conflicting decision at batch row N` | Row N of the data, not counting the header, repeats an identifier with other values, or changes the probability or answer of a record already imported. | Give each prediction its own identifier, and a repeated run new ones. To correct an answer already imported, import the corrected CSV into a new folder. |

Importing the same CSV with another `--question` wording raises no error: every row is added again
under **a new question**. If the Overview shows two groups, compare the wordings.

## Apply a cutoff in your program

Once you have chosen a band in the Workbench, your program can follow it. This step needs records
with known answers. In the **Threshold & Escalation Simulator**, set the lower and upper bounds, then
write the policy either way below. After 0.25.0 both write the same policy while the simulator's error
budget is at its 0.10; if you moved it, pass `error_budget=` too. The command the 0.25.0 image shows
always names the budget, so to write the policy it writes, pass the budget the simulator shows
(`error_budget=0.10` if you did not move it).

**With Python** (after 0.25.0), in the folder of the import. Put your two bounds in `band`, or press **Copy
code** under **Reproduce in Python** and run that from `s1-data/mine`, then `cd -` back: it is filled in, prints
nothing, and writes the file name in its last line, to use in place of `policy.json` below:

```python
import s1ops as s1

question = s1.NoulQuestion(instructions="Does the customer ask for a refund?")
wanted = (s1.question_id(question), "refund-v1", "noul")   # the question and model the simulator shows

records, source = s1.read_records_hashed("s1-data/mine/records.jsonl")
group = next(g for g in s1.select(records).groups if g.key == wanted)   # its records with known answers
policy = s1.tune_policy(group, band=(0.20, 0.80), source_sha256=source)
s1.save_policies([policy], "s1-data/mine/policy.json")
counts = policy.metrics_on_split
print(counts["accepted"], "of", policy.n, "decided without review,", counts["errors"], "of them wrong")
```

**Check:** it prints how many of the records with known answers the band decides by itself and how many
of those it gets wrong, and `s1-data/mine/policy.json` exists. The copied code prints nothing: the file its
last line names is in `s1-data/mine`.

**With the command the Workbench shows:**

1. Press **Copy command** under **Reproduce with the CLI**.
2. Run the command. If it starts with `docker run`, go to `s1-data/mine` and paste it there: it mounts
   that folder writable by itself. Then `cd -` back. If it starts with `cd`, open a shell in the image
   from the import's folder, paste the command there and leave with `exit`:

   ```bash
   docker run --rm -it --user "$(id -u):$(id -g)" \
     -v "$PWD/s1-data/mine:/data" \
     ghcr.io/memtomem/s1ops-community:0.25.0 sh
   ```
3. It wrote the policy into `s1-data/mine`, under the name after `-o` in the command. Use that name
   in place of `policy.json` below.

Then read the policy file in your program:

```python
import s1ops as s1

question = s1.NoulQuestion(instructions="Does the customer ask for a refund?")
gate = s1.DecisionGate.from_files("s1-data/mine/policy.json")

def next_step(p):
    decision = gate.evaluate_noul(
        question_id=s1.question_id(question), model_served="refund-v1", p_raw=p,
    )
    if decision.escalated:
        return "review"        # System 2: call a reasoning model or queue it for a person
    return "yes" if decision.predicted else "no"

print(next_step(0.93), next_step(0.55), next_step(0.04))
```

With a lower bound of 0.20 and an upper bound of 0.80, this prints `yes review no`.

- `DecisionGate` **only decides where an item goes.** Calling System 2 is your program's job.
- Check `escalated` first: an escalated decision also carries a `predicted` value.
- Keep System 1's original prediction for escalated items too, so you can check later whether the band
  still fits.
- Another wording or model needs a new policy. The gate
  [raises an error](PYTHON.md#when-the-gate-raises) for a question or model its policy was not made for.

## Check that the cutoff still holds

A month later, import the new predictions into **another folder**, with the same `--question` and
`--model` and new identifiers, for example `s1-data/next`. This check needs no answers:

```python
import s1ops as s1

policies = s1.load_policies("s1-data/mine/policy.json")
report = s1.audit_drift("s1-data/mine/records.jsonl", "s1-data/next/records.jsonl", policies=policies)
for question in report["questions"]:
    print(question["status"], "sent to review:", question["escalation_rate_ref"], "->", question["escalation_rate_cur"])
```

`WARN` or `CRITICAL` means something changed; `question["alerts"]` says what. `OK` means no alert was
raised. With few predictions that says little, since a shift has to be significant to raise one. The share sent to review never raises an alert, so compare the two numbers yourself.
If nothing is printed, the two folders hold no common question: compare the wordings.

To count mistakes you need some of the new answers. **Pick the predictions to label at random** from all
the new ones, not the ones that look wrong or went to review: the count covers labeled predictions only.
Fill in their answers, then run:

```python
import s1ops as s1

policies = s1.load_policies("s1-data/mine/policy.json")
tuned, _ = s1.read_tuned_on("s1-data/mine/records.jsonl", policies)
row = s1.check_policies(s1.read_records("s1-data/next/records.jsonl"), policies, tuned)["policies"][0]
print(row["accepted"], "of", row["n"], "decided without review,", row["errors"], "of them wrong")
print("upper bound on the error rate:", row["accepted_error_upper"])
```

- The last number is an upper bound at 95% confidence on how often such decisions are wrong, for randomly
  picked predictions only ([what the bound assumes](REFERENCE.md#held-out-policy-check-s1-policy-check)).
  With few of them it can be far above the rate you see. It is `None` when none was decided without review.
- `row["meets_budget"]` compares that bound with the policy's `error_budget`. A band you chose has none
  unless you set one, and the value is then `None`: pass `error_budget=` above to have it judged. The
  command the 0.25.0 image shows sets one, 0.10 unless you moved it.
- `s1-data/mine/records.jsonl` must be as it was when you made the policy. If you filled in answers there
  since, make the policy again. Use new
  identifiers: a labeled prediction whose identifier was among those the policy was made from is refused.
