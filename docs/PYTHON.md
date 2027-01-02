# Python SDK and record format

[Documentation](README.md) / [Repository](../README.md)

## What pip installs

`python -m pip install s1ops` installs the Python SDK. The `s1` command and the Workbench are in the
[Docker image](WORKBENCH.md#install-and-upgrade) or a source checkout.

| I want to… | With pip alone |
| --- | --- |
| Write records, audit and calibrate them, compare models, [check drift](#check-later-records-for-drift) | yes: [start with your own records](#bring-your-own-records), also for [choice and score questions](#choice-and-score-questions) |
| Route live answers with a compiled policy | yes: [`DecisionGate`](#evaluate-a-policy) |
| Tune a policy on your records and write `policy.json` | yes, since 0.26.0: [`tune_policy`](#tune-a-policy), which runs the code `s1 policy tune` runs. Up to 0.25.0 only the command in the image does it |
| Ask a live model | yes, with an extra: `s1ops[typesafe]` for `HttpSystemOneBackend`, `s1ops[openai]` for `OpenAIDecisionsBackend` |
| Send an export to Langfuse yourself | yes: `s1ops[langfuse]` installs their client; s1ops itself only writes the file |

## Evaluate a policy

Both Python imports work without a server.
For the file-based example below, generate [a sample workspace](../README.md#keep-a-workspace)
in Docker and start Python in the host's `s1-data` directory. To use your own data without Docker,
start with [Bring your own records](#bring-your-own-records).

The outputs in the comments are for a fresh `s1 demo s1-demo` workspace; the [CLI walkthrough](CLI.md) rewrites `fits.json` and `policy.json`, which changes the gate's decision.

`import s1` resolves every export at once, the fitting stack (`scipy.optimize`) included. `import s1ops` resolves exports on first use, and a process that only gates, such as a per-call hook, can import the gate directly: `from s1ops.runtime.gate import DecisionGate` (with `load_policies` / `load_fits`) loads numpy, `scipy.special` and pydantic, not scipy's optimizers, the CLI or the web app.

```python
import s1

# 1. Define a question and compute its canonical wire-form question_id
q = s1.NoulQuestion(instructions="Does the user message request a financial wire transfer?")
qid = s1.question_id(q)  # -> 'q-30076be2728be682'

# 2. Load and strictly group decision records by (question_id, model_served, primitive);
#    the demo has one noul group per file
train = s1.select(s1.read_records("s1-demo/records_train.jsonl")).groups[0]
group = s1.select(s1.read_records("s1-demo/records.jsonl")).groups[0]

# 3. Fit temperature scaling on the calibration fold, then audit the held-out fold
#    before/after calibration against the Monte Carlo noise floor
fit = s1.fit_group(train, method="temperature", split="cal")
after_P = s1.transform(fit.method, fit.primitive, fit.params, group.P)
report = s1.audit_group(group, bins=10, reps=500, after=after_P)
print("Raw ECE (mass):", report["before"]["ece_mass"], "-> Calibrated:", report["after"]["ece_mass"])

# 4. Sub-millisecond Runtime Gating (DecisionGate)
gate = s1.DecisionGate.from_files("s1-demo/policy.json", "s1-demo/fits.json")
decision = gate.evaluate_noul(
    question_id=group.question_id,
    model_served=group.model_served,
    p_raw=0.52,
)
print(decision.action, decision.escalated, decision.p_calibrated)  # -> 'ESCALATE', True, ...

# Choice and score questions: evaluate_choice / evaluate_score take the distribution;
# the action is SELECT:<label> or ESCALATE, and a score decision also reports expected_score.
# gate.evaluate_choice(question_id=..., model_served=..., probs_raw={"A": 0.7, "B": 0.3})
# gate.evaluate_score(question_id=..., model_served=..., probs_raw={"0": 0.1, "1": 0.2, "2": 0.7})
```

## Check a policy on held-out records

`metrics_on_split` is what a policy does on the records it was tuned on. `check_policies` counts the same on records it has not seen, as [`s1 policy check`](CLI.md#check-a-policy-on-held-out-records) does. The policy must name its tuning file (`source_sha256`), as one from `s1 policy tune` does, or from [`tune_policy`](#tune-a-policy) when you pass it; a fresh demo's `policy.json` names none: this example reads the `policy_threshold.json` the [CLI walkthrough](CLI.md#tune-a-routing-policy) writes.

```python
import s1

policies = s1.load_policies("s1-demo/policy_threshold.json")
tuned, _ = s1.read_tuned_on("s1-demo/records.jsonl", policies)  # refuses a file the policies were not tuned on
report = s1.check_policies(
    s1.read_records("s1-demo/records_holdout.jsonl"),
    policies,
    tuned,                                   # a record among these items raises HeldOutItemError
    fits=s1.load_fits("s1-demo/fits.json"),  # for a policy tuned on calibrated probabilities
)
row = report["policies"][0]
print(row["accepted"], row["errors"], round(row["accepted_error_upper"], 3), row["meets_budget"])  # -> 158 21 0.186 False
```

An empty collection of tuned items for a policy's group is your word that nothing overlaps, and nothing is compared then. See [what the bound says](REFERENCE.md#held-out-policy-check-s1-policy-check).

For live decisions, which have no labels, `sample_accepted` draws a random sample of the accepted ones as a blind review sheet and `estimate_accepted` bounds how many of all of them are wrong. See [the live decision sample](REFERENCE.md#live-decision-sample-s1-policy-sample).

## Handle an escalation

Continue with the `decision` from the example above. Your application owns the
handoff. The gate returns a routing decision and makes no System 2 request.

```python
def next_step(decision):
    if decision.escalated:
        return "review"
    return "yes" if decision.predicted else "no"

print(next_step(decision))  # review for the fresh binary demo above
```

For a binary question, check `escalated` before using `predicted`. Even an
escalated result carries a candidate prediction. Send the item to a reasoning
model or a review queue in the review branch. For choice or score questions,
use the selected label instead of converting it to a boolean.

Keep the original System 1 prediction for evaluation. Track the review outcome,
latency and cost separately. Use a verified label to assess quality and measure
how often the reviewer corrects the initial prediction.

### When the gate raises

The gate never falls back to another policy or to an uncalibrated answer. Decide what your
application does with these; sending the item to review is the safe default.

| Raised | When |
| --- | --- |
| `ModelServedMismatchError` | the policies for this question and primitive are for another `model_served` |
| `KeyError` | no policy for this question. Changing the wording or the option order makes it another question |
| `PolicyIntegrityError` | the policy is not the one named by `expected_policy_sha256`, or the policy records the fit it was tuned through (`fit_sha256`) and the fits file holds another. A policy with `fit_sha256: null` skips this comparison |
| `ValueError` | a probability outside 0 to 1, a distribution that does not sum to 1 ± 0.02, options that differ from the fit's, a policy for another primitive, or a calibrated policy without its fits file. Since 0.26.0 also when the gate is made: a `PolicyEntry` built in memory whose routing fields no tuned policy has, such as a band whose bounds are the wrong way round, a threshold outside 0 to 1, or a mode that is neither of the two |

`load_policies` and `load_fits`, and so `DecisionGate.from_files`, raise a `ValueError` naming the file
for a malformed one. Since 0.26.0 `save_policies` refuses to write a policy the gate would refuse (also two policies for one
group, or metrics JSON cannot hold, such as a `NaN` or a set) and leaves an existing file as it was, and `check_policies`,
`sample_accepted`, `audit_drift` and both exporters refuse such a policy as the gate does. The check
is of the fields that route (`s1ops.contracts.schemas.policy_problem`), not of the whole row:
`routing.route`, called directly, does not run it. `PolicyFingerprintError` means a policy's routing fields no longer match the
`policy_sha256` stored with them; a policy without one, or an edit to another field, is not detected.

## Certify a threshold

`certify_threshold` looks for the lowest confidence threshold it can show to keep the true error among accepted answers within a budget, at a stated confidence. It returns a `CertifiedThreshold`, whose `threshold` is `None` when the records cannot show one. [What the guarantee assumes](REFERENCE.md#certify-a-threshold-before-automating) applies here too.

```python
import random
import s1ops as s1

rng = random.Random(0)
confidence = [round(rng.uniform(0.5, 1.0), 2) for _ in range(3000)]  # the model's top probability
correct = [rng.random() < c for c in confidence]                    # whether that answer was right

result = s1.certify_threshold(confidence, correct, budget=0.10, confidence_level=0.95, n_classes=2)
print(result.threshold, result.accepted, result.errors)
print(result.min_accepted)  # the fewest accepted answers, all right, that could certify one
```

Since 0.26.0, when `threshold` is `None`, `result.nearest` is the threshold estimated to take the fewest records to certify, or `None` if none is close. The size of a new sample is estimated at `result.nearest.accepted_needed * n / result.nearest.accepted` records, where `n` is how many labeled records you started from, those left out for a tie included. Label that many when `accepted_needed` is at most 10,000. More is rarely practical: if `result.nearest.accepted` is small, the estimate is rough and a larger new sample may show that far fewer are enough; if not, raise the budget or improve the model. `tune_policy` and `s1 policy tune` say so in `certificate.nearest.note`.

Since 0.28.0, `method="count"` makes the same promise and usually accepts more answers; [how the two differ](REFERENCE.md#certify-a-threshold-before-automating). Pick one before you see a result. `result.method` says which was used, and `result.nearest` then plans for its threshold alone: another one that fails first still ends the run.

`budget` is from 0.000001 to under 1, and `n_classes` is the number of options the question has (2 for Noul). Leave out a choice or score answer with a tie at the top, since `DecisionGate` escalates it at any threshold.

## Sync a batch and add labels later

For large files and ongoing ingestion use [DecisionStore](MONITOR.md#feed-the-monitor).
It indexes records on disk and updates only affected decisions.

Install the SDK with `python -m pip install s1ops==0.30.0` on macOS or Linux.
Use a trusted local directory dedicated to SDK records. Each call validates the
batch and replaces the file atomically under a directory lock. New files use mode
0600. Only use this writer for the file. Keep exports from other tools separate.

```python
import s1ops as s1

path = "s1-data/tickets/records.jsonl"
row = s1.build_record(
    dataset="tickets", item_id="t-01", primitive="noul",
    question_id=s1.question_id(s1.NoulQuestion(instructions="Is this a refund request?")),
    model_requested="refund-v1", model_served="refund-v1", answer={"p": 0.83},
    latency_ms=72,
)
print(s1.sync_records(path, [row]))                   # insert a prediction
print(s1.sync_records(path, [dict(row, label=True)]))  # attach a review result
print(s1.sync_records(path, [row]))                   # replay preserves the label
```

On a fresh file the three calls report `inserted=1`, `labels_filled=1`, then
`unchanged=1`. The total stays at one. A decision is identified by dataset and
opaque item ID within its question, primitive and served model. Failures use the
requested model in a separate group. Give distinct attempts distinct IDs.

Send the original row with its new label. A changed prediction, different known
label, conflicting metadata or invalid row aborts the batch. Keep the option order
stable for tied choices. Only pass `build_record` rows. Use opaque identifiers,
keep raw inputs out of metadata and check the file before using real data.

The helper reads the full file on each call and writes a new snapshot when something
changes. Batch modest datasets. For high throughput or distributed workers, use your
application store and export consistent snapshots. Mount the directory read-only
for [Workbench analysis](WORKBENCH.md#connect-sdk-records). Local collection grants
no permission to share data.

## Bring your own records

`s1 probe` writes records from a states file, but decisions your application already makes, or answers another tool collected, can be written as records too: `s1.build_record` makes one `s1-record/1` row and checks it, and its written line, as the readers do. The checks on a whole file still apply to the file you write: an item once per group, and one set of classes in a group.

```python
import json
import random

import s1

q = s1.NoulQuestion(instructions="Does the customer ask for a refund?")
qid = s1.question_id(q)  # the wording you sent; another wording is another question

random.seed(0)
with open("my_records.jsonl", "w", encoding="utf-8") as f:
    for i in range(200):
        label = random.random() < 0.4               # what a reviewer said, if you know it
        p = min(0.99, max(0.01, (0.75 if label else 0.3) + random.gauss(0, 0.15)))
        row = s1.build_record(
            item_id=f"ticket-{i}", dataset="tickets", question_id=qid, primitive="noul",
            model_requested="jev-latest", model_served="jev-1.13.0",  # what the server reported
            answer={"p": p}, label=label, split="cal" if i % 2 else "eval",
            state=f"ticket text {i}",                # hashed into state_sha256, never written
            latency_ms=42.0,
        )
        f.write(json.dumps(row, sort_keys=True) + "\n")
```

Now fit a calibration on one half and measure it on the other. This needs no `s1` command:

```python
import s1

records = list(s1.read_records("my_records.jsonl"))

def half(split):
    # The example asked for "jev-latest" and got "jev-1.13.0". select() leaves such records out
    # unless you say the difference is expected; they are grouped by the model that answered.
    return s1.select(records, split=split, allow_model_mismatch=True).groups[0]

cal, held_out = half("cal"), half("eval")
fit = s1.fit_group(cal, method="temperature", split="cal")  # `split` is recorded in the fit
after = s1.transform(fit.method, fit.primitive, fit.params, held_out.P)
report = s1.audit_group(held_out, reps=500, after=after)
print(round(report["before"]["ece_mass"], 3), "->", round(report["after"]["ece_mass"], 3))  # -> 0.188 -> 0.06
print(round(report["ece_floor"]["mass"]["p95"], 3))  # the gap chance alone could produce: 0.143
s1.save_fits([fit], "fits.json")
```

Without `allow_model_mismatch=True` this file gives no group; `select(...).model_mismatch` counts what
was left out. In the image, `s1 audit my_records.jsonl` prints a report for every group,
whichever model name was asked for.

The report is a dictionary whose keys are typed, so an editor or a type checker knows them: an
`AuditReport` without `after`, and with it a `FittedAuditReport`, which also holds `after`, `after_ci`,
`delta_ci`, `direction_after`, `ece_floor_after`, `tie_mass_after` and `reliability_after`. Both import
from `s1ops`. The two types are new in 0.30.0; the dictionary itself is as it was. To add keys of
your own, copy it first: `mine = dict(report)`.

These results have a type of the same kind, also new in 0.30.0:

| Call | Type |
|---|---|
| `compare_records(...)` | `CompareReport` |
| `check_policies(...)` | `PolicyCheckReport` |
| `estimate_accepted(...)` | `AcceptedEstimate` |
| `apply_fits(...).summary()` | `AppliedFitsSummary` |
| `select(...).as_dict()` | `SelectionCounts` |
| `certify_threshold(...).as_dict()` | `CertifiedThresholdDict` |
| `audit_drift(...)` | `DriftAudit`; each of its `questions` is a `DriftReportDict` |
| `TrafficMonitor.as_dict()` | `TrafficReport` |
| `DecisionStore.report(...)` | `StoreReport`; with `since`, `None` when nothing has changed |
| `DecisionStore.datasets(...)` | `StoreDatasets` |
| `DecisionStore.analysis(...)` | `StoreAnalysis` |
| `DecisionStore.logs(...)` | `StoreLogs` |
| `DecisionStore.trace(...)` | `StoreTrace` |
| `DecisionStore.verify_backup(...)` | `BackupDetails` |
| `GateDecision.as_dict()` | `GateDecisionDict` |
| `CompiledDecision.as_dict()` | `CompiledDecisionDict` |
| `CombinedDecision.as_dict()` | `CombinedDecisionDict` |

A key marked `NotRequired` in the type may be missing: look first (`"false_pass" in row`, or
`row.get("false_pass")`).

`build_record` returns a plain `dict`, and `run_batch` a list of them, on purpose: the rows go into a file or back into
functions such as `select`, and a type checker refuses a typed dictionary where a `dict` is asked for.
For the same reason these return a plain `dict` too: a question's `wire_dict()` and `to_openai_decision(...)`, two forms
`parse_wire_question` reads; `PolicyEntry.to_dict()`, which makes a `PolicyEntry` again once you take out its
`policy_sha256`; and the `answer(...)` of a compiled or combined model, which goes into a `BackendResponse`.

What `build_record` takes:

| Field | Required | Meaning |
|---|---|---|
| `item_id`, `question_id`, `primitive`, `model_requested` | yes | the item (a string), the question as worded (`s1.question_id`), `noul` / `choice` / `score`, the model name sent |
| `model_served` | yes | the model name the server reported: an ASCII letter or digit, then ASCII letters, digits and `._:/@+-`, 128 characters at most; `None` for a failed call |
| `answer` | answered calls | noul `{"p": ...}`; choice `{"choice", "probabilities", "confidence"}`; score `{"score", "probabilities", "confidence"}` with string level keys (`"0"`, `"1"`, ...). Other keys are dropped |
| `error_code` | failed calls | a code of 1 to 64 characters, `[A-Za-z0-9][A-Za-z0-9._:-]*`, such as `timeout` or `http_503` (not `HTTP 503` or `backend/timeout`), never a server's text; a failed call has no answer and no `latency_ms` |
| `dataset` | no | defaults to `"default"`; `None` writes JSON `null`; `(dataset, item_id)` is an item's identity |
| `split`, `label`, `latency_ms` | no | written when given; `label` is a boolean, a choice option, an integer score level, or `None` (written as `null`; leave it out for no `label` key), and on a failed call only its type is checked; `latency_ms` a finite number >= 0 (not a boolean) |
| `trace_id` | no | your own trace's identifier: an ASCII letter or digit, then letters, digits and `._:-`, 128 characters at most. The [monitor](MONITOR.md) groups calls by it |
| `state` or `state_sha256` | no | the item's text (or JSON) is hashed with `s1.state_sha256` and dropped; or give the hash, 64 lowercase hexadecimal characters |

One record holds one answer. What the answer looks like depends on the primitive:

| Primitive | `answer` you pass | In the record |
|---|---|---|
| `noul` | `{"p": 0.83}` | `"p": 0.83`, the probability of true |
| `choice` | `{"choice": "refund", "probabilities": {"refund": 0.7, "other": 0.3}, "confidence": 0.7}` | the same three keys |
| `score` | `{"score": 1, "probabilities": {"0": 0.2, "1": 0.8}, "confidence": 0.8}` | the same three keys, levels as strings |

The builder writes no `calib`: `s1 apply` adds it, from a `fits.json`.

Anything a reader would refuse is refused here (`s1ops.contracts.records.RecordBuildError`, a `ValueError`). A refusal never shows `state` (it is only hashed), an `error_code`, or what a malformed field holds; otherwise it is the reader's own sentence, which may quote a choice, a label or a probability key you passed.

`model_served` is held to the model-name rule the shipped backends apply to a server's answer, which is stricter than the reader's. Records keep only the answer, so a fit or policy compiled from them applies to the same question wording and model.

Since 0.26.0 the rows also work without a file: `select`, `apply_fits`, `check_policies`, `sample_accepted`,
`audit_drift`, `build_manifest` and both exporters take a list of them in place of the records `read_records` gives. An error about one row then gives its position,
from 1, as the line. Up to 0.25.0, turn them
into records first for these functions: `[s1.parse_record(row, i) for i, row in enumerate(rows, 1)]`. To
[tune on calibrated probabilities](#tune-a-policy), read them from a file with `use_calib=True`:
`select` takes a row's raw ones. `compare_records` has always taken rows.

To correct labels later, `s1 labelaudit sheet` / `patch` (or `pull`, from a Langfuse review) replace a reviewed item's existing label; they do not label an unlabeled record.

## Convert OpenAI or vLLM chat completion logprobs

When a chat model answers a single-token classification prompt with `logprobs=True` and `top_logprobs`
(OpenAI Chat Completions, vLLM, SGLang, LiteLLM or OpenAI Batch API responses), `record_from_chat_completion`
and `answer_from_logprobs` aggregate BPE surface variants (such as `" yes"`, `"Yes"` and `"yes"`) and
renormalize over the question's classes without importing any client SDK:

```python
import math
import s1ops as s1

question = s1.NoulQuestion(instructions="Does the customer ask for a refund?")
completion = {
    "id": "chatcmpl-1",
    "model": "gpt-4o-mini-2024-07-18",
    "choices": [{
        "finish_reason": "stop",
        "message": {"role": "assistant", "content": "Yes"},
        "logprobs": {"content": [{
            "token": "Yes",
            "logprob": math.log(0.78),
            "top_logprobs": [
                {"token": "Yes", "logprob": math.log(0.78)},
                {"token": " yes", "logprob": math.log(0.06)},
                {"token": "No", "logprob": math.log(0.14)},
                {"token": " no", "logprob": math.log(0.01)},
            ],
        }]},
    }],
}

row = s1.record_from_chat_completion(
    completion,
    dataset="refunds",
    item_id="t-01",
    question=question,
    model_requested="gpt-4o-mini",
    label=True,
    latency_ms=84.0,
)
print(round(row["p"], 4))  # -> 0.8485
```

- Request at least two candidates in `top_logprobs` (for example `top_logprobs=5` or `10`, or `20` for
  many options): a single observed token would otherwise look 100% confident after renormalization and is
  refused with `LogprobsError` (`error_code="missing_logprobs"`). Renormalization is conditional on the
  candidate tokens present in `top_logprobs`, so if every returned candidate is a variant of one class
  (for example `"yes"` and `" Yes"` when `top_logprobs=2` omits `"no"`), the unobserved class receives `0`;
  choose `top_logprobs` wide enough that competing classes appear.
- Responses whose matched tokens hold less than `min_mass` (default `0.5`) of the next-token probability
  mass, or that emit more than one non-whitespace token (unless `token_index` names the decision token),
  raise `LogprobsError` (`low_mass` / `unmatched_token`) rather than stretching noise to sum to 1. Pass
  `on_unmatched="error_record"` to record model refusals, content-filter stops, unmatched completions and
  low-mass answers as failed-call `s1-record/1` rows (`model_served=None`, `error_code=...`).
- Pass `aliases` when the prompt asks for single-token codes (such as `aliases={"billing": ["A"], "other": ["B"]}`
  or `aliases={True: ["예"], False: ["아니오"]}`). From a terminal, `examples/from_logprobs.py` converts a
  JSONL file of completions or OpenAI Batch API rows into `records.jsonl` through `sync_records`.

## Choice and score questions

`criteria` holds the possible answers. For a choice question it maps each option to a description, in
the order the model was shown them. For a score question it lists the levels from the lowest, and a
level is its position, counted from 0:

```python
import s1

topic = s1.ChoiceQuestion(
    instructions="Which team should handle this ticket?",
    criteria={"billing": "Payments and refunds", "technical": "Errors and outages", "other": "Anything else"},
)
urgency = s1.ScoreQuestion(
    instructions="How urgent is this ticket?",
    criteria=["can wait", "this week", "today"],   # levels 0, 1 and 2
)

# What your model returned: one probability per option, or per level.
teams = {"billing": 0.82, "technical": 0.13, "other": 0.05}
levels = {"0": 0.1, "1": 0.2, "2": 0.7}
best_team = max(teams, key=teams.get)
expected_level = round(sum(int(level) * p for level, p in levels.items()), 6)   # 1.6

common = dict(dataset="tickets", item_id="t-01", model_requested="triage-v1", model_served="triage-v1")
rows = [
    s1.build_record(
        **common, question_id=s1.question_id(topic), primitive="choice", label="billing",
        answer={"choice": best_team, "probabilities": teams, "confidence": teams[best_team]},
    ),
    s1.build_record(
        **common, question_id=s1.question_id(urgency), primitive="score", label=1,
        answer={"score": expected_level, "probabilities": levels, "confidence": max(levels.values())},
    ),
]
print(s1.sync_records("s1-data/triage/records.jsonl", rows))  # -> inserted=2
```

Give every option its probability in every record: a group has one set of options. The probabilities
sum to 1, within 0.02. A score answer's `score` is a number, here the expected level; its `label` is a
whole level, and the gate picks the most probable one. Another option, order or description is another question, with records, fits and
policies of its own. `tune_policy`, `check_policies` and the rest take these records as they take yes/no
ones, and the gate answers with `evaluate_choice` and `evaluate_score`.

## Check later records for drift

`audit_drift` compares the records you tuned on with later ones. It needs no labels:

```python
import s1ops as s1

report = s1.audit_drift("s1-data/before/records.jsonl", "s1-data/after/records.jsonl")
for question in report["questions"]:
    print(question["question_id"], question["status"], question["alerts"])
```

`status` is the worst alert raised: `WARN`, `CRITICAL`, or `OK` for none. Read `alerts` for the reason: a
shift in the probabilities, another `model_served`, answers from a model other than the one requested, or
a jump in failed calls. `OK` on few records says little, since a shift has to be significant to raise an
alert. `question["notes"]` names a large PSI that was not; empty notes do not show that nothing moved.

Pass `policies=s1.load_policies(...)` to report the escalation rates too (`escalation_rate_ref`,
`escalation_rate_cur`). They never change the status, so read them yourself. A question no policy covers
has `None`, and a policy tuned on calibrated probabilities needs records that carry them.

Only questions with the same `question_id` in both files are compared. An empty `questions` means there
is none, for example because the wording, an option or their order changed, not that nothing drifted.
None of this says for sure whether the answers got worse. With enough labeled reference answers of a model (300 or more),
`question["accuracy_drop"]` (beta) [estimates it](REFERENCE.md#accuracy-drop-from-reference-labels-s1-drift) and can
miss a small fall. To know,
[check the policy](#check-a-policy-on-held-out-records) on later records whose answers you know.

## Tune a policy

Since 0.26.0, `tune_policy` makes the policy `s1 policy tune` writes for a group, with the command's
options under the same names, and `save_policies` writes it. Continue with `my_records.jsonl` from above:

```python
import s1

records = list(s1.read_records("my_records.jsonl"))
group = s1.select(records, split="eval", allow_model_mismatch=True).groups[0]

# Accept an answer when the model is sure enough that at most 5% of the accepted ones are wrong.
policy = s1.tune_policy(group, error_budget=0.05, noul_routing="threshold")
counts = policy.metrics_on_split
print(round(policy.threshold, 3), counts["accepted"], "of", policy.n, counts["errors"])  # -> 0.562 89 of 100 4
s1.save_policies([policy], "policy.json")

gate = s1.DecisionGate.from_files("policy.json")
for p in (0.97, 0.55, 0.02):
    decision = gate.evaluate_noul(question_id=group.question_id, model_served=group.model_served, p_raw=p)
    print(p, decision.action)  # -> 0.97 ALLOW, then 0.55 ESCALATE, then 0.02 BLOCK
```

Without `noul_routing="threshold"` a noul group gets the F1 escalation band, which `error_budget` does
not bound; `band=(lo, hi)` writes a band you chose, such as one from the Workbench's simulator (which shows this code filled in, under **Reproduce in Python**), with a budget only when you give `error_budget`, and
`certify=0.95` [certifies the threshold](REFERENCE.md#certify-a-threshold-before-automating), by the
`certify_method` you name (`"shares"` or `"count"`). A choice
or score group is always routed by a threshold (`mode` is `error_budget`), which is `None`, escalating
everything, when none meets the budget. A `ValueError` names the argument: a number out of its range,
options that replace each other (`band`, `max_false_pass`, `noul_routing="threshold"`,
`max_escalation`), `certify` with one it does not cover, and `band` or `max_false_pass` for a choice or
score group, which takes `noul_routing` and `max_escalation` and ignores them.

The function sees only the group, so three things are yours to say:

- **The tuning file**, for [`check_policies`](#check-a-policy-on-held-out-records):
  `records, source = s1.read_records_hashed(path)` and `tune_policy(group, source_sha256=source)`.
  `read_tuned_on` then takes every answered, labeled record of the group in that file as tuned on, so
  pass it only when the group holds all of them, not one `split` of the file as above.
- **A calibrated group.** To tune on calibrated probabilities, read records that carry the `calib`
  `apply_fits` writes with `read_records(path, use_calib=True)`, and pass `calibrated=True` and the fit
  they were calibrated through. `tuned_fit_sha256` refuses a record without a `calib`, which would
  otherwise be tuned on its raw probability, and records calibrated through different fits:

  ```python
  from s1ops.improve.policy import tuned_fit_sha256, tuned_rows

  records = list(s1.read_records("applied.jsonl", use_calib=True))   # as `s1 apply` wrote them
  group = s1.select(records, allow_model_mismatch=True).groups[0]     # selected from those records
  fit_sha256 = tuned_fit_sha256(group, tuned_rows(records)[group.key])
  policy = s1.tune_policy(group, calibrated=True, fit_sha256=fit_sha256)
  ```

  A group selected from records read without `use_calib=True` holds raw probabilities, whatever
  `calibrated` says.

  The gate then needs the fits file too, and refuses another fit than the one the policy names.
  Records from before `s1 apply` wrote `calib.fit_sha256` give `None`, and a policy that names
  no fit is run with any fit of its group.
- **Independence.** A certificate is about records the calibration was not fitted on: it chooses
  its threshold on the group it is given. A held-out check is about records neither the
  calibration nor the policy has seen.
