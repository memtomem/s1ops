# Questions and data flow

[Documentation](README.md) / [Repository](../README.md)

## System 1 and System 2

In s1ops, these names describe roles in your application. A single model can
play both roles if the second call gets more context or time to reason.

- **System 1** answers a repeatable question on every item. It might detect
  refund intent (`noul`), pick a queue (`choice`) or rate severity (`score`).
- **System 2** investigates a case that needs more evidence. For example,
  a reasoning model can read earlier messages to distinguish a refund request
  from a question about a refund already in progress. A human can also review it.

### Route a refund question

Ask “Is the customer requesting a refund?” The binary model returns `p`, the
probability of **yes**. A low value can mean a confident **no**. For this
example, use a binary escalation band with `band_lo=0.20` and `band_hi=0.80`.

| Probability used by the gate | Action | What the application does |
| --- | --- | --- |
| Below 0.20 | `BLOCK` | Keep the ticket out of the new refund queue. |
| 0.20 up to but excluding 0.80 | `ESCALATE` | Ask System 2 to inspect the conversation. |
| 0.80 or above | `ALLOW` | Route the ticket to the new refund queue. |

These illustrative settings classify intent only. They give no authority to
issue a refund. A calibrated policy uses the transformed probability here.
The [browser demo](WORKBENCH.md#compare-two-routing-policies) instead compares
confidence in the predicted queue against a single cutoff.

### Choose a policy for real traffic

Keep the wording and label order fixed. Fit on calibration data, choose a rule
on a tuning split, then evaluate it on untouched labeled items
([`s1 policy check`](CLI.md#check-a-policy-on-held-out-records) refuses an item the rule was tuned on). Track both
**coverage** (the fraction handled automatically) and **accepted error**
(the fraction of automatic answers that are wrong). Record failed calls separately.
When nothing is accepted, accepted error is undefined.

After the rule is live, its automatic decisions have no labels. Review a random
sample of them to bound their error
([`s1 policy sample`](CLI.md#measure-the-error-of-live-decisions)). Labels from escalated
cases cannot stand in for it: those are the cases the rule did not decide.

Check how many cases your reviewers can handle and measure their actual accuracy
on escalated cases. If the mix of tickets changes, compare a new labeled sample
with the baseline before reusing the cutoff. See the [CLI walkthrough](CLI.md)
and [routing rules](REFERENCE.md#safety-and-statistical-guardrails).

## What the reports measure

| Question | What to inspect |
| --- | --- |
| Do probabilities match accuracy? | Compare calibration error before and after fitting against the simulated noise floor. |
| Which decisions need review? | Compare accepted errors with escalation rates under candidate thresholds. |
| Does wording change the result? | Use the linter, a yes/no twin and an inverse question. |
| Did the model change? | Compare served model names, probability distributions and routing rates across runs. |
| What leaves the workspace? | Review exported identifiers and metadata. Keep raw states and review sheets private. |

## Questions and identifiers

The offline workflow reads local files including `questions.json`; decision records `records.jsonl` / `records_canary.jsonl` (`jev-record/1`, `s1-record/1`); pre-declared slice features `features.jsonl`; an optional local state store `states_local.jsonl`.

**Questions file.** A JSON object mapping question names to questions, or that mapping under one key, `{"questions": {...}}`. `s1 lint check`, `s1 probe` and `s1 labelaudit sheet --questions` read it the same way. An entry that is not a question, a repeated name, an empty file, or nesting past 100 levels stops `s1 probe` and `s1 labelaudit sheet` before anything is sent or written; `s1 lint check` reports each as a `JL000` finding and exits 1.

**Fix the wording before probing.** `question_id` hashes the exact wording, option order included. Data that permutes a question's options per row gives every permutation its own `question_id`, and so its own fits and policies: pick one wording per question first.

**A rating is a judgment.** "How many stars did this reviewer give?" with levels `"1 star: very negative"` .. `"5 stars: very positive"` gets `JL012` (counting) and `JL031` (numeric levels), which are written for quantities the model would have to count. Suppress them on that question with `"x-s1-lint": {"ignore": ["JL012", "JL031"]}`; `question_id` does not change.

## Lint rules and language support

**Lint evidence tags.** `s1 lint check` and `s1 lint rules` attach short `evidence` citations (for example `R§3`, `R-arch 3`, `R-new 7`) naming sections of a research report from the prototype `s1ops` consolidated; that report is not shipped with `s1ops`. `s1 lint check --format json` emits `s1-lint-report/2`, which drops the unresolvable `evidence_url` field of `s1-lint-report/1` (`s1 lint rules` and `/api/lint` findings drop it too).

**Korean questions.** JL010 (negation in a Noul), JL011 (double negation), JL012 (counting) and JL023's catch-all options also read Korean: long-form negation (`-지 않-`, `-지 못하-`, `아닌` / `아닙니다` ...), four fixed double negations (`-지 않을 수 없-`, `없지 않-`, `아닌 것은 아니다`, `-지 않으면 안 되-`), counting (`몇 개` / `명` / `건`, and a number followed by `개`, `명`, `번`, `건` or `회`, then `이상`, `이하`, `초과` or `미만`: `3개 이상`, `1,000건 이상`, `1.5회 이상`; not `3 이상`) and catch-all labels, when the whole label is one (`기타`, `기타 문의`, `해당 없음`, `그 외`, `모름`, `알 수 없음`; not `전기 기타` or `기타 수리`).

The set is small on purpose, kept to constructions that read one way: short-form `안` / `못`, the existential `없다`, `아니면` ("or" as often as a negative condition), `몇 번` (a count or a seat number), `합계` and a bare `없음` label are not read, and JL010 skips fixed words (`마지못하-`, `머지않-`, `못지않-`) and fixed "whether or not" pairs (`-지(, )아닌지`, `-인가(요)(, )아닌가(요)`, `-는지(, )하지 않(았)는지`, `-(할/을)지(, )하지 않을지`).

Text (or a choice label) longer than 4,000 characters gets no Korean check. A kept pattern can still have another reading, which the patterns cannot tell apart: `몇 개` as "a few", `3개 이상 여부` or `3건 초과 청구` naming something rather than comparing, a bare `기타` label meaning a guitar, `이미지 못해도` ("at least an image"), and "whether or not" clauses that repeat the verb (`요청했는지 요청하지 않았는지`, shaped like `왜 문의했는지 확인하지 않았는지`) or end in `그렇지 않은지` ("or not", or "whether it is not so"); the findings are warnings to read, not verdicts.

A Korean match is tried only when the rule found nothing in English, so a question without Hangul gets the findings it got before. The rules' evidence was measured on English questions: a Korean finding says the construction is there, not that it costs a model as much, so validate on labeled data in the question's language (`JL060`).

The Korean patterns match the text in composed form (NFC), while `JL060` counts the letters as written. Since JL010-JL012 are warnings, an unsuppressed one on a Korean question now fails `s1 lint check --strict`.

## From records to a policy

**Core engine** (`import s1ops` / `import s1`):

1. **Lint & Probe Runner** — rules `JL000`–`JL060`, budget-guarded probe runner, Noul/Choice twin and inverse coherence.
2. **Calibration & Noise Floor** — log loss, Brier, ECE (equal-width and equal-mass), Monte Carlo noise floor, tie-mass detector.
3. **Improvement Compiler** — fit/apply (temperature, Platt, isotonic), error-budget threshold and escalation band tuner, $/1k cost simulator.
4. **Slice & Blind Label Audit** — answerability (Wilson CI), Benjamini-Hochberg FDR error slice miner, blind review sheet with control lift.
5. **Shadow & Judge Audit** — Noul `|Δp|` and Choice TVD, exact McNemar-Holm test, rubric quadratic-weighted κ and bias.
6. **Drift Monitor & Runtime Gate** — PSI, Kolmogorov-Smirnov and Jensen-Shannon drift, silent `model_served` guard, sub-millisecond `DecisionGate`.

**Outputs**: compiled `fits.json` and `policy.json`, a blind review sheet, `safe-v1` Langfuse runs and scores (queue items from the SDK), Phoenix / OpenInference `GUARDRAIL` / `EVALUATOR` / `RERANKER` spans (noul / choice / score) as a file that has not been tried against a Phoenix server, and a local web workbench on `127.0.0.1:8765`.

The state store is read by three commands only: `s1 labelaudit sheet` and `s1 policy sample` write the state text of the items under review (the top-ranked flags plus random controls, or the live decisions drawn) into a review sheet, which is meant for a human reviewer (`s1 web --sheet` shows it in the browser, to this computer only), and `s1 probe` sends each state to the selected backend (a live API for `--backend systemone` or `openai`). s1ops never writes that state text into records, ledgers, probe output or exports; `s1 apply`, which copies its input rows, leaves a top-level `state` out.

See [the Python record format](PYTHON.md#bring-your-own-records) and [statistical guardrails](REFERENCE.md#safety-and-statistical-guardrails).
