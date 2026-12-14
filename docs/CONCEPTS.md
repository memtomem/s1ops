# Questions and data flow

[Documentation](README.md) / [Repository](../README.md)

A model answers one question about each item. For example, a support ticket can have a binary
urgency flag (`noul`), a suggested queue (`choice`), or a severity rating (`score`).
A routing policy uses the answer and its confidence to decide whether to escalate.

Keep the question wording and label order fixed. Fit a calibrator on one set of items,
then measure the result on a different set. The [CLI walkthrough](CLI.md) uses both sets.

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

The set is small on purpose, kept to constructions that read one way: short-form `안` / `못`, the existential `없다`, `아니면` ("or" as often as a negative condition), `몇 번` (a count or a seat number), `합계` and a bare `없음` label are not read.

Text (or a choice label) longer than 4,000 characters gets no Korean check. A kept pattern can still have another reading, which the patterns cannot tell apart: `몇 개` as "a few", `3개 이상 여부` or `3건 초과 청구` naming something rather than comparing, a bare `기타` label meaning a guitar, `이미지 못해도` ("at least an image"); the findings are warnings to read, not verdicts.

A Korean match is tried only when the rule found nothing in English, so a question without Hangul gets the findings it got before. The rules' evidence was measured on English questions: a Korean finding says the construction is there, not that it costs a model as much, so validate on labeled data in the question's language (`JL060`).

The Korean patterns match the text in composed form (NFC), while `JL060` counts the letters as written. Since JL010-JL012 are warnings, an unsuppressed one on a Korean question now fails `s1 lint check --strict`.

## From records to a policy

**Core engine** (`import s1ops` / `import s1`):

1. **Lint & Probe Runner** — rules `JL000`–`JL060`, budget-guarded probe runner, Noul/Choice twin and inverse coherence.
2. **Calibration & Noise Floor** — log loss, Brier, ECE (equal-width and equal-mass), Monte Carlo noise floor, tie-mass detector.
3. **Improvement Compiler** — fit/apply (temperature, Platt, isotonic), error-budget threshold and escalation band tuner, $/1k cost simulator.
4. **Slice & Blind Label Audit** — answerability (Wilson CI), Benjamini-Hochberg FDR error slice miner, blind review sheet with control lift.
5. **Shadow & Judge Audit** — Noul `|Δp|` and Choice TVD, exact McNemar-Holm test, rubric quadratic-weighted κ and bias.
6. **Drift Monitor & Runtime Gate** — PSI and Jensen-Shannon drift, silent `model_served` guard, sub-millisecond `DecisionGate`.

**Outputs**: compiled `fits.json` and `policy.json`, a blind review sheet, `safe-v1` Langfuse runs and scores (queue items from the SDK), Phoenix / OpenInference `GUARDRAIL` / `EVALUATOR` / `RERANKER` spans (noul / choice / score), and a local web workbench on `127.0.0.1:8765`.

The state store is read by two commands only: `s1 labelaudit sheet` writes the state text of every item under review (the top-ranked flags plus random controls) into the review sheet, which is meant for a human reviewer (`s1 web --sheet` shows it in the browser, to this computer only), and `s1 probe` sends each state to the selected backend (a live API for `--backend systemone` or `openai`). s1ops never writes that state text into records, ledgers, probe output or exports; `s1 apply`, which copies its input rows, leaves a top-level `state` out.

See [the Python record format](PYTHON.md#bring-your-own-records) and [statistical guardrails](REFERENCE.md#safety-and-statistical-guardrails).
