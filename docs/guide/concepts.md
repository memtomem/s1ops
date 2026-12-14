# Concepts

## Why System 1 Models Need Dedicated LLMOps

LLMOps platforms such as **Langfuse**, **Arize Phoenix** and **LangSmith** are built around **System 2 generative workflows** (free-text completions, prompt templates, multi-turn RAG chains, token streaming latency). For **System 1 decision models**, `s1ops` covers decision-model operations across seven dimensions:

| Dimension | Text-oriented LLMOps tooling (typical focus) | `s1ops` (System 1 LLMOps) |
| --- | --- | --- |
| **Primary Output** | Unstructured text (`string`) | Calibrated probability vector (`noul`: `p` in `[0, 1]`; `choice`: a distribution over K options; `score`: ordinal `0..L-1`) |
| **Aggregation Unit** | Trace, session or prompt version | Strict **`(question_id, model_served, primitive)`** group — never pools across wordings or models (drift's per-question report pools models on purpose, so a model change shows) |
| **Calibration & Small-n Bias** | Scores attached to traces; calibration fitting and small-sample noise floors are outside the usual workflow | **Equal-width/mass ECE**, **Monte Carlo Calibrated Noise Floor (`p95`)**, **Tie-Mass rounding detector**, **Temp/Platt/Isotonic** post-hoc fit |
| **Decision Thresholds & Routing** | Left to application code, often a fixed cutoff | **Tie-safe Error-Budget Threshold (`select_threshold` + Clopper-Pearson)**, **System 1 → System 2 Escalation Band (`[lo, hi)`)**, & **`DecisionGate` Runtime Evaluator** |
| **Prompt / Question QA** | Prompt playgrounds and versioning | **Static Linter (`JL000`–`JL060`)** + **Probe Coherence** (Noul vs Yes/No Choice twin gap & inverse sum `abs(p + p_inv - 1)`) |
| **Distribution & Model Drift** | Latency, token, cost and embedding-level monitoring | **Label-Free Probability PSI & Jensen-Shannon Divergence**, **Silent `model_served` Upgrade Alert**, & **Escalation Band Rate Shift** |
| **Data Privacy Default** | Prompt and response inspection for debugging | **`safe-v1` Zero-State Default**: never writes raw item `state` into records, probe ledgers, or exported spans/scores |

`s1ops` bridges both worlds: you run rigorous System 1 calibration, linting, drift monitoring, and policy compilation locally (`s1` CLI + `s1 web`), execute sub-millisecond runtime gating via `s1.DecisionGate`, and export **`safe-v1` body-free scores and OpenInference spans** as local files (annotation queue items through the SDK's `annotation_candidates`, which take a `labelaudit` flag's scalar fields only) for **Langfuse** and **Arize Phoenix**; `s1 export` uploads nothing.

## Architecture Overview

**Inputs** (local files; everything except a live probe runs offline): `questions.json`; decision records `records.jsonl` / `records_canary.jsonl` (`jev-record/1`, `s1-record/1`); pre-declared slice features `features.jsonl`; an optional local state store `states_local.jsonl`.

**Questions file.** A JSON object mapping question names to questions, or that mapping under one key, `{"questions": {...}}`. `s1 lint check`, `s1 probe` and `s1 labelaudit sheet --questions` read it the same way. An entry that is not a question, a repeated name, an empty file, or nesting past 100 levels stops `s1 probe` and `s1 labelaudit sheet` before anything is sent or written; `s1 lint check` reports each as a `JL000` finding and exits 1.

**Fix the wording before probing.** `question_id` hashes the exact wording, option order included. Data that permutes a question's options per row gives every permutation its own `question_id`, and so its own fits and policies: pick one wording per question first.

**A rating is a judgment.** "How many stars did this reviewer give?" with levels `"1 star: very negative"` .. `"5 stars: very positive"` gets `JL012` (counting) and `JL031` (numeric levels), which are written for quantities the model would have to count. Suppress them on that question with `"x-s1-lint": {"ignore": ["JL012", "JL031"]}`; `question_id` does not change.

**Lint evidence tags.** `s1 lint check` and `s1 lint rules` attach short `evidence` citations (for example `R§3`, `R-arch 3`, `R-new 7`) naming sections of a research report from the prototype `s1ops` consolidated; that report is not shipped with `s1ops`. `s1 lint check --format json` emits `s1-lint-report/2`, which drops the unresolvable `evidence_url` field of `s1-lint-report/1` (`s1 lint rules` and `/api/lint` findings drop it too).

**Korean questions.** JL010 (negation in a Noul), JL011 (double negation), JL012 (counting) and JL023's catch-all options also read Korean: long-form negation (`-지 않-`, `-지 못하-`, `아닌` / `아닙니다` ...), four fixed double negations (`-지 않을 수 없-`, `없지 않-`, `아닌 것은 아니다`, `-지 않으면 안 되-`), counting (`몇 개` / `명` / `건`, and a number followed by `개`, `명`, `번`, `건` or `회`, then `이상`, `이하`, `초과` or `미만`: `3개 이상`, `1,000건 이상`, `1.5회 이상`; not `3 이상`) and catch-all labels, when the whole label is one (`기타`, `기타 문의`, `해당 없음`, `그 외`, `모름`, `알 수 없음`; not `전기 기타` or `기타 수리`). The set is small on purpose, kept to constructions that read one way: short-form `안` / `못`, the existential `없다`, `아니면` ("or" as often as a negative condition), `몇 번` (a count or a seat number), `합계` and a bare `없음` label are not read. Text (or a choice label) longer than 4,000 characters gets no Korean check. A kept pattern can still have another reading, which the patterns cannot tell apart: `몇 개` as "a few", `3개 이상 여부` or `3건 초과 청구` naming something rather than comparing, a bare `기타` label meaning a guitar, `이미지 못해도` ("at least an image"); the findings are warnings to read, not verdicts. A Korean match is tried only when the rule found nothing in English, so a question without Hangul gets the findings it got before. The rules' evidence was measured on English questions: a Korean finding says the construction is there, not that it costs a model as much, so validate on labeled data in the question's language (`JL060`). The Korean patterns match the text in composed form (NFC), while `JL060` counts the letters as written. Since JL010-JL012 are warnings, an unsuppressed one on a Korean question now fails `s1 lint check --strict`.

**Core engine** (`import s1ops` / `import s1`):

1. **Lint & Probe Runner** — rules `JL000`–`JL060`, budget-guarded probe runner, Noul/Choice twin and inverse coherence.
2. **Calibration & Noise Floor** — log loss, Brier, ECE (equal-width and equal-mass), Monte Carlo noise floor, tie-mass detector.
3. **Improvement Compiler** — fit/apply (temperature, Platt, isotonic), error-budget threshold and escalation band tuner, $/1k cost simulator.
4. **Slice & Blind Label Audit** — answerability (Wilson CI), Benjamini-Hochberg FDR error slice miner, blind review sheet with control lift.
5. **Shadow & Judge Audit** — Noul `|Δp|` and Choice TVD, exact McNemar-Holm test, rubric quadratic-weighted κ and bias.
6. **Drift Monitor & Runtime Gate** — PSI and Jensen-Shannon drift, silent `model_served` guard, sub-millisecond `DecisionGate`.

**Outputs**: compiled `fits.json` and `policy.json`, a blind review sheet, `safe-v1` Langfuse runs and scores (queue items from the SDK), Phoenix / OpenInference `GUARDRAIL` / `EVALUATOR` / `RERANKER` spans (noul / choice / score), and a local web workbench on `127.0.0.1:8765`. The state store is read by two commands only: `s1 labelaudit sheet` writes the state text of every item under review (the top-ranked flags plus random controls) into the review sheet, which is meant for a human reviewer (`s1 web --sheet` shows it in the browser, to this computer only), and `s1 probe` sends each state to the selected backend (a live API for `--backend systemone` or `openai`). s1ops never writes that state text into records, ledgers, probe output or exports; `s1 apply`, which copies its input rows, leaves a top-level `state` out.
