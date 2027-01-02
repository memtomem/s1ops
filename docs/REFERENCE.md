# CLI and evaluation reference

[Documentation](README.md) / [Repository](../README.md)

## CLI Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Usage error, missing or malformed input, no matching groups, `lint check --strict` findings, policy fingerprint mismatch, ledger error, `s1 demo` target not new or empty |
| `2` | In-sample refusal: `s1 apply`, or `s1 drift` or `s1 export` with `--fit`, on an item the fit used (override with `--allow-in-sample`), or `--training-manifest` on an item the checkpoint trained on, or `s1 trainset record` on a data item its manifest does not list, or `s1 policy tune --certify --use-calib` on a record marked `in_fit_sample`, or `s1 policy check` on a record whose item its policy was tuned on or its policy's fit was fitted on, or `s1 policy sample` on a record whose item its policy's fit was fitted on (no override), or `s1 combine fit --training-manifest` on a labeled item a model trained on, or `s1 combine apply` on an item the merge was learned on (no override) |
| `3` | `model_served` mismatch against the fit or policy (`s1 apply` without `--pass-through-unfitted`, `s1 gate`), or a record by a model that is not one `s1 combine apply` merges |
| `4` | `s1 drift --fail-on-critical` found a `CRITICAL` question |
| `5` | `s1 policy check --require-budget`: a policy checked does not have `meets_budget: true` |

`s1 promote` exits with the code of the step that refused (`2` for a trained item or for calibrating on the evaluation fold, `3` for a `model_served` mismatch), and names the step. Errors print a single `s1: <message>` line on stderr; non-printable characters in it (a newline or an escape sequence inside an id or a path) are written escaped, as `\n` or `\x1b`, while printable text, non-ASCII included, is kept.

When an input that another command produces is missing, the message names that command (for example `run \`s1 fit\` first`). Set `S1_DEBUG=1` to re-raise errors raised by the library, with their traceback; checks the CLI makes itself (a missing input file, an empty grades file) still print one line.

A missing input path is an error everywhere, including `s1 ledger status`, except `s1 lint check`, which reports an unreadable questions file as a `JL000` finding in its normal (`--format json`) report.

## Safety and statistical guardrails

### Zero-State Privacy (`safe-v1`)

Record files, the ledgers `s1 probe` writes, probe outputs, and Langfuse/Phoenix exports never store raw item `state` text (in the SDK, `build_langfuse_events` takes `annotation_candidates` holding only a `labelaudit` flag's fields, `dataset`, `item_id`, `question_id`, `label`, `predicted`, `score` and `score_rule`, each a scalar, and refuses any other key, `state` included, with a `ValueError` that names the key, never a value).

A record's `state_sha256`, which both exporters copy out, is refused when it is read unless it is absent, `null`, or the 64 lowercase hex characters of a SHA-256 digest, so a records file cannot carry text to an export under that name; the error says the value's type and length and does not show it.

`s1 apply` copies its input rows, so it leaves a top-level `state` out of every row it writes (`state_sha256` and the other fields are kept) and adds `"state_dropped": N` to its JSON summary when any input record had one.

`Ledger.reserve` / `settle` refuse a `state` metadata key (`ValueError`, before anything is written), and `s1 ledger recover` refuses a journal whose entries carry one rather than copy it into a new file; a journal written that way by s1ops 0.2.0 or earlier still opens.

### One Routing Rule

`DecisionGate`, `s1 drift`'s escalation rate, and the `policy_action` of both exporters apply a policy through the same rule. Every one of them routes the distribution the policy was tuned on: the calibrated one exactly when the policy was compiled with `--use-calib` (`calibrated: true`), whatever a record carries.

The reports take it from the record's `calib`, so a calibrated policy needs `s1 apply` output, or `--fit` on `s1 drift` and `s1 export`, and refuses a record without `calib`; `s1 drift` applies to each record only the policy of its own `(question_id, model_served, primitive)` group, so records from another model (the demo canary's `jev-1.14.0-rc1` third) are left out of the escalation rate, which is `null` when no record has a policy.

The distributions `s1 drift` compares (PSI, JS divergence, quantiles, entropy) are a separate choice: raw on both sides, or calibrated on both with `--calibrated`, which refuses an answered record without `calib` rather than compare it raw, and records of one `(question_id, model_served, primitive)` group calibrated through different fits (`calib.fit_sha256`), since a refit would show as drift; the report says which in `distribution`. s1ops 0.1.0 and earlier compared each record's `calib` when present and its raw probabilities otherwise, and their drift reports have no `distribution`.

A Noul `error_budget` policy accepts when `max(p, 1 - p)` reaches the threshold (else escalates); a band accepts at or above `band_hi`, blocks below `band_lo`, and escalates between. `s1 policy tune --max-false-pass RATE` writes a Noul band with `band_lo == band_hi`, which never escalates: its cutoff is the smallest observed probability (or `1.0`) at which the share of the group's label-false items that reach it, computed as a floating-point rate, is at most `RATE` (with `--use-cp-upper`, its Clopper-Pearson upper bound), and `metrics_on_split` records the counts it was chosen on (every other policy records what it does on the split: `coverage`, `accepted`, `errors`, `accepted_error`); it replaces the F1 band, so `--max-escalation` is refused with it, and choice and score groups keep the error budget.

A choice or score policy selects the top answer when its probability reaches the threshold, and escalates on a tie at the top or when no threshold met the error budget (`threshold: null`); since a tie escalates at any threshold, `s1 policy tune`, `s1 policy curve` and the web simulator leave it out of every accepted error and count it only among the items (coverage, delegation).

Retuning choice or score data that has such ties can therefore change the threshold, and with it `policy_sha256`, from what s1ops 0.8.0 and earlier wrote; a policy already compiled routes as before; a policy tuned with `--use-calib` must be gated with its `fits.json`.

Without `--use-cp-upper` or `--certify`, the error budget and the false-pass cap are compared with the rate itself, as a floating-point number: `errors / accepted`, the `error_rate` that `s1 policy curve` reports for the same items, and `false_pass / n_false`, the cap policy's `metrics_on_split.false_pass_rate`; so 29 errors of 100 meets a budget of 0.29; s1ops 0.14.0 and earlier compared the count with a rounded product and refused it.

With `--use-cp-upper`, the bound is checked at each candidate threshold on its own, which does not bound the threshold chosen. [`--certify`](#certify-a-threshold-before-automating) counts the tries on the same records, and [`s1 policy check`](#held-out-policy-check-s1-policy-check) bounds the policy written on records it has not seen.

Retuning a group whose rate sits on such a floating-point boundary can give another threshold or cutoff, in either direction, and with it another `policy_sha256`; a policy already compiled routes as before. Exports of policy-routed records carry `routing_rule` (`s1.routing_rule` on Phoenix spans, `metadata.routing_rule` on Langfuse observations), currently `"3"`; exports from s1ops 0.1.0 and earlier have none, and their `policy_action` and `predicted` may differ for the same policy.

Choice and score probabilities are renormalized with an exactly rounded sum, so retune choice or score policies compiled by 0.1.0 or earlier on Python 3.11 (run `s1 apply` first for `--use-calib` ones).

### Certify a Threshold Before Automating

`s1 policy tune` measures a threshold's error on the records it chose the threshold on, so the error on new records is often higher. Take a model that is wrong 10.5 % of the time whatever its confidence, 500 labeled records and a budget of 0.10, where no threshold is good enough. In 400 simulated runs the default wrote a threshold in 357 of them, `--use-cp-upper` in 54 and `--certify 0.95` in 2 ([the simulation](../tests/test_certified_threshold.py)). `--use-cp-upper` bounds the error of one threshold at 95 %, but many are tried.

`--certify LEVEL` (from 0.5 to under 1) counts the tries. The chance that it writes a threshold whose true accepted error is over `--error-budget` is at most `1 - LEVEL`. It tests fixed thresholds, every 0.01 from an even split of the options, rounded down (0.50 for Noul, 0.33 for three options), to 1, and writes the lowest that passes. Each threshold is tested at its own part of the `1 - LEVEL`, fixed before the records are read: half is split equally, and half goes to 0.99 and down, each step 0.7 times the one above. The tests run from the highest threshold down, and one that passes hands everything it was tested at, its own part and what it was handed, to the next. The budget must be at least 0.000001 and under 1. When none passes, `threshold` is `null` and the policy escalates everything.

`metrics_on_split.certificate` holds the result: `certified`, `confidence_level`, `thresholds_tested` and `min_accepted`, the fewest accepted answers, all of them right, that could certify any threshold (46 for a Noul question at a budget of 0.10 and `LEVEL` 0.95). Real models make mistakes, so plan for more: the closer a model's error is to the budget, the more labeled records it takes, and a few hundred are often not enough.

Since 0.26.0, when nothing is certified, `certificate.nearest` is the threshold estimated to take the fewest records to certify, with its `accepted` and `errors` here and `records_needed`: about how many answered, labeled records to plan for. It aims at a 4 in 5 chance of certifying that threshold, for a sample that accepts the same share of records and a true error of `(errors + 1) / (accepted + 2)`, by a normal approximation that is poor at budgets near 0 or 1. It is a plan and proves nothing, and from a small sample it can be several times too low or too high. `nearest` is `null` when no threshold has that error under the budget, or each is estimated to need over a million accepted answers: the model may need to improve, or the budget to be higher. When the plan takes over 10,000 accepted answers, `nearest` also has a `note` saying that this is too many labels to be practical. If few answers were accepted here, the estimate is rough, and a larger new sample may show that far fewer are enough. If many were, raise the budget or improve the model. The 10,000 is a judgment, not a statistic.

`--certify-method count` (since 0.28.0) counts the tries in another way and makes the same promise. It starts at the highest threshold that accepts at least `min_accepted` records, here 1.5 times the fewest right answers that pass (44 for a budget of 0.10 and `LEVEL` 0.95, 89 for 0.05), spends the whole `1 - LEVEL` on each test, and stops at the first threshold that fails. [The proof](CERTIFY_COUNT.md) holds for any relation between confidence and error. On 43 record files the rule was not developed on, with the same questions and items, it accepted 9.4 % of the answers against 6.8 % for the default, `shares`, and on 8 yes/no files 77.8 % against 74.0 % ([the benchmark](../bench/RESULTS.md#counting-from-the-first-threshold-with-enough-answers)). It gains most with few records. On the ten files it was developed on, it also gained more when every confidence was scaled down so that none came near 1: from 11.7 % to 22.1 %, against 17.3 % to 21.7 % as recorded. It lost by more than 0.05 points in 6 of the 408 settings, by at most 4.7: one failure ends it where `shares` goes on, and it tests nothing that accepts fewer records than its start. It also comes closer to the promised limit, so records that are not independent may take it over sooner. Choose the method before you see a result: running both and keeping the better threshold is one more try.

A certificate made this way has `"method": "count"`, and its `thresholds_tested` is how many were tested on these records. A certificate without `method` is from `shares`. When nothing is certified, `nearest` is chosen among the threshold that failed and those above it, or among all of them when none accepted enough records to be tested. It plans for that threshold alone, so another one failing first can still end the run, and it can be `null` although a lower threshold looks good.

s1ops 0.25.0 split the `1 - LEVEL` equally, so the same records can give another threshold now. On 70 labeled record files, with budgets of 0.05 and 0.10 and 100 to 1,600 records, the share of answers accepted rose from 12.5 % to 14.8 % with raw probabilities (a mean in which each of four datasets counts the same), most for a 77-label question and hardly at all for yes/no questions. It can fall for a model whose confidence is never high: from 12.5 % to 11.9 % when the same confidences were scaled down so that none came near 1. The split was settled on these files.

Each time you tune again is another try with its own chance of being wrong, on new records as well as on these with more added. So, when `nearest` is not `null` and has no `note`, label one new sample of `records_needed` records, rather than add records until a threshold passes.

The guarantee assumes:

- **Representative records.** They are independent, correctly labeled, and drawn from the traffic the policy will route. `s1 drift` watches for the traffic changing.
- **Records from separate sources.** Records that share a query, document, customer or conversation tend to be wrong together, so they are worth fewer than their number. In 400 simulated runs of 50 queries with 20 records each, where no threshold was good enough, `--certify 0.95` wrote one in 65, against 4 for independent records ([the simulation](../tests/test_certified_threshold.py)). s1ops cannot see which records belong together. Draw records at random from so many sources that few share one. Keeping one record per source does it too, if the sources send about the same amount of traffic.
- **One tuning run.** Trying several budgets, levels, methods or versions of s1ops on the same records and keeping the best is a choice it cannot count.
- **The policy as written.** A threshold edited by hand is not certified, though the `certificate` stays in the file until you tune again.
- **One policy at a time.** With several groups in a file, each has its own chance of being wrong.
- **A calibration that has not seen the records.** With `--use-calib`, a record marked `in_fit_sample` is refused (exit 2), and so are records whose `calib` names no fit (exit 1).

A Noul group needs `--noul-routing threshold`, because the F1 band is not covered. `--use-cp-upper`, `--max-false-pass` and `--band` are refused with it. `s1 promote` takes `--certify` and `--certify-method` too. The Python function is [`certify_threshold`](PYTHON.md#certify-a-threshold).

### A Noul Band Is Not Bound by the Budget

Every policy records in `metrics_on_split` what it does on the split it was tuned on, by the routing rule itself. For a Noul group `s1 policy tune` picks an escalation band that maximizes F1 under `--max-escalation`, and the band then routes; `--error-budget` and `--use-cp-upper` govern the separate `threshold`, not the band.

So `accepted_error` can exceed the budget: on the demo records, raw, 0.238 at a budget of 0.10. `--max-escalation` does not help: at 0 the band is empty, one cutoff that sends nothing to System 2 and accepts every item (0.275 there), not the threshold.

`--noul-routing threshold` routes a Noul group by the threshold instead (`mode: error_budget`), so the budget bounds `accepted_error` on the split: 74 accepted, 7 wrong (0.095) there, with the other 86 escalated; it counts an item at `p == 0.5` as the rule answers it, true, and refuses `--max-escalation` and `--max-false-pass`.

`--max-false-pass` replaces the band with a cutoff that bounds the label-false items that pass. `--band LO HI` writes the band you give (escalate when `LO <= p < HI`) for the one Noul group `--question` and `--model` name (since 0.26.0, add `--primitive noul` where a choice or score group has the same question id and model), so a band the web simulator shows, which the 0.10 sweep may not hold, can be compiled; it refuses another primitive, a bound outside `0 <= LO <= HI <= 1`, and `--max-escalation`, `--max-false-pass` and `--noul-routing threshold` (exit `1`), and `s1 promote` does not take it, since it tunes every group. The error budget does not bound a band given by hand, so the policy records one only when you pass `--error-budget` (since 0.26.0): without it `error_budget` and `threshold` are `null`, and `s1 policy check` gives the band's counts and bound with `meets_budget: null`. Up to 0.25.0, `--band` without `--error-budget` recorded the default 0.10, and such a policy is still judged against it; tune it again to drop it.

### Ties in a Score Comparison (`s1 compare`)

When the two highest score levels tie, `s1 compare` and `compare_records` take the lowest level, as the record reader and the gate do. Up to 0.25.0 they took the first key in text order, so `"10"` came before `"2"`: flips, accuracies and `replaceable` can change for score questions with ten or more levels whose answers tie. Levels written with leading zeros (`"01"`) are compared as the levels they name.

### No Cross-Group Pooling

Metrics, fits, thresholds, and slice reports are keyed strictly to `(question_id, model_served, primitive)`; `s1 slice answerable` / `mine` and the workbench's Slices tab report each group separately. Two commands are exceptions.

Drift reports per `question_id` and pools its models, so a changed `model_served` shows (CRITICAL); its policy lookup and calibrated fit check stay per group, and it refuses a question whose records name more than one primitive (a `question_id` names one wire question).

`s1 compare` refuses a question whose paired records on one side come from more than one model or primitive; split such a file by `model_served`.

### Drift Alerts Need Evidence (`s1 drift`)

PSI of two samples from one distribution grows with smaller samples (about 0.33 at 54 records per side, over the `CRITICAL` threshold of 0.25), so a PSI over a threshold raises the status only when a permutation test puts it outside sampling noise: `CRITICAL` needs PSI >= 0.25 and p < 0.01, `WARN` needs PSI >= 0.10 and p < 0.01.

The p-value (`psi_p_value`) is a Monte Carlo estimate from 1,000 resamples of the answered records' bin counts (seeded per question; the draws can differ under another numpy, which matters only for a p near alpha).

PSI compares ten fixed bins, so it can stay small while the scores move inside or between a few of them, and more records do not change that. A two-sample Kolmogorov-Smirnov test of the same scores therefore warns too: where PSI did not alert, D >= 0.05 with p < 0.05 is `WARN` (`ks_statistic`, `ks_p_value`; it uses no `--bins`). It never makes a question `CRITICAL`, so `--fail-on-critical` does not depend on it.

In 0.26.0 PSI warned at p < 0.05 and the KS test at p < 0.01. The limits since 0.27.0 were chosen in simulations on ten labeled record files, then checked on two other sets of files against criteria written first. **That check failed**: on the second set, 8 files of a yes/no question, a simulated fall in accuracy is found less often than with the limits of 0.26.0 at 100 and 300 records a side. The limits were adopted knowing that. Runs that alerted, mean over files, by records a side:

| 0.26.0 → 0.27.0 | 100 | 300 | 1,000 |
|---|---|---|---|
| 43 files, no shift | 5.2 → 3.0 % | 5.1 → 3.4 % | 0.6 → 3.3 % |
| 43 files, wrong answers drawn twice as often | 10.6 → 10.8 % | 22.2 → 28.5 % | 47.0 → 58.7 % |
| 8 yes/no files, no shift | 4.4 → 3.4 % | 4.7 → 4.4 % | 0.9 → 3.8 % |
| 8 yes/no files, wrong answers drawn twice as often | 10.4 → 7.5 % | 23.3 → 18.3 % | 26.0 → 43.9 % |

At 1,000 records a question that did not change warns more often than before. At 300 most of these falls go unseen, and a fall in accuracy that leaves the scores as they were is invisible to both tests. This is weak evidence: the shifts are simulated and neither set of files was new. [The benchmark's results](../bench/RESULTS.md#drift-limits-chosen-after-0260) hold the criteria, every row and the limits of the check.

Two tests per question mean two chances of a false alarm: their nominal alphas add up to 6 %, 1 for PSI and 5 for KS. SciPy tries an exact KS p for up to 10,000 records a side, which ties can only make too large. Past that, or where the exact calculation fails, it approximates, and the p can be a little too small when one side has very few records.

A PSI over a threshold that is not significant is listed in `notes`, not `alerts`; each question also reports `n_ref_answered` / `n_cur_answered`, the records the test used. `OK` does not establish stability: small samples miss real shifts (in one measurement, 50 of 120 comparisons with a moderate shift at about 54 records per side stayed `OK`).

Both tests treat records as exchangeable, so they do not fit autocorrelated windows, and their nominal alphas are per question and per comparison, not across questions or repeated runs. Model changes, `model_requested` mismatches and failure-rate jumps alert as before.

The latency summary is informational: a statistic is `null` when no record has a numeric `latency_ms`, or when it is not finite (`latency_ms` is not validated, so very large values can overflow it). `audit_drift(..., psi_resamples=0)` restores the threshold-only rule: the KS test is then reported and does not alert (`ks_test.alerts` is `false`). s1ops 0.6.0 and earlier alerted on PSI without its test, 0.7.0 to 0.26.0 warned by PSI at p < 0.05, and 0.25.0 and earlier had no KS test. So a comparison an earlier version called `OK` can be `WARN` now, and one it called `WARN` can be `OK`; what is `CRITICAL` has not changed since 0.7.0.

### Expected Accuracy Without Labels (`s1 drift --calibrated`)

A calibrated comparison also reports `expected_accuracy_ref` and `expected_accuracy_cur`: over a side's answered records, the mean calibrated probability of each record's most probable answer (noul: true at `p >= 0.5`). That is the expected fraction of correct answers if the calibrated probabilities are accurate. No label is read, so the current side needs none. Both are `null` for a raw comparison, the default, which compares the probabilities as the model gave them and applies no calibration; one is `null` for a side without an answered record. They change no status, alert or note.

It is not the accuracy of a policy's decisions, nor of the ones it accepts. No policy is read: a noul record counts `max(p, 1 - p)` even where a band blocks or escalates it, and a tied choice or score top counts the tied value. For a policy's accepted decisions, review a random sample: `s1 policy sample`, the finished sheet, then `s1 policy estimate`.

Two files with the same calibrated probabilities get the same number whatever their accuracies, so a fall in accuracy that leaves the probabilities as they were does not move it.

What was measured, on 2026-12-25: a temperature fit on each file's fit split, then 200 draws of 500 of its scored records per condition. "Low-conf" drew a scored record whose raw top probability was under the median of the scored records three times as often. "Errors" drew a scored record whose raw top answer (the first class of a tie) was not its label twice as often. The estimate is compared with the accuracy counted that same way, and beside it stands one constant used as the estimate, the accuracy of the fit split.

| Files | Mean absolute error of the estimate, points: none / low-conf / errors | Mean absolute error of the fit split's accuracy as the estimate | Mean change, low-conf: accuracy / estimate | Mean change, errors: accuracy / estimate | Errors, per file: the estimate's change |
|---|---|---|---|---|---|
| 10 choice files | 2.4 / 3.0 / 10.2 | 3.3 / 9.6 / 16.5 | -8.04 / -8.81 | -15.02 / -3.28 | -4.44 to -1.50 |
| 43 choice files: other outputs on the same items | 2.8 / 3.3 / 13.3 | 3.8 / 9.1 / 16.0 | -7.54 / -8.04 | -14.46 / -2.82 | -5.35 to 0.00 |
| 8 noul files of another dataset, 300 scored records each | 1.6 / 2.7 / 7.3 | 1.4 / 5.4 / 8.6 | -2.61 / -3.21 | -7.85 / -1.27 | -2.59 to +0.08 |

In the errors draws the estimate was too high by 10.2, 13.3 and 7.3 points on average, and in one noul file the accuracy fell 16.41 points while the estimate rose 0.08. These are resamples of one file, not a change over time, and no score file and no Platt or isotonic fit was measured.

### Accuracy Drop From Reference Labels (`s1 drift`)

*Beta.* A shift in the scores is not a loss: the KS test above also warns when answers got better. When the reference records have labels, each question's `accuracy_drop` says whether **accuracy** seems to have fallen. The current side needs no labels, and one it has is not read. The field is information only: it changes no `status`, alert, note or exit code, and `--fail-on-critical` does not read it.

It is a list with one entry per `model_served` that answered on either side, since what a probability says about being right is learned per model. A model is compared with itself only, so after a rename both names say `not_run`.

| Key | Holds |
| --- | --- |
| `model_served` | the model |
| `verdict` | `drop_suspected`, `no_drop_seen` or `not_run` |
| `reason` | why it did not run, else `null` |
| `estimated_accuracy_ref`, `estimated_accuracy_cur`, `estimated_drop` | the estimates for both sides, and the first minus the second |
| `z` | the estimated drop over its standard error; `null` when all the estimates of both sides are equal (to within 1e-12) |
| `ks_p_value` | the KS p it used: this model's labeled reference answers against its current ones, so it can differ from the question's own `ks_p_value` |
| `n_ref_labeled`, `n_ref_right`, `n_cur` | labeled reference answers, how many are right, and current answers |
| `n_ref_left_out`, `n_cur_left_out` | labeled reference answers, and current ones, that name an option no reference label names; they are not learned from, but count in both estimates |

The estimates, `z` and `ks_p_value` are `null` when it did not run; the counts are given as far as it got. The report's own `accuracy_drop` block holds the limits.

**How it decides.** A small logistic model learns from the labeled reference answers how likely an answer is right, given its probabilities and the option it names. An option answered seldom counts for little. Each reference answer is scored by a model that did not see it (five folds; the mean of the five for one that was not learned from), each current answer by the mean of the five. `z` is the estimated drop over a standard error taken from both sides together. The verdict is `drop_suspected` when the estimated drop is at least 0.015 **and** either `z` is at least 1.96 or `ks_p_value` is at most 0.025. It reads the distribution compared: raw, or calibrated with `--calibrated`. An answer is the largest probability, the first of a tie in the option order of the model's first labeled reference record, and a noul `p` of exactly 0.5 is true, as in `s1 audit` and the gate. The folds follow the order of the reference records, so another order gives slightly different numbers.

**When it runs.** It needs 300 labeled reference answers of the model, the fewest the final test used. On neither side may more than a fifth of the answers name an option that no reference label names: nothing is known of those, so a model that turns to such an option could look as good as before. Among the other reference answers there must be a right and a wrong one. It needs 100 current answers; the final test had at least 300, and a separate check without any change (26 development files, 150 draws each, 300 reference and 100 current records) suspected a drop in 3.3 % of draws, 4.7 % in the worst file. Every labeled reference answer and every current one must have the same options, and there must be at least 3.75 times as many labeled reference answers as options, whichever options they name, so more than 300 from 81 options on: in simulations without any change, 300 answers over 150 options suspected a drop in up to 17 % of draws, and 563 in up to 6 %.

**What it promises, and what it does not.**

- When nothing changed, a false alarm is meant to have a chance of about 5 % at most for each model of each question and each comparison: 2.5 % for each of the two tests. The half that rests on `z` is an approximation, so this is **not a guarantee**: in 40 simulated settings without any change (yes/no, 4, 20 and 77 options, rare kinds of answers, 300 to 5,000 reference and 100 to 1,000 current records, 1,241 draws each) it suspected a drop in 2.0 % of draws on average and 4.0 % in the worst setting; in 8 development files, 200 draws each, in 6 % in the worst file. With 20,000 reference and 100 current records and a rare kind of answer (0.44 %) that alone is wrong, it was 6.5 % of 3,268 draws. It is for records drawn independently, so not for an autocorrelated window or a file that repeats items (1,000 rows a side drawn from 500 items: 18 % of simulated draws), and only if the labeled reference records are like the rest of the reference. If you labeled mostly the sure answers, expect a false alarm: with the sure ones labeled twice as often, every simulated draw had one. If you labeled mostly the unsure ones, such as those a policy escalated, a real fall can stay unseen.
- When scores or the mix of items changed but accuracy did not fall, there is no such limit; the first row below is what was measured.
- **`estimated_drop` is not the size of the fall.** It can be far too small: where wrong answers were drawn twice as often, development runs of the earlier rule had a true drop of 14.7 points and an estimate of 3.4. It can also be too large, when answers of one confidence are right less often than the model's curve has it: in a made-up example, 12 points for a true 3.
- **It is wrong when another model answers under the same name.** It learns what the reference model's probabilities mean, and another model's mean something else. In the final test, a swap that raised accuracy by 10 points was suspected in every draw, and one that cut it by 9 points in at most 1 %; Evidently's test alerted on both in 98 to 100 % of draws. `status` still warns when the scores change: after such a warning, find out whether the model changed before you read this field.
- **Some falls no method can see without current labels.** If what is right changed while the probabilities look the same (a new policy, a label that now means something else, the same confident mistakes on more items), nothing in the records shows it. `no_drop_seen` is not evidence that accuracy held. To know the accuracy, review a random sample.
- Failed calls are not counted; the failure rate has its own alert.

**What was measured.** One final test on 2026-12-31, with the rule, the script and the criteria fixed before its records were read, and all criteria met: about 4,000 English news items answered by four models, 200 draws for each combination of model, question, shift and size (300 to 1,000 reference and current records). `choice` is their category among 16. `yes/no` is **derived** from those answers (the probability of one category as `p`, for politics, crime and sports), so no model was asked a yes/no question. The numbers are the share of comparisons with an alert, averaged over the combinations, by how far accuracy truly fell. "Mean confidence fell" is a plain one-sided test at 5 % that needs no label; Evidently is 0.7.23 at its default, on the same scores.

| Question | True change in accuracy | Combinations | `accuracy_drop` | Mean confidence fell | Evidently, default |
|---|---|---|---|---|---|
| choice | rose by 1 point or more | 28 | 12.4 % | 13.4 % | 56.0 % |
| choice | within 1 point | 14 | 8.6 % | 11.0 % | 12.2 % |
| choice | fell by 1 to 3 points | 4 | 18.8 % | 10.6 % | 82.9 % |
| choice | fell by 3 to 5 points | 8 | 58.7 % | 21.9 % | 13.8 % |
| choice | fell by 5 points or more | 42 | 82.7 % | 77.8 % | 80.0 % |
| yes/no | rose by 1 point or more | 32 | 0.1 % | 9.1 % | 14.8 % |
| yes/no | within 1 point | 51 | 3.9 % | 11.1 % | 15.2 % |
| yes/no | fell by 1 to 3 points | 56 | 39.6 % | 48.8 % | 56.9 % |
| yes/no | fell by 3 to 5 points | 28 | 57.4 % | 54.4 % | 33.7 % |
| yes/no | fell by 5 points or more | 49 | 79.2 % | 74.2 % | 55.0 % |

With nothing changed it suspected a drop in 4.1 % (`choice`) and 1.4 % (`yes/no`) of draws on average, and 6.0 % in the worst combination. So it is quieter than Evidently where nothing was lost, and finds large falls about as often or more often; it still **misses many small ones**, and the plain test is not far behind on large ones. Read the numbers with care. Evidently's test asks whether the scores changed, which in most combinations they did. All shifts were made, by drawing some items more often or by swapping the model under one name; those by right and wrong answers use labels a monitor would not have. The combinations share items, so they are not independent. No score question, no calibrated comparison, no other language or field and no real change over time was in the test.

An earlier rule had its own final test on 2026-12-30 and was replaced after faults were found in it. The limits on record counts above, and the figures for repeated items and for labels not drawn at random, come from tests of that rule.

### Out-of-Sample & Model-Mismatch Enforcement (`s1 apply` & `DecisionGate`)

- Attempting to apply a calibration fit to any `(dataset, item_id)` used during `s1 fit` exits with **code `2`**.
- With `--training-manifest`, fitting or evaluating a checkpoint on an item it trained on also exits with **code `2`** ([Fine-Tuning](TRAINING.md)).
- Attempting to apply a calibration fit or runtime `DecisionGate` to a record whose `model_served` differs from the fitted/compiled model exits with **code `3`** (`ModelServedMismatchError`). For a production file that mixes models, `s1 apply --pass-through-unfitted` calibrates the records it has a fit for, writes the others unchanged (except a top-level `state`, as above), and prints how many of each (with the reason per group); class mismatches and in-sample items are still refused.
- `s1 drift --fit` and `s1 export langfuse|phoenix --fit` do the same in memory, so no intermediate file is needed: reports and export files equal the ones made through `s1 apply --pass-through-unfitted`, a stored `calib` is replaced on a record the fit file has a fit for and kept on any other, in-sample items exit `2` (`--allow-in-sample`), and class mismatches exit `1`. A refusal to apply the fit, and an input line the record reader refuses, name the input file and its own line. `s1 drift`'s report and the printed export summaries gain a `fit` block with what was calibrated and what was passed through, per file; an export file is unchanged. `s1 drift --fit` needs `--policy` or `--calibrated`, since a raw comparison without a policy compares and routes no calibrated probabilities. The web workbench writes no calibrated records: `s1 web --fit` names the fits file its Calibration view and its label ranking apply in memory. Drift compares raw probabilities and routes the answered records a policy covers on the distribution that policy was tuned on, taking a record's stored `calib` only for a calibrated policy. In the SDK: `apply_fits(read_records(path), fits, pass_through_unfitted=True).records`.

### Held-Out Policy Check (`s1 policy check`)

A policy's `metrics_on_split` is counted on the records its threshold or band was chosen on, which flatters it. `s1 policy check RECORDS --policy POLICY --tuned-on TUNED [--fit FITS]` counts the same things on labeled records the policy has not seen, by the one routing rule, and prints an `s1-policy-check/1` report with one row per policy: `n`, `accepted`, `errors`, `coverage`, `accepted_error`, its one-sided Clopper-Pearson upper bound `accepted_error_upper` at confidence `1 - alpha` (`--alpha`, default 0.05), and `meets_budget`, true when that bound is at or under the policy's `error_budget`.

A noul row also has `false_pass`: of the label-false records, how many are not blocked, their rate and its upper bound. `--max-false-pass` caps that rate on the tuning records only, so this is the held-out evidence about it; it carries no verdict. A count over an empty denominator is 0, and its rate, bound and verdict are `null`; `meets_budget` is also `null` for a policy without an `error_budget`.

The command exits `0` whatever the verdict is. With `--require-budget` (since 0.29.0) it prints the same report and then exits `5` unless `meets_budget` is `true` in every row, with one line on stderr that names each other policy and why. A `null` fails too, so a run that checked nothing does not pass. [Run the checks in CI](CI.md) shows it in a workflow.

The report's keys:

| Key | Holds |
| --- | --- |
| `schema`, `alpha`, `routing_rule` | `"s1-policy-check/1"`, the `alpha` used, and the routing rule's version, as exports carry it |
| `records_sha256`, `tuned_on_sha256` | the SHA-256 of the held-out file and of the `--tuned-on` file, as read (the CLI adds these two; `check_policies` returns the rest) |
| `policies` | one row per selected policy, in the policy file's order |
| a row's `question_id`, `model_served`, `primitive`, `policy_sha256`, `mode`, `calibrated`, `fit_sha256`, `error_budget` | the policy's own values |
| a row's `fit_applied` | the `fit_sha256` of the fit its records are calibrated with, also when it has no record here; `null` for a policy that is not calibrated |
| a row's `n`, `accepted`, `errors` | integers: the answered, labeled records of its group, those not escalated, and the accepted ones whose answer differs from the label |
| a row's `coverage`, `accepted_error`, `accepted_error_upper` | numbers or `null`: `accepted / n`, `errors / accepted`, and the bound |
| a row's `meets_budget` | `true`, `false` or `null` |
| a noul row's `false_pass` | an object: `n_false` and `false_pass` (integers), `false_pass_rate` and `false_pass_upper` (numbers or `null`) |
| `no_policy` | one `{question_id, model_served, primitive, n}` per group of the records that no selected policy covers, ordered by that key |

Two overlaps are refused with exit `2`, and neither has an override.

- **The tuning sample.** `--tuned-on` is the records file `s1 policy tune` was given. Its SHA-256 must be the `source_sha256` of every checked policy (exit `1` otherwise, and for a policy that names no file, such as the demo's own `policy.json`), and a held-out record of a policy's group whose `(dataset, item_id)` is among that group's answered, labeled records there is refused. One file given as both is refused before either is read.
- **The fit's sample.** A policy tuned with `--use-calib` needs `--fit`: the records it scores are calibrated in memory from their raw probabilities, as `s1 apply` would, and an item the fit was fitted on is refused (in the SDK, `apply_fits`' own `FitApplyError`). A fit other than the one the policy records (`fit_sha256`) is exit `1`, whether or not the policy has a record in the file. A `calib` the records already carry is never read, for any policy.

`--question` and `--model` select policies and records alike. A group of the records that no selected policy covers is listed under `no_policy` and counted nowhere, and `--training-manifest` refuses a trained item only in a group that is scored.

What the bound says, and when:

- It holds when the labeled records are a representative sample of the traffic the policy will route: independent draws, picked for labeling by a rule that has nothing to do with whether System 1 was right on them. Records labeled because a reviewer doubted them, or taken from the customers who complained, do not qualify.
- It holds for one policy, with its fit, and one evaluation, all settled before looking. Choosing among policies by their results on one held-out file makes that file a tuning set, and adding records until the bound passes is another procedure than this one. `alpha` is per policy, not across the policies of a file, and a noul row's two bounds are each at `1 - alpha`, not jointly.
- `meets_budget: false` means the records do not show that the budget is met, not that it is exceeded: with no error at all, a budget of 0.10 needs 29 accepted records at alpha 0.05.
- The overlap checks take two values as written: a policy's `source_sha256`, which `policy_sha256` does not cover, and a fit's `items`, which `fit_sha256` does not cover. An edited one is not detected, and an item under another id is another item. A policy with `fit_sha256: null` is checked with the fits file given; a row's `fit_applied` is the `fit_sha256` of the fit its records are calibrated with, `null` for a raw policy.

In 0.28.0 and earlier, without `--require-budget`: `jq -e 'all(.policies[]; .meets_budget == true)' report.json` exits non-zero unless every checked policy is shown to meet its budget.

In the SDK: `check_policies(read_records(path), policies, read_tuned_on(tuned_path, policies)[0], fits=load_fits(fits_path))`. A policy's group given an empty collection of tuned items is the caller's word that nothing overlaps, and nothing is compared then.

**`--use-cp-upper` bounds each threshold, not the one chosen.** ([Certify a Threshold](#certify-a-threshold-before-automating) reports another simulation, of another model and record count, so its rates differ.) `s1 policy tune --use-cp-upper` checks the bound at every candidate threshold and takes the lowest that passes, so a threshold over the budget gets several chances. In one simulation (`scripts/measure_cp_selection.py`: 2,000 runs per setting, budget 0.10, alpha 0.05; the draws can differ under another numpy) the chosen threshold's true accepted error was over the budget in 1.2% to 2.6% of runs where confidence tracked accuracy, and in 9.3%, 8.8% and 5.2% of runs (300, 1,000 and 3,000 records) where confidence carried no information and every threshold's error was 0.11. The default, which compares the rate itself, chose a threshold over the budget in 40% to 56% and in 71% to 89% of the same runs. A fixed policy whose true accepted error is 0.11, 0.12 or 0.15 is reported as meeting a budget of 0.10, on 100, 300 or 1,000 accepted held-out records, with probability 0.0131 at most (exact, nothing simulated).


### Live Decision Sample (`s1 policy sample`)

`s1 policy sample RECORDS --policy POLICY --states STATES -o SHEET -k KEY` routes live records by the gate's rule and draws `--size` (default 100, at most 10,000) of the accepted ones uniformly at random, without replacement. The records need no labels; ones they carry must be valid, as in any records file, and are not used. `s1 policy estimate SHEET --key KEY` prints an `s1-policy-sample/1` report from the finished sheet. The sheet must be the one written with the key: its `Review ID:` block is checked against the key's items, and a sheet without one (from s1ops 0.30.0 or earlier) needs `--allow-unverified-sheet`, or `allow_unverified=True` in `estimate_accepted`.

| Key | Holds |
| --- | --- |
| `question_id`, `model_served`, `primitive`, `policy_sha256`, `fit_sha256`, `routing_rule`, `error_budget`, `alpha` | what the sample was drawn under, from the key |
| `records_sha256` | the SHA-256 of the records file; `null` for a key made in the SDK, which reads no file |
| `answered`, `accepted`, `coverage` | the answered records of the policy's group, those not escalated, and their share |
| `reviewed`, `errors`, `accepted_error` | the reviewed decisions, those the reviewer answered otherwise than System 1, and their share |
| `accepted_errors_upper`, `accepted_error_upper` | at confidence `1 - alpha`, the most of the `accepted` decisions that are wrong, as a count and as a share |
| `meets_budget` | `accepted_error_upper <= error_budget`; `null` for a policy without a budget |
| `wrong` | the reviewed decisions counted in `errors`, by id, with both answers |

What the bound says, and when:

- It is about the accepted decisions in the records file, not about later ones. It is the hypergeometric bound for a finite population, taken so that rounding can only raise it (a count is ruled out when its tail probability is at most `alpha` × (1 − 10⁻⁶)), so it assumes nothing about how the decisions arose, and reviewing all of them gives the count itself.
- It takes the reviewer's answer as the truth. A reviewer who is wrong moves the count either way.
- It holds for one sample whose size was settled first, drawn with the fresh seed each run takes. `--seed` repeats an earlier draw (the seed is in the key and the summary). `alpha` and the budget are written into the key when the sample is drawn. Drawing again until the budget is met is not covered, and reports for several weeks are each at `1 - alpha`, not jointly.
- Every item must be answered. Leaving out the ones that are hard to judge would leave a sample that is no longer random, so an unanswered item is refused (exit `1`).
- `meets_budget: false` means the review does not show that the budget is met, not that it is exceeded.

A policy tuned with `--use-calib` needs `--fit`, as `s1 policy check` does: another fit than the one the policy records is exit `1`, and an item the fit was fitted on is exit `2`. A sample is of one policy, so a file with several needs `--question` and `--model`. The summary's `not_covered` counts the decisions of the same question that the policy does not decide: failed calls, and answers of another `model_served`, which the gate refuses. An item answered twice in the group is refused, as elsewhere.

The key and the report hold ids and answers, never `state`; the sheet holds the state text of the sampled items. The states file must hold every accepted decision, not only the drawn ones: otherwise drawing again until all have a state would sample only those that do. A state that does not match its record's `state_sha256` is refused, so the reviewer judges what System 1 saw; a record without the hash is not checked. A score sheet made with `--questions` offers every level of the question, also one no record holds. The sheet and the key are written as new files that only you can read; a path that exists is refused (exit `1`), so an earlier key is never replaced. A reviewed sample is of accepted decisions only, so do not fit or tune on it as if it were all traffic.

In the SDK: `sample_accepted(records, policy, text_of, size, fit=...)` returns an `AcceptedSample` (`form`, `key`), and `estimate_accepted(form, key)` the report.

### Label Ranking (`s1 labelaudit`)

`rank`, `sheet` and the workbench score each answered, labeled record: 0 when the model's answer is the label, else `1 - p(label)`, from calibrated probabilities with `--fit` and raw ones without. The workbench also calibrates with the `fits.json` it finds in the workspace, and uses raw probabilities when there is none or it cannot be read.

- **Order.** A question with three or more options is ordered by score; equal scores by the label's probability, lowest first, then by `item_id`. So every score above 0 comes before the records the model agrees with, and those follow with the least believed label first. On a question with two options the given labels take turns, in string order, each giving its highest-scored record left (equal scores by `item_id`); a label whose disagreements have run out still takes its turn, with a record scored 0. `--balance` asks for turns and `--no-balance` for none, whatever the question. Without either, records of several questions ranked together take turns only when none of them has more than two options. `balance` in `rank`'s output, in `/api/labelaudit` and in a sheet's key says which order was used. Up to 0.26.0 the labels took turns on every question, and equal scores went by `item_id` without turns too.
- **Why the default differs.** People's label errors gather in a few labels, and turns look equally often under each. On 1,946 English news texts labeled by a majority of three people (four labels, 383 of them wrong), read once after the rule was fixed, 66 of the first 100 candidates were errors with turns and 92.5 without, as means over four models. On the 2,009 texts it was chosen on, 205 of the 368 errors were under one label. With simulated errors at 5 %, precision among as many candidates as errors was 45 % with turns and 77 % without on a 77-label question, but 57 % and 48 % on a 7-label one, where turns were better that deep in the list and worse in the first 20. On 18 yes/no files going without turns changed the average precision by between +8 and -19 points, so there turns stay.
- **What it was measured on.** Two Korean text classification sets and two address-matching sets, with simulated label errors, and one English news set with real ones (NoisyAG-News; its annotators were students, and three of the four models had trained on about 1,000 of AG News' 120,000 training texts). A sheet's control arm shows how much more often the reviewer disagrees with the flagged labels than with a random sample of the other items, which is not a count of label errors.
- **`score_rule`.** Every flag s1ops makes (`rank` rows, the web's, a sheet's key items) names the rule, `self-confidence/1`; a sheet's key also records `balance`. A score without one is from 0.25.0 or earlier: `p(answer) - p(label)`, never below 0. Do not compare scores of two rules. `build_langfuse_events` takes candidates with or without it: pass flags saved by an earlier version as the mappings they are, since `Flag(...)` would mark them with today's rule. s1ops 0.25.0 and earlier refuse a candidate that has it.

### Policy Fingerprint (`policy_sha256`)

Every `PolicyEntry` carries a canonical SHA-256 fingerprint of its routing fields. Verification is opt-in: pass the expected fingerprint to `DecisionGate.evaluate_noul(expected_policy_sha256=...)` or `s1 gate --expected-sha256`, and a mismatch raises `PolicyIntegrityError`.

Loading `policy.json` also compares each row's stored fingerprint with one recomputed from its fields and refuses a mismatch (`PolicyFingerprintError`, CLI exit 1; in the Workbench a 400 from `/api/drift`, while the views open without the policy and [name the file](WORKBENCH.md#threshold--escalation-simulator)), so a threshold or band edited after `s1 policy tune` wrote the file is caught at load.

To accept a deliberate hand edit, remove that row's `policy_sha256`; a row without one is only recomputed.

### Fit Provenance (`fit_sha256`)

`s1 apply` writes the fit's `fit_sha256` into each record's `calib`. `s1 policy tune --use-calib` refuses a selected record without calibrated probabilities, a non-null `calib.fit_sha256` that is not a string, and a group whose records were calibrated through different fits (exit `1`, naming the records file), and records the group's hash in the policy (`null` when every record's hash is missing or `null`).

`s1 policy curve --use-calib` refuses the same records in the groups it selects, and `s1 slice answerable` / `mine --use-calib` and `/api/slices?use_calib=true` in the groups they report (exit `1` / HTTP 400, naming the records file), and so does the web workbench's policy simulator (`/api/simulate-policy`) for the group it simulates on calibrated probabilities (HTTP 400 naming the records file).

Without `use_calib` the simulator picks: calibrated when any labeled, answered record of the group has `calib.p` (noul) or `calib.probabilities` (choice, score) (so a group mixing calibrated and raw records is still refused), raw when none does; `use_calib=false` or `true` chooses, and the response's `distribution` says which was used. A workspace without a labeled group answers `{"group": null}` (HTTP 200) when the request names no group; a request that names one it cannot find is HTTP 404. s1ops 0.9.0 and 0.10.0 defaulted to calibrated and refused a group without `calib` unless `use_calib=false` was sent; earlier versions simulated a record without `calib` on its raw probabilities as if they were calibrated.

A calibrated policy that records a hash accepts only that fit, always, independent of the opt-in fingerprint check: `DecisionGate` raises `PolicyIntegrityError` for another `fits.json`, and `s1 drift` and both exporters refuse a record whose `calib.fit_sha256` differs, is `null`, or is missing (run `s1 apply` again with the policy's `fits.json`).

A policy with `fit_sha256: null` takes any fit.

### Strict Inputs

Records with NaN or infinite values (in a records file, `NaN`, `Infinity` or a literal that overflows to infinity, such as `1e400`, anywhere in a row, whether anything reads that field or not; a row already decoded and passed to `parse_record` has only the fields it reads checked), a lone surrogate (half of a UTF-16 pair, which JSON can escape on its own and no UTF-8 file can hold; refused under the same two conditions, so no command writes part of a `fits.json` or `policy.json` and stops at one), JSON booleans as numbers, or probabilities that do not sum to `1 ± 0.02` are refused with their file and line number; score keys must be 1–20 ASCII digits naming distinct levels up to `2**53` (`"0"` and `"00"` together are refused), and wherever the calibrated distribution is read (`s1 drift`, both exporters, `--use-calib`) a calibrated choice or score distribution must have exactly the raw keys. `s1 probe` and `run_batch` hold a states row's `label` to the record rule of every question the row selects (all questions when `"questions"` is omitted, or only `"questions"` when given) and check `"labels": {"<question name>": <label>}` per question (a row carries `"label"` or `"labels"`, not both, and every `"labels"` key must name a question the row selects), refusing bad rows before anything is sent; a non-finite number, non-string object key, or lone surrogate in a states row's `state` (string or structured), a duplicate object key in a states file (refused without quoting the key name in both `s1 probe` and `s1 labelaudit sheet`), or a lone surrogate in `item_id`, `dataset`, `split`, the model name, or a question's name or wording is refused there too, before anything is reserved. A custom `Backend`'s `answer` contributes only the answer keys (`p`; `choice`, `probabilities`, `confidence`; `score`, `probabilities`, `confidence`), and a response that would not read back as a record is recorded as `invalid_response`, once its cost is settled, so a run leaves only records the reader takes (a `cost_usd` the ledger refuses stops the run, with no record of that call). `s1 gate --p` / `evaluate_noul(p_raw=...)` takes a finite number in `[0, 1]` (not a boolean), and `--probs` / `probs_raw` at least two classes summing to `1 ± 0.02`, renormalized before routing. `policy.json` and `fits.json` hold one entry per group; an `escalation_band` needs `0 <= band_lo <= band_hi <= 1`. Malformed input raises `ValueError` in the SDK and exits `1` in the CLI.

### Reserve-Then-Settle Budget Ledger (`s1 ledger` & `s1 probe`)

The ledger uses exclusive `flock` on `<journal>.lock`, rejects hard-linked ledgers, and halts immediately if a measured cost exceeds its reservation (`LedgerUnusable`).

## Stability

**Migration for 0.20.0**. The PyPI package is now SDK-only. Both Python namespaces remain
available. Shell scripts calling `s1` or `s1ops` must run in the [Community container](CLI.md)
or use the source checkout's launcher. Mount data explicitly and use container paths.

s1ops is beta (`0.x`). The surfaces in this table change with a note: a change that breaks compatibility, or a file an older reader refuses, is named in the [changelog](../CHANGELOG.md) under the version that makes it. GitHub Releases carry the same notes.

| Surface | What is covered |
| --- | --- |
| File formats | records (`s1-record/1`, `jev-record/1`), `fits.json`, `policy.json`, and the files `s1 export` writes. When the same record would be routed differently, an export's `routing_rule` changes too |
| Python SDK | every name `s1ops` exports, `DecisionGate`, `DecisionStore` and `sync_records` included |
| CLI | the commands, their options and [exit codes](#cli-exit-codes), `s1 store` included |

What is listed as beta below is not covered, whichever row it belongs to. Open the monitor's database (`decisions.sqlite3`) only through `DecisionStore` or `s1 store`: its tables are not a format.

These are **beta**: their commands, output and files can still change without such a note.

- **Project registry**: `s1 project`, its SQLite file, and `s1 web --db`, which serves every registered project from one workbench and adds, renames and removes projects from its list.
- **Compiled models**: [`s1 compile`](COMPILE.md), its options, summary and file (`s1-compiled/1`), `s1 probe --backend compiled` and the `traffic` it prints, and in the SDK `compile_question` with its `helper`, `CompileResult`, `load_compiled`, `CompiledModel`, `CompiledDecision`, `CompiledBackend` and `TrafficMonitor`. An upgrade can ask you to compile again.
- **Combined models**: [`s1 combine`](COMBINE.md) `fit` / `apply`, their options, summaries and file (`s1-combined/1`), and in the SDK `combine_records`, `CombineResult`, `apply_combined`, `CombinedRecords`, `load_combined`, `save_combined`, `CombinedModel` and `CombinedDecision`. An upgrade can ask you to combine again.
- **Accuracy drop**: `accuracy_drop` in the `s1 drift` / `audit_drift` report, on each question and at the top.
- **Fine-tuning helpers**: `s1 trainset export` / `record`, the training manifest and training-run record files, `--training-run`, and the workbench's Checkpoints view. `s1 policy tune --training-run` writes `trainrun_id` into each policy whose model a run record names, and a reader at 0.11.1 or earlier refuses a `policy.json` holding that field. The training functions `s1ops` exports (`build_manifest`, `build_trainrun`, `check_training_overlap` and the rest) are covered by the table above; only the formats of the files they write are beta.
- **Langfuse label pull**: `s1 labelaudit pull`.
- **Held-out policy check**: `s1 policy check`, its `s1-policy-check/1` report, and `check_policies` / `read_tuned_on` in the SDK.
- **Live decision sample**: `s1 policy sample` / `estimate`, the `s1-policy-sample-key/1` key, the `s1-policy-sample/1` report, and `sample_accepted` / `estimate_accepted` in the SDK.
- **Quality report sharing**: `s1 share`, `Sharing` and `Quality` in `s1ops.bridges.sharing`, `--sharing-config`, and what they send to a recipient.
- **The web workbench**: `s1 web`, its views and the live monitor, and the `/api/*` routes they read.

`--training-manifest` and `s1 promote` are not beta, although the manifest file they read is: a manifest may have to be exported again after an upgrade, but what an overlap does (exit `2`) changes only with a note.

### Exceptions

`s1ops` exports every exception below. Those marked * only since 0.26.0: up to 0.25.0, import them from the module given. Most are a `ValueError`, so catching that covers a file, a record or an argument the SDK refuses.

| Exception | Is a | Raised by |
| --- | --- | --- |
| `RecordError`, `RecordBuildError`* (`s1ops.contracts.records`) | `ValueError` | `read_records`, `parse_record`, `select` / `build_record` |
| `FitError`, `FitApplyError` | `ValueError` | `load_fits`, `fit_group` (also when a fit does not converge) / `apply_fits` |
| `PolicyFingerprintError` | `ValueError` | `load_policies` |
| `CompareInputError`* (`s1ops.eval.compare`), `DriftInputError`* (`s1ops.monitor.drift`) | `ValueError` | `compare_records` / `audit_drift` |
| `RoutingInputError`* (`s1ops.runtime.routing`) | `ValueError` | `audit_drift` and both exporters, for a record a policy cannot route |
| `HeldOutItemError`, `SampleKeyError` | `ValueError` | `check_policies` / `estimate_accepted` |
| `NoCutoffError` | `ValueError` | `tune_policy` with `max_false_pass`, when no cutoff keeps the false-pass rate, or with `use_cp_upper` its upper bound, within it. New in 0.26.0, as the function is |
| `CompileError` | `ValueError` | `compile_question`, for a question, rows or options it cannot use. New in 0.28.0, as compiled models are |
| `CompiledModelError`, `UnfamiliarInputError` | `ValueError` | `load_compiled`, for a file that is damaged or no compiled model / `CompiledModel.answer`, for a text unlike the training texts |
| `CombineError` | `ValueError` | `combine_records`, `apply_combined`, for records or options they cannot use. New in 0.28.0, as combined models are |
| `CombinedModelError`, `SourceAnswerError` | `ValueError` | `load_combined`, for a file that was edited or is no combined model / `CombinedModel.answer`, when a source's answer is missing or cannot be read |
| `LogprobsError` | `ValueError` | [`answer_from_logprobs` and `record_from_chat_completion`](PYTHON.md#convert-openai-or-vllm-chat-completion-logprobs), when a completion or `top_logprobs` payload cannot be turned into an answer (carries `error_code`, never server text) |
| `ManifestError`, `TrainRunError` | `ValueError` | the training manifest / run record functions; `ManifestError` also by `check_training_overlap`, where it would check nothing |
| `TrainedItemError` | `ValueError` | `compare_records` and `combine_records` with a manifest, and [`check_training_overlap`](TRAINING.md#from-python), for an item the checkpoint trained on; `apply_combined`, for an item the merge was learned on |
| `TrainingDataError` | `ValueError` | `build_trainrun`, for a data item the manifest does not list |
| `LedgerCorrupt`* (`s1ops.ledger.journal`) | `ValueError` | opening a `Ledger` |
| `ModelServedMismatchError`, `PolicyIntegrityError` | `RuntimeError` | [`DecisionGate`](PYTHON.md#when-the-gate-raises); the first also `apply_combined`, for a model that is no source |
| `BudgetExceeded`*, `LedgerUnusable`* (`s1ops.ledger.journal`) | `RuntimeError` | `Ledger`, `run_batch` |
| `StoreError` | `sqlite3.OperationalError` | [`DecisionStore`](MONITOR.md#feed-the-monitor), its backup and its restore, for a database that is `busy` or `unusable`, or that the other side of a Docker Desktop mount writes (`other_writer`), as its `kind` says. Up to 0.27.0 they raised SQLite's own errors |
| `BackendError` | `RuntimeError` | a `Backend`. `run_batch` records it as a failed call, after the retries you allow (`max_retries`, 0 by default) |
