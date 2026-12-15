# CLI and evaluation reference

[Documentation](README.md) / [Repository](../README.md)

## CLI Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Usage error, missing or malformed input, no matching groups, `lint check --strict` findings, policy fingerprint mismatch, ledger error, `s1 demo` target not new or empty |
| `2` | In-sample refusal: `s1 apply`, or `s1 drift` or `s1 export` with `--fit`, on an item the fit used (override with `--allow-in-sample`), or `--training-manifest` on an item the checkpoint trained on, or `s1 trainset record` on a data item its manifest does not list |
| `3` | `model_served` mismatch against the fit or policy (`s1 apply` without `--pass-through-unfitted`, `s1 gate`) |
| `4` | `s1 drift --fail-on-critical` found a `CRITICAL` question |

`s1 promote` exits with the code of the step that refused (`2` for a trained item or for calibrating on the evaluation fold, `3` for a `model_served` mismatch), and names the step. Errors print a single `s1: <message>` line on stderr; non-printable characters in it (a newline or an escape sequence inside an id or a path) are written escaped, as `\n` or `\x1b`, while printable text, non-ASCII included, is kept.

When an input that another command produces is missing, the message names that command (for example `run \`s1 fit\` first`). Set `S1_DEBUG=1` to re-raise errors raised by the library, with their traceback; checks the CLI makes itself (a missing input file, an empty grades file) still print one line.

A missing input path is an error everywhere, including `s1 ledger status`, except `s1 lint check`, which reports an unreadable questions file as a `JL000` finding in its normal (`--format json`) report.

## Safety and statistical guardrails

### Zero-State Privacy (`safe-v1`)

Record files, the ledgers `s1 probe` writes, probe outputs, and Langfuse/Phoenix exports never store raw item `state` text (in the SDK, `build_langfuse_events` takes `annotation_candidates` holding only a `labelaudit` flag's fields, `dataset`, `item_id`, `question_id`, `label`, `predicted` and `score`, each a scalar, and refuses any other key, `state` included, with a `ValueError` that names the key, never a value).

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

Without `--use-cp-upper`, the error budget and the false-pass cap are compared with the rate itself, as a floating-point number: `errors / accepted`, the `error_rate` that `s1 policy curve` reports for the same items, and `false_pass / n_false`, the cap policy's `metrics_on_split.false_pass_rate`; so 29 errors of 100 meets a budget of 0.29; s1ops 0.14.0 and earlier compared the count with a rounded product and refused it.

Retuning a group whose rate sits on such a floating-point boundary can give another threshold or cutoff, in either direction, and with it another `policy_sha256`; a policy already compiled routes as before. Exports of policy-routed records carry `routing_rule` (`s1.routing_rule` on Phoenix spans, `metadata.routing_rule` on Langfuse observations), currently `"3"`; exports from s1ops 0.1.0 and earlier have none, and their `policy_action` and `predicted` may differ for the same policy.

Choice and score probabilities are renormalized with an exactly rounded sum, so retune choice or score policies compiled by 0.1.0 or earlier on Python 3.11 (run `s1 apply` first for `--use-calib` ones).

### A Noul Band Is Not Bound by the Budget

Every policy records in `metrics_on_split` what it does on the split it was tuned on, by the routing rule itself. For a Noul group `s1 policy tune` picks an escalation band that maximizes F1 under `--max-escalation`, and the band then routes; `--error-budget` and `--use-cp-upper` govern the separate `threshold`, not the band.

So `accepted_error` can exceed the budget: on the demo records, raw, 0.238 at a budget of 0.10. `--max-escalation` does not help: at 0 the band is empty, one cutoff that sends nothing to System 2 and accepts every item (0.275 there), not the threshold.

`--noul-routing threshold` routes a Noul group by the threshold instead (`mode: error_budget`), so the budget bounds `accepted_error` on the split: 74 accepted, 7 wrong (0.095) there, with the other 86 escalated; it counts an item at `p == 0.5` as the rule answers it, true, and refuses `--max-escalation` and `--max-false-pass`.

`--max-false-pass` replaces the band with a cutoff that bounds the label-false items that pass. `--band LO HI` writes the band you give (escalate when `LO <= p < HI`) for the one Noul group `--question` and `--model` name, every other field as the F1 path writes it, so a band the web simulator shows, which the 0.10 sweep may not hold, can be compiled; it refuses another primitive, a bound outside `0 <= LO <= HI <= 1`, and `--max-escalation`, `--max-false-pass` and `--noul-routing threshold` (exit `1`), and `s1 promote` does not take it, since it tunes every group.

### No Cross-Group Pooling

Metrics, fits, thresholds, and slice reports are keyed strictly to `(question_id, model_served, primitive)`; `s1 slice answerable` / `mine` and the workbench's Slices tab report each group separately. Two commands are exceptions.

Drift reports per `question_id` and pools its models, so a changed `model_served` shows (CRITICAL); its policy lookup and calibrated fit check stay per group, and it refuses a question whose records name more than one primitive (a `question_id` names one wire question).

`s1 compare` refuses a question whose paired records on one side come from more than one model or primitive; split such a file by `model_served`.

### Drift Alerts Need Evidence (`s1 drift`)

PSI of two samples from one distribution grows with smaller samples (about 0.33 at 54 records per side, over the `CRITICAL` threshold of 0.25), so a PSI over a threshold raises the status only when a permutation test puts it outside sampling noise: `CRITICAL` needs PSI >= 0.25 and p < 0.01, `WARN` needs PSI >= 0.10 and p < 0.05.

The p-value (`psi_p_value`) is a Monte Carlo estimate from 1,000 resamples of the answered records' bin counts (seeded per question; the draws can differ under another numpy, which matters only for a p near alpha).

A PSI over a threshold that is not significant is listed in `notes`, not `alerts`; each question also reports `n_ref_answered` / `n_cur_answered`, the records the test used. `OK` does not establish stability: small samples miss real shifts (in one measurement, 50 of 120 comparisons with a moderate shift at about 54 records per side stayed `OK`).

The test treats records as exchangeable, so it does not fit autocorrelated windows, and its alpha holds per question and per comparison, not across questions or repeated runs. Model changes, `model_requested` mismatches and failure-rate jumps alert as before.

The latency summary is informational: a statistic is `null` when no record has a numeric `latency_ms`, or when it is not finite (`latency_ms` is not validated, so very large values can overflow it). `audit_drift(..., psi_resamples=0)` restores the threshold-only rule. s1ops 0.6.0 and earlier alerted on PSI alone.

### Out-of-Sample & Model-Mismatch Enforcement (`s1 apply` & `DecisionGate`)

- Attempting to apply a calibration fit to any `(dataset, item_id)` used during `s1 fit` exits with **code `2`**.
- With `--training-manifest`, fitting or evaluating a checkpoint on an item it trained on also exits with **code `2`** ([Fine-Tuning](TRAINING.md)).
- Attempting to apply a calibration fit or runtime `DecisionGate` to a record whose `model_served` differs from the fitted/compiled model exits with **code `3`** (`ModelServedMismatchError`). For a production file that mixes models, `s1 apply --pass-through-unfitted` calibrates the records it has a fit for, writes the others unchanged (except a top-level `state`, as above), and prints how many of each (with the reason per group); class mismatches and in-sample items are still refused.
- `s1 drift --fit` and `s1 export langfuse|phoenix --fit` do the same in memory, so no intermediate file is needed: reports and export files equal the ones made through `s1 apply --pass-through-unfitted`, a stored `calib` is replaced on a record the fit file has a fit for and kept on any other, in-sample items exit `2` (`--allow-in-sample`), and class mismatches exit `1`. A refusal to apply the fit, and an input line the record reader refuses, name the input file and its own line. `s1 drift`'s report and the printed export summaries gain a `fit` block with what was calibrated and what was passed through, per file; an export file is unchanged. `s1 drift --fit` needs `--policy` or `--calibrated`, since a raw comparison without a policy compares and routes no calibrated probabilities. The web workbench writes no calibrated records: `s1 web --fit` names the fits file its Calibration view and its label ranking apply in memory. Drift compares raw probabilities and routes the answered records a policy covers on the distribution that policy was tuned on, taking a record's stored `calib` only for a calibrated policy. In the SDK: `apply_fits(read_records(path), fits, pass_through_unfitted=True).records`.

### Policy Fingerprint (`policy_sha256`)

Every `PolicyEntry` carries a canonical SHA-256 fingerprint of its routing fields. Verification is opt-in: pass the expected fingerprint to `DecisionGate.evaluate_noul(expected_policy_sha256=...)` or `s1 gate --expected-sha256`, and a mismatch raises `PolicyIntegrityError`.

Loading `policy.json` also compares each row's stored fingerprint with one recomputed from its fields and refuses a mismatch (`PolicyFingerprintError`, CLI exit 1, web 400), so a threshold or band edited after `s1 policy tune` wrote the file is caught at load.

To accept a deliberate hand edit, remove that row's `policy_sha256`; a row without one is only recomputed.

### Fit Provenance (`fit_sha256`)

`s1 apply` writes the fit's `fit_sha256` into each record's `calib`. `s1 policy tune --use-calib` refuses a selected record without calibrated probabilities, a non-null `calib.fit_sha256` that is not a string, and a group whose records were calibrated through different fits (exit `1`, naming the records file), and records the group's hash in the policy (`null` when every record's hash is missing or `null`).

`s1 policy curve --use-calib` refuses the same records in the groups it selects, and `s1 slice answerable` / `mine --use-calib` and `/api/slices?use_calib=true` in the groups they report (exit `1` / HTTP 400, naming the records file), and so does the web workbench's policy simulator (`/api/simulate-policy`) for the group it simulates on calibrated probabilities (HTTP 400 naming the records file).

Without `use_calib` the simulator picks: calibrated when any labeled, answered record of the group has `calib.p` (noul) or `calib.probabilities` (choice, score) (so a group mixing calibrated and raw records is still refused), raw when none does; `use_calib=false` or `true` chooses, and the response's `distribution` says which was used. s1ops 0.9.0 and 0.10.0 defaulted to calibrated and refused a group without `calib` unless `use_calib=false` was sent; earlier versions simulated a record without `calib` on its raw probabilities as if they were calibrated.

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

s1ops is beta (`0.x`). The [CLI walkthrough](CLI.md), the Python SDK and `DecisionGate`, and the formats of records, `fits.json` and `policy.json` change with a note: a change that breaks compatibility, or a file an older reader refuses, is named in the release notes of the version that makes it (the version bump's pull request).

These are **beta**: their commands, output and files can still change without such a note.

- **Project registry**: `s1 project`, its SQLite file, and `s1 web --db`, which serves every registered project from one workbench and adds, renames and removes projects from its list.
- **Fine-tuning helpers**: `s1 trainset export` / `record`, the training manifest and training-run record files, `--training-run`, and the workbench's Checkpoints view. `s1 policy tune --training-run` writes `trainrun_id` into each policy whose model a run record names, and a reader at 0.11.1 or earlier refuses a `policy.json` holding that field.
- **Langfuse label pull**: `s1 labelaudit pull`.
- **The web workbench**: `s1 web`, its views, and the `/api/*` routes they read.
