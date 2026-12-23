# Results, 2026-12-23

s1ops 0.25.0 against scikit-learn 1.10.0, MAPIE 1.6.0, cleanlab 2.9.0, Evidently 0.7.23 and NannyML 0.13.1,
by the rules in [the protocol](PROTOCOL.md). No part is left out, and each tool's default line is here, won or
lost. This is a summary, as means over the record files: the per-model tables and the temperature-scaled label
columns are not in the repository.

| Part | s1ops | Rival | Verdict | Rerun with |
|---|---|---|---|---|
| A. threshold, the default rule (80 settings, 1,000 repeats) | `select_threshold`, the rule under `s1 policy tune`, which promises nothing (on every record's top probability; the command also leaves out a tied top answer): over budget in up to 68.2% of repeats, in more than 5% of them in 79 of 80 settings, coverage 42.78% | — | reported, not ranked: it makes no promise | not in this harness yet |
| A. threshold, promise <= 5% over budget | `certify_threshold` at 0.95, the rule under `--certify`: worst 1.0%, coverage 12.65% | MAPIE default (Holm): worst 0.1%, coverage 11.31% | both keep the promise, so coverage decides: s1ops covers 1.3 points more; MAPIE's worst rate is the lower one | not in this harness yet |
| A. tuned MAPIE | the same | MAPIE `fixed_sequence`, grid high to low: worst 3.7%, coverage 19.71% | both keep the promise; MAPIE covers 7.1 points more: loss | not in this harness yet |
| B. calibration, log loss | temperature | scikit-learn temperature: the same log loss to four decimals on all 10 files | tie (sigmoid: better on 2, worse on 3 of 10) | not in this harness yet |
| C. random label flips, precision in top k | 48.7% (`balance=False` 50.3%) | cleanlab self_confidence 71.2% | loss | `bench.run labels`, as in [the README](README.md#run) |
| C. confusable flips (post hoc) | 41.5% (`balance=False` 48.5%) | cleanlab self_confidence 53.9% | loss | `bench.run labels`, as in [the README](README.md#run) |
| D. drift, n = 100 / 300 / 1000: false alarms | 5.3 / 5.6 / 0.0% | Evidently 3.3 / 3.8 / 4.5%; NannyML default 40.1 / 26.5 / 30.4% | Evidently at 100 and 300, s1ops at 1000 | not in this harness yet |
| D. detects low-conf shift | 51.2 / 97.1 / 99.1% | Evidently 88.7 / 100 / 100%; NannyML default 79.4 / 73.3 / 98.3% | loss to Evidently; NannyML's rates come with its false alarms above | not in this harness yet |
| D. detects errors shift | 8.4 / 18.3 / 0.4% | Evidently 12.9 / 35.3 / 80.9%; NannyML default 49.6 / 29.7 / 36.5% | loss to Evidently; NannyML's rates come with its false alarms above | not in this harness yet |
| E. live accuracy, mean abs. error: none / low-conf / errors | no label-free estimate; a reviewed random sample, simulated with NumPy and not drawn by `s1 policy sample`: 100 reviews 3.0 / 3.3 / 3.6, 200 reviews 1.9 / 2.0 / 2.1 points | NannyML CBPE 4.5 / 4.5 / 15.7, no reviews | 100 simulated reviews beat CBPE; s1ops has nothing without reviews | not in this harness yet |

Notes

- C: on the probabilities as recorded, cleanlab's `normalized_margin` finds the same number of flipped labels as
  `balance=False` in every one of 2,000 repeats. On temperature-scaled probabilities the two differ in 13 of
  2,000 repeats, by less than 0.045 points in any row.
- B: scikit-learn's temperature gives another ECE on 2 of the 10 files (0.0739 against 0.0816, 0.0695 against 0.0735).
- A: `--use-cp-upper` (promises nothing): worst 5.3%, over 5% in 3 of 80 settings, coverage 27.0%.
- A: `fixed_sequence` is not better everywhere: with few records above 0.99 it stops at once (one KLUE model at
  budget 0.10, n = 200: coverage 0.2% against 0.9%).
- D: at n = 1000 s1ops raised an alert on the errors shift in 0.4% of runs. The first run put that down to PSI
  staying under its 0.10 floor; which of the alert's two conditions failed was not saved, so the cause is to be
  checked when the part is moved here.
- E: mean temperature-scaled confidence (not an s1ops feature) estimates accuracy better than CBPE: 2.4 / 3.0 / 10.2
  points.
- D: NannyML's second line, the whole current side against a constant 0.1: false alarms 99.5 / 85.4 / 3.3%, the low-conf
  shift detected in 100 / 100 / 100% and the errors shift in 99.6 / 93.5 / 45.0%.
- D: the first run called inner functions for speed; a check on one file at n = 200 found the public API's
  verdict in 40 of 40 cases for each tool.

Limits: 10 record files from two Korean datasets, i.i.d. resamples, simulated shifts and label errors.
Not run: netcal, CoSQ, SeaPig. Usage reporting of NannyML and Evidently was switched off.

## After 0.25.0

Part C again on the main branch of 2026-12-23, where a disagreement is scored by `1 - p[label]` instead
of the margin `p[answer] - p[label]`. The same record files, repeats and rival; cleanlab's rows did not change.

| Part | 0.25.0 | main | Rival | Verdict |
|---|---|---|---|---|
| C. random label flips, precision in top k | 48.7% (`balance=False` 50.3%) | 58.9% (`balance=False` 71.2%) | cleanlab self_confidence 71.2% | loss by default, 12.3 points; the same to one decimal without the class balance |
| C. confusable flips (post hoc) | 41.5% (`balance=False` 48.5%) | 46.0% (`balance=False` 53.9%) | cleanlab self_confidence 53.9% | loss by default, 7.9 points; the same to one decimal without the class balance |

Without the class balance the two tools find the same number of flipped labels in all but 17 of 2,000 repeats.
Between s1ops' own two columns, taking the labels in turn costs 12.3 and 7.9 points on these files.

Part D has not been run again. The drift report on main also warns by a Kolmogorov-Smirnov test, which the
rows of part D above, measured on 0.25.0, do not include.

## What this harness reproduces

Part C, from the checkout or from another copy of s1ops, such as an installed release. The rewrite was held to the scripts of the first run on
s1ops 0.25.0: all 320 means and all 16,000 repeats are equal, unrounded, and the 336 printed values are the ones
of the first run's tables. Parts A, B, D and E are the first run's numbers until they are moved here.
