# Results, 2026-12-23

s1ops 0.25.0 against scikit-learn 1.10.0, MAPIE 1.6.0, cleanlab 2.9.0, Evidently 0.7.23 and NannyML 0.13.1,
by the rules in [the protocol](PROTOCOL.md). Every tie and loss is here. The rows are means over the
record files; the per-model tables are not in the repository.

| Part | s1ops | Rival | Verdict | Rerun with |
|---|---|---|---|---|
| A. threshold, promise <= 5% over budget (80 settings, 1,000 repeats) | `--certify 0.95`: worst 1.0%, coverage 12.65% | MAPIE default (Holm): worst 0.1%, coverage 11.31% | small win | not in this harness yet |
| A. tuned MAPIE | the same | MAPIE `fixed_sequence`, grid high to low: worst 3.7%, coverage 19.71% | loss | not in this harness yet |
| B. calibration, log loss | temperature | scikit-learn temperature: the same log loss to four decimals on all 10 files | tie (sigmoid: better on 2, worse on 3 of 10) | not in this harness yet |
| C. random label flips, precision in top k | 48.7% (`balance=False` 50.3%) | cleanlab self_confidence 71.2% | loss | `python -m bench.run labels` |
| C. confusable flips (post hoc) | 41.5% (`balance=False` 48.5%) | cleanlab self_confidence 53.9% | loss | `python -m bench.run labels` |
| D. drift, n = 100 / 300 / 1000: false alarms | 5.3 / 5.6 / 0.0% | Evidently 3.3 / 3.8 / 4.5%; NannyML default 40.1 / 26.5 / 30.4% | Evidently at 100 and 300, s1ops at 1000 | not in this harness yet |
| D. detects low-conf shift | 51.2 / 97.1 / 99.1% | Evidently 88.7 / 100 / 100% | loss to Evidently | not in this harness yet |
| D. detects errors shift | 8.4 / 18.3 / 0.4% | Evidently 12.9 / 35.3 / 80.9% | loss to Evidently | not in this harness yet |
| E. live accuracy, mean abs. error: none / low-conf / errors | no label-free estimate; 100 reviews 3.0 / 3.3 / 3.6, 200 reviews 1.9 / 2.0 / 2.1 points | NannyML CBPE 4.5 / 4.5 / 15.7, no reviews | s1ops wins with 100 reviews; it has nothing without any | not in this harness yet |

Notes

- C: on the probabilities as recorded, cleanlab's `normalized_margin` finds the same number of flipped labels as
  `balance=False` in every one of 2,000 repeats, so that loss is the ranking score, not the code. On
  temperature-scaled probabilities the two differ in 13 of 2,000 repeats, by at most 0.044 points in a row.
- B: scikit-learn's temperature gives another ECE on 2 of the 10 files (0.0739 against 0.0816, 0.0695 against 0.0735).
- A: `--use-cp-upper` (promises nothing): worst 5.3%, over 5% in 3 of 80 settings, coverage 27.0%.
- A: `fixed_sequence` is not better everywhere: with few records above 0.99 it stops at once (one KLUE model at
  budget 0.10, n = 200: coverage 0.2% against 0.9%).
- D: s1ops misses the errors shift at n = 1000 because PSI stays under the 0.10 floor: a design choice, not a power
  problem.
- E: mean temperature-scaled confidence (not an s1ops feature) estimates accuracy better than CBPE: 2.4 / 3.0 / 10.2
  points.
- D: the first run called inner functions for speed; a check found the public API's verdict in 40 of 40 cases for
  each tool.

Limits: 10 record files from two Korean datasets, i.i.d. resamples, simulated shifts and label errors.
Not run: netcal, CoSQ, SeaPig. Usage reporting of NannyML and Evidently was switched off.

## What this harness reproduces

Part C, from the checkout or from the installed release. The rewrite was held to the scripts of the first run on
s1ops 0.25.0: all 320 means and all 16,000 repeats are equal, unrounded, and the 336 printed values are the ones
of the first run's tables. Parts A, B, D and E are the first run's numbers until they are moved here.
