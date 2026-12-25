# Results, 2026-12-23

s1ops 0.25.0 against scikit-learn 1.10.0, MAPIE 1.6.0, cleanlab 2.9.0, Evidently 0.7.23 and NannyML 0.13.1,
by the rules in [the protocol](PROTOCOL.md). No part is left out, and each tool's default line is here, won or
lost. This is a summary, as means over the record files: the per-model tables and the temperature-scaled label
columns are not in the repository.

| Part | s1ops | Rival | Verdict | Rerun with |
|---|---|---|---|---|
| A. threshold, the default rule (80 settings, 1,000 repeats) | `select_threshold`, the rule under `s1 policy tune`, which promises nothing (on every record's top probability; the command also leaves out a tied top answer): over budget in up to 68.2% of repeats, in more than 5% of them in 79 of 80 settings, coverage 42.78% | — | reported, not ranked: it makes no promise | `bench.run thresholds`, as in [the README](README.md#run) |
| A. threshold, promise <= 5% over budget | `certify_threshold` at 0.95, the rule under `--certify`: worst 1.0%, coverage 12.65% | MAPIE default (Holm): worst 0.1%, coverage 11.31% | both keep the promise, so coverage decides: s1ops covers 1.3 points more; MAPIE's worst rate is the lower one | `bench.run thresholds`, as in [the README](README.md#run) |
| A. tuned MAPIE | the same | MAPIE `fixed_sequence`, grid high to low: worst 3.7%, coverage 19.71% | both keep the promise; MAPIE covers 7.1 points more: loss | `bench.run thresholds`, as in [the README](README.md#run) |
| B. calibration, log loss | temperature | scikit-learn temperature: the same log loss to four decimals on all 10 files | tie (sigmoid: better on 2, worse on 3 of 10) | not in this harness yet |
| C. random label flips, precision in top k | 48.7% (`balance=False` 50.3%) | cleanlab self_confidence 71.2% | loss | `bench.run labels`, as in [the README](README.md#run) |
| C. confusable flips (post hoc) | 41.5% (`balance=False` 48.5%) | cleanlab self_confidence 53.9% | loss | `bench.run labels`, as in [the README](README.md#run) |
| D. drift, n = 100 / 300 / 1000: false alarms | 5.3 / 5.6 / 0.0% | Evidently 3.3 / 3.8 / 4.5%; NannyML default 40.1 / 26.5 / 30.4% | Evidently at 100 and 300, s1ops at 1000 | `bench.run drift`, as in [the README](README.md#run) |
| D. detects low-conf shift | 51.2 / 97.1 / 99.1% | Evidently 88.7 / 100 / 100%; NannyML default 79.4 / 73.3 / 98.3% | loss to Evidently; NannyML's rates come with its false alarms above | `bench.run drift`, as in [the README](README.md#run) |
| D. detects errors shift | 8.4 / 18.3 / 0.4% | Evidently 12.9 / 35.3 / 80.9%; NannyML default 49.6 / 29.7 / 36.5% | loss to Evidently; NannyML's rates come with its false alarms above | `bench.run drift`, as in [the README](README.md#run) |
| E. live accuracy, mean abs. error: none / low-conf / errors | no label-free estimate; a reviewed random sample, simulated with NumPy and not drawn by `s1 policy sample`: 100 reviews 3.0 / 3.3 / 3.6, 200 reviews 1.9 / 2.0 / 2.1 points | NannyML CBPE 4.5 / 4.5 / 15.7, no reviews | 100 simulated reviews beat CBPE; s1ops has nothing without reviews | not in this harness yet |

Notes

- C: on the probabilities as recorded, cleanlab's `normalized_margin` finds the same number of flipped labels as
  `balance=False` in every one of 2,000 repeats. On temperature-scaled probabilities the two differ in 13 of
  2,000 repeats, by less than 0.045 points in any row.
- B: scikit-learn's temperature gives another ECE on 2 of the 10 files (0.0739 against 0.0816, 0.0695 against 0.0735).
- A: `--use-cp-upper` (promises nothing): worst 5.3%, over 5% in 3 of 80 settings, coverage 27.0%.
- A: `fixed_sequence` is not better everywhere: with few records above 0.99 it stops at once (one KLUE model at
  budget 0.10, n = 200: coverage 0.2% against 0.9%).
- D: at n = 1000 s1ops raised an alert on the errors shift in only 0.4% of runs, because PSI stayed under its 0.10
  floor: it reached the floor in 0.4% of the 5,000 runs (median 0.035), while its permutation test was under
  0.05 in 61.8%. Checked when the part was moved here; the first run had only supposed it.
- E: mean temperature-scaled confidence (not an s1ops feature) estimates accuracy better than CBPE: 2.4 / 3.0 / 10.2
  points.
- D: NannyML's second line, the whole current side against a constant 0.1: false alarms 99.5 / 85.4 / 3.3%, the low-conf
  shift detected in 100 / 100 / 100% and the errors shift in 99.6 / 93.5 / 45.0%.
- D: the first run called inner functions of each tool for speed. The harness asks the public APIs, and all
  180,000 verdicts of the three tools are the same.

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

Part D again on the main branch of 2026-12-24 (8a9672a), where the drift report also warns by a
Kolmogorov-Smirnov test (D of 0.05 or more, p under 0.01). The same record files, draws and rival; Evidently's
verdicts are the same in every repeat. NannyML was not run beside main: its rows do not depend on s1ops.

| Part D, n = 100 / 300 / 1000 | 0.25.0 | main | Evidently | Verdict |
|---|---|---|---|---|
| false alarms | 5.3 / 5.6 / 0.0% | 5.9 / 6.0 / 1.0% | 3.3 / 3.8 / 4.5% | Evidently at 100 and 300, s1ops at 1000 |
| detects low-conf shift | 51.2 / 97.1 / 99.1% | 79.5 / 99.9 / 100.0% | 88.7 / 100.0 / 100.0% | loss at 100, 9.2 points; within 0.1 at 300 and 1000 |
| detects errors shift | 8.4 / 18.3 / 0.4% | 11.3 / 25.4 / 64.7% | 12.9 / 35.3 / 80.9% | loss at every size: 1.6, 9.9 and 16.2 points |

The KS test adds alerts and takes none away: no repeat that alerted on 0.25.0 is silent on main. Evidently
alerts on the same test at p of 0.05 or less, with no floor on D; at n = 1000 it finds more of the errors shift
and raises more false alarms.

Part A again on the main branch of 2026-12-24 (cc64fd2), where `certify_threshold` no longer splits its error level
equally between the thresholds it tests. The same record files, samples and rival; every other rule wrote the
same threshold in every repeat.

| Part A, 80 settings, promise <= 5% over budget | worst over budget | a threshold written | coverage | Verdict |
|---|---|---|---|---|
| `certify_threshold` at 0.95, 0.25.0 | 1.0% | 24.2% | 12.65% | |
| `certify_threshold` at 0.95, main | 2.7% | 33.1% | 17.30% | keeps the promise and covers 4.7 points more than 0.25.0 |
| MAPIE default (Holm) | 0.1% | 22.8% | 11.31% | s1ops covers 6.0 points more |
| MAPIE `fixed_sequence`, high to low | 3.7% | 38.6% | 19.71% | loss, 2.4 points (7.1 on 0.25.0) |

Of the 80 settings, main covers more than 0.25.0 in 60 and as much in 20; it covers more than MAPIE's
`fixed_sequence` in 8, as much in 13 and less in 59. The new split was settled on a set of files that includes
these ten, so the gain is not independent evidence of its size. The promise does not rest on it.

## On files no rule was developed on

The three changes after 0.25.0 were settled on record files that include the ten above. Parts A, C and D
again, 2026-12-25, on files none of the development scripts read: s1ops 0.25.0 against the commit released as
0.26.0 (40b65ff, whose package differs from the release in the version number only), the same rivals, the
harness's defaults. What would count as confirmed was written down before each run: for A, `certify_threshold`
keeps its promise and covers more than on 0.25.0; for C, the default order has a higher mean precision than on
0.25.0, on random and on confusable flips; for D, more of the errors shift is detected at n = 1000 and false
alarms rise by at most 2 points at any size.

Two sets of files. The first is 43 files of answers requested from other models on the same two datasets, and
the same items, as the ten: held out from the development of the rules, not by dataset. Forty of them were
served under one name, so the records alone do not show how far those models differ. The second is 8 files of
a yes/no question on a third dataset, 500 records each, of which the 300 of the larger split are scored.
Forty-one of the 51 files were served under another name than the one requested, and the harness then left
such rows out; they were read as copies with `model_requested` set to the served name and nothing else changed.

| 43 files, other models | 0.25.0 | 0.26.0 | Rival | Criterion |
|---|---|---|---|---|
| A. `certify_threshold` at 0.95, 344 settings: worst over budget, coverage | 0.9%, 4.57% | 2.8%, 6.80% | MAPIE default 0.2%, 3.95%; `fixed_sequence` 3.7%, 8.19% | met; loss to `fixed_sequence`, 1.4 points |
| C. random label flips, precision in top k | 44.9% (`balance=False` 40.6%) | 52.0% (`balance=False` 54.1%) | cleanlab self_confidence 54.1% | met; loss by default, 2.1 points |
| C. confusable flips | 38.8% (`balance=False` 39.3%) | 41.4% (`balance=False` 42.1%) | cleanlab self_confidence 42.1% | met; loss by default, 0.7 points |
| D. false alarms, n = 100 / 300 / 1000 | 4.8 / 4.7 / 0.0% | 5.2 / 5.1 / 0.6% | Evidently 2.2 / 2.5 / 3.3% | met; more false alarms than Evidently at 100 and 300, fewer at 1000 |
| D. detects low-conf shift | 35.1 / 68.5 / 54.3% | 68.9 / 95.5 / 100.0% | Evidently 76.3 / 97.2 / 100.0% | not a criterion; loss at 100 and 300 |
| D. detects errors shift | 7.9 / 16.2 / 0.5% | 10.6 / 22.2 / 47.0% | Evidently 9.9 / 27.6 / 58.7% | met; loss at 300 and 1000, 5.4 and 11.7 points |

| 8 files, a third dataset, yes/no | 0.25.0 | 0.26.0 | Rival | Criterion |
|---|---|---|---|---|
| A. `certify_threshold` at 0.95, 64 settings: worst over budget, coverage | 5.1%, 71.40% | 5.2%, 74.04% | MAPIE default 0.2%, 37.85%; `fixed_sequence` 4.8%, 60.35% | not met: both versions are over 5% in 1 of the 64 settings, and both of MAPIE's lines keep their promise |
| C. label flips, precision in top k (with two classes both kinds of flip are the same) | 75.8% (`balance=False` 70.2%) | 75.8% (`balance=False` 70.2%) | cleanlab self_confidence 70.2% | not met: the printed `mean` lines, which the criterion was to be read from, are equal; unrounded, 75.808% and 75.837% |
| D. false alarms, n = 100 / 300 / 1000 | 3.9 / 4.2 / 0.0% | 4.4 / 4.7 / 0.9% | Evidently 2.5 / 3.5 / 3.8% | met; more false alarms than Evidently at 100 and 300, fewer at 1000 |
| D. detects low-conf shift | 32.7 / 80.6 / 83.6% | 68.5 / 99.8 / 100.0% | Evidently 76.2 / 99.8 / 100.0% | not a criterion; loss at 100 |
| D. detects errors shift | 8.8 / 21.3 / 6.0% | 10.3 / 23.3 / 26.0% | Evidently 6.0 / 13.3 / 43.8% | met; loss at 1000, 17.8 points |

- A, the promise on the yes/no files: one setting of the 64 (budget 0.10, n = 1600) was over the budget in 5.2%
  of its 1,000 repeats, and in 5.1% on 0.25.0, which the harness counts as broken. That setting again with
  20,000 repeats: 3.7% and 3.6%. The longer run was decided after the result was seen, and it is not a second
  sample: the harness seeds a setting by its size and budget, so its first 1,000 repeats are the same ones.
- C on the yes/no files: the two versions found the same number of flipped labels in every repeat on 7 of
  the 8 files. On the eighth, for each kind of flip, the default order's count differed in 1 of 50 repeats
  at 5% flips and in 5 of 50 at 10%, and its mean precision rose by 0.13 and 0.33 points; with
  `balance=False` the counts were the same in every repeat. Over the 8 files that is 0.029 points for each
  kind of flip, which the `mean` line, printed to one decimal, does not show.
- Part A draws its samples of 800 and 1600 with replacement from the 300 scored records of a yes/no file, so
  records recur within a sample.
- Part C measures simulated label flips only, as above: a label that was wrong before is unknown to the
  benchmark and counts as a miss.

## What this harness reproduces

Parts A, C and D, from the checkout or from another copy of s1ops, such as an installed release. The rewrite of part C was held to the scripts of the first run on
s1ops 0.25.0: all 320 means and all 16,000 repeats are equal, unrounded, and the 336 printed values are the ones
of the first run's tables. The rewrite of part D was held to them the same way: every verdict of every repeat is
equal, 45,000 for s1ops, 45,000 for Evidently and 90,000 for NannyML's two lines. The rewrite of part
A gives the first run's outcome in all 400,000 repeats, 80,000 for each of the five rules. Parts B and E are
the first run's numbers until they are moved here.
