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
| E. live accuracy, mean abs. error: none / low-conf / errors | no label-free estimate; a reviewed random sample, simulated with NumPy and not drawn by `s1 policy sample`: 100 reviews 3.0 / 3.3 / 3.6, 200 reviews 1.9 / 2.0 / 2.1 points | NannyML CBPE 4.5 / 4.5 / 15.7, no reviews | 100 simulated reviews beat CBPE; s1ops 0.25.0 has nothing without reviews | `bench.run accuracy` on a later s1ops, as in [the README](README.md#run) |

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
- E: mean temperature-scaled confidence (not an s1ops feature in 0.25.0) estimates accuracy better than CBPE: 2.4 / 3.0 / 10.2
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

Part E on the main branch of 2026-12-25 (09191f5), where a calibrated drift report gives each side's expected
accuracy, the mean calibrated top probability. The same record files, chunks and rival.

| Part E, mean absolute error in points | none | low-conf | errors |
|---|---|---|---|
| s1ops `expected_accuracy_cur`, main | 2.4 | 3.0 | 10.2 |
| NannyML CBPE | 4.5 | 4.5 | 15.7 |
| the fit split's accuracy, a constant | 3.3 | 9.6 | 16.5 |
| 100 simulated reviews | 3.0 | 3.3 | 3.6 |
| 200 simulated reviews | 1.9 | 2.0 | 2.1 |

Of the 10 files, s1ops was nearer than CBPE on 8, 7 and 10. In the errors draws both were too high on average, by
10.2 and 15.7 points, and 100 reviews were nearer than either.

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

Part E on the same two sets of files, 2026-12-25, on the main branch (09191f5). Neither release above has the
field, so there is no column for them, and the original files were read, not the copies. No criterion was
written for the comparison with CBPE before its numbers were seen, so none is given. The files are not new to the field:
whether to report it was decided on the first set, by a rule written before its numbers there were seen (at most 0.5 points worse
than the constant without a shift, and better in the low-conf draws), which it met.

| Part E, mean absolute error in points: none / low-conf / errors | 43 files, other models | 8 files, a third dataset, yes/no |
|---|---|---|
| s1ops `expected_accuracy_cur`, main | 2.8 / 3.3 / 13.3 | 1.6 / 2.7 / 7.3 |
| NannyML CBPE | 6.0 / 6.0 / 17.5 | 4.4 / 6.3 / 6.9 |
| the fit split's accuracy, a constant | 3.8 / 9.1 / 16.0 | 1.4 / 5.4 / 8.6 |
| 100 simulated reviews | 3.0 / 3.2 / 3.4 | 2.1 / 2.4 / 2.5 |
| 200 simulated reviews | 1.8 / 2.0 / 2.1 | 1.3 / 1.4 / 1.5 |
| files on which s1ops was nearer than CBPE | 41 / 35 / 40 of 43 | 6 / 7 / 4 of 8 |

On the yes/no files s1ops loses twice: to CBPE in the errors draws, 7.3 against 6.9, and to the constant without a
shift, 1.6 against 1.4. In the errors draws 100 reviews had a lower mean error than every estimate without
labels, on both sets.

## Drift limits chosen after 0.26.0

The drift report warned by PSI at p under 0.05 and by the Kolmogorov-Smirnov test at p under 0.01; it now does so at
0.01 and 0.05. The PSI thresholds (0.10, 0.25), the floor on D (0.05) and what is CRITICAL did not change. The two limits
were chosen on the ten files of the first run, then checked on 2026-12-25 on the 43 and the 8 files of the section above.
Four criteria were written down before the check, all of them to hold on both sets:

1. the errors shift is found at least 5 points more often at n = 1000: met on both sets;
2. it is found no less often at n = 100 and 300: met on the 43 files, **not met on the 8 yes/no files**;
3. the mean rate of false alarms is at most 5.0% up to n = 1000 and at most 1.0% at n = 5000: met on both sets;
4. each of two changes in the shape of the scores is found at most 5 points less often at any size: met on both sets.

**The check as a whole failed.** The limits were adopted knowing that: on the 43 files no errors rate falls, and on
the 8 files 17.9 points at n = 1000 stand against 2.8 and 5.0 points lost at 100 and 300.

| 43 files, other models: alert %, n = 100 / 300 / 1000 / 5000 | 0.26.0 | now | KS at p < 0.05, no floor |
|---|---|---|---|
| no shift | 5.24 / 5.12 / 0.60 / 0.00 | 2.98 / 3.36 / 3.29 / 0.00 | 2.17 / 2.53 / 3.29 / 3.02 |
| low-conf shift | 68.91 / 95.49 / 100.00 / 100.00 | 76.91 / 97.34 / 100.00 / 100.00 | 76.30 / 97.22 / 100.00 / 100.00 |
| errors shift | 10.56 / 22.22 / 46.96 / 63.40 | 10.79 / 28.54 / 58.68 / 63.40 | 9.91 / 27.55 / 58.68 / 85.44 |
| wrong answers 1.1 times as likely | 4.98 / 5.44 / 0.90 / 0.07 | 3.06 / 4.13 / 4.03 / 0.07 | 2.42 / 3.38 / 4.03 / 10.07 |
| scores from Q1 to Q3, both included, 3 times as likely | 27.56 / 76.18 / 88.84 / 97.00 | 27.42 / 79.94 / 92.06 / 97.00 | 24.01 / 78.34 / 92.05 / 100.00 |
| the other scores 3 times as likely | 42.48 / 91.17 / 100.00 / 100.00 | 48.74 / 95.80 / 100.00 / 100.00 | 46.22 / 95.35 / 100.00 / 100.00 |

| 8 files, a third dataset, yes/no: alert %, n = 100 / 300 / 1000 / 5000 | 0.26.0 | now | KS at p < 0.05, no floor |
|---|---|---|---|
| no shift | 4.40 / 4.72 / 0.90 / 0.00 | 3.35 / 4.40 / 3.75 / 0.00 | 2.55 / 3.50 / 3.75 / 2.50 |
| low-conf shift | 68.50 / 99.77 / 100.00 / 100.00 | 77.08 / 99.95 / 100.00 / 100.00 | 76.15 / 99.80 / 100.00 / 100.00 |
| errors shift | 10.35 / 23.28 / 25.98 / 41.75 | 7.53 / 18.25 / 43.85 / 41.75 | 5.95 / 13.30 / 43.77 / 81.88 |
| wrong answers 1.1 times as likely | 4.68 / 5.10 / 0.78 / 0.00 | 3.93 / 4.88 / 3.48 / 0.00 | 3.25 / 4.20 / 3.48 / 7.50 |
| scores from Q1 to Q3, both included, 3 times as likely | 26.95 / 82.17 / 100.00 / 100.00 | 29.60 / 92.15 / 100.00 / 100.00 | 26.40 / 91.40 / 100.00 / 100.00 |
| the other scores 3 times as likely | 43.05 / 94.22 / 100.00 / 100.00 | 49.68 / 98.27 / 100.00 / 100.00 | 47.13 / 97.73 / 100.00 / 100.00 |

- 500 repeats a file up to n = 1000 and 100 at n = 5000; means over files. The last column stands for
  Evidently's default up to n = 1000: the same test computed here, at p under 0.05 where Evidently alerts at 0.05 or less.
- Single files go higher than the means: at n = 1000 the most false alarms of one file are 6.8% now, 1.6% on 0.26.0.
- The floor on D matters at n = 5000. Without it (the last column) the errors shift is found in 85.44 and 81.88% of
  repeats instead of 63.40 and 41.75%, and wrong answers only 1.1 times as likely warn in 10.07 and 7.50% instead of
  0.07 and 0.00%.
- The shifts are simulated, by drawing recorded answers with other weights. The 43 files share their datasets and
  items with the ten, and 40 of them were served under one name.
- Neither set was unseen: the rates of 0.26.0 and of Evidently in the section above come from the same files, so the first
  criterion could be expected to hold.

Part D on the ten files the limits were chosen on, by `bench.run drift` before and after the change (Evidently's verdicts
are the same in every repeat). These rows show what the rule does there, not that it generalizes:

| Part D, n = 100 / 300 / 1000 | 0.26.0 | now | Evidently | Verdict |
|---|---|---|---|---|
| false alarms | 5.9 / 6.0 / 1.0% | 4.5 / 4.8 / 4.5% | 3.3 / 3.8 / 4.5% | Evidently at 100 and 300, a tie at 1000 |
| detects low-conf shift | 79.5 / 99.9 / 100.0% | 88.9 / 100.0 / 100.0% | 88.7 / 100.0 / 100.0% | s1ops by 0.2 points at 100, with its false alarms above; a tie at 300 and 1000 |
| detects errors shift | 11.3 / 25.4 / 64.7% | 14.0 / 36.0 / 80.9% | 12.9 / 35.3 / 80.9% | s1ops by 1.1 and 0.7 points at 100 and 300, with its false alarms above; a tie at 1000 |

## Label order chosen after 0.26.0

Up to 0.26.0 the default order let the given labels take turns on every question. It now does so only on questions with two
options; with three or more it is the order by score alone, equal scores by the label's probability, lowest first. The
change was chosen on real label errors, which no part above has: NoisyAG-News, English news texts of four classes, each
labeled by three students beside the label AG News gives. 4,000 of its texts were answered by four local models (Kev 0.8B, 4B and
9B, Kanana-2-v-decide 3B) and halved by hash; 45 of the 4,000 nearly repeated a text of the other half or of a pilot and were left
out. One half was used to choose the order, the other was read once, on 2026-12-26, after the code was fixed.

Four criteria were written down before the code: over the four models, precision in the top k (k = the labels that differ from
AG News') at least 10 points higher; no model lower there; precision in the top 100 at least 10 points higher; on two
synthetic label sets of the same texts, precision in the top k at most 3 points lower. **All four were met.**

| Half read once, 1,946 texts, means over four models | 0.26.0's order | now | cleanlab self_confidence |
|---|---|---|---|
| majority of three people (383 wrong), top k | 47.7% | 68.3% | 68.3% |
| the same, top 100 | 66.0% | 92.5% | 92.5% |
| synthetic, any other class with equal chance (410 wrong), top k | 85.5% | 85.1% | 85.1% |
| synthetic, `sameNTM` (373 wrong), top k | 60.2% | 78.2% | 78.2% |
| the same, top 100 (not a criterion) | 93.8% | 89.5% | 89.5% |

- By model, top k on people's errors: 50.7 -> 74.4, 50.7 -> 77.8, 51.2 -> 76.8 and, for Kanana, 38.4 -> 44.1%. Kanana falls on the
  first synthetic set, 83.9 -> 77.3%, and on the set where a label is wrong only if all three people were (30.6 -> 25.3%).
- With three or more options the order now finds as many errors as cleanlab's in every row of these runs: level with it, not better.
- The three Kev models had trained on about 1,000 of AG News' 120,000 training texts; which ones is not known. AG News' own labels are
  taken as the truth; on 4% of the 50,000 texts three people and three language models agree against them.

Part C by `bench.run labels` before and after, `mean` lines, precision in the top k; cleanlab's lines did not change:

| Files | flips | 0.26.0's order | now | cleanlab self_confidence |
|---|---|---|---|---|
| the ten of the first run | random | 58.9% | 71.2% | 71.2% |
| | confusable | 46.0% | 53.9% | 53.9% |
| 43 files, other models | random | 52.0% | 54.1% | 54.1% |
| | confusable | 41.4% | 42.1% | 42.1% |
| 8 yes/no files | both the same | 75.8% | 75.8% | 70.2% |

## Counting from the first threshold with enough answers

`certify_threshold(method="count")`, added after 0.27.0 beside the default, was developed on the ten files of the first run. Its rule, the
seeds and three criteria were then fixed in a script, and it was compared once, on 2026-12-27, on the 43 and the 8 files of the reruns
above. **All three were met:** on the 43 files at least 1 point more coverage than the default, and at least MAPIE's `fixed_sequence`; on the yes/no
files at most 0.5 points less than the default. That script draws its own samples, so its numbers differ a little from this harness's.

| Coverage, promise <= 5% over budget | default (`shares`) | `count` | MAPIE `fixed_sequence` |
|---|---|---|---|
| 43 files, 344 settings | 6.80% | 9.42% | 8.17% |
| the same, worst over budget | 3.0% | 4.7% | 4.2% |
| 8 yes/no files, 64 settings | 73.96% | 77.83% | 60.34% |
| the same, worst over budget | 4.8% | 4.8% | 4.6% |

- Against the default, `count` covers over 0.05 points more in 214 of the 408 settings and less in 6, by 4.7 points at most.
- By sample size on the 43 files, default and `count`: 1.7 and 4.4% at n = 200, 5.0 and 7.9% at 400, 8.6 and 11.3% at 800, 11.9 and 14.1% at 1600.
- With 20,000 other samples a setting, the most over budget is 3.9%. Those runs are of that script's copy of the rule, which chose
  the same threshold as `certify_threshold` in 20,000 random samples. The promise rests on
  [the proof](../docs/CERTIFY_COUNT.md).
- Neither set was unseen: the default and MAPIE had been read on them, and the 43 files share their items with the ten.
- Not measured: records that are wrong together. `count` spends more of the 5%, so it has less room for them.

Part A by this harness on the ten files the rule was developed on, so no evidence of its own. Every other rule wrote the same threshold in
every repeat as on cc64fd2.

| Part A, 80 settings, promise <= 5% over budget | worst over budget | a threshold written | coverage |
|---|---|---|---|
| `certify_threshold` at 0.95, default | 2.7% | 33.1% | 17.30% |
| the same, `method="count"` | 4.5% | 43.0% | 21.67% |
| MAPIE default (Holm) | 0.1% | 22.8% | 11.31% |
| MAPIE `fixed_sequence`, high to low | 3.7% | 38.6% | 19.71% |

`count` covers over 0.05 points more than the default in 66 of the 80 settings and less in none; against `fixed_sequence`, more in 58 and
less in 6, by 2.2 points at most.

## What this harness reproduces

Parts A, C, D and E, from the checkout or from another copy of s1ops, such as an installed release. The rewrite of part C was held to the scripts of the first run on
s1ops 0.25.0: all 320 means and all 16,000 repeats are equal, unrounded, and the 336 printed values are the ones
of the first run's tables. The rewrite of part D was held to them the same way: every verdict of every repeat is
equal, 45,000 for s1ops, 45,000 for Evidently and 90,000 for NannyML's two lines. The rewrite of part
A gives the first run's outcome in all 400,000 repeats, 80,000 for each of the five rules. The rewrite
of part E gives the first run's estimate in each of the 6,000 chunks, exactly for the constant and both review
columns, for CBPE to within 1e-12 points, and for s1ops within the rounding of the reported field, 0.00005 points. Part B is the first run's
number until it is moved here.
