# Comparison protocol (written before any result was seen)

This is the protocol as it was written on 2026-12-23, with one edit made when it was added to the
repository: the private project that produced the records is called "an earlier internal prototype".
The rules and the dated addenda are unchanged.

s1ops 0.25.0 from PyPI. Real records made by an earlier internal prototype: KLUE-YNAT (7 options) and
Banking77-ko, the ko-ko run of every model (order2 excluded). `val` is for fitting, `test` for scoring,
as split by that project. Read only.

A. Threshold under an error budget. Population = the test records of one model, resampled i.i.d., so the true accepted
   error of any threshold is known exactly. Budgets 0.05, 0.10; n = 200, 400, 800, 1600; level 0.95; 1,000 repeats.
   Score: share of repeats whose threshold is truly over budget (promise: <= 5%), then mean coverage.
   A rule that breaks its promise loses whatever its coverage. A rule that makes no promise is reported as such.
B. Calibration. Fit on val, score on test: log loss (primary), then Brier and top-label ECE (15 equal-mass bins).
   Paired bootstrap 95% interval of the log-loss difference; a win needs an interval that excludes 0.
C. Label errors. Flip 5% and 10% of test labels at random, 50 repeats; precision among the top k = number flipped.
D. Drift. Two halves of one population (false alarms) and a shifted one (detection), n = 100, 300, 1000, 500 repeats.
E. Live accuracy without labels: absolute error of the estimate, before and after a shift. An estimator that needs
   reviews is charged their number.
Every tie or loss is reported. Defaults first; a tuned setting only as a second line, for both sides.

## Addendum, 2026-12-23 (written before any rival's result was seen; fills in what the text above left open)

A. Rival: MAPIE 1.6.0 `BinaryClassificationController(risk="precision", target_level=1-budget, confidence_level=0.95)` on
   X = top probability, y = correct. Default line: Holm on its own 100-point grid. Tuned line: `fixed_sequence`, the
   grid from high to low. Same resamples (same seeds) for every rule; no threshold counts as coverage 0.
C. Rival: cleanlab 2.9.0. A flipped label is a uniformly random other class. Default: `get_label_quality_scores`
   (self_confidence). Second line: normalized_margin; and both tools on the temperature-scaled probabilities (fit on val).
   s1ops default is `rank` (class-balanced), second line `balance=False`. Real label errors count as misses for all.
D. Rivals: Evidently 0.7.23 (its default for n <= 1000: KS, p <= 0.05) and NannyML 0.13.1 (Jensen-Shannon, its default
   threshold), on the top probability. s1ops alert = WARN or CRITICAL. n = 1000 exceeds half of the test records, so
   both sides are i.i.d. resamples of the same population instead of disjoint halves. Shifts, by sampling weight:
   "low-conf" = records under the median confidence x3 (inputs change, calibration holds);
   "errors" = wrongly answered records x2 (accuracy falls, calibration breaks).
E. Rival: NannyML CBPE accuracy (default isotonic), reference = val, 200 chunks of 500 test records per condition, the
   two shifts of D. s1ops has no label-free estimate; its reviewed random sample is charged 100 and 200 reviews.
D, correction (before any NannyML result was seen): the 0.1 threshold in NannyML's docstring is not its 0.13.1 default, which is
mean +- 3 std of the reference chunks' distances. Default line: both sides in its default 10 chunks, an alert in any chunk
counts. Second line: the whole current side as one chunk against the constant 0.1.
C, post hoc (added after C was seen): the same with flips to a confusable class (probability proportional to the mean
predicted probability of each other class on test records of the true class).

## Part E in the harness, 2026-12-25 (written after its numbers were seen)
The s1ops column is now `expected_accuracy_cur`, which `s1 drift --calibrated` reports since that day. That it is the plain mean of
the calibrated top probabilities was settled by a rule written after the ten files' numbers for that mean were seen and before those
of two other estimators, either of which could have replaced it; neither met the rule. CBPE, the chunks, the shifts and the
reviews are those of the addendum of 2026-12-23. Added here: the fit split's accuracy as a constant estimate, which the first run
printed; the first class on a tie; and the binary form of CBPE for two classes. CBPE was first run on the 51 other files while the
move was planned, with no criterion for that comparison written before. The mean itself had been held to one on 43 of them, against
the constant, before s1ops reported it.
