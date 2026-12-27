# Why `--certify-method count` keeps its promise

This page is the proof behind `s1 policy tune --certify LEVEL --certify-method count` and
`certify_threshold(..., method="count")`. You do not need it to use them:
[Certify a Threshold](REFERENCE.md#certify-a-threshold-before-automating) says what the certificate assumes.

## The rule

Write `b` for the error budget and `a` for `1 - LEVEL`. Two things are fixed before the records are read: the thresholds
(every 0.01 from an even split of the options, rounded down, to 1) and a count `m0`. `m0` is 1.5 times the fewest answers,
all right, that pass the test below, rounded up; `min_accepted` shows it.

1. Start at the highest threshold that accepts at least `m0` of the records. If none does, certify nothing.
2. Test each threshold from there down. `e` errors among `m` accepted answers pass when `P(Bin(m, b) <= e) <= a`.
3. Stop at the first failure and write the last threshold that passed, if any.

## The claim

For independent records from one source, any model, and any relation between confidence and error, the chance of writing a
threshold whose true accepted error is over `b` is at most `a`.

Where to start is read from the same records, so this needs an argument: the start depends on the confidences, and
confidences and errors are related.

## The proof

**Only bad thresholds matter.** Call a threshold bad if it accepts a positive share of the traffic with a true error over `b`.
If none is bad there is nothing to prove. Consider the first bad threshold, from the top, that accepts at least `m0` records.
Writing any bad threshold means that this one passed its test. So it is enough to bound the chance that it passes, whether or not
a good threshold above it has already ended the run.

Keep only the bad thresholds, `t_1 > t_2 > ... > t_k`. Condition on how many records `t_k` accepts. If that is under `m0`, no bad threshold is
written. Otherwise those records are independent draws from what `t_k` accepts; scale its share of the traffic to 1. The first
*cell* is what `t_1` accepts, and cell `j` what `t_j` accepts and `t_(j-1)` does not. Let `Q_j` be the share `t_j` accepts and `E_j` the share that it accepts and that is wrong, so `E_j >= b Q_j` for every `j`.

**Lower the error to the budget.** Replace each `E_j` by `min(E_j, b)`. No cell's errors rise, so tests pass at least as often, `E_j >= b Q_j` still holds, and now
`E_k = b`. Call a population *balanced* when both hold: `E_j >= b Q_j` for every `j`, and equality for the whole.

**Make the test exact.** Let `g_m(e)` be the chance that the test of `m` answers with `e` errors passes when it is randomized at its boundary
to have size exactly `a` at error rate `b`. It is at least the real test's 0 or 1.

**Padding.** Let `X` be an error count among `m` answers whose likelihood ratio to `Bin(m, b)` does not fall as `X` grows. Let `Y` be the errors among `l` more
answers, independent of each other and of `X`, with rates at most `b`. Then `E g_m(X) <= E g_{m+l}(X + Y)`.

*Proof.* First let the rates be `b`. The difference `E g_{m+l}(x + Y) - g_m(x)` is at most 0 for `x` below the boundary, where `g_m` is 1, and at least 0 above it, where `g_m` is 0. So it
changes sign once, upward. Its mean under `Bin(m, b)` is `a - a = 0`. Weighting by a ratio that does not fall makes the mean at least 0. Lower rates make `Y` smaller and
only raise `g_{m+l}`.

The likelihood ratio condition survives adding independent answers with rates of at least `b`. Given their sum, binomials of one rate split it
hypergeometrically, and each part grows with the sum; so does the mean of a product of ratios that do not fall.

**The statement to prove by induction** on the number of cells `k`: take a balanced population, and any fixed number of independent *initial* answers with error rates
of at least `b`, counted by every threshold. Then the test at the first threshold that reaches the count (the last threshold, if none does) passes at most as often as the
test of all answers. A cell keeps its place when it is empty, so no stopping point is lost.

- *One cell.* The two tests are the same.
- *Some `j < k` has `E_j = b Q_j`.* Split there and condition on the number of answers in each part. Each part is balanced. If the count is reached in the first part, the
  statement for fewer cells bounds the test there by the test of all answers up to `t_j`, and padding adds the second part, whose errors come at rate `b`. If it is not reached,
  the answers of the first part, independent errors at rate `b`, join the initial ones, and the statement holds for the second part.
- *Otherwise* let `d > 0` be the smallest `E_j - b Q_j` for `j < k`. The first cell errs at over `b`, the last at under `b`. Take from the first cell a part `H` with `d` more
  wrong than `b` times its share, and from the last a part `L` with `d` fewer. The rest is balanced and has `E_j = b Q_j` for some `j < k`. Condition on the number of answers in `H`, in `L` and in the
  rest, and count `H` among the initial answers. If nothing is left as the rest, the first test uses the initial answers alone, or everything, and padding adds `L`. Otherwise the case above bounds the test at the first threshold that reaches the count by the test
  of all answers but `L`, where the last threshold is read without `L`.
  Let `D` be the event that the count is reached before the last cell. Outside `D` these two tests are the same one, so the bound also holds on `D` alone. Given `D`, the errors of all answers but `L`
  still meet the likelihood ratio condition: in the rest, a wrong answer is at least as likely as a right one to lie outside the last cell. With `x` wrong answers in the rest, the number outside the last cell is a sum of
  `x` draws with the one chance and the others with the other, so the chance of `D` does not fall as `x` grows. Conditioning on `D` multiplies the chance of each `x` by it, up to a constant, and the
  initial answers and `H` keep the order as above. Padding adds `L` on `D`. Outside `D` the procedure tests everything already.

**The end.** Without initial answers the statement says that the first bad threshold tested passes at most as often as the test of all answers. In the balanced population
those are the `n` answers `t_k` accepts, a number we conditioned on, at error rate `b`, which pass with chance exactly `a`.

## What was checked beside the proof

- [`tests/test_certified_threshold.py`](../tests/test_certified_threshold.py) computes the chance exactly, in fractions, for small populations whose error rates rise and fall, and never finds more than `a`.
  It also computes a case outside the claim, where the first threshold is under the budget, and does find more: 5/16 against 1/4.
- [The benchmark](../bench/RESULTS.md#counting-from-the-first-threshold-with-enough-answers) resamples recorded answers of real models.

## What it does not cover

- Records that are wrong together, such as several of one customer or document.
- A choice made after seeing results: trying both methods, several budgets or levels, or new samples until one certifies. `m0` has no option for this reason.
