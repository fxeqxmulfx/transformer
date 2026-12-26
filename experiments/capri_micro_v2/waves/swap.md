# Which part of the first weights chooses the winners?

## Result

The first weights fall into three independent parts: the *powers* of the 48 waves in the number table, their *directions* (128 channels), and the *matrices* `Up` and `Down`.

1. **Of a table only the powers count by themselves.** Moved alone into another network they hand on as much as the whole table: overlap 0.28 ± 0.04 against 0.23 ± 0.04 on the whole table
   (24 starts), 0.21 ± 0.04 against 0.26 ± 0.04 on halves (28 starts, the reviewer's networks). The directions alone hand on nothing, and neither do the matrices.
2. **Directions with matrices, the *fit*, count about as much as the powers.** Under a stranger's powers they hand on 0.23 ± 0.04 on the whole table and 0.16 ± 0.04 on a half. Either one without the other: 0.
3. **The two parts add up in a hidden score, not in the overlap.** Wave k wins if `power + fit + noise` passes a cut. Powers hold 0.49 ± 0.04 of the score, the fit 0.46 ± 0.06, the start 0.98 ± 0.01, on the
   whole table. This was made up after those numbers were seen; then it foretold the fit on a half as 0.18 ± 0.03, where adding overlaps gives 0.32, and 0.16 ± 0.04 was measured (24 new networks).
   One of six other comparisons misses, by 2.6 errors.

What the fit *is*, which reading of the first weights gives it, is still open.

All overlaps are correlations of the winners among waves 1 to 47, mean ± standard error over starts. Frequency 48 is left out: it wins in 104 of 200 networks whatever the start, the others in 17 to 36
(as even as chance: chi-square 38 on 46 degrees of freedom). It adds up to 0.05 to unrelated networks. Tables also give the winners with 48, and the units' strengths without a threshold.

## Derived

- **An overlap is a share of variance.** Let y be the outcome of a wave and S a part of the first weights. Two networks that share S alone have the covariance Var E[y | S]. The three parts are independent
  draws, so these values for the seven sets of parts split the start's into four effects that only sets have, and three single ones. (Correlations are taken within a network and averaged, so this holds about, not exactly.)
- **The matrices alone must give 0.** Relabelling x to x^m keeps the task and the law of the table and of a random half, so for given matrices all frequencies with the same greatest common divisor with 96 win equally
  often. The measured 0.005 ± 0.020 agrees; it is no finding of its own.
- **A correlation with the winners must be squared before it is set against an overlap.** Var E[y | T] ≥ corr(y, s)² Var y for any score s of the table T (Cauchy-Schwarz). Picking the longest waves gives a correlation of 0.394 ± 0.014 with the winners
  (200 networks), squared 0.155. So "the powers name 43 to 47% of the winners" and "a table hands on a quarter" never contradicted each other. A theorem: measuring that the bound holds tests nothing.
- **Hidden score.** Let the score be Gaussian with variance 1, and let 12% of the waves pass the cut. Two networks whose scores have the correlation ρ then overlap by
  `(P(both pass) - 0.12²) / (0.12 · 0.88)`, which bends: ρ = 0.45 gives 0.23, ρ = 0.98 gives 0.84 (`src/race_causes/score.rs`). ρ of independent parts add up.

## Measured: what each part hands on

Whole table (9312 cells, so that no choice of cells interferes), 24 starts, 3000 updates. No pair shares its batch order. In brackets unrelated pairs.

| shared | winners, with 48 | winners 1 to 47 | strengths 1 to 47 |
|---|---|---|---|
| the whole start | 0.837 ± 0.021 (0.01) | 0.839 ± 0.022 (-0.01) | 0.916 ± 0.014 (-0.01) |
| the table | 0.249 ± 0.036 (0.02) | 0.232 ± 0.039 (-0.01) | 0.243 ± 0.049 (-0.01) |
| the powers | 0.285 ± 0.042 (0.04) | 0.278 ± 0.045 (0.00) | 0.298 ± 0.043 (0.00) |
| the directions | 0.005 ± 0.026 (0.01) | -0.030 ± 0.022 (-0.01) | -0.034 ± 0.026 (-0.01) |
| the matrices | 0.000 ± 0.026 (0.03) | -0.036 ± 0.022 (0.00) | -0.045 ± 0.022 (0.00) |
| powers and matrices | 0.248 ± 0.032 (0.04) | 0.219 ± 0.032 (-0.01) | 0.260 ± 0.046 (-0.01) |
| directions and matrices | 0.251 ± 0.038 (0.03) | 0.232 ± 0.042 (0.01) | 0.295 ± 0.041 (0.00) |

Half of the table. The networks compared share neither half nor batches, but for the row marked *.

| shared | networks | winners, with 48 | winners 1 to 47 | strengths 1 to 47 |
|---|---|---|---|---|
| the whole start | 24 | 0.564 ± 0.042 (0.04) | 0.545 ± 0.041 (0.00) | 0.619 ± 0.040 (0.00) |
| the table, here and in the review | 52 | 0.263 ± 0.028 (0.04) | 0.225 ± 0.029 (0.00) | 0.283 ± 0.031 (0.00) |
| the table, half and batches * | 24 | 0.240 ± 0.051 (0.05) | 0.193 ± 0.052 (0.00) | 0.214 ± 0.050 (0.00) |
| the matrices | 51 | 0.046 ± 0.019 (0.04) | 0.005 ± 0.020 (0.00) | 0.027 ± 0.026 (0.00) |
| directions and matrices | 24 | | 0.160 ± 0.041 (0.00) | |
| review: the powers, half and batches * | 28 | 0.236 ± 0.038 (0.04) | 0.213 ± 0.039 (0.00) | 0.232 ± 0.042 (0.00) |
| review: the table of the same 28, half and batches * | 28 | 0.288 ± 0.035 (0.04) | 0.259 ± 0.036 (0.00) | 0.328 ± 0.040 (0.00) |
| review: the directions | 28 | 0.034 ± 0.034 (0.04) | 0.019 ± 0.032 (0.00) | 0.025 ± 0.029 (0.00) |

(28 of the 52 tables, the reviewer's, share half and batches too; of the 51 matrices none do. The reviewer's networks are read here with this track's own reader.)

**The table is its powers.** The table less the powers, start by start: -0.05 ± 0.06 on the whole table. A second way: the chance to win against the power of a wave, in 12 bins, fitted on networks 1053 to 1200, explains
0.237 ± 0.020 of the winners' variance in networks 1001 to 1052, and leaves of what a table hands on 0.010 ± 0.024 on halves (52 tables) and 0.022 ± 0.031 on the whole table. For strengths it leaves 0.044 ± 0.025 and
0.021 ± 0.039. So up to about 0.08, a third of the table's part, is not excluded, and nothing beyond the powers is shown.

**The powers act.** In the `fit` networks the powers of the stranger explain 0.232 ± 0.040 of the variance, and the powers that these directions had before foretell worse than nothing (-0.21 ± 0.03).

**The start less the table**, start by start, 24 starts: 0.61 ± 0.05 on the whole table (0.59 with 48, 0.67 for strengths). This is not "the fit": the fit by itself hands on 0.23, and 0.37 ± 0.07 shows only when powers,
directions and matrices are all there. The hidden score says why.

## The hidden score

Winning against the power of a wave, networks 1053 to 1200, z the power in standard deviations within its network. The line is `P(win) = Φ(-1.54 + 0.84 z)`, two fitted numbers
(415 more waves lie below z = -1.5; none of them wins, the line expects 0.6):

| z | -1.2 | -0.7 | -0.2 | 0.3 | 0.7 | 1.2 | 1.7 | 2.2 | 2.7 | 3.4 |
|---|---|---|---|---|---|---|---|---|---|---|
| waves | 713 | 1134 | 1327 | 1242 | 1010 | 618 | 304 | 144 | 33 | 16 |
| win, % | 0.4 | 2.2 | 4.4 | 9.2 | 17.3 | 30.4 | 43.8 | 66.7 | 81.8 | 93.8 |
| the line, % | 0.5 | 1.6 | 4.2 | 9.3 | 18.1 | 30.6 | 46.5 | 62.4 | 77.3 | 89.4 |

So a wave wins when `0.84 z + (a normal variable of variance 1)` passes 1.54: the powers are 0.84² / (1 + 0.84²) = 0.415 of the score. The overlaps, turned into shares of the score (errors from 2000 redraws of the starts):

| | overlap | share of the score |
|---|---|---|
| whole table: the start | 0.839 ± 0.022 | 0.977 ± 0.006 |
| the powers (mean of the powers' and the table's networks) | 0.255 ± 0.031 | 0.491 ± 0.044 |
| the fit | 0.232 ± 0.042 | 0.457 ± 0.064 |
| start less powers less fit | | 0.029 ± 0.061 |
| half: the start | 0.545 ± 0.041 | 0.816 ± 0.034 |
| the table | 0.225 ± 0.029 | 0.446 ± 0.043 |
| the fit, trained after the forecast | 0.160 ± 0.041 | 0.339 ± 0.071 |
| start less table less fit | 0.160 ± 0.060 | 0.031 ± 0.087 |

In overlaps the two parts miss the start by 0.16 ± 0.06 on the half and by 0.35 ± 0.06 on the whole table; in shares of the score they add up on both.

More forecasts of the same model, for networks that `equations` had trained (starts 1121 to 1140; all 47 powers made equal, or shuffled; half and batches of `untouched`). They were computed after I had seen that track's own rank
correlations for these networks, so they are weaker evidence than the half:

| pair | forecast | measured, 20 starts |
|---|---|---|
| untouched, original (another half) | 0.545 | 0.555 ± 0.036 |
| equal, untouched | 0.486 | 0.480 ± 0.041 |
| equal, original | 0.278 | 0.306 ± 0.035 |
| shuffled, original | 0.196 | 0.211 ± 0.040 |
| shuffled, untouched | 0.323 | 0.297 ± 0.037 |
| shuffled, equal | 0.486 | 0.385 ± 0.039 |

The last is 2.6 errors low. `equations` finds the same kind of miss in its own measure: networks on one half with different powers agree less than a sum allows. So the noise of a half is not quite a separate summand;
it depends a little on the powers it meets.

## Predictions

First design, before its 96 networks: table alone 0.10 to 0.25 on the half and 0.15 to 0.35 on the whole table: 0.24 and 0.25, yes. The 16 starts not known from `causes` gave 0.29, above the range. That the table's part grows with the
start's: **no**. The matrices alone near 0: yes, but this is derived. Foretelling in mixed networks as in plain ones: tests nothing (below).

Second design (`bb6980b6e`, before its 64 networks), overlaps without 48:

| | expected | measured | |
|---|---|---|---|
| start alone, 24 starts | 0.80 ± 0.05; strengths 0.90 | 0.84; 0.92 | yes |
| powers alone | 0.13 to 0.29, within two errors of the table | 0.28, table 0.23 | yes |
| directions alone, matrices alone | 0 ± 0.06 | -0.03, -0.04 | yes |
| directions and matrices | 0.45 to 0.65; below 0.35 "the choice would need all three at once" | 0.23 | **no** |
| powers and matrices no more than powers, within 0.08 | | 0.22 against 0.28 | yes |
| directions × matrices holds the rest, other interactions below 0.12 | 0.45 to 0.65 | 0.30 ± 0.04, and 0.37 ± 0.07 for all three | **no** |
| a rule from the powers leaves less than 0.08 of the table's part | | 0.010 ± 0.024 | yes |

Third design (`db4745fe5`, before its 24 networks): the fit on a half 0.18 ± 0.03 by the hidden score, 0.32 by adding overlaps: 0.160 ± 0.041, the score. The stranger's powers in them 0.21 ± 0.05: 0.285 ± 0.043, above, by 1.5 errors.

## Withdrawn after the review

- *"The strengths of its waves are at least half of the table's quarter."* True as a bound and misleading: they are nearly all of it. The gap between 0.24 and 0.14 came from the crude pick and from 48.
- *"About 0.6 is in how the table and the matrices fit together."* The reviewer was right that it set 8 starts against 24, and asked for 16 more networks. On the same 24 starts the difference is 0.59 ± 0.05 (0.61 without 48), so the
  number stays and the reviewer's 0.54 ± 0.06 (8 starts) is replaced. The reading of it does not stay: by itself the fit hands on 0.23.
- *"In mixed networks the lengths foretell worse on the whole table" (0.36 against 0.46).* A plain network's table and matrices are independent draws too, so both have the same expectation. The difference is 0.09 ± 0.05: chance. Pooled:
  0.372 ± 0.027 on the half, 0.409 ± 0.025 on the whole table, 0.394 ± 0.014 in 200 networks of `seeds`. That the other start's table foretells nothing is true by construction as well.
- *"The overlap is not below the square of the simple pick"* as a prediction: a theorem.
- *"Naming 43% of the winners and handing on a seventh of the choice are the same fact."* The powers explain 0.24 ± 0.02 of who wins, and a table hands on 0.225 ± 0.029. These are the same fact.
- *"A wave made 10% stronger wins 53% of the time"* and *"the one cause that can be named"*: `planting` now has 30 of 64 (47%, 16 networks), and 39 of 64 for the units' readings raised by half, against 7 of 64 untouched. Taken from its
  notes, not rerun. The powers are the strongest named cause, not the only one.
- *"The 8 repeated runs have the same winners"* holds on the half. On the whole table start 1001 differs from its repeat in one wave, 46, near the 5% cut (units' strength 1.73 against 1.94).

One point of the review is not followed: it adds "what the start decides beyond the powers" as a difference of overlaps (0.33 and 0.61) and places all of it in directions with matrices. Changing the powers alone takes away about
half of that on the half and more than half on the whole table, so the difference does not measure the fit.

## Limits

One shape and recipe, 300 epochs. The new networks of the whole table share one order of cells for each batch seed; those of the half share half 101. Neighbours in the ring of starts share matrices, so the 24 pairs of the table's networks are
not fully independent. The hidden score assumes Gaussian parts and one cut for all networks; it is a description of who wins, not a mechanism, and does not say when in training the parts are summed. Networks with foreign powers have
powers and directions that never met in a draw; both are typical by themselves. The row powers were made equal to the target within 1e-5; the row of 0 is untouched.

## Commands

B is the built binary, run in `experiments/capri_micro_v2`, everything through the queues. `gpu-slot`: 88 new networks, 3.4 s each when the card is free, 12 minutes beside other work.

    B causes train swap runs/race/swap/runs ; B causes read runs/race/swap/all.csv runs/race/swap/runs
    B causes train swap-powers runs/race/swap/power-runs ; B causes train swap-half runs/race/swap/power-runs
    B causes read runs/race/swap/powers.csv runs/race/swap/power-runs
    B waves 128 1 128 runs/race/swap/census.csv runs/race/seeds/ckpt/*/e00300.bin --bound 6
    B waves 128 1 128 runs/race/swap/review-table.csv runs/race/review-swap/nets/table/ckpt/*/e00300.bin --bound 6     # and review-power.csv
    (head -1 runs/race/causes/all-two.csv; grep '^whole-table-order/' runs/race/causes/all-two.csv) > runs/race/swap/whole-table-order.csv
    cp runs/race/equations/arms-equal.csv runs/race/swap/equal.csv                                                     # and untouched, shuffled
    B causes swap runs/race/swap          # every table above
    cargo test --release race_causes      # 16 tests
