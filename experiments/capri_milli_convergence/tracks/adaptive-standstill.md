# Track adaptive-standstill: a slope hidden in the noise of the batches

## Question

The score of the networks of [`capri_milli_mixed`](../../capri_milli_mixed) stays at 2/97 for 11,500 to 37,250 updates. The
first round of the study showed that a small slope alone does not make a rule wait that divides by the slope
([`Standstill/UnitSpeed`](../../../src/Transformer/TwoBases/Standstill/UnitSpeed.lean)). AdamW divides by the root of the
second moment, and the noise of the batches fills that moment. How long does a mode of the loss wait whose mean slope is
far below this noise, and when does it never leave?

## The model

Weights whose scale the scores do not see, and one direction among them, the *mode*, along which the loss bends down. Written
for one weight on average:

- the batch gives along the mode `signal · share + noise / √batch · draw`, where `share` is the weight along the mode over
  the root mean square of the weights, and `draw` has mean 0 and variance 1;
- AdamW divides this by its root mean square, which is `noise / √batch` as long as the signal is small beside it, multiplies
  the weights by `1 − rate · decay`, and adds `rate` times the quotient;
- so each step has the mean square `rate²`, and the size of the weights comes to rest at `rate / √(1 − shrink²)`, with
  `shrink = 1 − rate · decay` ([`WeightSize`](../../../src/Transformer/TwoBases/WeightSize.lean)).

With `clearness = signal · √batch / noise` and `turn = √(1 − shrink²)`, about `√(2 · rate · decay)`, the share then follows

```text
share ← (shrink + clearness · turn) · share + turn · draw
```

Without a signal its mean square is 1, that of any direction. It grows out of this if and only if
`clearness > √(q / (2 − q))`, `q = rate · decay`. The mode is *left* when the share reaches half of the length of all the
weights that carry it. Momentum and the running mean of the second moment are left out.

[`adaptive_standstill`](../adaptive_standstill) draws this, with the size of the weights as it moves in the warmup and the
cooldown, for one mode in the 16,384 weights of one matrix, 1,000 runs for each line:

```sh
cd experiments/capri_milli_convergence/adaptive_standstill
cargo run --release -- scan 0.01 0.01 2048 4410 441047          # finds the clearness
cargo run --release -- 0.02136 0.01 0.01 2048 1000 100000       # CLEARNESS RATE DECAY BATCH WARMUP UPDATES
```

## What it foretells

Written before I read the notes of the tracks `standstill`, `warmup` and `batch-noise`. I knew the ten seeds in `task.md`
and the README of `capri_milli_v3`.

One number is fitted. The mean of the ten first reports above 4% is 20,850 updates, and this gives the clearness 0.0214 at
2,048 windows. The spread was not fitted: it comes out as 5,400 updates, and the ten seeds have 6,600.

All other settings are those of the ten seeds, rate 0.01, decay 0.01, batch 2,048, a warmup of 4,410 of 441,047 updates.

| Changed | Time to leave, 10%, 50% and 90% of the runs |
| --- | --- |
| nothing | 15,300, 19,700, 27,600 |
| batch 8,192 | 4,800, 6,100, 8,800 |
| batch 1,024 | 29,000, 37,000, 53,000 |
| batch 512 | 62,000, 80,000, 109,000 |
| batch 256 | 26% leave before the cooldown at 397,000 |
| batch 128 | none leaves |
| all 451,632 seen triples in each batch | 980, 1,100, 1,300 |
| rate 0.003 | 18,600, 24,600, 35,600 |
| rate 0.03 | 15,200, 18,900, 26,600 |
| rate 0.1, or decay 0.1 | none before the cooldown, 93% in it |
| decay 0 | 17,500, 24,100, 39,800 |
| decay 0.001 | 17,200, 23,300, 36,700 |
| decay 0.03 | 15,300, 19,200, 26,200 |
| warmup 1,000, run of 100,000 updates | 15,100, 19,400, 27,300, and all leave |
| warmup 4,410, run of 100,000 updates | 15,300, 19,700, 27,600, and all leave |

In words:

1. **The batch decides.** Four times the batch makes the standstill three times shorter, and at a sixteenth it does not end.
2. **The rate and the decay count only as their product**, once the weights have the size that belongs to it, and between a
   tenth and three times the recipe's product they hardly count: the median stays between 18,000 and 25,000. At ten times the
   product the run never leaves at the peak rate, and leaves when the cooldown makes the steps smaller.
3. **The warmup does not count.** Hypothesis C of `task.md` is false in this model.
4. **During the standstill the mode grows by a constant factor**, twofold in 3,400 updates. What the loss is below its level
   at the standstill goes with the square, twofold in 1,700 updates, long before the score moves.

**Already at odds with the model** are the 21 runs of `capri_milli_v3`: 20 of them stay at the rate 0.01 for the 90,000
updates before the cooldown, where the model lets all leave, and seven of seven leave at 0.003 after 12,000 to 23,000 updates,
where it asks for 17,900 to 34,900. One clearness for both rates would have to lie just at the threshold of 0.01, and then
the way from the size of any direction to half of all weights would be far too long for the runs at 0.003. If the model holds
for the ten seeds, something else holds the runs of `capri_milli_v3`.

A mode of the third order, whose signal goes with the square of the share, does no better with one mode. With the same mean
time (clearness 0.881 at the share of all weights) 10% of the runs leave before 5,600 updates and 10% after 42,900, a spread of
17,600 where the ten seeds have 6,600.

## What is proved of the model

In [`src/Transformer/TwoBases/AdaptiveStandstill`](../../../src/Transformer/TwoBases/AdaptiveStandstill.lean), for one mode, a noise
of the windows that is fresh, bounded and of the variance 1, and one root of the second moment that is fixed before the batch
is drawn. `q = rate · decay`, `clearness = signal · √batch / spread`, and the size of the weights is at rest except where a
schedule is named.

| Theorem | In words |
| --- | --- |
| `one_lt_restGrowth_iff`, `restGrowth_lt_one_iff` | the mode grows if and only if `q / (2 − q) < batch · (signal / spread)²`, and shrinks if and only if the opposite holds |
| `standstill_lasts` | above the threshold the probability to have left by update `t` is at most `growth^(2t) · (start² + seed) / (finish² + seed)` |
| `standstill_ends` | with a signal that keeps above the threshold, the mean time to leave is at most `8/7 · (log((seed + reach²) / (seed + near²)) + 9) / (growth² − 1)`, from every start |
| `standstill_stays` | below the threshold the probability to have left by update `t` is at most `t` times a number that falls exponentially with `finish²` |
| `windows_needed` | for every schedule of rates, every decay and every batch: up to a logarithm no run leaves before `(spread / signal)²` windows |
| `high_order_stays` | a mode whose signal goes with a power of the share: the time to pass a share at which it is still below the threshold is at least exponential in the same way |
| `one_lt_momentumGrowth_iff` | momentum does not move the threshold |

With the numbers of the recipe, the clearness 0.02136, a coin for the noise of each window, a start at the share 1 and the end at 64:
half of the runs or more have not left by update 17,800 (`recipe_lasts`), the mean time is at most 46,000 updates (`recipe_ends`), and
at the decay 0.1 a run has left by update 441,047 with a probability of at most 10⁻¹³ (`recipe_stays`, at a constant rate).
The program puts the median at 19,700, so the lower bound is near and the upper one 2.2 times too high.

`windows_needed` is a weak bound when a single step is long against the weights: its logarithm depends on the longest step.

**Put in by hand:** the law of the size, which holds for steps at a right angle to the weights; one root for the whole mode, where AdamW has
one for each weight; and that the slope of the update itself does not go into this root. The theorems say nothing about a network
until its signal and its noise are measured.

## Against the notes of the other tracks

Read after the predictions above were committed (`7ff2a3480`) and after the theorems were proved. The numbers are from the pages
`standstill.md`, `warmup.md` and `batch-noise.md` of those tracks and from the logs in `../../capri_milli_mixed/runs/why`, as they
stood then, with *left* at the first report above 4%. The last two rows were computed after I had read that these runs stood or left.

| What | The model | Recorded |
| --- | --- | --- |
| recipe, 32 seeds that the fit has not seen (100 to 131) | 10%, 50%, 90% at 15,300, 19,700, 27,600; mean 20,800, spread 5,400 | 14,750, 17,875, 26,500; mean 19,800, spread 5,500 |
| warmup 1,000 | as with 4,410 | 5 of 5 leave, at 12,250 to 29,000 |
| warmup 1 (computed afterwards: 14,800, 19,100, 27,700) | as with 4,410 | 4 of 4 leave, at 14,750 to 25,500 |
| 512 windows, up to 60,000 | 7% have left | 0 of 6 |
| decay 0.1 | none before the cooldown, 93% in it | 0 of 5 before it, 3 of 5 in it |
| the weights at rest | `√(rate / (2 · decay)) = 0.707` for each | 0.70 |
| rate 0.003, decay 0.1 (computed afterwards) | 16,100, 20,000, 27,300 | 10 of 10 leave, later: 21,000 to 61,500, by the mark of 10% |
| a random walk of 0.5, 1 and 3 times the steps' variance added from 7,500 on (computed afterwards: argument `WALK`) | by 30,000: median wait 1.4 times as long; 32% left; none | 6 of 6 leave, 1.3 times as long; 0 of 6; 0 of 6 |

**What held.** The times and the spread of 32 new seeds come out right with one number fitted. That runs with 512 windows stand up to 60,000
fits too, but it would also fit a model in which they stand for ever. The warmup does not count, and hypothesis C failed on nine
seeds of nine. The track `batch-noise` came by itself to the same threshold: its *heat*
`rate · decay / windows` is the left side of `restGrowth_lt_one_iff` over the batch.

**What did not.**

1. *The threshold is nearer than the fit says.* The fit puts it at 9 times the recipe's heat. As much wear again as the recipe has keeps six runs
   of six at the standstill up to 30,000, with a lift of the answer by `x` below 0.003 there, where the runs without it leave at 0.6 to 2.4.
   The model lets a third of all runs out by then. For six runs that has a probability of 0.1, and more for these six, which were chosen
   because they leave late. So it is a hint and no refutation. The late runs at the rate 0.003 and the decay 0.1, at 3 times the heat,
   point the same way.
2. *The growth is not by one factor.* The part of the state at `c` that hangs on `a` and `b` together does grow about three times in 2,500
   updates, and the model has 2.75 for the square of its share. But that is mostly memory of single triples. The use of `x` that carries over to other triples stays at the
   level of chance until 2,500 to 7,500 updates before the exit and then grows by 20 to more than 3,000 times in 2,500 updates. So what leaves is not one mode
   that was there from the start with a constant clearness. Something else has to come first. What it is the model does not say.
3. *The clearness hangs on the data.* At the rate and the decay 0.01 seven seeds of eight stand without hidden pairs, all 45 leave with 500 pairs `(x, c)`
   hidden, and hiding them frees three standing networks of three. The 21 runs of `capri_milli_v3` had no hidden pairs. In the words of the model they had a smaller signal,
   and hypothesis C was a wrong reason for a right observation. But a constant signal that stands at 0.01 has a clearness below 0.0071, and
   then no step makes the share grow by more than 2.5 · 10⁻⁵ of itself an update (`shareGrowth_sq_le`), which takes 170,000 updates to the share 64.
   At 0.003 all seven left within 23,000. For those runs the model fails, whatever its one number is.

**Where the two readings part.** Not run when I read the pages. `batch-noise` expects an edge between 3 and 4 times the recipe's heat, this model at 9.

| Runs | `batch-noise` expects | The model |
| --- | --- | --- |
| 1,024 windows, up to 60,000 | at least 4 of 6 leave | 96% leave, half of them by 36,700 |
| decay 0.04, up to 40,000 | at most 1 of 4 leaves | 99% leave, half of them by 20,500 |
| 8,192 windows and decay 0.04, up to 40,000 | at least 3 of 4 leave | all leave, half of them by 5,700 |
| 512 windows and decay 0.0025, up to 120,000 | at least 2 of 3 leave | 94% leave, half of them by 76,900 |
| rate 0.03 and decay 0.03, up to 50,000 (`warmup`) | 0 of 3 leave | none leaves |

`standstill` expects that half the rate from update 7,500 on ends the wait sooner in at least 4 seeds of 6. In the model the growth falls
at once from 2.0 to 1.3 · 10⁻⁴ an update, so it ends later.

The second row of the table decides. If the runs with the decay 0.04 stand, the one mode of this model wears too slowly: its share loses `q = 10⁻⁴` of itself an update,
where `standstill` measured a loss of 0.0017 to 0.0034 an update for the use of `x`, a product of several matrices with a table whose rows have grown alike.
