# Track adaptive-standstill: a slope hidden in the noise of the batches

## In short

In a model of one mode of the loss, the noise of the batches makes AdamW wait. That is proved, with bounds from below and from above. With one
number fitted and another chosen by hand the model gives the times of 32 other seeds of the recipe. **Its own deciding test went against it**: with
four times the decay the runs leave much later than it says, and with half the batch sooner. What holds in the runs is a rule that it shares with other
models: at one `rate · decay / batch` the wait goes about as `1 / (rate · decay)`. So a slope under the noise of the batches is a possible reason
for the wait, and this one mode with a constant signal is not a full account of it.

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

Without a signal its mean square is 1, that of any direction. The factor of the share is above 1 if and only if
`clearness > √(q / (2 − q))`, `q = rate · decay`; below that the share rests at a size that the noise keeps up. The mode is *left* when the share reaches half of the length of all the
weights that carry it. Momentum and the running mean of the second moment are left out.

[`adaptive_standstill`](../adaptive_standstill) draws this, with the size of the weights as it moves in the warmup and the
cooldown, for one mode in the 16,384 weights of one matrix, 1,000 runs for each line:

```sh
cd experiments/capri_milli_convergence/adaptive_standstill
cargo run --release -- scan 0.01 0.01 2048 4410 441047          # finds the clearness
cargo run --release -- 0.02136 0.01 0.01 2048 1000 100000       # CLEARNESS RATE DECAY BATCH WARMUP UPDATES [NAME=NUMBER ...]
```

## What it foretells

Written before I read the notes of the tracks `standstill`, `warmup` and `batch-noise`. I knew the ten seeds in `task.md`
and the README of `capri_milli_v3`.

One number is fitted. The mean of the ten first reports above 4% is 20,850 updates, and this gives the clearness 0.0214 at
2,048 windows. The spread was not fitted: it comes out as 5,400 updates, and the ten seeds have 6,600 (6,400 by the program's own formula; found later).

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

In [`src/Transformer/TwoBases/AdaptiveStandstill`](../../../src/Transformer/TwoBases/AdaptiveStandstill.lean), for one mode and a fresh, bounded
noise of the windows with the variance 1. `q = rate · decay` and `clearness = signal · √batch / spread`. The size of the weights is at rest except
where a schedule is named. Two numbers came in after the second reading. The root may be anything from `low` times the noise of the batch on, as a running mean
of squares swings around that noise. And `wear` is what an update takes from the mode besides what the size of the weights takes; it is 0 in all numbers of this page
unless said otherwise.

| Theorem | In words |
| --- | --- |
| `one_lt_restGrowth_iff`, `restGrowth_lt_one_iff` | with the root equal to the noise of the batch and no added wear, the factor of the share is above 1 if and only if `q / (2 − q) < batch · (signal / spread)²`, and below 1 if and only if the opposite holds. With `wear` the left side is `(q + wear / (1 − wear))² / (q · (2 − q))` |
| `restGrowth_eq_heat` | at one `q / batch` the factor is above 1 by a number that goes as `q`, but for the `2 − q` under a root |
| `standstill_lasts` | if the largest signal over the smallest root has a factor `growth > 1`, the probability to have left by update `t` is at most `growth^(2t) · (start² + seed) / (finish² + seed)` |
| `standstill_ends` | if the smallest signal over the largest root still has one above 1, the mean time to leave is at most `8/7 · (log((seed + reach²) / (seed + near²)) + 9) / (growth² − 1)`, from every start |
| `standstill_stays` | if the largest signal over the smallest root has a factor below 1, the probability to have left by update `t` is at most `2 · t · exp(−(finish − start)² / (2 · rest))`, with `rest` the mean square at which the noise holds the share. It is small only if `finish` is several times `√rest`. Near the threshold `rest` is large and the bound says nothing |
| `tendsto_mean_sq`, `mean_sq_le` | with one factor below 1 and one kick the mean square goes to `kick² / (1 − growth²)`: the share does not die out. With a factor and a kick that change it stays below that number for the largest of both, or below that of the start |
| `windows_needed` | for every schedule of rates: with probability at least `1 − chance` a run has not left while the windows seen times `(signal / spread)²` are at most `low²` times a logarithm. Where the logarithm is not positive this says nothing |
| `high_order_stays` | for a signal that goes with a power of the share: `standstill_stays` up to a share at which the signal is still below the threshold. A barrier only if that share is several times what the noise alone gives |
| `one_lt_momentumGrowth_iff` | for the same shrink and the same pull, momentum does not move the threshold. That the pull at rest is the same with momentum is not proved |

**With the numbers of the recipe**: the clearness 0.02136, a start at the share 1 and the end at 64, a root between 0.98 and 1.021 times the noise, and the signal of
`modeLoss`, the loss of `Slope.lean`, which falls to three quarters on the way.

| Theorem | Bound | The program |
| --- | --- | --- |
| `recipe_lasts` | with probability 1/2 or more a run has not left by update 17,000 | half of the runs by 21,500, 1.5% by 17,000 |
| `warmup_lasts` | with the warmup 13,000 | half by 20,800 |
| `recipe_ends` | the mean time is at most 77,000 updates | 22,900 |
| `recipe_stays` | at the decay 0.1 a run has left by update 441,047 with a probability of at most 10⁻¹³, at a constant rate | none |
| `fourth_order_lasts` | with the signal `0.881 · (share / 128)²` a run has passed the share 9 by update 20,000 with a probability of at most 1/4 | none of 1,000 reaches 64 within 441,047 |

`IsRecipeRun` has the first, the third and the fourth for every noise whose windows reach at most 20 standard deviations, and not for coins only. The program draws normal
numbers and has no swing of the root; the first and the third row are `rest=1 fading=1`, the second `fading=1`, the last `order=4 rest=1` with the clearness 0.881.

A mode of the third order has no such barrier: with the signal `0.881 · share / 128` the factor is above 1 from the share 1.04 on, the size of any
direction, and all runs leave.

**Put in by hand:**

- the law of the size, which holds for steps at a right angle to the weights;
- one root for the whole mode, fixed before the batch is drawn, where AdamW has one for each weight that holds the slope of the update too;
- a noise of one window that stays the same through the whole standstill, and draws that are fresh;
- that the mode lies in the 16,384 weights of one matrix. This is a second number behind the predictions, chosen and not fitted:

| Weights that carry the mode | Clearness fitted to the mean 20,850 | Spread of the times | Threshold, in units of the recipe's `rate · decay` |
| ---: | ---: | ---: | ---: |
| 1,024 | 0.0172 | 7,600 | 6 |
| 16,384 | 0.0214 | 5,400 | 9 |
| 405,664, all | 0.0259 | 4,000 | 13 |

So neither the spread nor the place of the threshold was foretold without a choice. The theorems say nothing about a network until its signal, its noise and its wear are measured.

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
| a random walk of 0.5, 1 and 3 times the steps' variance added from 7,500 on (computed afterwards: `walk=`) | by 30,000: median wait 1.4 times as long; 32% left; none | 6 of 6 leave, 1.3 times as long; 0 of 6; 0 of 6 |

The warmup does not count, and hypothesis C failed on nine seeds of nine. The track `batch-noise` came by itself to a threshold of the same form: its *heat*
`rate · decay / windows` is, up to `2 − q`, the right side of `restGrowth_lt_one_iff` over the batch.

## The deciding test, and what else came in

I had written that the runs at the decay 0.04 with 2,048 windows decide: 99% leave by 40,000 in the model, half of them by 20,500, and `batch-noise` expected
that at most 1 of 4 leaves. **Neither held.** Two of four had left by 40,000, at 31,750 and 34,500. The track `small-model`, which I had not read, had the same
four runs since an hour before, up to 60,000 and equal in every report: a third leaves at 42,500 and one stands. In the model 94% have left by 31,500, so four of four later than that has a
probability of 10⁻⁵. The fitted model is refuted there.

All runs of the network at the rate 0.01 whose rate · decay or batch is not that of the recipe, with 500 hidden pairs. Heat is `rate · decay / batch` in units of the recipe's. The times are in
thousands of updates, from the logs of `batch-noise/standstill` and `small-model/network`. The rows of 8,192 windows, of 512, and those with 1,024 at 0.01 and 2,048 at 0.04 were
foretold in an earlier version of this page; the others were computed when the runs were there. *Wear 1.75* is the same model with a share that loses 1.75 times what the law of the size takes, fitted again to the ten seeds
(clearness 0.0286). The second reader chose this number after seeing the results.

| Windows, decay | Heat | The model: 10%, 50%, 90% | Wear 1.75 | Recorded |
| --- | ---: | --- | --- | --- |
| 8,192, 0.04 | 1 | 4.6, 5.7, 7.6 | 4.3, 5.3, 7.0 | 12 of 12: 4 to 6.25, median 5 |
| 4,096, 0.02 | 1 | 8.1, 10.2, 14.5 | 8.1, 10.0, 13.7 | 8 of 8: 8 to 14, median 9.25 |
| 1,024, 0.005 | 1 | 30.4, 38.6, 55.5 | 31.6, 39.2, 52.6 | 8 of 8: 23 to 53.25, median 33 |
| 512, 0.0025 | 1 | 59.5, 76.9, 110.8 | 62.1, 77.6, 106.9 | 3 of 3: 39, 48, 89.5; seeds chosen because they are quick |
| 2,048, 0.0025 | 1/4 | 16.7, 22.3, 33.9 | 16.5, 20.9, 29.7 | 1 of 4 by 60, at 19.75; the others learn their triples by rote |
| 2,048, 0.005 | 1/2 | 16.1, 21.0, 30.7 | 16.2, 20.3, 28.1 | 4 of 4: 19.5, 20, 25.5, 41.75 |
| 1,024, 0.01 | 2 | 29.1, 36.7, 53.2 | 33.2, 41.5, 55.9 | 6 of 6: 26, 26.5, 27, 27.25, 32, 34.25 |
| 2,048, 0.02 | 2 | 14.9, 18.8, 25.7 | 17.3, 21.1, 28.5 | 4 of 4: 17.5, 19, 23, 31 |
| 2,048, 0.04 | 4 | 16.3, 20.5, 28.3 | 28.8, 37.2, 52.5 | 3 of 4 by 60: 31.75, 34.5, 42.5 |
| 512, 0.01 | 4 | 61.8, 79.7, 109.4 | 111.8, 144.0, 209.1 | 0 of 6 by 60 |

**What held.**

1. *The times of new seeds of the recipe*, with one number fitted and the number of the weights chosen.
2. *The rule of one heat.* Over sixteen times in `rate · decay` the median goes from 5 to 33 thousand updates where the heat is that of the recipe. The
   model gives 5.7 to 38.6 with nothing fitted anew. In the model the reason is `restGrowth_eq_heat`. The rule does not speak for one mode: the track `small-model`
   foretold the same from a product of three parts, and says that any loss with a slope under the draw of the batch would obey it.
3. *A standstill at much heat*: at ten times the decay nothing leaves before the cooldown. That runs with 512 windows stand up to 60,000 would also fit a model in which they stand for ever.

**What did not.**

1. *Decay and batch away from one heat.* At the decay 0.04 the runs leave later than the model says, and with 1,024 windows sooner: four of six before its mark of 10%, which has a
   probability of 4 · 10⁻⁵. One wear more does not repair both. 1.75 fits the decay 0.04, the decay 0.1 and the 512 windows, and puts 1,024 windows still later. 2.5 puts the decay 0.04 at 254,000.
2. *As much wear again as the recipe has* keeps six runs of six at the standstill up to 30,000, with a lift of the answer by `x` below 0.003 there, where the runs without it leave at 0.6 to 2.4.
   The fitted model lets a third of all runs out by then, that with the wear 1.75 46%, so six of six has a probability of 0.1 or 0.03. The six seeds were chosen because they leave late.
3. *The growth is not by one factor.* The part of the state at `c` that hangs on `a` and `b` together does grow about three times in 2,500
   updates, and the model has 2.75 for the square of its share. But that is mostly memory of single triples. The use of `x` that carries over to other triples stays at the
   level of chance until 2,500 to 7,500 updates before the exit and then grows by 20 to more than 3,000 times in 2,500 updates. So what leaves is not one mode
   that was there from the start with a constant clearness. Something else has to come first. What it is the model does not say.
4. *The clearness hangs on the data.* At the rate and the decay 0.01 seven seeds of eight stand without hidden pairs, all 45 leave with 500 pairs `(x, c)`
   hidden, and hiding them frees three standing networks of three. The 21 runs of `capri_milli_v3` had no hidden pairs. In the words of the model they had a smaller signal.
   But no constant signal does what they do. To stand for 90,000 updates at the rate 0.01 is not to stand for ever: with the clearness 0.0085 no run of 1,000 leaves within 100,000 updates in the program, and with
   0.009 5% do. At the rate 0.003 half of the runs with these clearnesses leave by 115,000 and 103,000, and none by 23,000, where all seven recorded ones had left. Those are seven
   activations on one seed. (I had written 170,000 here, from a clearness at the threshold itself.)

`standstill` expects that half the rate from update 7,500 on ends the wait sooner in at least 4 seeds of 6. In the model the growth falls
at once from 2.0 to 1.3 · 10⁻⁴ an update, so it ends later. Not run when I looked.

**What would decide more than another fit**: the signal, the spread and the wear read off the recorded networks. That needs the direction in the weights that raises the use of `x`, and
along it the share, the mean slope over a large fixed set of triples, the spread over single windows, and the loss of the share under random steps. `standstill` measured
one of them for a product of several matrices with a table whose rows have grown alike, a loss of 0.0017 to 0.0034 an update for the use of `x`. The size of the weights alone takes `q = 10⁻⁴`.
