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
