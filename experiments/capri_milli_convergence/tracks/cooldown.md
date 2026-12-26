# Track cooldown: what the falling rate of the last updates does

## Question

All ten recorded networks answer every seen triple right after their last update, 441,047. After 400,000 updates the same ten
have between 5 and 6,164 of the 451,632 seen triples wrong ([`stays-right`](stays-right.md)). The recorded schedule holds the rate
at 0.01 up to update 396,942 and then lowers it to 0 along a cosine. Can the falling rate alone do this? And how many wrong
triples does a model of it foretell from the weights after 400,000 updates?

## The model

One direction of the weights near a minimum, with the noise of the batches kept. `place` is the distance from the minimum. A batch
gives there the slope `bend · place + spread / √batch · draw`, where `draw` has mean 0 and variance 1. AdamW divides it by the root of its
second moment and adds the decay:

```text
place ← place − rate · (decay · place + (bend · place + spread / √batch · draw) / root)
```

So an update takes the share `rate · pull` of the distance away, `pull = decay + bend / root`, and kicks the place by `rate · kick`,
`kick = spread / √batch / root`. The mean square of the distance follows

```text
square ← (1 − rate · pull)² · square + (rate · kick)²
```

At a constant rate it rests near `kick² · rate / (2 · pull)`. So a lower rate means a smaller spread, if the place has the time to
follow.

A seen triple has a margin, the score of its answer less the largest other score. In the model it is `margin + place`, with a `margin` at the
minimum that the noise does not change, and the answer is wrong when the sum is not positive.

**Put in by hand:**

- the minimum stays where it is, though the decay pulls towards 0 and the balance of the two pulls moves with the root;
- the root is fixed before the batch is drawn, where that of AdamW holds the slope of the update itself with the share 0.02;
- no momentum;
- for the chances, normal draws with one pull and one kick for each triple.

## What is proved

In [`src/Transformer/TwoBases/Cooldown`](../../../src/Transformer/TwoBases/Cooldown.lean). `length` is the number of updates of the
cooldown, `peak` the rate before it.

| Theorem | In words |
| --- | --- |
| `IsBowlRun.rest_le_mean_sq` | the mean square is never below `lowKick² · rate / (2 · highPull)`, for the rate of the last update |
| `IsBowlRun.mean_sq_le_rest` | it is at most `highKick² · rate / (lowPull · (1 − lowPull · peak))` until `left` updates before the end, for any `left` in the last quarter with `length² ≤ lowPull · peak · left³` |
| `IsBowlRun.mean_sq_end_le`, `IsBowlRun.le_mean_sq_end` | after the last update it is between a quarter of and five times `kick² · peak · (stall / length)² / pull`, where `stall³ · pull · peak = length²` |
| `half_le_meanSquare_end` | if `pull · peak · length ≤ 0.3`, at least half of the mean square is still there at the end |
| `IsBowlRun.far_le` | the chance to be `margin` away is at most `2 · exp(−margin² / (2 · square))` |
| `IsNormalRun.wrong_eq` | for normal draws a triple is wrong with the probability `tail(margin / √square)`, exactly |
| `card_wrong_mem` | if every mean square falls by at most the factor `scale²`, a mean number of `wrong` among `N` falls to at least `N / 2 · (2 · wrong / N)^(scale²)` and at most `wrong` |
| `count_alone_does_not_tell` | two sets of margins have the same mean number of wrong answers before; after the spreads have fallen one has all but one of them still, and the other has as many as margins that are all alike give |
| `recipe_fall` | with the numbers of the recipe and a pull between 3/4 and 30 the mean square falls from the weights after 400,000 updates to the last ones by a factor between 4.6 and 3,200 |
| `recipe_wrong_file`, `recipe_wrong_end`, `constant_wrong` | if every margin is 3.5 spreads, between 100 and 1,000 of 451,632 triples are wrong on the mean after 400,000 updates, and with a probability of at most 10⁻⁶ any is wrong after the last; at the constant rate the number stays |

The first three are for a loss that need not be a parabola, a root that may swing, and any fresh and bounded noise. The distance between
their two sides is that of the pulls and kicks.

### The end of the cooldown

`left` updates before the end the rate is about `peak · (π/2 · left / length)²`. An update lowers it by the share `2 / left`, and a place can follow at the
share `rate · pull`. The two are equal at `left³ ≈ length² / (peak · pull)`, up to a number near 1. From there on the place stays where it is.
So the rates of the last updates, which go to 0, do not count: the spread that is left is that of the rate `stall` updates before the end.

| Pull | Updates before the end at which it stops to follow (`stall`) | Mean square at the end over that after 400,000 updates | The same for the distance |
| ---: | ---: | ---: | ---: |
| 0.01, the decay alone | 26,900 | 0.48 | 0.69 |
| 0.1 | 12,500 | 0.124 | 0.35 |
| 1 | 5,800 | 0.028 | 0.17 |
| 3 | 4,000 | 0.013 | 0.11 |
| 10.8 | 2,600 | 0.0054 | 0.07 |

(From the recursion, with the recorded rates; `stall` for the first two rows is above a fifth of the cooldown, where the theorem does not speak.)

### The number of wrong answers

If all margins are alike in units of their spreads, the number after 400,000 updates gives this one height, and with it the number at any later update.
The lower bound of `card_wrong_mem` is close to that. But the bound from above is the number itself, and `count_alone_does_not_tell` shows that nothing
better holds: a triple whose margin at the minimum is 0 stays wrong half of the time at every spread. **So the number after 400,000 updates alone does not tell the last number.**
What it tells is how small the last number can be.

## What the weights after 400,000 updates say

[`cooldown`](../cooldown) reads the weight files in binary64 on the processor:

```sh
cd experiments/capri_milli_convergence/cooldown
cargo test --release
cargo run --release -- read THREADS 400000 RUN...
cargo run --release -- foretell WRONG:PULL...
cargo run --release -- drop THREADS RUN 300 1000 1 0.1 0.01
```

**The linear theory.** Take the network as linear in its weights near the file. The gradients of the loss at single seen triples give the root of each
weight, the kick of each margin at an update, and the bend of the loss (the triples with the largest residuals, 40,000 at most, which hold 0.91 to 0.99 of all of
them; the bend for two classes, the answer and the rest). So each margin gets a pull and, at rest, a spread. Middle values of 64 margins drawn at random:

| Seed | Wrong | Mean margin | Scatter of the margins | Pull | Spread by the theory | Wrong by the theory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 111 | 11.7 | 2.4 | 1.3 | 6.3 | 18,000 |
| 1 | 305 | 12.1 | 3.2 | 4.4 | 5.4 | 12,100 |
| 2 | 1,536 | 9.0 | 2.7 | 10.8 | 4.2 | not in yet |
| 3 | 5 | not in yet | not in yet | 2.4 | 4.1 | not in yet |
| 4 | 661 | 11.7 | 3.2 | 1.8 | 6.2 | 20,300 |
| 5 | 6,164 | 7.3 | 2.9 | 11.5 | 4.2 | 33,000 |
| 6 | 168 | 11.9 | 2.8 | 1.7 | 5.8 | not in yet |
| 7 | 4,711 | 8.0 | 3.1 | 12.4 | 4.6 | 32,300 |
| 8 | 354 | 12.3 | 3.1 | 2.0 | 6.8 | 22,500 |
| 9 | 338 | 9.8 | 2.0 | 1.6 | 5.2 | not in yet |

The last column is the mean number of wrong triples if the margins of the file were those at the minimum and each had the spread of the theory. **So the theory
is refuted at 400,000 updates already**: it foretells far more wrong triples than there are, and spreads larger than the scatter of all margins of one file. What I keep of it
below are the pulls, the ratio of its bend and its roots.

## The forecast

Written on 2026-12-26 before I read any file or any line of a log from after update 400,000 with a program of this track.

**What I knew.** [`stays-right`](stays-right.md) had told me that no seen triple is wrong after the last update in any of the ten, the losses and the penalties
of the last files, and that the last wrong answer in the reports of the logs, which score 16,384 seen triples every 250 updates, comes after
427,250 to 433,250 updates. So the forecast of the last number is no blind one, and I know of B below that it will fail.

**A. The last number.** With the pulls of the table and margins that are all alike, the mean number of wrong triples after 441,047 updates is below 10⁻⁹⁰ for each seed. By
`card_wrong_mem` it is between about that and the number after 400,000 updates.

**B. The reports in between.** For margins that are all alike:

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fewer than one of 16,384 wrong on the mean from update (thousands) | 409.5 | 413.5 | 419 | 400 | 416.5 | 423.8 | 411.3 | 422.8 | 414.3 | 414 |

If the last wrong answers come later, the margins are not alike: some triples are nearer to being wrong at the minimum than the others, by more than a common spread explains.

**C. The weights.** The weights themselves are the one place where a spread can be read from a file. If a matrix were nothing but the noise of the steps against the
decay (pull 0.01, minimum at 0), its mean square would fall to 0.48 of that after 400,000 updates, and the correlation of its numbers in the two files would
be 0.22. For a matrix that sits at a minimum far from 0 the correlation is near 1.

**D. A sudden drop.** The test that can be done with everything else held. From the weights after 400,000 updates I train on, on the processor, with empty moments and new
batches: 300 updates at the rate 0.0099 that they had, then from there 1,000 updates at this rate, at a tenth and at a hundredth of it, with the same batches in all
three. Every 50 updates a fixed eleventh of the seen triples, 41,058, is scored. The model says for margins that are all alike:

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Updates until fewer than one is wrong on the mean, a tenth | 140 | 63 | 45 | 0 | 209 | 66 | 128 | 56 | 144 | 174 |
| The same, a hundredth | 1,244 | 555 | 386 | 0 | 1,825 | 547 | 1,140 | 469 | 1,271 | 1,530 |

1. At the full rate the wrong answers stay: their number over the last 500 updates, summed over the seeds, is within a factor of 5 of the 1,300 or so that the files have among these
   triples.
2. At a tenth it is at most a hundredth of that at the full rate, over the same updates.
3. At a hundredth the wrong answers go *later* than at a tenth, though the noise is ten times smaller: the weights need `1 / (rate · pull)` updates. This is what tells
   the model from the simple view that less noise means fewer errors at once.

**E. The scatter of the margins, written after I had seen the last files of seeds 0 and 1 and before those of the others.** The scatter of all margins of a file, the
root of their mean squared distance from their mean, was meant for a check only. In the last files it had fallen from 2.42 to 0.38 (seed 0) and from 3.19 to 0.32
(seed 1): its square to 0.025 and 0.010 of what it was. The recursion with the pulls of the table, 1.26 and 4.38, gives 0.024 and 0.010. If that is no accident, the last scatter of the other
seeds is, within a factor of 1.5:

| Seed | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean square, last over first | 0.0054 | 0.015 | 0.019 | 0.0052 | 0.020 | 0.0049 | 0.017 | 0.020 |
| Scatter after 400,000 updates | 2.67 | 2.29 | 3.22 | 2.85 | 2.79 | 3.05 | 3.13 | 2.03 |
| Last scatter, foretold | 0.20 | 0.28 | 0.44 | 0.21 | 0.39 | 0.21 | 0.41 | 0.29 |
