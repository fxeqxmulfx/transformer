# Track `warmup`: which warmups, rates, decays and lengths leave the standstill at all?

## Design of stage 1, before any run

Two recipes at rate 0.01 and decay 0.01 disagree. The *mixed* recipe (`capri_milli_mixed`: warmup 4,410, 500 hidden pairs, SiLU,
441,047 updates) left the standstill on ten seeds of ten. The *v3* recipe (`capri_milli_v3`: warmup 1,000, no hidden pairs, mostly
other activations, 100,000 updates) left it before the cooldown on one seed of 21.

**The length needs no run.** The rate is the peak from the end of the warmup to the cooldown, whatever the length, and the batches
hang on the update alone. So a run of 100,000 updates is, bit for bit, the first 90,000 updates of one of 441,047 with the same
`--warmup`. The length can only act through the 1% that sets the warmup, and through the cooldown. A test of the schedule checks it.

*Leaves* means: the first of two reports in a row (`--hold 0.1 1`) above 10% of the other held-out triples, where a guess gives 2.06%.
*Stands* means: has not left when stopped at update 60,000. In the recorded runs of the mixed recipe the ten seeds pass 10% at 12,750 to
33,250, so 60,000 is 1.8 times the latest. The report's sample is 16,384 triples; its spread at 2% is 0.11 points.

| Arm | Warmup | Hidden pairs | Activation | Seeds |
| --- | ---: | ---: | --- | --- |
| mixed | 4,410 | 500 | SiLU | the cohort, 100–131, not run here |
| `short` | 1,000 | 500 | SiLU | 100–109 |
| `v3-silu` | 1,000 | 0 | SiLU | 100–103 |
| `v3-bounded` | 1,000 | 0 | bounded SiLU | 100–103 |
| `bounded` | 4,410 | 500 | bounded SiLU | 100–103, only if `v3-bounded` stands more often than `v3-silu` |
| `none-hidden` | 4,410 | 0 | SiLU | 100–103, only if `v3-silu` stands more often than `short` |

All with `--trainer fused --layers 4 --batch 2048 --epochs 2000 --rate 1e-2 --decay 1e-2`. A seed has the same first weights and batches in
every arm; with and without hidden pairs the halves differ in the triples that the hiding moves.

**Predictions.**

1. Hypothesis C: at most 3 of the 10 seeds of `short` leave, and at least 9 of the cohort's same ten seeds do.
2. `v3-silu` and `v3-bounded` leave on at most 2 seeds of 8 together.
3. If 1 holds, the hidden pairs and the activation make no difference beyond one seed of four.

If 1 fails, the warmup of 1,000 is not what kept the v3 runs standing, and the arms `v3-*` tell whether anything in this program does.

**Then**, whatever comes: (a) shorter warmups (100, 1) and other rates and decays, to find an edge; (b) what differs in the weights at
updates 250 to 20,000 between a run that stands and one of the same seed that leaves (size of the matrices, dead units, gains, the attention's
weights, the spread of the table's rows); (c) one intervention on the best candidate, with a control that restarts from the same
weights unchanged. The predictions of each are written here before its runs.

## Design of stage 2a, before its runs and before any result of stage 1 (the queue for the card is long)

What the recorded runs of the mixed recipe with warmup 4,410 say when they are counted by *leaves* (first 10% of the other held-out triples,
before the cooldown at 396,942). Nothing here was run for this; the logs are of `runs/hidden-pairs` and `runs/seeds`.

| Rate | Decay | Hidden pairs | Seeds that leave | First 10% at, thousands | `√(2 · rate · decay)` |
| ---: | ---: | ---: | --- | --- | ---: |
| 0.01 | 0 | 0 | 10 of 10 | 11–54.75 | 0 |
| 0.01 | 0 | 500 | 5 of 10, the other five by rote | 14–37 | 0 |
| 0.003 | 0 | 500 | 1 of 5, the other four by rote | 17.25 | 0 |
| 0.01 | 0.01 | 500 | 10 of 10 | 12.75–33.25 | 0.014 |
| 0.003 | 0.1 | 500 | 10 of 10 | 21–61.5 | 0.024 |
| 0.01 | 0.1 | 500 | 0 of 5; three in the cooldown | – | 0.045 |
| 0.01 | 1 | 500 | 0 of 1 | – | 0.14 |

There are two ways not to leave. Without decay a run that fails learns its training triples *by rote*: at update 200,000 seed 0 answers 17% of
them, while its loss on the held-out ones has risen from 4.53 to 5.7. With much decay it *stands*: the loss stays at 4.53, near the 4.517 of
knowing only `a = 0`, for 390,000 updates, and three of five leave once the cooldown has lowered the rate.

A matrix that a norm follows keeps, under a constant rate and decay, a size near which AdamW's step is about `√(2 · rate · decay)` of it (the noise
of a step of size `rate` and the shrink `rate · decay` in balance). **Guess: a run stands when this relative step is above an edge between 0.024
and 0.045, whichever of rate and decay sets it.** All with warmup 4,410, 500 hidden pairs, SiLU, seeds 100–102, stopped at 50,000:

| Arm | Rate | Decay | `√(2 · rate · decay)` | Predicted to leave |
| --- | ---: | ---: | ---: | --- |
| `rate3e-2-decay1e-2` | 0.03 | 0.01 | 0.024 | at least 2 of 3 |
| `rate1e-2-decay3e-2` | 0.01 | 0.03 | 0.024 | at least 2 of 3 |
| `rate3e-2-decay3e-2` | 0.03 | 0.03 | 0.042 | 0 of 3 |

If it is the violence of the start that keeps a run standing and not the balance, the first arm stands too: its rate climbs like that of a
warmup of 1,470 at the rate 0.01.

## What stage 1 gave so far, and the design of stage 2b, before its runs

First 10% of the other held-out triples, thousands of updates; – is a run that stood at 60,000.

| Arm | Warmup | Hidden pairs | Activation | Seed 100 | 101 | 102 | 103 | 104 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| cohort | 4,410 | 500 | SiLU | 32.75 | 28.25 | 17 | 14 | 11.75 |
| `short` | 1,000 | 500 | SiLU | 12.75 | 16 | 29.25 | 27.25 | 21.75 |
| `v3-bounded` | 1,000 | 0 | bounded SiLU | – | – | – | 13.25 | not run |

**Prediction 1 failed: hypothesis C is wrong.** Five seeds of five leave with the warmup of 1,000, where C allowed three of ten. The other five
seeds of `short` were taken off the queue after seeing this. `v3-silu` and stage 2a have not run yet.

What stands is there, in this program too, on three seeds of four of the v3 recipe with the bounded SiLU. The weights of the three
(`why warmup state`) say how: the 97 normed rows of the table have grown alike. The part of their mean square that all rows share is 0.02 at the
start, 0.94 to 0.96 at update 5,000 and 0.98 at 60,000, and of the stream after the last block at `c` only 0.0005 of the mean square of
about 2 still tells one window from another. In the cohort the shared part passes 0.89 to 0.91 at 5,000 and falls again, to 0.88 at
10,000 and 0.60 to 0.79 at 20,000.

**The new guess: it is the hidden pairs.** A hidden pair `(x, c)` is a pair `(c, q)`, `q = x + c`, that never comes in training. So with 500 of
them hidden the network can learn something from `c` alone: which 5% of the answers never follow it. The best guess from `c` falls from
`ln 96 = 4.564` by about `−ln(1 − 500/9409) = 0.055`, with no `a` or `b`. That is a slope at the standstill, and it needs rows of the table that
differ. Without hidden pairs nothing can be had from one input alone but `a = 0`, scores that are all alike are nearly the best ones, and as the rows
are normed and score the answers too, the way to equal scores is equal rows. Then `a` and `b` can no longer be told apart either.
The logs agree: at update 5,000 the training loss is 4.507–4.510 in `short`, 4.522–4.525 in the cohort, 4.531–4.534 in `v3-bounded`.

| Arm | Warmup | Hidden pairs | Activation | Seeds | Stopped at | Predicted |
| --- | ---: | ---: | --- | --- | ---: | --- |
| `v3-silu` (queued) | 1,000 | 0 | SiLU | 100–103 | 60,000 | at most 1 leaves |
| `none-hidden` | 4,410 | 0 | SiLU | 100–103 | 60,000 | at most 1 leaves |
| `bounded-hidden` | 1,000 | 500 | bounded SiLU | 100–103 | 60,000 | at least 3 leave |
| `no-warmup` | 1 | 500 | SiLU | 100–103 | 60,000 | at least 3 leave |
| `switched` | from `v3-bounded` at 60,000, 500 pairs hidden from then on | | | 100–102 | 100,000 | at least 2 leave |
| `continued` | from the same weights, no pair hidden, the same new moments | | | 100–102 | 100,000 | at most 1 leaves |

`switched` against `continued` is the intervention: the same standing weights, and only the training triples differ. If both stand, a collapsed
table is a state that the signal cannot undo; if both leave, the restart does it.

Counted exactly on the triples trained on (`why warmup alone SEED PAIRS...`, seeds 100–102), the answer that can be had from `c` alone, over a
guess among the 96 left, and from `a` alone:

| Hidden pairs `(x, c)` | 0 | 100 | 200 | 500 | 1,000 | 2,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nats from `c` | 0.0052 | 0.016 | 0.026 | 0.059 | 0.116 | 0.241 |
| nats from `a` | 0.0052 | 0.0052 | 0.0052 | 0.0052 | 0.0052 | 0.0052 |

The 0.0052 is the chance of the random half, `96² / (4 · 451,632)`; it does not carry over to the held-out half.

## Design of stage 2c, before its runs

Is it that whole pairs are hidden, or that the hidden pairs tell something of `q` from one input? `--hide-by numerator` hides 500 pairs `(a, c)`:
as many triples, as whole, but every answer still follows every `c`. `--hide-by numerator-answer` hides 500 pairs `(a, q)`, which tells 0.059
nats from `a` alone and nothing from `c`. Both in the recipe of `v3-bounded` (warmup 1,000, bounded SiLU), seeds 100–102, the ones that stand
there with no pair hidden, stopped at 45,000 (every one of the 15 seeds that left so far did by 37,750).

| Arm | Predicted to leave |
| --- | --- |
| `numerator` | at most 1 of 3 |
| `numerator-answer` | at least 2 of 3, less sure: the network must look at `a` first |

To keep the budget, stage 2a loses its seed 102, before any of its runs.

## Design of stage 2d, before its runs: is the table grown alike a trap, or what the lack of a signal leads to?

From the three standing runs of `v3-bounded` at update 60,000, no pair hidden, new moments as in `continued`, to 90,000. `why warmup rows`:
`apart` takes the mean row from every row of the table and brings the table back to its size, so that the 97 rows share nothing; `turned`
puts another direction of the same length in the mean row's place, a larger move that leaves the rows as alike as before.

| Outcome of `apart` | Reading |
| --- | --- |
| at least 2 of 3 leave, and `turned` and `continued` do not | the likeness of the rows is what holds the run, a trap that it fell into at the start |
| at most 1 of 3 leaves, and the rows share 0.9 again within 5,000 updates | the likeness is where training goes without a signal; it is not a trap but a rest |

I expect the second: at most 1 of 3 leaves in each of the two arms.

## What stage 2b gave so far, and two more arms before their runs

First 10% of the other held-out triples, thousands of updates:

| Arm | Seed 100 | 101 | 102 | 103 |
| --- | ---: | ---: | ---: | ---: |
| `bounded-hidden` | 12.5 | 12 | 18.25 | 18 |
| `switched`, after the switch | 10 | 8.25 | 11.75 | |
| `continued`, to 40 after | – | – | – | |

Four of four leave, and the three standing networks all leave once 500 pairs are taken out of what they are trained on, where the
same weights with the same new moments and no pair taken out stand. The shared part of the rows falls from 0.98 to 0.967–0.970 in the first 250
updates after the switch, to 0.95 in 1,000 and 0.90–0.92 in 5,000, and stays at 0.98 in `continued`. On seed 102 every unit of the first
block is `off` or `on` at `c` before the switch and to its leaving: dead units do not hold it.

Two changes to the queue, made after this and before any run of the arms named: `v3-silu`, `none-hidden` and `no-warmup` stop at 45,000, as all 22
seeds that left did so within 37,750; and `turned` runs only if `apart` leaves, as `continued` is a control already.

**`slower`.** Without decay ten of ten seeds left with no hidden pair, and at rate 0.003 all of the v3 runs did. In both the steps are small against the weights. So a
second way out should be open from the same three standing weights: rate 0.003 in place of 0.01, no pair hidden, everything else as in
`continued`. Their matrices keep their size of about 0.65 for a while, so the relative step falls from 0.015 to 0.0045 at once. Predicted: at least
2 of 3 leave by 100,000.

## What stage 2c gave, and the design of stage 2e before its runs

`numerator` 0 of 3 leave; `numerator-answer` 3 of 3, at 34.5, 23 and 27 thousand. Both as predicted. The rows share 0.94–0.95 at update 5,000 in both arms;
in `numerator-answer` the table comes apart later, once the scores depend on `a`.

**`hidden-100`.** From the three standing weights again, as `switched`, with 100 pairs `(x, c)` hidden in place of 500: 0.016 nats from `c`, three
times what the random half gives by chance and a quarter of what 500 give. To 100,000. My guess is that the edge of the signal rises with the relative step; the
recorded runs put it above 0.059 at a step of 0.045 and below 0.059 at 0.024, so at 0.015 a line through 0 puts it at 0.020 to 0.037.
Predicted: at most 1 of 3 leaves. It is close to a coin toss.

## What stages 2a, 2d and 2e gave, and the control `turned`, before its runs

`hidden-100` 3 of 3 (at most 1 predicted), `v3-silu` 0 of 3, the grid as predicted. `slower` 1 of 3 (at least 2 predicted) and `apart` 2 of 3 (at most 1 predicted).
None of these six stood on, though: the others learn their training triples by rote, 8% of them at the end, with a loss of 4.11 to 4.17 on them and 4.97 to 5.07 on the held-out ones.

So the likeness of the rows is a trap after all, unless any blow of that size does it. As designed, `turned` now runs: another direction in the mean
row's place, a larger move of the table, the rows as alike as before. `turned` against `apart`, seeds 100–102, 60,000 to 90,000. Predicted: at least 2 of 3 stand on, that is, neither
leave nor get below a training loss of 4.50 by 90,000.
