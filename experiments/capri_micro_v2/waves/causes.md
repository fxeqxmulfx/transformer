# What decides which waves win: the start, the half that is trained on, or the batch order

Track *causes* of S16. Every forecast above "Results" was committed before the runs it foretells were read;
design 6 came after the crossed design had been read, the others before any. Networks: width 128, one block, 128 units, bounded-silu with c = 6, AdamW
(0.9, 0.98), rate 0.001, decay 0.01, epsilon 1e-8, minibatches of 512, unless a recipe says otherwise.

## Measures

- The *winners* of a run: the frequencies that hold at least 5% of the units' strength
  (`explain::main_frequencies`) after 3000 updates (300 epochs).
- *Overlap* of two runs: the correlation, over the 48 frequencies, of the two indicators of winning. It is 0 on
  average for sets drawn at random and 1 for equal sets, whatever the sizes.
- *Agreement of strengths*: the correlation over the 48 frequencies of the shares of the rows' power
  (`table_share`).
- Read before the predictions, to fix the time of reading: in the ten long runs of `runs/bounded` (seeds 11..53) the
  winners at epoch 250 are 5 to 8, 60 of these 62 are still winners at the end (epochs 1340 to 9569; the two lost are both 48), and 0 to 5
  more join later. So epoch 300 reads the first and larger part of the final set.

## Designs (`causes train DESIGN OUT`)

1. `crossed`: 8 starts (1001..1008) x 4 halves (101..104) x 2 batch orders (201, 202), 64 networks. The batch seed
   orders places in the list of trained cells, so on two halves the same batch seed gives different cells: batch
   order can only have an effect of its own within a half.
2. `parts`: the number table of start i with the `Up` and `Down` of start i+1, and the same for `Up` and for `Down`
   alone, 24 networks, half 101, batches 201. Which part of the start carries the choice?
3. `recipes`: the 8 starts, half 101, batches 201, one change each: rate x 1.001 (does a tiny push change the winners?), rate
   x 1/2 and x 2 with as much rate x updates, decay 0, SiLU, the whole half in every update (no batch noise), the
   whole table instead of a half, and gradient descent with momentum (epsilon 1, decay x rate kept).

Tests: the label of the factor (start, half or batch order) is permuted within each combination of the other two, which
is exact if the factor does nothing. Ranges are over the starts.

What the numbers of the crossed design give, derived: let y be the outcome of one frequency, seen as a random function of independent
start S, half H, batches B. The covariance of two runs that share exactly the factors in a set F is the sum of the
variances of the effects (main and joint) of the factors inside F, plus the variance of the frequency's own mean. So
the overlaps by class are the shares of the variance. And no predictor that sees the start alone can correlate with
the outcome better than sqrt(overlap of runs that share the start alone), because its best guess is the mean over H and B.

## Predictions

The hypothesis to break says that the start decides: sharing the start alone gives an overlap of at least 0.75.
My own guess is lower, because the half enters every gradient with a noise that is about as large as the start's own small differences:

| shared | overlap foretold |
|---|---|
| nothing | 0.00 +- 0.05 |
| batches alone | 0.00 +- 0.05 |
| half alone | 0.10 (0.03 to 0.20) |
| start alone | 0.35 (0.2 to 0.5) |
| start and half | 0.65 (0.5 to 0.8) |

- Parts: two parts of three from the same start, 0.25 to 0.35 of overlap with that start's run; one part alone, 0.10. No part
  decides by itself. (The full start at the same half and batches is 1 by definition, so the control is another start: 0.10, the half's own.)
- Recipes, overlap with the plain run of the same start, half and batches: rate x 1.001, 0.9; decay 0, 0.9;
  whole half in every update, 0.65; SiLU, 0.6; rate x 1/2, 0.55; rate x 2, 0.5; whole table, 0.35; gradient
  descent, 0.3. Every one above the plain runs of other starts.

Added before any result was read, when the first runs were still training (the engines are equal enough to mix: seed 1001 trained on the
processor and on the card differs by 2e-7 of the rows' shares after 450 updates, 1.5e-6 after 1500, 2e-2 after 3000,
and has the same winners):

4. `orders`: the whole table with a second batch order, 8 more networks. If the choice of a half is the noise that the
   start has to beat, then without it the start decides: two batch orders on the whole table agree by 0.75 or more,
   more than two orders on one half (0.65).
5. `switch`: the same start, trained on half 101 for the first 450, 900 or 1500 updates and on half 102 after that, 24 networks. Which half's
   winners does it end with? Foretold: switched at 450, 0.45 with the first half's run and 0.45 with the second's; at 900,
   0.65 and 0.35; at 1500, 0.85 and 0.35.

Added after the crossed design was read (nothing shared 0.02, half alone 0.02, start alone 0.53, start and half 0.81), before any run on more than a
half was read. Why the half has no taste of its own and yet changes a quarter of the outcome, derived for the first push on the waves: let
m(i, j) be 1 on the trained cells, i = log a, j = log b, and f their share of the table. The cross term u v w sends the waves
(k1, k2) of the two operands into the wave k of the answer with the weight of the Fourier coefficient of m at (k1 - k, k2 - k), which is f at (0, 0)
and, for cells drawn at random, a random number of mean square f (1 - f) / 9216 elsewhere. So

- the push of k on itself is f for every k: the half does not prefer any frequency, whatever its cells;
- each pair of other waves leaks into k with the relative size sqrt((1 - f) / f) / 96, 1% for a half. But there are about 96^2 such
  pairs, so at the start, with all waves equally strong, the leaks add up to a push sqrt((1 - f) / f) times the size of the push of k on itself, 1 for a half.
  Their sign and size depend on the start's own waves. So the half acts only together with the start, as it does in the runs.

A minibatch leaks in the same way, but an epoch's minibatches add up to the half, so most of it cancels.

6. `three-quarters`: 8 starts, the first 6984 cells (75%) of the tables of halves 101 and 102, batches 201, 16 networks, with the same 3000 updates.
   The variance that the leaks put in goes as (1 - f) / f: 1 at a half, 1/3 at three quarters, 0 on the whole table. With
   0.28 for the half and 0.19 for the batch order at f = 1/2, foretold for two runs that share the start alone (other cells, or
   another order on the whole table): 0.53 at a half, 1 - 0.28/3 - 0.19 = 0.72 at three quarters, 0.81 on the whole table.

## Results

168 networks, all trained cells answered in 156 of them at the end of training, the median plain network with 4312 of 4656
held-out cells. Overlap and agreement are means over pairs; `chance` is the permutation test (10,000 permutations, so 0.0001 is the least it can say).

**The crossed design at 3000 updates** (64 networks, 6.0 winners each, 4 to 9):

| shared | pairs | overlap | range over the 8 starts | chance | agreement of strengths | winners in common |
|---|---|---|---|---|---|---|
| nothing | 672 | 0.025 | -0.06 to 0.07 | | 0.02 | 0.9 |
| batches alone | 672 | 0.027 | -0.06 to 0.08 | 0.09 | 0.02 | 0.9 |
| half alone | 224 | 0.022 | -0.05 to 0.07 | 0.75 | 0.02 | 0.9 |
| start alone | 96 | **0.534** | 0.31 to 0.78 | 0.0001 | 0.65 | 3.5 |
| start and half | 32 | **0.812** | 0.64 to 0.95 | 0.0001 | 0.94 | 4.9 |

As shares of the variance of who wins: the start 51%, the start and the half together 28%, the half by itself 0%, the batch order
(only through the other two) and what is left 19%, a taste common to all networks 2%. Of the strengths: 63%, 29%, 0%, 6%, 2%.

- A start has waves of its own: 15 pairs of a start and a frequency win in all 8 runs of the start, 22 in at least 7. With the starts
  permuted it is 0.08 and 0.7. Start 1005 wins with 1, 14, 18 and 21 on every half, start 1006 with 21, 39 and 40, start 1004 with none always.
- The half comes in while the network trains: agreement of the runs that share the start alone is 0.94, 0.84, 0.70, 0.65 after 450, 900,
  1500 and 3000 updates, that of the runs that share the half too 0.99, 0.98, 0.96, 0.94.
- Not chaos: a rate larger by 1/1000 leaves the overlap at 0.96, and the rounding of another processor grows from
  2e-7 to 1.5e-6 of the shares over the first 1500 updates. The outcome is a smooth function of its causes until late.
- Derived from the table: a predictor that sees the first weights alone cannot correlate with the winners better than about sqrt(0.534) =
  0.73, or with the strengths better than sqrt(0.652) = 0.81; on the whole table 0.92 and 0.97. (About, because the correlations are taken within
  each pair of networks and then averaged.)

**More cells, less say for the choice of cells** (runs that share the start alone):

| cells | networks | foretold | overlap | the 8 starts | agreement |
|---|---|---|---|---|---|
| half | 64 | (0.53, given) | 0.534 | 0.43 0.44 0.45 0.31 0.78 0.61 0.60 0.65 | 0.65 |
| three quarters | 16 | 0.72 | 0.657 | 0.61 0.56 0.79 0.36 0.68 0.74 0.74 0.80 | 0.72 |
| the whole table, two batch orders | 16 | 0.81 | 0.842 | 0.83 0.81 1.00 0.83 0.92 0.85 0.81 0.70 | 0.95 |

By start, the whole table is above the half on 8 of 8 (sign test 0.004) and three quarters above the half on 7 of 8 (0.035). The half is an
input of the forecast, the whole table comes out as foretold, and three quarters lies between them but lower than foretold.
More cells also change when the network stops learning by heart, so this supports the leaks and does not single them out.

**Which part of the start** (8 networks each, half 101, batches 201; the overlap of runs of different starts there is 0.05 to 0.11):

| kept from a start | overlap with its plain run | least and most | chance |
|---|---|---|---|
| table and `Up` | 0.31 | -0.11 to 0.81 | 0.001 |
| table and `Down` | 0.27 | -0.17 to 0.56 | 0.0002 |
| `Up` and `Down` | 0.05 | -0.12 to 0.44 | 0.50 |
| table alone | 0.14 | -0.16 to 0.43 | 0.05 |
| `Up` alone, `Down` alone | 0.00, -0.02 | -0.16 to 0.20 | 0.99, 0.99 |

The matrices without their table say nothing, as they must: a unit's waves are its weights read against the rows. But the table without its
matrices says little too. The choice lies in how the three fit together, not in a wave that the table holds larger.

**Another recipe, same start, half and batches** (8 networks each; every chance 0.0001; other starts 0.00 to 0.07):

| recipe | foretold | overlap | least and most | agreement |
|---|---|---|---|---|
| decay 0 | 0.9 | 0.98 | 0.88 to 1.00 | 1.00 |
| rate x 1.001 | 0.9 | 0.96 | 0.88 to 1.00 | 1.00 |
| SiLU for bounded-silu | 0.6 | 0.93 | 0.81 to 1.00 | 0.99 |
| rate x 2, half the updates | 0.5 | 0.85 | 0.70 to 1.00 | 0.97 |
| rate x 1/2, twice the updates | 0.55 | 0.80 | 0.57 to 0.92 | 0.92 |
| whole table for the half | 0.35 | 0.53 | 0.20 to 0.92 | 0.67 |
| gradient descent with momentum (rate 0.3, 6000 updates) | 0.3 | 0.48 | 0.30 to 0.76 | 0.55 |
| whole half in every update | 0.65 | not run | | |

What the network computes with, how fast it goes and whether it decays hardly matter. The cells it sees matter as much as leaving
Adam altogether.


## Second round: designs and forecasts (after a review)

A reviewer recounted the tables above, trained 144 more networks and showed that the argument on leaks does not describe the real first push.
The open question he left is *when* the half acts, if not at the first push. Written and committed before any number of this section was computed
(I knew the reviewer's numbers and my own crossed table).

7. `switch`, now with six times: the first 50, 150, 300, 450, 900 or 1500 updates on half 101, the rest on half 102, 8 starts, batches 201,
   48 networks. Measured: the overlap with the plain run on 101 and with that on 102. The scale: two halves from the start on give
   0.53, the same half in another order 0.81, and 0.81 is the most that the second half can give here because the order starts anew at the switch.
   Where the two curves cross, half of the half's say has been spent. If the push that the half gives at the very start mattered, 50
   updates would already cost the second half something.

   | switched after | with 101's winners | with 102's winners |
   |---|---|---|
   | 50 | 0.54 | 0.80 |
   | 150 | 0.57 | 0.74 |
   | 300 | 0.65 | 0.65 |
   | 450 | 0.70 | 0.60 |
   | 900 | 0.80 | 0.55 |
   | 1500 | 0.90 | 0.53 |

8. `first-push`, no training: the real gradient at the first weights gives, for each half, the push of the units' `w` on the drive of every frequency.
   For two halves and one start, does the difference of the two pushes foretell the difference of the winners? If the leaks of the first push
   decide, the correlation over the frequencies is well above 0; I expect 0.05 +- 0.05 for the real gradient and the same for the product term alone. The
   size of the difference itself, relative to the push of the whole table: 0.16 for the real gradient and 1.0 for the product, as the reviewer has it.
9. From the crossed runs, no training: does the difference between two halves after 450, 900 and 1500 updates foretell the difference of the winners at the end? Correlation
   of the difference of the drives with that of the winners: 0.4, 0.6, 0.75; and of a run's own winners at these times with its winners at the end 0.7, 0.8, 0.9.
10. Recounts with errors over the starts (the unit is a start): the reviewer's numbers should come out again. `shares`: 16 starts (1009..1024), 35, 50 and 75% of the table, halves
   301 and 302, orders 401 and 402, 144 networks, trained by the reviewer with this program. On the card, 8 of them should
   repeat with overlap 0.95 or more.
11. `whole-half` of design 3 (no batch noise), foretold 0.65 then. After the crossed result I would say 0.80, as for another batch order.

## What failed

- "The start decides, 0.75 or more": 0.53 on a half. It is true on the whole table (0.84), where nothing else is left but the batch order.
- My 0.35 for the start alone was too low, and so was 0.65 for start and half. My 0.10 for the half alone was wrong: there is no such effect, and the
  argument on leaks says why; I found that argument after seeing the number, and the test on more cells is what it was then put to.
- Every recipe changes the winners less than I foretold.
- `Up` and `Down` together were foretold 0.25 to 0.35 and give 0.05.

## Limits

- Eight starts, four halves; recipes and parts on one half and one batch order. Winners are read at 300 epochs, when 0 to 5 more are still to
  join (`runs/bounded`), and a winner is a frequency above 5%: some of the change between runs is a wave on that edge.
- The leak argument is for the first push at the start, with waves of equal strength; I extend it to the whole training by
  assuming that the leaks add variance in proportion to (1 - f) / f. The 0.28 and 0.19 in the forecast are measured, not derived.
- Gradient descent ended with 1740 to 3240 held-out cells of 4656: its race may not be over. Its rate comes from a pilot on start 1009 (rates
  0.3, 1, 3, 10; the lowest had the lowest losses).
- `switch` (change the half in the middle) and the whole half in every update are in the code and were not run: the card was taken.
- 40 of the 64 plain networks and all the others were trained on the processor (`race_causes/host.rs`, checked against the binary64 model).
  Seed 1001 has the same winners on both.

## Commands

`B` is the binary built with `RUSTFLAGS="-C target-cpu=native"`, `O` is `runs/race/causes/runs`; `train` in place of `host` uses the card.

    B causes host crossed O;  B causes host parts O;  B causes host orders O;  B causes host three-quarters O
    B causes host recipes O 0 40;  B causes host recipes O 48 8;  B causes host descent:0.3:6000 O
    B causes read runs/race/causes/all.csv O
    B causes compare runs/race/causes/all.csv      # every number above
