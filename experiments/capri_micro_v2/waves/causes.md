# What decides which waves win: the start, the half that is trained on, or the batch order

Track *causes* of S16, corrected after a review. Networks: width 128, one block, 128 units, bounded-silu with c = 6, AdamW
(0.9, 0.98), rate 0.001, decay 0.01, epsilon 1e-8, minibatches of 512, 3000 updates, unless a recipe says otherwise.

Which forecasts came first. The text of "Designs", "Predictions" and "Second round: designs and forecasts" stands as it was committed, wrong guesses
included; the argument on leaks in design 6 no longer stands for the real network (see "Withdrawn"). The first round was committed (d9a3ce2d1, c5159e2db, 13:08) before any result was read, design 6 (ce2a0cbe9, 13:29) after the crossed design
and before any run on more cells was read. The second round (47b481af4, 15:00) was committed before any number of its own was computed, but with the review's numbers known;
its runs started at 15:05, were cut off by a shutdown and finished the same evening. Not foretold, and so only description: which *own* waves a changed run
keeps, the whole half against the other half's run, and the rows of the shared networks.

## The answer, corrected

- **The start decides a bit more than half of who wins on a training half.** Overlap of runs that share the start alone 0.57 ± 0.04, the start and the
  half 0.85 ± 0.02, nothing 0.02 (24 starts). The half has no taste of its own (0.02): it acts only together with the start.
- **The half acts between updates 50 and 450 (epochs 5 and 45), by intervention.** Exchanged after 50 updates, the first half leaves no trace among the winners; exchanged
  after 450, the network keeps the first half's waves as well as if only its batches had been in another order. At the first push the two halves
  push nearly alike, and what little differs there does not foretell the winners. *How* the half acts in that window is not explained here.
- **More than half of the start's say is in the fit of table, `Up` and `Down`.** The two matrices without their table carry nothing (by symmetry), the table alone about 0.24 (24 starts, `swap.md`: the notes of another track, on its own branch, as `planting.md` is).
- **Decay and the bound of the activation hardly matter; the size of the batch does.** Twice or half the rate changes the winners as much as another
  batch order, the whole half in every update as much as another half.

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

## Results of the first round, with the review's corrections

± is the standard error over the starts, and ranges are over the starts too. 168 networks of my own (64 of them the crossed design), 144 of the reviewer's on 16 new starts
(1009..1024, halves 301, 302, orders 401, 402; trained with this program on the processor, their readings are `shares.csv`), and the first
weights and ends of the 180 shared networks of the census. All trained cells are answered in 156 of my 168. `chance` is the permutation test (10,000 permutations, so 0.0001 is the least it can say).

**The crossed design at 3000 updates** (64 networks, 6.0 winners each, 4 to 9), and the same classes on the 16 new starts:

| shared | overlap, 8 starts | range | chance | agreement of strengths | overlap, 16 new starts | all 24 |
|---|---|---|---|---|---|---|
| nothing | 0.025 | -0.06 to 0.07 | | 0.02 | 0.014 ± 0.010 | 0.018 ± 0.009 |
| batches alone | 0.027 | -0.06 to 0.08 | 0.09 | 0.02 | | |
| half alone | 0.022 | -0.05 to 0.07 | 0.75 | 0.02 | | |
| start alone | 0.54 ± 0.06 | 0.31 to 0.78 | 0.0001 | 0.66 ± 0.06 | 0.58 ± 0.05 | **0.569 ± 0.038** |
| start and half | 0.81 ± 0.04 | 0.64 to 0.95 | 0.0001 | 0.94 ± 0.02 | 0.87 ± 0.02 | **0.847 ± 0.020** |

As shares of the variance of who wins, over the 24 starts: the start 55%, the start and the half together 28%, the half by itself 0% (8 starts), common to all networks 2%, the
rest 15%. Of the strengths 65%, 29%, 0%, 1%, 5%.

- *The 2% are frequency 48 and nothing else.* It wins in 94 of the 180 networks, every other one in 15 to 29. Without it two unrelated networks overlap by -0.002, not 0.028, and the
  other 47 are even (chi square 33 on 46).
- *The rest is mostly the 5% line, not another choice.* Of two runs that differ in their batch order alone, the winners they share have a
  row share of 0.042 (median), those that only one of them has 0.023. The strongest wave of one wins in the other in 64 of 64 ordered pairs, in 308 of 384 when the halves differ.
- A start has waves of its own: 15 pairs of a start and a frequency win in all 8 runs of the start, 22 in at least 7; with the starts permuted it is 0.08 and 0.7. Start 1005 wins with 1, 14, 18 and 21
  on every half, start 1004 with none always. One of the 15 is the common favorite 48. Frequency 21 is an always-winner in 4 of the 8 starts, but wins in 24 of the 180 networks: these starts, not a taste.
- Not chaos: with a rate larger by 1/1000 the largest change of any row share in a network is 2.4e-6, 2.1e-5, 4.6e-5 and 6.9e-4 (medians over 8 networks) after 450, 900, 1500 and 3000 updates, 7.6e-3 at most. The
  card against the processor, 9 networks: 1e-8, 1e-8, 6e-8 and 3e-4, 1.6e-3 at most, with the same winners in all 9.

**How good can a forecast from the start be?** (derived) A predictor that sees the first weights alone has the mean over halves and orders as its best guess, so it cannot correlate
with the winners better than sqrt(0.569) = 0.75 (0.73 to 0.78 for one standard error of the overlap), or with the strengths better than sqrt(0.656) = 0.81. One that knows the half as well: sqrt(0.847) = 0.92. About, because the correlations are taken
within a network and then averaged. The simplest numbers are far below: over the 180 networks the row shares of the first weights correlate with the winners by 0.21 ± 0.01, the drives by 0.08 ± 0.01; naming the longest waves
of the table gives 0.37 ± 0.04 (`swap.md`, 24 starts). In variance that is 0.14 of 0.57. This gap is the open question of the track.

**More cells, less say for the choice of cells**:

| cells | starts | start alone | foretold | start and cells | the cells' part | the same, strengths |
|---|---|---|---|---|---|---|
| 35% | 16 | 0.39 ± 0.04 | | 0.90 ± 0.02 | 0.51 ± 0.05 | 0.39 ± 0.04 |
| half | 16 | 0.58 ± 0.05 | | 0.87 ± 0.02 | 0.28 ± 0.05 | 0.30 ± 0.04 |
| half | 8 | 0.54 ± 0.06 | (0.53, given) | 0.81 ± 0.04 | 0.27 ± 0.06 | 0.28 ± 0.06 |
| 75% | 16 | 0.70 ± 0.04 | | 0.86 ± 0.03 | 0.16 ± 0.03 | 0.17 ± 0.04 |
| 75% | 8 | 0.66 (0.36 to 0.80) | 0.72 | | | |
| whole table | 8 | | 0.81 | 0.84 ± 0.03 | 0 by construction | |

On the whole table two runs of a start cannot differ in cells. So its 0.84 belongs beside the 0.81 of "start and half", and is not a sign that the start got stronger: the paired difference is 0.030 ± 0.038, above 0 on 6 of 8 starts. The start
and the cells together fix 0.81 to 0.90 at every size; only the split between the two moves.

The leak argument (design 6) wants the cells' part to go as (1 - f) / f. Its ratio to the part at a half, with the 95% range when the starts are drawn again:

| cells | (1 - f) / f | as the share of cells that may differ | winners | strengths | drives |
|---|---|---|---|---|---|
| 35% | 1.86 | 1.30 | 1.81 (1.35 to 2.62) | 1.33 (1.03 to 1.73) | 1.32 (1.01 to 1.72) |
| 75% | 0.33 | 0.50 | 0.59 (0.34 to 1.03) | 0.57 (0.35 to 0.88) | 0.54 (0.30 to 0.88) |

The rule is just outside the range at both ends of the strengths and at 35% of the drives; the plain share of cells that may differ is inside all but one (winners at 35%). The data
do not support the leak rule, and would not single out leaks if they did, since a mean over cells drawn at random varies as (1 - f) / f whatever is averaged. Most networks at 35% had not learned to divide yet (median 1163 of 4656 cells of the other half).

**Which part of the start** (8 networks each, half 101, batches 201; the overlap of runs of different starts there is 0.05 to 0.11):

| kept from a start | overlap with its plain run | least and most | chance | agreement | over 24 starts (`swap.md`) |
|---|---|---|---|---|---|
| table and `Up` | 0.31 ± 0.10 | -0.11 to 0.81 | 0.001 | 0.30 ± 0.09 | |
| table and `Down` | 0.27 ± 0.10 | -0.17 to 0.56 | 0.0002 | 0.33 ± 0.09 | |
| `Up` and `Down` | 0.05 ± 0.07 | -0.12 to 0.44 | 0.50 | 0.11 ± 0.08 | 0.05 ± 0.03 |
| table alone | 0.14 ± 0.08 | -0.16 to 0.43 | 0.05 | 0.21 ± 0.06 | 0.24 ± 0.05 |
| `Up` alone, `Down` alone | 0.00 ± 0.05, -0.02 ± 0.04 | -0.16 to 0.20 | 0.99, 0.99 | -0.01, -0.06 | |

That the matrices alone carry nothing is not left to eight networks; it follows from the symmetry of the table (derived). Take m prime to 96 and give the row of x to x^m. Division is kept, since (a / b)^m = a^m / b^m; AdamW
moves every entry by itself; so the network with the moved rows, trained on the moved cells, is the old one with moved rows after every update, with the same `Up` and `Down`, and its wave k has gone to a wave k' with the
same common divisor with 96, any such k' for a fitting m. A Gaussian table and a random half are as likely as the moved ones. So for given `Up` and `Down`, over tables and halves, all frequencies with one divisor win equally often:
the matrices can only share in the common taste (48 is alone in its class).

The table alone carries about a quarter, and the strength of its waves is the part of that which has been named (`swap.md`, `planting.md`). Its 0.24 was measured with the half and the batches shared too, so
it is an upper value for the table by itself: at least 0.57 - 0.24 = 0.33, more than half of the start's say, is in how the three fit together.

**Another recipe, same start, half and batches** (8 networks each). The control is the same start and half with another batch order, 0.835 ± 0.063 on this half; the third column is the paired difference from it.

| recipe | foretold | overlap | less another batch order | starts above it | agreement | winners |
|---|---|---|---|---|---|---|
| decay 0 | 0.9 | 0.98 ± 0.02 | 0.14 ± 0.06 | 6 | 1.00 | 5.9 |
| rate x 1.001 | 0.9 | 0.96 ± 0.02 | 0.13 ± 0.06 | 6 | 1.00 | 5.8 |
| SiLU for bounded-silu | 0.6 | 0.93 ± 0.02 | 0.10 ± 0.06 | 5 | 0.99 | 5.9 |
| rate x 2, half the updates | 0.5 | 0.85 ± 0.04 | 0.01 ± 0.07 | 4 | 0.97 | 5.8 |
| rate x 1/2, twice the updates | 0.55 | 0.80 ± 0.04 | -0.03 ± 0.07 | 3 | 0.92 | 7.1 |
| whole half in every update | 0.65, then 0.80 | **0.57 ± 0.06** | -0.26 ± 0.06 | 0 | 0.70 | 7.9 |
| whole table for the half | 0.35 | 0.53 ± 0.07 | -0.30 ± 0.08 | 2 | 0.67 | 6.8 |
| gradient descent with momentum (rate 0.3, 6000 updates) | 0.3 | (0.48 ± 0.05, race not over) | | | 0.55 | 4.5 |

- Decay hardly matters, and a bound of 6 for SiLU is a small change that makes a small difference. Twice or half the rate is worth another batch order.
- *The size of the batch matters as much as the choice of the half.* With all 4656 cells in every update the network ends with 7.9 winners and 4646 to 4656 held-out cells, keeps 33 of the 45 winners of its plain
  runs (the run of the other half keeps 27), and is hardly closer to the plain run of its own half than to that of the other half (0.57 against 0.50, difference 0.07 ± 0.08). So "the recipe hardly matters" was wrong. Without the
  noise of the batches AdamW's steps are longer too, so this does not say which of the two does it.
- Gradient descent says nothing yet: 4.5 winners, 1740 to 3240 held-out cells, and its overlap still rises (0.30, 0.42, 0.44, 0.48 at 15, 30, 50 and 100% of the updates, the reviewer's reading).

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

## Second round: results

**When the half acts** (design 7, the missing test; 48 networks, 8 starts). Trained on half 101 first and on half 102 afterwards. *Own* waves are winners of one plain run and not
of the other: 18 of half 101, 24 of half 102, over the 8 starts.

| half changed after | winners with 101's run, foretold | measured | with 102's run, foretold | measured | first less second | starts above 0 | strengths: first less second | 101's own waves kept | 102's own waves won |
|---|---|---|---|---|---|---|---|---|---|
| (102 all along, other order) | | 0.52 ± 0.10 | | 0.81 ± 0.06 | -0.30 ± 0.09 | 0 | -0.30 ± 0.09 | 1 of 18 | 16 of 24 |
| 50 updates, epoch 5 | 0.54 | 0.51 ± 0.07 | 0.80 | 0.83 ± 0.04 | -0.32 ± 0.08 | 0 | -0.19 ± 0.05 | 0 | 15 |
| 150, epoch 15 | 0.57 | 0.64 ± 0.09 | 0.74 | 0.66 ± 0.09 | -0.02 ± 0.10 | 4 | -0.01 ± 0.04 | 4 | 7 |
| 300, epoch 30 | 0.65 | 0.67 ± 0.08 | 0.65 | 0.66 ± 0.09 | 0.01 ± 0.09 | 4 | 0.11 ± 0.04 | 6 | 8 |
| 450, epoch 45 | 0.70 | 0.81 ± 0.04 | 0.60 | 0.60 ± 0.08 | 0.21 ± 0.09 | 6 | 0.17 ± 0.05 | 13 | 6 |
| 900, epoch 90 | 0.80 | 0.90 ± 0.04 | 0.55 | 0.57 ± 0.07 | 0.33 ± 0.08 | 7 | 0.29 ± 0.08 | 14 | 2 |
| 1500, epoch 150 | 0.90 | 0.94 ± 0.02 | 0.53 | 0.53 ± 0.09 | 0.41 ± 0.09 | 7 | 0.34 ± 0.09 | 16 | 1 |
| (101 all along, other order) | | 0.84 ± 0.06 | | 0.53 ± 0.09 | 0.31 ± 0.09 | 6 | 0.28 ± 0.08 | 14 of 18 | 3 of 24 |

- The first 50 updates of a half leave nothing among the winners: the row is that of a network that never saw half 101. After 450 updates the row is close to that of a network that saw only half 101, in another order. So the half does nearly all of its choosing
  between epochs 5 and 45, and half of it is done by epoch 15 to 30. After 450 updates it can still add a little (6, then 2, then 1 of the 24).
- In between the networks belong to neither: changed at 150 or 300, they win with 11 and 14 of the 42 own waves, against 17 for a network that stays on one half.
- The forecast held in its order, in its ends and in the crossing; the first half's hold after 450 and 900 updates is 0.1 stronger than foretold (2.7 and 2.8 standard errors).

This is an intervention on the cells, so *that* the half acts in this window is a cause, for this recipe. In the same window the waves have hardly shown yet who will win. A run's own winners after 450 updates correlate by only 0.50 ± 0.04 with
its winners at the end (0.42 ± 0.05 for the other half's run), after 900 by 0.69 ± 0.02 (0.51), after 1500 by 0.85 ± 0.02 (0.53): the state holds the choice before the list of strongest waves shows it.
The overlaps between runs that share the start are as large after 450 updates (0.49 alone, 0.76 with the half) as at the end, while the agreement of strengths of the runs that share the start alone falls, 0.94, 0.84, 0.70, 0.65 after 450, 900, 1500 and 3000 updates (0.99 to 0.94 with the half):
strengths draw apart after the choice is made.

**The first push does not foretell it** (design 8, no training). The distance of a half's push on the units' `w` from the push of the whole table, relative, median over the frequencies, 8 starts and 4 halves; and the correlation, over the frequencies, of what the
pushes of two halves add to the drives, for `w` alone and for all weights. The later epochs are the shared networks 1001 to 1008, asked about halves they were not trained on.

| push | distance (least to most) | two halves alike, `w` alone | all weights |
|---|---|---|---|
| the product `u v` alone, first weights | 1.01 (0.59 to 1.57) | 0.95 | 0.95 |
| the real gradient, epoch 0 | 0.17 (0.12 to 0.28) | 0.98 | 0.96 |
| epoch 3 | 0.19 | 0.97 | 0.95 |
| epoch 5 | 0.27 | 0.94 | 0.91 |
| epoch 8 | 0.44 | 0.89 | 0.84 |
| epoch 12 | 0.61 | 0.83 | 0.73 |
| epoch 20 | 0.47 | 0.88 | 0.90 |
| epoch 30 | 0.23 | 0.95 | 0.93 |
| epoch 45 | 0.26 | 0.94 | 0.90 |
| epoch 70 | 0.32 | 0.94 | 0.90 |

- The derivation is right for the term it is about (1.01, derived 1) and is not the first push of this network (0.17). At the first weights every cell is answered with a itself, at a loss of 128, and the reviewer still finds that in 492 of the 512 cells he looked at after epoch 12, in 430 after epoch 20 and in 120 after epoch 30. My guess is that unlearning this one wrong answer,
  the same for all cells, is what makes the halves push alike.
- The difference of the first pushes of two halves does not foretell the difference of their winners: 0.01 ± 0.04 for the real gradient, 0.01 ± 0.03 for the product (another start's winners: 0.01 and 0.01). After 450 updates there is a trace in the strengths, 0.07 ± 0.03.
- The halves push most differently at epochs 8 to 20, inside the window that the change of the half finds. That fits, and it is no proof that the leaks or anything else in these pushes make the choice.

**Does the difference early foretell the difference late?** (design 9) The difference of the *drives* of two halves after 450, 900 and 1500 updates correlates with the difference of the winners at the end by 0.35 ± 0.04, 0.36 ± 0.06, 0.37 ± 0.05
(foretold 0.4, 0.6, 0.75); that of the row shares by 0.28 ± 0.04, 0.42 ± 0.05, 0.55 ± 0.05.

**The card against the reviewer's processor runs** (design 10): 8 of his networks (start 1009..1016, half 301, order 401) trained again on the card have the same winners at all four times.

## What failed

| forecast | result |
|---|---|
| the coordinator's: the start alone 0.75 or more | no: 0.57 ± 0.04 |
| start alone 0.35 (0.2 to 0.5); start and half 0.65 (0.5 to 0.8); half alone 0.10 (0.03 to 0.20) | no: 0.53, 0.81, 0.02 |
| nothing shared, batches alone: 0.00 ± 0.05 | held: 0.025, 0.027 |
| two of three parts 0.25 to 0.35, one part 0.10 | with the table yes (0.31, 0.27; 0.14); `Up` and `Down` 0.05, each alone 0: no, and symmetry says so |
| recipes | push of the rate and decay held (0.96, 0.98 for 0.9); SiLU, both rates, whole table and gradient descent came out 0.18 to 0.35 above the forecast |
| whole half in every update 0.65, second forecast 0.80 | the first nearly (0.57 ± 0.06), the second failed |
| two orders on the whole table 0.75 or more, more than on one half | 0.84; "more" is not shown (0.03 ± 0.04) |
| leaks: 0.72 on three quarters, 0.81 on the whole table | 0.66 (0.70 ± 0.04 on 16 new starts); the second number is no test |
| change of the half after 50 to 1500 updates | order, ends and crossing held; 0.1 too low for the first half at 450 and 900 |
| first push foretells the winners' difference by 0.05 ± 0.05; distances 0.16 and 1.0 | held: 0.01 and 0.01; 0.17 and 1.01 |
| drives' early difference 0.4, 0.6, 0.75; own winners early 0.7, 0.8, 0.9 | first only: 0.35, 0.36, 0.37; last only: 0.50, 0.69, 0.85 |
| the reviewer's networks repeat on the card by 0.95 or more | held: 1.00 on 8 |

## Withdrawn after the review

1. *"The start decides on the whole table, 0.84 against 0.53 on a half (8 of 8 starts, p 0.004)."* The comparison was with runs that differ in cells. Against runs that share them the difference is 0.03 ± 0.04.
2. *"The whole table comes out as the leaks foretell."* The 0.81 there was the measured value for start and half, carried over.
3. *"The half changes the outcome because the first push leaks other waves into each wave."* Right for the product term alone, wrong for this network's first push (0.17, not 1), and the first push does not foretell the winners. The growth of the cells' part does not follow (1 - f) / f in the strengths.
   What replaces it is a time, epochs 5 to 45, not a mechanism.
4. *"The recipe hardly matters."* True of decay and of the bound only. The rate counts as much as the batch order, the batch size as much as the half; gradient descent is undecided.
5. *"The choice does not lie in a wave that the table holds larger."* The table alone carries 0.24, and the strengths of its waves are the named part of it (`swap.md`).
6. *"A taste common to all networks, 2%"* is frequency 48; *"the batch order, 19%"* is 15% over 24 starts and mostly waves at the 5% line (5% of the strengths).
7. *The rounding figures 2e-7, 4e-7, 1.5e-6, 2e-2* named no measure and do not come out of the saved networks. The table above replaces them.
8. *"The half's influence builds up during training"* was read off the strengths. On the winners the overlaps are as large at the first reading as at the end; the change of the half shows when it acts.

One remark on the review. It takes the overlap of the winners at 450 updates (0.49 and 0.76, as at the end) to say that the half's influence on the set is there by then. The conclusion is right, but not from that number, since the winners at 450 updates are mostly not
those of the end (0.50); the change of the half at 450 updates shows it.

## Limits

- 24 starts for the main overlaps, but 8 for the parts, the recipes and the change of the half, with one half (or one ordered pair of halves, 101 then 102) and one batch order each.
- The change of the half also changes which cells must be learned by heart, and carries over AdamW's moments. All of the changed networks but 3 of 48 still answer every trained cell of the second half.
- Winners are read at 300 epochs, when 0 to 5 more are still to join (`runs/bounded`), by a line at 5%. Strengths are given beside them.
- The 144 networks on new starts were trained by the reviewer with my program, and I have only his readings; 8 were trained again on the card. I did not repeat his figure for the whole activation (distance 3.08), the cells answered with a, or gradient descent's course.
- 40 of the 64 plain networks and all of the first round's others were trained on the processor (`race_causes/host.rs`, checked against the binary64 model); the changed halves and the whole half on the card.
- Open: how the half acts between epochs 5 and 45, and what in the fit of the table with `Up` and `Down` carries the 0.33 or more.

## Commands

`B` is the binary built with `RUSTFLAGS="-C target-cpu=native"`, `C` is `runs/race/causes`, `O` is `C/runs`; `train` uses the card, `host` the processor.

    B causes host crossed O;  B causes host parts O;  B causes host orders O;  B causes host three-quarters O
    B causes host recipes O 0 40;  B causes host recipes O 48 8;  B causes host descent:0.3:6000 O
    B causes train switch O;  B causes train recipes O 40 8;  B causes train shares C/card 48 8
    B causes read C/all-two.csv O;  B causes read C/card.csv C/card
    B causes compare C/all-two.csv                      # permutation tests, ranges, the classes at every time
    B causes origins C/all-two.csv C/shares.csv         # errors over starts, ratios, the 5% line, recipes, the change of the half
    B causes push C/all-two.csv runs/race/seeds/ckpt 0,1,3,5,8,12,20,30,45,70
    B causes twins C/card.csv C/shares.csv              # card against processor
    B causes seeds runs/race/census/waves-all180.csv    # frequency 48, the first weights' simple numbers
