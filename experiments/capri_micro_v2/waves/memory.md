# Why not a list

The network could learn the trained cells of `a / b` one by one. Why do the waves win?
Code: `src/race_memory.rs`, command `memory`. Outputs: `runs/race/memory/` (ignored by git).

## The argument, before any run

One unit of the block adds `u(a) v(b) w(q) / 2` to the logits to second order. On the trained cells it is
paid `Σ u(a) v(b) w(a/b)`, the sum of what it adds to the right answers (a constant in `q` is worth nothing).
Give each of `u, v, w` the norm 1 and ask what the best unit is paid. With `n = 96` numbers and `N` trained cells:

- **A unit for one cell** (`u, v, w` each one number) is paid 1, whatever `N` is.
- **A wave** with matched phases has `u, v, w = √(2/n) cos(...)`; over all `n²` cells it is paid
  `n² (2/n)^{3/2} / 4 = √(n/2) = √48 = 6.93`, and on a random part of `N` cells `N √48 / n² = N / 1330`.
  Every trained cell pays the same wave, so its pay grows with `N`.
- No unit is paid more than `√n` by the whole table (Parseval over the characters), and only a single
  character reaches it: that is why it is a wave and not another function of the group.
- **A shared list**: a unit that serves many cells by chance. On a random table of the same density the best
  one is paid like the norm of a random tensor, `c √(N / n²)` with `c` near 3, never below 1.

So the price of a wave falls under the price of a list near `N = 1330` to `1700`. Below that number a list is
the cheaper answer and nothing pushes the network to the waves.

At the first step the kernel of the network is nearly diagonal in the cells: with random `u, v, w`,
`Σ_i v_i(b) v_i(b') w_i(q) w_i(q')` is `H` on the diagonal and `√H` off it. So the first updates write a list.
A wave appears only when `u`, `v` and `w` of the same unit have moved together: under Adam, whose steps have a fixed
length, the list grows like `t` and the wave like `t³`.

## Predictions, set 1 (written before running `memory prices` and before any curve below `N = 4656` was seen)

1. `prices`, ascent from random units, 5 splits: the best shuffled unit is paid 1.0 for `N ≤ 900` and about 2
   (1.7 to 2.4) at `N = 4656`. The best wave is paid `N / 1330` plus at most 30%.
2. The share of random starts that end as waves is 0 at `N = 466`, half between `N = 1400` and `2000`, and
   above 0.9 at `N = 4656`.

### What set 1 gave (`memory prices`, 200 starts, 5 splits)

Medians over the splits; a wave means a common frequency with half of the power of each signal.

| `N` | wave, `√48 N/n²` | best unit found, `a / b` | median end, `a / b` | ends that are waves | best list, shuffled | median list, shuffled |
|---|---|---|---|---|---|---|
| 466 | 0.35 | 1.22 | 1.15 | 0% | 1.61 | 1.41 |
| 931 | 0.69 | 1.33 | 1.26 | 0% | 1.84 | 1.61 |
| 1397 | 1.04 | 1.61 | 1.34 | 14.5% | 2.00 | 1.66 |
| 1862 | 1.39 | 2.10 | 1.65 | 99% | 2.07 | 1.74 |
| 2328 | 1.73 | 2.58 | 1.98 | 100% | 2.13 | 1.84 |
| 2794 | 2.08 | 3.05 | 2.31 | 100% | 2.17 | 1.94 |
| 3259 | 2.42 | 3.53 | 2.65 | 100% | 2.37 | 2.02 |
| 3725 | 2.77 | 4.01 | 2.98 | 100% | 2.37 | 2.09 |
| 4190 | 3.11 | 4.49 | 3.31 | 100% | 2.50 | 2.18 |
| 4656 | 3.46 | 4.97 | 3.65 | 100% | 2.52 | 2.25 |

Prediction 2 held. Prediction 1 failed twice: a small list is paid 1.6 and not 1 (four cells that share two rows,
two columns and two answers pay one unit more than one cell does), and the best wave is frequency 48, whose signals
are signs and which is paid `√96 N / n²`; I had left it out.

## Predictions, set 2 (written before `follow` was run and before any curve below `N = 4656` was seen; the curves of
40 seeds at `N = 4656` were seen: half of the held-out cells at 2,040 updates in the median, 99% of the trained at 1,450)

So the network learns its list first. The waves come after it, out of what the list leaves of the loss.

3. `follow`, `N = 4656`: at epoch 0 the shared part of the push has 0.25 of its power (the pull to the answer is
   shared by half of the cells, the push away from the network's first answer, `a`, by none), and the shared part of the
   gradient in the weights as much. The memory (the lift of the answer that only trained cells have) is at least 5 times
   the shared lift at epoch 100, and less than the shared lift at epoch 200.
4. The shared part of the gradient in the weights passes 0.5 by epoch 100, is at least 0.7 at epochs 150 and 200, and
   is below 0.3 at epoch 300. A step along the rest of the gradient takes nothing off the held-out loss at any epoch.
5. Time. In a list that is already there, a wave takes over at a rate set by how much more it is paid. With `A` the
   median end on `a / b` over the median end on the shuffled table, the updates to half of the held-out cells go like
   `0.62 / (A(N) − 1)`, with the constant from `N = 4656`: about 2,050 updates at 4656, 2,400 at 4190, 3,000 at 3725,
   4,100 at 3259, 6,600 at 2794, 18,000 at 2328, and never at 1862 and below. Rivals: the same number of updates at
   every `N`; `1 / N`; `1 / (1 − 1550 / N)` (the place where half of the ascents end in a wave).
6. On the shuffled table no wave comes, and the network still learns all trained cells by heart at `N = 4656`
   within 3,000 updates. At `N ≤ 2328` the trained cells of `a / b` are learned as fast as those of the shuffled
   table, to within 10%; at 4656 the shuffled ones take at least 1.3 times as long to 99%.
7. After 5,000 updates the mean lift of the trained answers at `N = 4656` is 1.6 times higher on `a / b` than on the
   shuffled table, and at `N = 1862` the same to within 10%.

### What `follow` gave at first, and why the split has to be in three (4 seeds, 1001 to 1004)

Prediction 3: the shared part of the push at epoch 0 is 0.2497 to 0.2502 (held). Its share of the gradient in the
weights is 0.0036, not 0.25 (failed). The rest of the push is not a list alone: at the start the network answers `a / b = a` with a logit of
128, and unlearning this is a function of `a` and `q`, which the held-out cells need as much as the trained ones (a step along the rest takes as much off
the held-out loss). Prediction 4 as written failed for the same reason. Also, a function of `a` and `q` can be a list of
its own: each `(a, q)` belongs to one `b`, so raising the answers seen in row `a` lifts trained cells and lowers held-out ones (lift +2.3
and −1.7 at epoch 5).

What I read there and did not expect: from epoch 100 to 150 the trained cells go from 40% to 99%, and 80% of the lift they gain is gained by the
held-out cells too. So the last half of the trained cells may not be learned by the list at all.

So the push is now cut in three orthogonal parts, as `decompose.rs` cuts the logits: the *clock*, a function of `a / (b q)`;
the *pairs*, functions of `(a, q)`, `(b, q)` and `q`; the *list*, what is left. For each part `T` the yield
`|gradient of T|² / |T|²` is the loss that a unit of push buys, per step.

## Predictions, set 3 (before the split in three was run, and before the shuffled runs were read)

8. The yield of the clock over the yield of the list is 1 to within a factor 1.5 at epochs 0 to 3 (the kernel is diagonal in the
   cells), above 5 at epoch 100 and above 20 at epoch 150. The yield of the pairs is above 50 times the list's at epoch 0.
9. The yield of the list changes by less than a factor 3 from epoch 30 to 150.
10. On the shuffled table at `N = 4656` the trained cells pass 40% at about the same update as on `a / b` (within
    20%) but take at least twice as long to 99%, if they get there within 5,000 updates. (This makes prediction 6 sharper.)

### What the split in three gave (`memory follow`, 8 seeds 1001 to 1008, `N = 4656`, medians)

A list that lifts only trained answers by `x` shows in this split as a clock lift of `x / 2` and a list lift of `x / 2`
(half of the cells are trained). So the *waves* are the clock lift less the list lift, and the *list* is twice the list
lift.

| epoch | 0 | 1 | 3 | 8 | 20 | 30 | 45 | 70 | 100 | 150 | 200 | 300 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trained right | 1% | 1% | 1% | 1% | 2% | 8% | 13% | 24% | 42% | 99.6% | 100% | 100% |
| held-out right | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 6% | 35% | 90% |
| clock lift | 0.02 | 0.08 | 0.20 | 0.38 | 0.45 | 0.41 | 0.61 | 1.12 | 2.27 | 10.1 | 19.4 | 27.8 |
| list lift, trained | 0.00 | 0.06 | 0.15 | 0.31 | 0.39 | 0.35 | 0.51 | 0.89 | 1.46 | 2.12 | 2.06 | 1.21 |
| waves: the first less the second | 0.01 | 0.02 | 0.05 | 0.07 | 0.05 | 0.06 | 0.10 | 0.23 | 0.81 | 8.0 | 17.3 | 26.6 |
| pairs lift, trained | 0.07 | 0.62 | 1.32 | 2.11 | 2.25 | 1.25 | 1.27 | 1.52 | 1.80 | 1.95 | 1.75 | 1.31 |
| push: clock, pairs, list, % | 25, 26, 49 | 25, 26, 49 | 25, 26, 49 | 25, 26, 49 | 29, 15, 56 | 46, 2, 53 | 47, 1, 52 | 45, 1, 54 | 41, 1, 58 | 24, 2, 75 | 22, 2, 77 | 13, 2, 85 |
| yield of the clock over that of the list | 1.01 | 1.00 | 0.95 | 0.87 | 0.84 | 1.45 | 1.60 | 1.78 | 2.33 | 6.5 | 11.6 | 26 |

- Prediction 8: at epochs 0 to 3 the two yields are equal to 5%: at the start the network has no taste for waves at all
  (held). The pairs yield 266 times more (held). But the ratio is 2.3 at epoch 100 and 6.5 at 150, not 5 and 20 (failed).
- Prediction 9 failed: the list's yield grows too, 10 times from epoch 30 to 150; the clock's grows 45 times.

## Predictions, set 4 (before any run on fewer cells was read)

Second moments of Adam are set by the noise of the minibatch, which does not depend on `N`; the clock's part of the mean gradient does not
depend on `N` either, and a cell's own part is `1 / N` of it.

11. Per update, the waves (clock lift less list lift, corrected for `N`: see below) grow between updates 450 and 1000 at the same
    rate at every `N ≥ 2328` as at 4656, to within 25%. The list's lift at update 450 goes like `1 / N`: twice as large at 2328 as at 4656.
    For a share `s = N / 96²` of trained cells a pure list of size `x` has clock lift `s x` and list lift `(1 − s) x` on the trained
    cells, so the waves are the clock lift less `s / (1 − s)` of the list lift.

### What seeds 11 and 17 showed on fewer cells, and the rule read off them (made after looking, so it needs its own test)

The waves grow by the same clock at every `N` (waves lift 0.11 to 0.20 at update 450 for `N` from 1862 to 4656) as long as the
trained cells are still wrong. The list finishes the sooner the fewer the cells, and with it the push ends. So it is a race
against one clock: what matters is how large the waves are at the update where 99% of the trained cells are right:
0.12 at 2328 (never generalizes), 0.5 at 2794 (11,500 updates to half of the held-out cells), 1.3 at 3259 (3,500), 3.7 at 3725 (2,275),
6 at 4190 (2,050), 9.5 at 4656 (1,900).

## Predictions, set 5: change the speed of the list and nothing else about the task (before any other shape was trained)

Two seeds (11, 17), 12,000 updates at most (8,000 for the larger one).

12. A network three times smaller (`W 64, H 64`) is slower to finish its list: 99% of the trained cells at least 1.5 times later
    than `W 128, H 128` at `N = 2794` and 3259. So it needs *fewer* updates to half of the held-out cells: under 5,000
    at 2794 (against 11,500) and under 2,800 at 3259 (against 3,600).
13. A network with twice the units (`W 128, H 256`) finishes its list sooner (at most 0.85 of the time) and finds the waves
    later: above 5,000 updates at 3259, and more than 1.1 times the updates of `H 128` at 4190.
14. In at least 6 of these 8 runs the updates to half of the held-out cells are those the rule above gives for the
    waves at the 99% mark, to within a factor 1.5.

15. (Written after the four runs of the small network were read, before these.) The small network answers half of the held-out
    cells at `N = 2328` within 8,000 updates on both seeds, where the larger one does not in 20,000; at 1862, where 99% of the ascents
    end in a wave but a wave is paid no more than a list, it does not in 12,000.
