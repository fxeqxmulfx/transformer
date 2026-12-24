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
