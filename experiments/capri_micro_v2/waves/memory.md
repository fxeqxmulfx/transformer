# Why not a list

The network could learn the trained cells of `a / b` one by one; it has the room. Why do the waves win?

**Answer.** They do not win at the start, and not because the network likes them. At the first step a push toward the wave
common to all cells buys as much as a push toward one cell's own answer, and for about 1,000 updates the network writes the
same list that it writes when the answers are shuffled. Two things turn it. *Price*: every trained cell pays the same wave,
`N √48 / 96²` for a unit of norm 1, while the best list unit is paid about the same, 2.1 to 2.5 for `N` from 1862 to 4656; the wave is worth
more from about 2,000 to 2,700 of the 9,312 cells on. *Time*: the waves feed themselves and grow by nearly the same clock at every `N`; the
list is finished the sooner the fewer the cells, and what is finished stops pushing. If the list is done first, the waves freeze or crawl.
So a network that is slower at lists needs fewer cells: one three times smaller answers at `N = 2328`, where the larger never does.

Code: `src/race_memory.rs`, command `memory` (`shuffled`, `prices`, `train`, `follow`, `race`). Outputs: `runs/race/memory/`
(ignored by git). Predictions were committed before the runs they speak of; they are kept word for word below, with what became of them.

## The race, measured

All runs: `W 128, H 128, --bound 6`, rate 0.001, decay 0.01, `ε` 1e-8, seeds 11, 17, 23, 29, 12,000 updates at most. Trained on the
CPU by `memory train` (same weights, minibatches and AdamW; its times to 99% of the trained and to half of the held-out cells are the GPU's for the four seeds at `N = 4656` to
35 updates; it scores every 25). Median (least to greatest) over four networks. *Waves*: the lift of the answer over the mean candidate that all
cells share, less what a pure list would show there.

| `N` | 99% of trained, `a / b` | 99%, shuffled answers | waves at that update | half of the held-out | predicted (5) |
|---|---|---|---|---|---|
| 1397 | 275 (275–275) | – | – | none of 4 | never |
| 1862 | 325 (325–325) | 325 (325–325) | 0.13 (0.10–0.16) | none of 4 | never |
| 2328 | 425 (425–450) | – | 0.16 (0.11–0.23) | none of 4 | 18,000 |
| 2794 | 612 (575–625) | 562 (550–575) | 0.39 (0.25–0.49) | 8,575 (5,525–11,500) | 6,600 |
| 3259 | 812 (800–850) | – | 0.97 (0.73–1.33) | 3,462 (2,675–3,625) | 4,100 |
| 3725 | 988 (950–1,075) | 1,075 (1,025–1,150) | 2.8 (2.4–3.5) | 2,288 (2,175–2,400) | 3,000 |
| 4190 | 1,162 (1,125–1,250) | – | 4.2 (3.7–5.6) | 2,138 (1,775–2,275) | 2,400 |
| 4656 | 1,375 (1,350–1,475) | 2,350 (2,300–2,550) | 7.1 (6.4–8.1) | 1,925 (1,875–2,025) | 2,050 (fitted here) |

The GPU runs of `runs/bounded/cells-N` that were there (seed 11, and 17 from 1397 on, 20,000 updates) agree: 94 and 91 held-out cells of 4,656 at most at `N = 1397`,
179 and 430 at 2328, half of them after 10,662 and 6,726 updates at 2794, 3,521 and 3,640 at 3259, 2,264 and 2,304 at 3725. At 466 and 931 (seed 11): 89
at most. A network that knows only `0 / b = 0` answers about 48, and one that guesses the rest too about 96.

- **The first 700 updates are the list's, the same one as for shuffled answers.** What only trained cells are lifted by, `a / b` against shuffled (seed 11):
  3.6 and 3.5 at update 450, 4.8 and 4.6 at 700, 6.3 and 6.1 at 1000 (`N = 4656`). Then they part: 6.1 and 11.1 at 2000.
- **The last half of the trained cells is not learned by the list.** With shuffled answers half of the 4656 cells are right after 1,025 updates, as on `a / b` (1,025),
  but 99% after 2,350, not 1,375. On `a / b` the waves bring the rest.
- **The waves keep one clock while the push lasts.** At update 450 the median lift is 0.11 at 4656 and 0.13 to 0.18 at the other `N` from 1862 on. From 450 to 1000 it
  grows `e^4.8`, `e^5.5`, `e^5.4`, `e^4.7` per 1,000 updates at 4656, 4190, 3725, 3259, and `e^3.7`, `e^2.5`, `e^1.4` at 2794, 2328, 1862, where the list is done before the middle of that time.
- **What a list can hold falls with `N`.** Lift of the shuffled answers after 5,000 updates (2 seeds): 32.0 and 29.9 at 1862, 23.3 and 23.6 at 2794, 19.6 and 19.1 at 3725,
  16.0 and 16.4 at 4656, near `N^-0.7`. On `a / b` at 4656 the lift is 35 to 38 after 5,000 updates (10 GPU runs), of it 32 to 35 on held-out cells too.

## A network slower at lists needs fewer cells (predictions 12, 13 and 15, made before the runs)

Seeds 11 and 17; updates to 99% of the trained cells, then to half of the held-out ones.

| `N` | `W 64, H 64` (14,400 weights) | `W 128, H 128` (45,184) | `W 128, H 256` (77,952) |
|---|---|---|---|
| 1862 | 1,100, 1,125: never, never | 325, 325: never, never | – |
| 2328 | 1,800, 1,575: 6,050, 6,800 | 425, 425: never, never | – |
| 2794 | 2,250, 1,925: 3,075, 2,800 | 625, 575: 11,500, 7,650 | – |
| 3259 | 2,350, 2,300: 2,975, 2,825 | 800, 800: 3,525, 3,625 | 475, 475: 5,025, 7,150 |
| 4190 | – | 1,150, 1,125: 2,050, 1,775 | 725, 750: 2,525, 2,925 |

More room makes the network generalize later, less room sooner, in each of the 10 pairs of neighbouring shapes where one of the two answers (1 in 1,024 if the
shapes were alike and the pairs independent, which two seeds at four `N` are not). The waves of the small network are not faster: 0.41 to 0.96 at update 1000 at 2794, against 0.75 to 2.4.
It is the list that is slower.
The small network fails at 1862, where a wave is paid no more than a list.

## What became of the predictions

| | prediction | result |
|---|---|---|
| 1 | best shuffled unit paid 1.0 for `N ≤ 900`, 1.7 to 2.4 at 4656; best wave at most 30% over `N / 1330` | failed: 1.6 to 1.9 for `N ≤ 931`, 2.3 to 2.6 at 4656; the best wave is frequency 48, paid `√96 N / 96²`, 44% over |
| 2 | ascents that end in waves: 0 at 466, half between 1400 and 2000, over 0.9 at 4656 | held: 0; 0.15 at 1397 and 0.99 at 1862; 1.00 |
| 3 | epoch 0: the shared part has 0.25 of the push and of the gradient; list over 5 times the shared lift at epoch 100 and below it at 200 | the push 0.250 on 8 networks (held), the gradient 0.004 (failed), the lifts held |
| 4 | shared part of the gradient over 0.5 by epoch 100, 0.7 at 150 to 200, under 0.3 at 300; the rest takes nothing off the held-out loss | failed: 0.05, 0.19 and 0.27, 0.46 (4 networks); the rest helps held-out cells, for it holds the unlearning of the first answer, `a` |
| 5 | updates to half of the held-out cells `∝ 1 / (A(N) − 1)` | partly: within 31% at the five `N` that generalize, 8,575 against 6,600 the worst; at 2328 none by 20,000, not 18,000. The rivals are worse: a constant is 4.2 times off at 2794, `1 / N` 2.5 times, `1 / (1 − 1550 / N)` 2.8 times and it lets 2328 generalize by 4,100 |
| 6 | shuffled 4656 learned within 3,000 updates and at least 1.3 times slower; the same speed for `N ≤ 2328` | held: 2,350, 1.7 times; 325 and 325 at 1862 |
| 7 | lift of trained answers 1.6 times the shuffled one at 4656, the same at 1862 | 2.2 times at 4656 (failed, larger), 0.97 at 1862 (held, read at update 2,000) |
| 8 | yields of clock and list equal at epochs 0 to 3, 5 to 1 at 100, 20 to 1 at 150; pairs 50 to 1 at epoch 0 | held at the start (1.01, 1.00, 0.95) and for the pairs (266), failed later (2.3 and 6.5) |
| 9 | the list's yield changes under 3 times from epoch 30 to 150 | failed: 10 times |
| 10 | shuffled 4656: 40% as soon as `a / b`, 99% twice as late | half held: the first half as soon, 99% 1.7 times as late |
| 11 | waves grow at one rate at `N ≥ 2328` (25%), the list's lift at 450 `∝ 1 / N` | partly: one rate for `N ≥ 2794` (24% less there), half of it at 2328; the list goes like `N^-2.4` (5.3 times from 4656 to 2328, not 2) |
| 12 | `W 64, H 64`: list 1.5 times slower; half of the held-out under 5,000 at 2794, under 2,800 at 3259 | list 2.9 to 3.6 times slower, 2,800 to 3,075 at 2794 (held); 2,825 and 2,975 at 3259, sooner than the larger network but missing 2,800 |
| 13 | `H 256`: list in 0.85 of the time or less, over 5,000 at 3259, over 1.1 times at 4190 | held: 0.59 to 0.67; 5,025 and 7,150; 1.23 and 1.65 times |
| 14 | the waves at the 99% mark give the time by one rule for all shapes, 6 of 8 within 1.5 | failed: 3 of 8. The rule orders the `N` of one shape, not the shapes, nor the seeds of one `N` |
| 15 | the small network answers half at 2328 within 8,000 updates, and not at 1862 | held: 6,050 and 6,800; at most 148 and 154 of 4,656 |

## What is derived, measured and guessed

- *Derived*: the pay of a wave `√48 N / 96²` and of a single cell 1; that the shared part of the first push has a quarter of its power. *Computed*, not derived: what the
  best list unit is paid and where ascents end.
- *Measured*: the tables above. *A guess that fits*: that the form `1 / (A(N) − 1)` is the law of the time; it has no derivation and misses `N = 2328`.
- *Not separated*: the smaller network differs in `W` and in `H`, and its room for a list goes with its speed. "Slower at lists" is read from the 99% mark, not set by hand.
- The price is that of free signals `u, v, w` and of the product `u v w` alone. The network has one table for all three, 128 units and a bounded activation.
- One rate, one decay, one task; the critical `N` depends on them. "Never" means not within 12,000 updates (20,000 on the GPU runs), when the trained loss
  is near 1e-6 and a gradient is close to Adam's `ε`; training of 100,000 updates was not tried.

## Commands

```
memory shuffled SEED OUT                 # a table for train --table
memory prices prices.csv 200 11,17,23,29,31 466,931,...,4656,9312
memory train 128 1 128 division 12000 300,450,700,1000,1500,2000 11,17,23,29 4656,...,1397 division --bound 6
memory train 128 1 128 shuffled 5000 300,450,700,1000,1500,2000,5000 11,17,23,29 4656,1862,2794,3725 shuffled --bound 6
memory train 64 1 64 small 12000 300,450,600,800,1000,1250,1500,2000,2500 11,17 2794,3259 division --bound 6     # fewer: 2328,1862
memory train 128 1 256 large 8000 (the same) 11,17 3259,4190 division --bound 6
memory follow 128 1 128 OUT.csv FOLDER/e*.bin --bound 6 --cells N [--table SEED]
memory race CURVES.csv READINGS.csv...   # the race table
```

# The log: argument and predictions as committed before the runs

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

## Predictions, set 6 (after a review; written before any of these runs)

The review showed three things in the runs above: `a / b` is learned by heart more slowly than shuffled answers, `N = 2328` generalizes after all
(half of the held-out cells after 34,000 and 42,000 updates on two of three seeds of the reviewer's trainer), and cells with shuffled answers added to the true ones do not bring the
waves sooner although they keep the list busy: none of 16 networks. So "price" was measured with the wrong list, and "time" was never tested alone.

16. *The right list.* A shuffled table lets one row hold the same answer several times, `a / b` never. A random Latin square
    has the same rule as `a / b` and no group. On it the best list unit is paid 1.5 to 1.9 at `N = 4656` (shuffled 2.5) and 1.45 to 1.6 at 1862 (`a / b` 1.50 to 1.55), no ascent ends as a wave, and
    the network learns it as slowly as `a / b` at first: trained loss at update 450 within 0.15 of that on `a / b` for each of 4 seeds, so
    above the shuffled one. To 99% of the trained cells it takes longer than the shuffled table (over 2,350 updates).
17. *Added wrong cells, on the GPU, new seeds 37 and 41.* 3725 true cells alone: half of the held-out cells by 2,700 updates. With 931 shuffled cells more:
    not within 12,000. 2328 true and 2328 shuffled: at most 200 held-out cells.
18. *Fewer cells for longer.* `N = 1862`, 60,000 updates, seeds 11, 17, 23 (CPU) and 17 (GPU, 50,000): none reaches half of the held-out cells.
19. *Does the end of the push stop the waves?* After update 500, when the list is done, the loss is that of the logits over 4, so that an
    answered cell goes on pushing; the cells, the network, the batches and the first 500 updates are those of the runs above. If the end of the push is
    what stops the waves, `N = 2328` reaches half of the held-out cells within 8,000 updates on all of seeds 11, 17, 23 (it had at most 192 cells at 12,000),
    and 1862 on at least 2 of 3 within 12,000. If it is not, they stay under 1,000 cells. Where a list is paid more than a wave the push does not help:
    `N = 931` stays under 200 cells. At 1397, where 14.5% of the ascents end as waves, I do not know.

## Predictions, set 7 (written when seed 11 of prediction 19 was read: at most 165 held-out cells at `N = 2328`, 100 at 1862, 92 at 1397)

20. *Did the push stay on?* If it did, the trained cells' loss of the logits over 4 is above 0.01 at update 12,000 at `N = 2328`, where the loss that the runs above
    train on is near 1e-6, and the gradient of the trained loss is at least 100 times longer than there.
21. *Where waves do come.* The same temperature after update 500 at `N = 2794` and 3259, seeds 11, 17, 23 (without it: 11,500, 7,650, 9,500 and 3,525, 3,625, 3,400
    updates to half of the held-out cells). If the end of the push is the brake, all three at 2794 are there within 5,000. After seed 11 above I expect no gain: no
    run in less than two thirds of its time without the temperature.

## Prediction 22 (written when the prices of the Latin squares were read, before any state below `N = 2328` was read by frequency)

Against the best list unit of a random Latin square an ordinary wave is paid more from 2,004 to 2,026 cells on (5 splits), and frequency 48, paid `√2` more, from
1,312 to 1,358 on. So at `N = 1862` only frequency 48 is worth learning.

22. In the networks trained at `N = 1862` (three of 60,000 updates, three of 12,000 with the temperature) frequency 48 has the largest drive of all 48 frequencies in at
    least 5 of 6, and the median of the other frequencies is under a fifth of it. By chance one frequency named beforehand comes first in 1 network of 48. At
    `N = 931` (the temperature, three networks) it comes first in none.

## Predictions, set 8 (written when five of the six runs of prediction 21 were not all read: seeds 11 and 17 at 2794 and seed 11 at 3259)

Prediction 21 went against me: with the push kept on, half of the held-out cells came after 2,950 and 1,725 updates at 2794 (11,500 and 7,650 without) and 1,475 at 3259
(3,525). At 2328 and below it changed nothing. So a new rule, to be tested: the *price* on the trained table decides whether the waves can win, and the *push* of the
cells that pay them decides how soon. Let `R` be the pay of an ordinary wave, `K / 1330` for `K` true cells, over the best list unit on a table of the same kind without a group (a Latin square, with
the same share of cells shuffled). On `a / b` alone `R` is 0.94 at 1862, 1.12 at 2328 and 1.29 at 2794.

23. `R` of the mixtures: above 1.15 for 3725 + 931, 0.95 to 1.15 for 3259 + 1397, below 0.95 for 2794 + 1862, below 0.8 for 2328 + 2328. So one order of `R` holds `a / b` alone and the mixtures: those
    above 1.2 get to half or are on their way at 12,000 updates, those below 1 stay under 200 held-out cells.
24. The temperature 4 after update 500 on the mixtures, 8,000 updates, seeds 11, 17, 23: 3725 + 931 gets to half of the held-out cells on all three (at most 1,830 cells in 12,000 updates without it);
    2794 + 1862 stays under 300 on all three. If added wrong cells were a brake of their own, the first would fail; if the push were all that counts, the second would.

## Prediction 25 (written after 19 to 24 were read; a check of the intervention, not of the theory)

25. Prediction 20 was read at `N = 2328`, where the temperature did not bring the waves. At `N = 2794`, where it did, seeds 11, 17, 23: the mean step of Adam over the
    trained cells' push is at least 3 times larger with the temperature than without it at update 2,000, and at least 5 times at 4,000.

## Prediction 26 (written when prediction 25 was read: it failed on seed 23)

At `N = 2794` the step with the temperature is 14 and 15 times the one without it at update 2,000 on seeds 11 and 17 and 6.6 and 6.2 times at 4,000, but 0.8 and 0.3 times on
seed 23. The curve of that run has a burst of the loss at both places (0.009 to 0.033 three epochs after the first, 0.03 around the second), so one saved state may say little. The test is many states:
42 of them, evenly from update 1,500 to 3,960, the same seeds.

26. The median step over the 42 states is at least 5 times larger with the temperature than without it on each of the three seeds, 23 included; without it at most a quarter of the states
    have a trained loss above 0.01. If seed 23 fails again, the temperature did not keep the push on there, and its shorter time (2,375 against 9,500 updates) has another cause.
