# A small model with the same three stages

Track `small-model` of [`task.md`](../task.md). Program: `capri-milli-mixed why small-model`,
[`small_model.rs`](../../capri_milli_mixed/src/why/small_model.rs) and the files of `small_model/`.

## The model

The products `h_i = u_i(a) v_i(b)` are read twice, `z(a, b, c, q) = Σ_i h_i [ T_i(c, q) + Σ_j f_j(i) g_j(c) w_j(q) ]`: by a *table* `T`, a number for
each `(i, c, q)`, which shares nothing between two `c`, and by *units* `f_j g_j w_j`, which can share a rule. Cross-entropy, a small prime `p`,
`a ≠ 0`, whole pairs `(x, c)` hidden, binary64. No basis is put in. It is trained by gradient descent on all triples (*descent*) or by the network's
AdamW on drawn batches (*AdamW*).

## The equations

**One equation, twice.** Near its saddle each wave of a division unit, and each wave of a sum unit, is three complex numbers with

`x' = push (y z)* − decay x`,  `y' = push (x z)* − decay y`,  `z' = push (x y)* − decay z`   (`*` the conjugate).

`push = rest / ((p − 1) √p)` for the division, `rest · d / (p − 1)` for the sum: `d` is the length of a pair's products and `rest` the part of the answer that
is still missing, 1 at the start and a percent or two once the table is right. While the push is constant this is solved. Without decay the three
are infinite at `wait / push`, `wait` a number of the start alone, `1 / r` for three equal aligned ones of size `r`. The decay bends the clock to
`(1 − e^(−decay t)) / decay`, which ends at `1 / decay`. So with `S = decay · wait / push`

`time = −ln (1 − S) / (rate · decay)` updates, and **never if `S ≥ 1`**.   (1)

- *Standstill*: `push` is constant, as nothing is known yet. `wait` goes as one over the size of the start.
- *Switch*: the table at rest holds the push where its own decay is made good, so `push ∝ decay`, and `S` hardly hangs on the decay: it is the unit's least
  size that grows, over the size it has. The time then goes as `1 / (rate · decay)`.
- With a share `h` of the pairs hidden the table is pushed `1 / (1 − h)` harder in the cells it sees and the units are not: `S ∝ (1 − h)^(−2/3)`.

For units that are no waves the push is the slope of the loss itself, frozen, and `wait` is found by following the unit alone (`unit_wait`).

**With AdamW** each push is divided by the noise of its own gradient, which has the sizes of the other two factors in it. What is left is the cosine `α` of a
weight's direction with the useful one, `α' = (θ / N) · rest · α² − (θ² / 2) α`, `θ = √(2 · rate · decay)` the size of a step against weights at rest and `N` the noise
for a rest of 1. So again (1), with `rate · decay = θ² / 2`, and
- *Standstill*: `S = θ / θ₀`, `θ₀ ∝ 1 / N`. The time is `−2 ln (1 − θ / θ₀) / θ²`: least at `θ = 0.72 θ₀`, without end at `θ₀`, and as `1 / θ` far below it. The size of the
  first weights does not come in once the steps have outgrown it.
- *Switch*: `rest` is what the blur of the table leaves, `∝ θ N`, so `N` and `θ` cancel in `S`: the time goes as `1 / (rate · decay)` whatever the batch.

This is a mean-field argument, not a derivation: that the noise is a constant and that the products stay balanced is put in.

## What was seen before this page (exploration, seeds 0 to 5)

Descent at `p` = 11: the exit from the standstill (loss 0.25 below its start) came at 0.99, 0.97 and 0.91 of the time foretold for starts of 0.05, 0.1 and 0.2.
Units put in at the table's rest left it if `S < 1` (24 of 24 runs but one, `S` = 1.04) and 1.0 to 1.2 times later than foretold for `S` of 0.8 to 0.87. AdamW at
`p` = 11, 23: hidden pairs come last and at about `1 / (rate · decay)`; there is no standstill to speak of (some 200 updates). With few products (12) and units (23) at `p` = 23
the table stage lasts 10,000 to more than 60,000 updates and ends within a few thousand.

## Predictions, before the runs

Seeds 100 and up, none seen. *Exit*: loss 0.25 below the start. *Leaves*: the units' lead of the answer passes a tenth of the table's.

| | Runs | Foretold |
| --- | --- | --- |
| D1 | descent, `p` = 7, 13, 17, start 0.05 and 0.1, decay 0, 5% of the pairs hidden, 12 seeds each | exit over foretold time 0.93 to 1.01 at 0.05 and 0.88 to 1.01 at 0.1 in 90% of the runs |
| D2 | `p` = 13, start 0.1, the decay set for each seed so that `S` = 0.5, 0.9, 1.1 | 0.85 to 1.02 of `−ln (1 − S) / (rate · decay)` in 90%; none of 12 leaves at 1.1 within 10 times the wait |
| D3 | `p` = 13, rates 0.25 and 4 against 1 | exit times rate the same to 3% |
| D4 | units put in at the table's rest, `p` = 13, decay 5e-4, start 0.08 to 0.2, 12 seeds each | `S < 0.9` leaves, `S > 1.1` does not, 95% each; the waits of the first 0.9 to 1.5 of the foretold |
| D5 | the same at start 0.15, decay 2.5e-4 to 2e-3 | median `S` changes by less than 1.35 over the 8 times; wait times decay by less than 2 |
| D6 | the same with 5%, 20% and 40% of the pairs hidden | median `S` 1, 1.12, 1.36 times that at 5%, each to 10% |
| A1 | AdamW, `p` = 11, `rate · decay` 2e-4 and 8e-4, each as rate 0.005 and as 0.02, batch 64, half of the triples, 12 seeds | time to half of the hidden pairs times `rate · decay`: the four medians within a factor 1.6 |
| A2 | first weights 0.1 and 5 times as large | medians within a factor 1.3 |
| A3 | batches of 16 and 256 against 64 | medians within a factor 1.5 (noise 4 times apart) |

**The real network.** Its standstill, 12,500 to 33,000 updates at `θ²/2 = rate · decay = 10⁻⁴`, is `−ln (1 − S)` = 1.25 to 3.3, so `S = θ / θ₀` = 0.71 to 0.96: it trains
just under the wall. Hence, with `--stop` at the exit (10% of the other held-out triples), seeds of the cohort and its times as the control:

| | Runs | Foretold | If the standstill is a drift without a wall |
| --- | --- | --- | --- |
| R1 | the first matrices 1/4 and 4 times as large, 4 seeds each | median ratio to the control 0.75 to 1.33 | |
| R2 | decay 0.02 and 0.04, 4 seeds each, 60,000 updates | `S` = 1.0 to 1.36 and more: at most half leave at 0.02, at most one at 0.04 | all leave, 0.7 or 0.5 and 0.5 or 0.25 times sooner |
| R3 | decay 0.005 and 0.0025 | 1.0 to 1.3 times and 0.8 to 1.4 times the control | 1.4 or 2, and 2 or 4 times |
| R4 | the clock's shape `A` in the cohort's table stage | `A^(−1/3)` goes as `X₀ − C e^(rate · decay · t)`, its rate not fitted: from two models 10,000 updates apart the time until the shape passes the table to a factor 1.5 (median) | |

## Changed before the runs R1 to R3: the recorded runs already speak against R2

Read after the page above was committed, before any run of the network by this track: the logs of `runs/hidden-pairs`. First 10% of the other held-out triples, median
(and range), in thousands of updates: 18.75 (11.75 to 37.75) at `rate · decay` 1e-4 (11 seeds of the cohort); 33.1 (21 to 61.5) at 3e-4 (rate 0.003, decay 0.1, 10 seeds of
10); at 1e-3 none of 5 in 397,000 updates at the full rate, two of them in the cooldown. So the wall is there and it is no wall: at 3e-4, where (1) gives `S` = 1.23 and more and so
never, all ten leave, only later. The equation has no chance in it, and a step is mostly a draw. With the draws `α` wanders and may cross its least size by chance, at a rate that
falls as `e^(−(θ / θ₁)²)`, as for any barrier whose height over the noise goes as `θ²`:

`time = K / θ² · e^((θ / θ₁)²)`.   (2)

`K` and `θ₁` are fitted to the two medians: `θ₁²/2` = 1.2e-4 and 0.8e4 updates of `1 / (rate · decay)` at 1e-4. Its form is an argument and not a derivation. It foretells the
medians in between and below, none of which was run:

| Decay at rate 0.01 | 0.0025 | 0.005 | 0.01 | 0.02 | 0.04 |
| --- | ---: | ---: | ---: | ---: | ---: |
| (2), thousands of updates | 40 | 24.8 | fitted | 21.6 | 57.5 |
| drift at the pace `θ²`; `θ` | 75; 37 | 37; 27 | 18.75 | 9.4; 13.3 | 4.7; 9.4 |

R2 as first written (at most half leave at 0.02) I now expect to fail. The new prediction: the median of 4 seeds within a factor 1.5 of (2) at each decay, and all five decays in the
order of (2). R1 stands. The track `warmup` found the same runs by itself and asks for the edge at higher rates and decays.

The product model under AdamW has no such trap at any decay tried (seeds 0 to 5, exploration, `p` = 13 and 23, decay to 1): its table reads the products of the first,
random `u` and `v` and learns from them at once, by a push of degree 1. So its standstill is that of descent only.

## More predictions, before their runs

- **D7**, all three stages in one run of descent: `p` = 13, half of the triples of the seen pairs, 8 pairs hidden, first weights 0.05 (division) and 0.2 (units) from update 0, rate 2,
  decay 2e-4, 12 seeds. The exit at 0.8 to 1.02 of the foretold time although half of the triples are missing; at least 9 of 12 pass 90% of the held-out triples
  before 10% of the hidden pairs; at least 8 end with all hidden pairs right by 30 / (rate · decay · 10) = 7,500 updates or more after the exit.
- **A5**, AdamW with 4, 16 and 47 of the 156 pairs hidden, `p` = 13, otherwise as A1 at 2e-4: the median time to half of the hidden pairs grows with their number, by 1.2 to 2.5
  times from 4 to 47.
- **R4 is already lost.** The track `foretelling` reads the clock's shape `A` and the table `T` of the shared runs. On `s100` to `s110`, two models 10,000 updates apart and `A^(−1/3)` give the time
  to `A = T` to a factor 2.15, not 1.5, and say of 56 of 78 models of runs that did not switch by 160,000 that they would. Seen on the same seeds: `1 / A` falls about on a line, 0.25 every
  10,000 updates in `s107` for 80,000 updates and 0.08 to 0.11 in `s102`, `s103`, `s109`. So `A' = g A²` with a `g` of each seed's own, and not `A^(4/3)`. To be tested on `s111` to `s131`, whose
  readings I have not seen: the line of `1 / A` foretells the time better than `A^(−1/3)`, than a line of `ln A` and than the law of the share with `g` = 0.63; the median
  error of the seeds is below a factor 2.

## A second round of predictions, before its runs (after D1 to D7, A1 to A3 were read)

What the first round broke: with half of the triples the exit comes at 0.52 to 0.96 of the foretold time (D7), as the missing half pushes too; units with `S` < 0.6 take 2.5 times
the foretold wait (D4). `Single` now follows one unit under the slope of the loss as it stands, triples, mask and all, with no wave put in. On seeds 0 to 5 it gives the exit with
half of the triples at 0.98 to 0.99, and near the threshold the time at which the first unit is 1.5 times as long. Fresh seeds, 200 to 211, `p` = 13:

- **D8**: half of the triples, start 0.05 and 0.1, decay 0: exit over foretold 0.96 to 1.0 at 0.05, 0.93 to 1.0 at 0.1, all 12 each.
- **D9**: units of start 0.13, 0.14, 0.15 put in at the table's rest (decay 5e-4). Of the runs with `S` from 0.75 to 0.97: the median wait until the first unit is 1.5 times as long is
  0.95 to 1.25 times the foretold, and the unit foretold is the one that comes first in at least 60% (chance: 1 of 78).
- **D10**, before its run: the three stages at `p` = 11 as in the exploration, all triples of the seen pairs, 5 pairs hidden, starts 0.05 and 0.2, rate 2, decay 2e-4, seeds 100 to 111, 40,000 updates.
  The exit at 0.93 to 1.0 of the foretold; all seen triples right before half of the hidden pairs in 12 of 12; all hidden pairs right at the end in at least 8. And with decay 0, otherwise
  the same: in at most 3.

## The trap: AdamW's standstill as an equation of its own, before its tests

Written when 8 runs of R2 and R3 were in (decay 0.005: 26.25, 21.25, 42, 20.25; decay 0.02: 43.25, 17.75, 27.5, 19.5 thousand updates to 10%, `s100` to `s103`) and none at 0.0025 and 0.04, with other
first matrices or with other batches. `trap.rs`: one planted product, three vectors with a slope `x₀ y₀ z₀` under a draw that goes by the sizes of the other two vectors. Under AdamW
`u = x₀ / |x|` and its like follow, in the time `t = rate · decay · updates`,

`u' = G v w − u + √2 · white noise`,  `G = (√2 / noise) / √(rate · decay)`,   (3)

`noise` being the draw over the slope for a wave of size 1. All constants are derived. (My first `G` had a factor `√(1/19)` for the momentum, which is wrong; the comparison with the trained
product, 10 times too fast, showed it.) The three numbers sit in a hollow round 0 with a rim of height `1 / (2 G²)`, so the wait is `W(G, tries) / (rate · decay)` and
has the form (2) at a high rim. Against the product trained by AdamW itself (60 draws each, rates 0.003 to 0.03, decays 0.01 and 0.1): the medians agree to 20% wherever both are finite, for `G` from
0.7 to 8.6.

For the network two numbers are unknown: `G` at the plain recipe and the number of products that try. The two *recorded* medians, 1.875 at 1e-4 and 9.93 at 3e-4 in units of
`1 / (rate · decay)`, give `G` = 0.47 and 300 tries. It then says at 0.005 and 0.02 21.8 and 19.9 thousand (seen by then: 23.75 and 23.5). Foretold, not seen:

| | (3), median | Failed if |
| --- | --- | --- |
| **N1** decay 0.0025 | 27 thousand (law (2) said 40) | the median of 4 is outside 18 to 41 |
| **N2** decay 0.04 | rest 30 and more in units of 2,500: 75 thousand and more | more than 1 of 4 leaves by 60,000 |
| **N3** batch 512 at the plain recipe, runs of the track `batch-noise` (4% of the held-out, limit 60,000): the draw is twice as large, `G` = 0.235 | hundreds of thousands: none leaves | more than 1 of 6 leaves |
| **N4** batch 8,192, the same track: `G` = 0.94 | 7 thousand and the warmup, so 7 to 12 | the median of 4 is above 14 |
| **N5** any run at `rate · decay` = 3e-4, whichever of the two is raised; at 9e-4 | 32 (18 to 97) thousand; none by 60,000 | medians outside 21 to 48; more than one in six |

N3 is the test that parts (3) from everything that goes by the size of the steps alone, which says "as before" there. The spread between seeds is not foretold well: (3) gives 14 to 22 thousand for the
middle 80% at the plain recipe, the 11 seeds have 11.75 to 37.75.
- **D11**, before its run: D10's exit again after a repair made on D10's seeds (the table's column starts with what the units, 0.2 large, add to it, and the time bends with the decay). Fresh seeds 300 to 311, 1,200
  updates, `p` = 11 and the same with `p` = 13: exit over foretold 0.93 to 1.06 in at least 11 of 12 each.

**The product model does have this trap** (exploration, seeds 0 to 11; I had said that it has none, as I had not gone far enough). `p` = 23, 12 products, 23 units, half of the triples, rate = decay, so that
the weights rest at 0.7, where they also start. Median updates to 10% of the held-out triples with batch 4: 980, 780, 845, 1,190 at `rate · decay` = 0.4, 0.9, 2.0, 3.6 thousandths; at 6.4 most
and at 10 and 17 none of 12 leaves in 6,000. A fall, a least time and a wall, as in the network. As the draw goes as `1 / √batch`, (3) has only `rate · decay / batch` in it:
`updates(k · batch, k · rate · decay) = updates(batch, rate · decay) / k`. Foretold for seeds 100 to 111, not seen:

- **N6**, `p` = 23. Batch 8, rates 0.0424, 0.0636, 0.0849, 0.113: 390, 423, 595, more than half never (6,000 / 2 updates). Batch 16, rates 0.06, 0.09, 0.12, 0.16: 195, 211, 298, never (1,500). Batch 4 itself, rates 0.03,
  0.045, 0.06, 0.08, as the control. Each median within a factor 1.3 of batch 4's of the same seeds, scaled. If the batch did not matter, they would be 2 and 4 times above it.
- **N7**, `p` = 47, 12 products, batch 16. With the noise of a wave, `p^1.5 / (0.7 √batch)`, the same curve lies at 0.47 times the `rate · decay`: rates 0.0206, 0.0309, 0.0411, 0.0548 give 1,660, 1,800, 2,530,
  never (12,800). Within a factor 1.6; a weaker guess, as the number of tries and the least useful size change with `p`.
- **A6**, before its run: A2's control (`p` = 11, AdamW, rate 0.01, batch 64, starts 0.1, 12 seeds) with decay 0 in place of 0.02: at most 3 of 12 have half of the hidden pairs right by 20,000 updates;
  with decay 0.02 all 12 had by 3,000.

## The rule of the batch in the network, with nothing fitted, before its runs

Known by now: N1 failed (decay 0.0025: 1 of 4 leaves, at 20.75 thousand; the other three learn their training triples by rote, 10% of them by 60,000, while the held-out loss rises to 5.15), N2 failed (decay
0.04: 32, 45, 42.75 thousand and one that stays), N3 held (batch 512: none of 6, the cohort's same seeds all). The fitted numbers of (3) are therefore not to be trusted, but its form has a rule without them, N6's:
`updates(k · batch, k · rate · decay) = updates(batch, rate · decay) / k`, the warmup scaled too. `recipe` with the same number of epochs scales the warmup by itself. Seeds 100 to 107; the
cohort's median there is 19.1 thousand to 10% of the held-out triples.

- **N8** batch 4,096 and decay 0.02: median 9.6 thousand (6.4 to 14.3). If the batch does not matter: 23.5, as at decay 0.02.
- **N9** batch 1,024 and decay 0.005, 80,000 updates at most: median 38 thousand (25.5 to 57). If the batch does not matter: 23.75, as at decay 0.005. A run by rote counts as one that stays.
- **N10**, before its runs (N8: 9.5, N9: 46.75 thousand, both held): batch 8,192 and decay 0.04, seeds 100 to 107, 20,000 updates at most: median 4.8 thousand (3.2 to 7.2). If the batch does not matter: 44, as at
  decay 0.04, so none by 20,000.
