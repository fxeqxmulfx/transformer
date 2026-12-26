# A small model with the same three stages

Track `small-model` of [`task.md`](../task.md). Program: `capri-milli-mixed why small-model`,
[`small_model.rs`](../../capri_milli_mixed/src/why/small_model.rs) and the files of `small_model/`. This page was corrected after a review; what that changed is the second section.

## Answer

**There is a small model with all three stages at one setting, with no basis put in**: products `u(a) v(b)` read by a table and by units `f(x) g(c) h(q)`, `p` = 13, AdamW, one triple a batch. At rate = decay = 0.01
its held-out triples stand near chance, then the seen pairs come right, then the hidden ones: half of them in 11 of 12 fresh seeds, all of them in 9.

- **A product that stands still is held by a rim** (cause, small model at `p` = 23, not tried at the setting above). A product with a wave of `a / b` put in by hand grows if the wave is large enough and falls back if it is not, and the size it needs grows with the noise: with the same rate and decay the same
  wave grows in 12 of 12 runs at batch 4 and in 0 of 12 at batch 1. But the exit is no single crossing: one product over the rim does not end the standstill sooner, twelve do (0.39 of the wait).
- **The network's standstill goes by `rate · decay / batch`** (cause; nothing fitted). `k` times the batch with `k` times the decay leaves about `k` times sooner over a factor 8. At four times the plain value of that number runs stand
  much longer, at a quarter of it many learn by rote, each seen at two batches. The rate does what the decay does: at batch 8,192 four times the rate frees 10 seeds of 10, where 3 of 6 left. That a *product with a rim* is what the network is held by has not been shown.
- **The decay makes the switch, in both** (cause). In the table stage of the small model, four times the decay cuts the wait for the hidden pairs to 0.28 of itself, and without the decay no run of 12 gets half of them. Carried over with nothing fitted: four times the decay cuts the network's wait to 0.28 too (six seeds, 0.22 to 0.30),
  and without the decay none of 5 seeds has even 10% of them after 1.4 times the wait.
- **More hidden pairs make the switch later in the small model** (cause): 4.7 times from 4 to 47 of 156, at the same number of training triples. Not tried in the network.
- **Not explained**: why seeds differ so much, what sets the length of the switch from the state of the table, and the pace of the clock's growth in the network. My laws for that lost.

## What the review changed

1. *Withdrawn*: that the AdamW standstill and the table and the switch had been shown together. They had not; the model above was found afterwards, and is another setting (V1 to V7).
2. *Corrected*: the wall at `p` = 47 (N7). I had foretold "never" by 12,800 updates; 10 of 12 seeds left, at 4,570 to 9,530, and the page said "never in 2,820" and "held". It also said that the run had 6,000 updates; it had 12,800. So 9 of 12 settings held,
   not 10, and the power 3 of `p` in the rule is not established: the reviewer's `p` = 31 obeys it at four settings, `p` = 47 has its wall higher.
3. *Narrowed*: formula (1) gives the first exit to 2 to 11% only for the table alone on all triples of the seen pairs. With half of the triples the exit comes at 0.77 to 0.93 of its time and with units at 0.35 to 1.02; the 0.948 to 0.989 that I had quoted for it
   were of `Single`, an integration from the weights. The 72 runs of D1 have no decay, so they test the wait and not the logarithm, which D2 tests at `p` = 13 alone.
4. *Narrowed*: "a smaller batch alone holds the network" is "leaves much later": 2 of 9 seeds are out by the loss at 60,000, and only one was followed to 120,000 and still stood.
5. *Added*: a second mark of the exit, the held-out loss below 4.3, because 10% of the triples can come up to 28,000 updates after the first character of `x`; the rival that only the number of *examples seen* counts, which foretells the same
   three medians. It is refuted at batch 512, where decay 0.0025 frees 3 of 3 seeds and 0.01 only 2 of 9, and at batch 8,192 (table below).
6. *Tested*: the rim, which had been a reading. A single product behaves as (2) says, up to the height of the rim; that the exit is one product's crossing is wrong.
7. *Corrected*: seeds are counted, not cases. The switch under descent needs the decay in 20 of 24 seeds against 0 of 24, not "12 of 12". The rise of the switch's time with the hidden pairs, 11 times, was partly the loss of 28% of the triples; the reviewer's
   runs with equal triples give 3.7 and 5.0 times. Equation (2) was compared at settings that were the same run twice: `trap` now runs each once.

**Not accepted, by number.** (a) The loss mark comes 5,000 updates or more before the 10% mark in 10 of the 32 cohort runs, not 12 (`exits runs/why/cohort`). (b) "Nothing shows a rim" holds for the network; for the small model it is refuted by P1 to P3.
(c) That equation (2) has no median within 30 at the gain 0.45: with 100 draws it is 28.7, and the trained product has 18.8 to 26.4.

## The models

The products `h_i = u_i(a) v_i(b)` are read twice, `z(a, b, c, q) = Σ_i h_i [ T_i(c, q) + Σ_j f_j(i) g_j(c) w_j(q) ]`: by a *table* `T`, a number for each `(i, c, q)`, which shares
nothing between two `c`, and by *units* `f_j g_j w_j`, which can share a rule. Cross-entropy, `a ≠ 0`, whole pairs `(x, c)` hidden. Trained by gradient descent on all triples
(*descent*) or by the network's AdamW on drawn batches (*AdamW*). The form, products of three, is put in; the bases are not.

## The equations

**Descent.** Near 0 a product of the division with its column of the table, and a unit of the sum, are three vectors, each pushed by the slope of the loss times the other two:
`x' = push · (y ⊗ z) − decay · x` and so on. While the slope stands still, the time without decay to infinity is a number `wait / push` of the start, and with decay

`time = −ln (1 − S) / (rate · decay)`,  `S = decay · wait / push`,  never for `S ≥ 1`.   (1)

For three waves in step `wait` is one over their size. For any start `Single` follows the three vectors under the slope as it stands, by integration.

**AdamW** divides the slope by the size of the draw. One product, `u = x₀ / |x|` and its like, `t = rate · decay · updates`:

`u' = G v w − u + √2 · white noise`,  `G = (√2 / noise) / √(rate · decay)`,   (2)

`noise` the draw over the slope. All three grow past a rim at `u = v = w = 1 / G` and fall back below it. For a wave in the small model the noise is `p^1.5 / (0.7 √batch)`. Derived, with the draw taken as larger than the slope. Against one
product trained by AdamW at 21 distinct settings (`G` 0.45 to 8, 100 draws each) the median waits are 0.58 to 1.51 of (2), within 30% at 18; at `G` below 0.6 the product is always the faster.

## One model with all three stages

`p` = 13, 12 products, 39 units, 7 of 156 pairs hidden, half of the other triples, first weights at 0.7. Seeds 500 to 511, foretold in `55e38c3b4` after an exploration on seeds 0 to 11. *Exit*: 25% of the held-out triples (chance 7.7%). Updates, medians.

| | Foretold | Came | |
| --- | --- | --- | --- |
| V1 rate = decay = 0.01, batch 1 | exit 1,500 to 2,500; exit, then 90% of the seen, then half of the hidden, in ≥ 11; all hidden in ≥ 8 | 2,050 (1,600 to 2,500); 3,600; 22,050 (10,300 to 39,700), 11 of 12 in this order; 9 | held |
| V2 the decay 0 | half of the hidden in ≤ 3, all in 0 | 0, 0 | held |
| V3 no units | half of the hidden in 0 | 0, though 90% of the seen come in 12 of 12 | held |
| V4 rate = decay = 0.08, 30,000 updates | ≤ 1 leaves | 0 | held |
| V5 batch 2 at 0.01414, batch 4 at 0.02 | exit · batch within 1.3 of V1; half of the hidden · batch within 2 | 0.88, 0.98; 0.71, and at batch 4 only 6 of 12 come there | exit held, switch failed |
| V6 from update 5,000 decay 0.04; 0.0025; 0 | wait to half of the hidden over V1's, seed by seed: 0.2 to 0.45; 1.6 to 3.5; ≤ 5 come there | 0.28 (0.11 to 0.57, 11 seeds); 1.8 (0.25 to 3.05); 0 of 12 | held |
| V7 4, 16, 47 pairs hidden, 894 triples each | later with more, 2 to 8 times from 4 to 47 | 13,350, 20,300, 62,550 (12, 10, 9 of 12): 4.7 times | held |

V2 hangs on the rate: at rate 0.02 without decay 5 of 6 exploratory seeds got half of the hidden pairs by 10,600 updates, and none all of them. At `p` = 11, batch 64, with decay 24 of 24 seeds get half and without 2 of 24; under descent 20 of 24 and 0 of 24, also after
160,000 updates (12 seeds); with the table alone 0 of 12 under either optimizer (the reviewer's runs, counted here by `read`).
The standstill of V1 is short, 0.2 / (rate · decay); the network's is 1.6 of these. In the small model a longer one, at rate = decay = 0.03 to 0.04, leaves too much noise for all hidden pairs to come right.

## The rim

`p` = 23, 12 products, 23 units, batch 4, rate = decay. At update 300 a wave of `a / b` with `u = v = w = s` is put into one product; the sham has another character in the table's part, which the loss does not push. *Holds*: `w ≥ s` 600 updates later. Seeds 500 to 511.

| | Foretold | Came | |
| --- | --- | --- | --- |
| P1 0.045, `s` = 2, 6; sham of 6 | ≤ 4, ≥ 11, ≤ 1 | 3, 12, 0 (`s` = 4, no forecast: 8) | held |
| P1 0.06, `s` = 3, 8 | ≤ 5, ≥ 11 | 2, 9 | 8 failed |
| P2 0.045 at batch 1, `s` = 6 | ≤ 3 | 0 | held |
| P2 0.0225 at batch 1, `s` = 6, four times as long | ≥ 10 | 12 | held |
| P3 0.06, waves of 6 in 1, 4, 12 products: exit over the sham's | 0.85 to 1.15, 0.6 to 0.85, < 0.55 | 1.08, 0.70, 0.39 | held |
| P3 waves of 3 in 12 products | 0.75 to 1.25 | 0.92 | held |

No sham of `s` ≥ 3 holds in any of 84 runs. The rim is some 1.2 to 1.6 times as high as (2) puts it: with the exploration, half of the waves hold at 3 to 4 where (2) says 2.5, and at 4 to 5 where it says 3.3. At 0.08, where the model stands for good, (2) puts it at 4.5 and not even `s` = 8 holds. A likely reason, not
tested: `u` and `v` have 22 weights each, so a wave can fill them only up to about √22 = 4.7, and (2) knows no such end. So the wall would be where the rim leaves the vector.

## The network's standstill

Median exit in thousands of updates, by the held-out loss below 4.3 and, in brackets, by 10% of the other held-out triples; how many leave by 60. Rate 0.01.

| Batch | decay 0.0025 | 0.005 | 0.01 | 0.02 | 0.04 |
| --- | --- | --- | --- | --- | --- |
| 512 | 41 (–), 3 of 3 ᵇ | | 2 of 9 ᵇʳ | | |
| 1,024 | | 31.75 (46.75), 8 of 8 | 27 (–), 6 of 6 ᵇ | | |
| 2,048 | 1 of 4, 3 by rote | 22.75 (23.75), 4 of 4 | **15.75 (19)**, 32 of 32 | 17.75 (23.5), 4 of 4 | 37 (44), 3 of 4 |
| 4,096 | | | | 8.4 (9.5), 8 of 8 | |
| 8,192 | | | 3 of 6 at 3.25 to 4.25, 3 by rote ʳ | | 4.4 (5.5), 14 of 14 ʳ |

ᵇ runs of the track `batch-noise`, stopped at 4%, warmup 4,410 at every batch; ʳ the reviewer's, all or some, at batch 8,192 and decay 0.01 watched to 16 and at batch 512 one of three to 120; the rest mine, warmup 1% of the schedule, seeds from 100. *By rote*: more than 6% of the training triples right with a held-out loss above a guess's 4.57.

- Down the diagonal, `k` times the batch and the decay: 31.75, 15.75, 8.4, 4.4; ratios to the recipe on the same seeds 2.02, 0.53, 0.28 by the loss and 2.44, 0.50, 0.29 by the 10%. Foretold 2, 0.5, 0.25.
- Beside the diagonal the two ways to fail lie on diagonals too: four times `rate · decay / batch` (2,048 at 0.04, 512 at 0.01) stands long, a quarter of it (2,048 at 0.0025, 8,192 at 0.01) learns by rote in 6 runs of 10. (2) contains the first and not the second.
- Between decay 0.005 and 0.02 the decay does nothing that can be seen, and the batch alone gives the same times. So "a fixed number of examples" is as good a rule there, and nowhere else in the table.
- **N11, the rate** (foretold: ≥ 9 of 10 leave, median to 10% 3.2 to 7.2; half by rote if the decay is what counts): batch 8,192, rate 0.04, decay 0.01, seeds 108 to 117: 10 of 10 leave, none by rote, median 5.9 (7.0). Held; against the 3 of 6 at rate 0.01
  chance gives this once in 28 (Fisher, one-sided). It is 1.5 times later by the loss than a quarter of the recipe's time and 1.3 times later than decay 0.04, so rate and decay are not quite the same thing.
- First matrices 1/4 and 4 times as large: 17.25 and 15.25 by the loss (4 seeds each), the cohort's same seeds 15: the size of the start does not matter within the spread.

## The switch in the network

Six seeds of the cohort from a model of the table stage, 14,000 updates or more before their 10% of the hidden pairs (chosen by a rule, before the runs). *Wait*: thousands of updates from there to half of the hidden pairs; the control is the cohort's own
run. The seeds were chosen because their own runs switch, so what a restart alone does matters: three of `batch-noise`, from 100, 106 and 107 with fresh moments and other batches, came within 1,000 updates of their run.

| Seed, from | 106, 70 | 107, 120 | 111, 50 | 112, 80 | 119, 50 | 123, 100 | |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| decay 0.01, the cohort | 21.75 | 17.75 | 19 | 22 | 19.75 | 23.5 | |
| S1 decay 0.04 | 6 | 5.25 | 5.5 | 5.75 | 5.75 | 5.25 | |
| ratio | 0.28 | 0.30 | 0.29 | 0.26 | 0.29 | 0.22 | median 0.28; foretold 0.32 (0.2 to 0.45): held |
| S2 decay 0, most hidden pairs right by 1.4 times the wait | 1.2% | 1.5% | 1.9% | 1.3% | 1.4% | not run | 0 of 5; foretold at most 1: held |

- Without the decay the other held-out triples stay at 99.7 to 100% right: the table is kept and the rule does not come. That is a cause on five seeds, where `capri_milli_mixed/README.md` had one (seed 4).
- V6 gave 0.28 too, but this does not make the small model a theory of the switch. The README's law, that the switch goes by the square of the steps against the weights, says 0.32 to 0.35 for these six waits `W` with nothing from the small model: the squared size of the weights falls to a quarter as `e^(−t / τ)`, `τ` = 1,250, which gives `τ ln (4 e^(W / 4τ) − 3)`. All six came sooner than that. Both
  models have `rate · decay` = 1e-4 here. The small model does not tell when a given seed switches.
- S2 stops at 1.4 times the wait. It shows that the decay is needed for a switch in that time and not that there would never be one. Seed 123 was dropped by the rule of the budget.

## Earlier predictions and outcomes

Seeds 100 and up are not in the exploration (0 to 11). 12 seeds an arm in the small model, 4 in the network. Committed before the runs that test them: D1 to D6, A1 to A3, R1 to R3 in `37ea2badf`; the law with chance in `2389a8ced`; D7, A5, R4 in `6835b7f55`; D8, D9 in `50bb198e0`; D10 in `6d473d571`;
N1 to N5 in `5dc9c0f96`; D11 in `aae9201ca`; N6, N7 in `c0bf07f47`; A6 in `752baa10f`; N8, N9 in `45b39741b`; N10 in `fc4951995`.

| | Foretold | Came | |
| --- | --- | --- | --- |
| D1 exit of the table alone, `p` = 7, 13, 17, starts 0.05, 0.1, no decay | 0.93 to 1.01 and 0.88 to 1.01 of (1) | 0.948 to 0.978 and 0.918 to 0.967, 12 seeds in each of 6 arms; tests the wait, not the logarithm | held |
| D2 the same, `p` = 13, the decay set so that `S` = 0.5, 0.9, 1.1 | 0.85 to 1.02 of (1); at 1.1 none | 0.938 to 0.969, 0.890 to 0.946; 0 of 12 | held |
| D3 rates 0.25, 1, 4 | the same to 3% times the rate | to 1.3% | held |
| D4 units put in under a finished table | `S` < 0.9 leaves, > 1.1 not, 95% each; waits 0.9 to 1.5 of (1) | 22 of 23 cases, 0 of 33; waits 2.1 (8 of 22 inside). The cases are 12 seeds at five sizes. With D5 and D6, 62 of 66 cases below 0.9 leave; two of the four others are at decay 2e-3 with `S` = 0.32 and 0.56 | half failed |
| D5 decay 2.5e-4 to 2e-3 there | `S` within 1.35; wait · decay within 2 | 0.53 to 0.90, so 1.7 (1.09 without 2e-3); 1.56 | half failed |
| D6 5%, 20%, 40% of the pairs hidden | `S` 1, 1.12, 1.36 | 1, 1.02, 0.99 | failed |
| D7 all stages, half of the triples, `p` = 13 | exit 0.8 to 1.02; ≥ 9 of 12 table first; ≥ 8 end with all hidden pairs right | 0.52 to 0.96 (of (1): 0.38 to 0.77); 6; 2 | failed |
| D8 exit with half of the triples, by `Single` | 0.96 to 1.0, 0.93 to 1.0 | 0.979 to 0.989, 0.948 to 0.975; of (1) it is 0.79 to 0.93 and 0.77 to 0.89 | held |
| D9 first unit to grow 1.5 times under the finished table, `S` 0.75 to 0.97 | median wait 0.95 to 1.25 of `Single`'s; the unit named right in 60% | 1.12 (0.86 to 2.05), 23 of 24 cases leave; 19 of 24 (chance 1 of 78). By seed: named right in most sizes in 8 of 11, in none in 2 | held |
| D10 all stages, `p` = 11, decay 2e-4; decay 0 | exit 0.93 to 1.0; seen before hidden 12 of 12; all hidden right in ≥ 8; ≤ 3 without decay | 0.45 to 0.95 (of (1): 0.35 to 0.79); 12 of 12; 7; 0. The reviewer's seeds 400 to 411: half of the hidden in 8, all in 4, without decay 0 | two of four failed |
| D11 D10's exit, the units' start put into the formula | 0.93 to 1.06 in 11 of 12 at `p` = 11 and 13 | 12 of 12; 6 of 12 (to 1.15) | half failed |
| A1 to A3 AdamW, time to half of the hidden pairs | goes as 1 / (rate · decay) to 1.6; free of the start to 1.3 and of the batch to 1.5 | 1.9; 16 (starts 0.01 to 0.5); 1.6 | failed |
| A5 4, 16, 47 of 156 pairs hidden, `p` = 13, batch 64 | grows 1.2 to 2.5 times | 1, 1.3, 11 times, 5 of 12 not by the end; with 654 triples each (the reviewer) 4 and 47 pairs differ 3.7 times, with 912 each 5.0 times | failed: steeper |
| A6 AdamW without the decay, 20,000 updates | half of the hidden pairs in ≤ 3 of 12 (with it 12 of 12 by 3,000) | 1 of 12 | held |
| N6 AdamW's exit, `p` = 23, batch 8 and 16, four rates each; batch 4: 760, 745, 1,470 updates, never in 6,000 | batch 4's curve, `rate · decay` and pace scaled, each median to 1.3; at the fastest more than half never | batch 8: 0.99, 0.97, 0.86, 1 of 12 leaves; batch 16: 1.00, 0.89, then 0.54 and 12 of 12 leave | 6 of 8 |
| N7 the same at `p` = 47, batch 16, rates 0.0206, 0.0309, 0.0411, 0.0548 | 1,660, 1,800, 2,530, never (12,800 updates), to 1.6 | 1,550, 1,530, 1,770, and **10 of 12 leave**, at 4,570 to 9,530, median 7,750; batch 4 at `p` = 23 given 27,000 updates, as many when scaled: 1 of 12 | 3 of 4; misreported before |
| **Network** | | | |
| R1 first matrices 1/4 and 4 times as large | median ratio to the cohort 0.75 to 1.33 | 1.04 (0.45 to 1.41); 1.36 (0.65 to more than 1.8) | half failed, by a hair |
| R2, first form: decay 0.02, 0.04 | at most 2 and 1 of 4 leave | 4 and 3 of 4 | failed |
| R2, R3 by a law with chance, `K / θ² · e^((θ / θ₁)²)`, `θ² = 2 · rate · decay`, two numbers fitted to recorded medians | decay 0.0025, 0.005, 0.02, 0.04: 40, 24.8, 21.6, 57.5 thousand, to 1.5, in this order | more than 60, 23.75, 23.5, 43.9 | failed at 0.0025 and in the order |
| N1 decay 0.0025, by (2) with two fitted numbers | 27 (18 to 41) thousand | more than 60: 1 of 4 leaves, three learn by rote | failed |
| N2 decay 0.04, the same | at most 1 of 4 by 60,000 | 3 of 4, at 32 to 45 | failed |
| N3 batch 512, plain decay (runs of the track `batch-noise`; foretold before they were made) | at most 1 of 6 above 4% by 60,000 | 0 of 6, one of them out by the loss at 44.75; the reviewer's: 1 of 3, at 52.25 | held; "none ever" is not shown |
| N8 batch 4,096, decay 0.02, 8 seeds, nothing fitted | 9.6 (6.4 to 14.3); 23.5 if the batch does not matter | 9.5 (8 to 18.5) | held |
| N9 batch 1,024, decay 0.005, 8 seeds, nothing fitted | 38 (25.5 to 57); 23.75 if not | 46.75 (23.5 to 66) | held |
| N10 batch 8,192, decay 0.04, 8 seeds, nothing fitted | 4.8 (3.2 to 7.2); 44 if not | 5.5 (4.25 to 8) | held |
| N4 batch 8,192, plain decay (the reviewer's runs) | 7 to 12; failed if above 14 | 3 of 6 at 3.5 to 5.25, 3 by rote at 16 | failed |
| N5 rate · decay = 3e-4 and 9e-4 by either | 21 to 48; at most one in six by 60 | not run | open |
| R4 the clock's shape `A`: `A^(−1/3)`; then `1 / A` on a line, seeds 111 to 131 | time to `A` = table to 1.5; to 2 and best of five laws | 2.2; 2.16 on the 14 seeds that switch, the share law with 0.63 has 1.66 | failed twice |

*Exit* of the network: the first report above 10% of the other held-out triples, thousands of updates; 2.1% is chance. Everything but the named option is the cohort's; the warmup is 1% of the updates of 2,000 epochs. Each seed: `exits runs/why/small-model/network/ARM`.

## Limits

- The step from the small model to the network is one of form and of ratios, not of times. Its noise of a wave would put the network's wall at `rate · decay` near 1e-2; it lies between 4e-4 and 1e-3. The two constants of (2) that I had fitted to the network failed at decay 0.0025 and 0.04 and are withdrawn.
- Of the network this page shows what the exit goes by. That a product of three with a rim is what is held there is a guess: any slope that is small under the draw, on weights whose size a norm divides out, would obey the rule of the batch. The test would be P1 to P3 in the network.
- In the small model one product over the rim does not end the standstill, and what else has to be there was not measured beyond the number of products.
- V1 to V7 are one shape at one prime. Why the switch at batch 4 does not follow the rule of the batch, as the exit does, is open; so is why batch 16 left too soon at `p` = 23 (N6).
- `S` of (1) tells which units can grow under a finished table and not how long they take (D4, D5). D6 failed, so (1) does not say how hidden pairs act.
- Descent with no draws and AdamW with them stand still for different reasons. (1) says nothing of the network.
- Choices made after seeing data: V1 to V7 and P1 to P3 after an exploration of some 40 settings on seeds 0 to 11, the mark of 25% among them; `Single` and D8 to D11 after D1 to D7; (2) after the recorded logs; N8 to N10 after N1 to N3; the loss mark after the review.

## Commands

From `experiments/capri_milli_mixed`. Each file of `runs/why/small-model/` begins with its own command, each run of the network has a `command.txt`; the scripts of the second design are in `runs/why/small-model/second/program`.

```
capri-milli-mixed why small-model train --prime 13 --seed 500 --seeds 12 --optimizer adam --batch 1 --rate 0.01 --decay 0.01 --start-division 0.7 --start-table 0.7 --start-clock 0.7 --division 12 --clock 39 --share 0.5 --updates 100000 --hold 5 --exit 0.25   # V1
   ... --then 5000 --then-rate 0.01 --then-decay 0.04                                                            # V6
capri-milli-mixed why small-model train --prime 23 --seed 500 --seeds 12 --optimizer adam --batch 4 --rate 0.06 --decay 0.06 --start-division 0.7 --start-table 0.7 --start-clock 0.7 --division 12 --clock 23 --share 0.5 --report 20 --updates 6000 --plant 300 --plant-size 6 --plant-count 12   # P3; the sham: --sham true
capri-milli-mixed why small-model foretell --prime 11 --seed 100 --seeds 12 --rate 2 --hidden 5 --share 1 --start-division 0.05 --start-clock 0.2 --updates 40000 --report 40 --decay 2e-4   # D10
capri-milli-mixed why small-model trap --noise 100 --rates 0.01 --decays 0.01,0.03,0.1 --last 60 --draws 100    # (2) against the trained product
capri-milli-mixed why small-model trap --gains 0.4,0.3 --plants 1,2,3,4,6 --last 5                              # the rim of (2)
capri-milli-mixed why small-model laws 0.1 0.5 runs/why/foretelling/readings/s1{11..31}.jsonl                    # R4
capri-milli-mixed why small-model read FILE...                                                                  # medians and counts of the small model's files
capri-milli-mixed why small-model exits runs/why/cohort/s100-107 runs/why/small-model/network/batch4096-decay0.02   # both marks, rote, the switch
capri-milli-mixed recipe --trainer fused --layers 4 --epochs 2000 --rate 1e-2 --hide-pairs 500 --decay 0.04 --from runs/why/cohort/s106:70000 --seed 106 --stop-at 83000   # S1
cargo test --release small_model
```

The card did 1,593,000 updates for this track, 288,000 of them after the review (N11 73,250, S1 74,500, S2 140,250), and 330,000 for the reviewer. No shared source file was changed.
