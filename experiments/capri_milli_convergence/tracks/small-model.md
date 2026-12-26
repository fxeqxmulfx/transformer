# A small model with the same three stages

Track `small-model` of [`task.md`](../task.md). Program: `capri-milli-mixed why small-model`,
[`small_model.rs`](../../capri_milli_mixed/src/why/small_model.rs) and the files of `small_model/`.

## Answer

A product model with a table shows the standstill, the table stage and the switch at `p` = 11 in binary64, with no basis put in. Its standstills can be worked out, and one of them carries over to the network.

- **AdamW's standstill is a trap with noise.** The draw of the batch shakes the weights, the decay forgets, and a product of three has to get over a rim before it can grow. The equation has only
  `rate · decay / batch` in it, so with `k` times the batch and `k` times the decay the wait must be `k` times shorter. It held in the small model at 10 of 12 settings (two primes) and **in the network with nothing
  fitted**: median exit of 9.5, 19.1, 46.75 thousand updates at (batch, decay) = (4,096, 0.02), (2,048, 0.01), (1,024, 0.005), and 5.5 at (8,192, 0.04), 8 seeds each, foretold 9.6, 38 and 4.8. At batch 2,048 and decay 0.04 it is 43.9 (4 seeds). With
  batch 512 and the plain decay none of 6 seeds leaves in 60,000 updates, as foretold. My fit of the equation's two constants failed at both ends (decay 0.0025 and 0.04).
- **Descent.** Without draws a product of three leaves after `−ln (1 − S) / (rate · decay)` updates or, for `S ≥ 1`, never. With nothing fitted this gives the exit to 1 to 8% on 96 runs of three primes and tells which
  units can grow under a finished table: 22 of 23 with `S` < 0.9 leave, 0 of 33 with `S` > 1.1. It does not give the *length* of the switch.
- **The decay makes the switch in the small model** (cause): half of the hidden pairs come right in 12 of 12 runs with decay and 0 of 12 without (descent), 12 of 12 and 1 of 12 (AdamW).
- **Not explained**: how long the switch takes, and the pace of the clock's growth in the network. My laws for both lost.

## The model

The products `h_i = u_i(a) v_i(b)` are read twice, `z(a, b, c, q) = Σ_i h_i [ T_i(c, q) + Σ_j f_j(i) g_j(c) w_j(q) ]`: by a *table* `T`, a number for each `(i, c, q)`, which shares
nothing between two `c`, and by *units* `f_j g_j w_j`, which can share a rule. Cross-entropy, `a ≠ 0`, whole pairs `(x, c)` hidden. Trained by gradient descent on all triples
(*descent*) or by the network's AdamW on drawn batches (*AdamW*).

## The equations

**Descent.** Near 0 a product of the division with its column of the table, and a unit of the sum, are three vectors, each pushed by the slope of the loss times the other two:
`x' = push · (y ⊗ z) − decay · x` and so on. While the slope stands still, the time without decay to infinity is a number `wait / push` of the start, and with decay

`time = −ln (1 − S) / (rate · decay)`,  `S = decay · wait / push`,  never for `S ≥ 1`.   (1)

For three waves in step `wait` is one over their size. For any start `Single` follows the three vectors under the slope as it stands. At the start the push is that of an empty table; at
the switch it is what the finished table leaves missing, which the table's own decay holds up. That is why the switch needs the decay.

**AdamW** divides the slope by the size of the draw. One planted product, `u = x₀ / |x|` and its like, `t = rate · decay · updates`:

`u' = G v w − u + √2 · white noise`,  `G = (√2 / noise) / √(rate · decay)`,   (2)

`noise` the draw over the slope. The hollow round 0 has a rim of height `1 / (2 G²)` and the wait is `W(G, tries) / (rate · decay)`. For a wave the noise is `p^1.5 / (0.7 √batch)`. Derived, but with the
draw taken as larger than the slope and products apart. Against one product trained by AdamW the median waits agree to 30% wherever both are finite, `G` from 0.5 to 8.6 (60 to 200 draws, 31 settings); below `rate · decay` = 1e-3 the product is the faster, 0.71 to 0.91 of (2) at `G` = 0.5 to 1.

## Predictions and outcomes

All were committed before the runs that test them, except where said. Seeds 100 and up are not in the exploration (0 to 11). 12 seeds an arm in the small model, 4 in the network.

| | Foretold | Came | |
| --- | --- | --- | --- |
| D1 exit, `p` = 7, 13, 17, starts 0.05, 0.1, no decay | 0.93 to 1.01 and 0.88 to 1.01 of (1) | 0.948 to 0.978 and 0.918 to 0.967, 72 runs | held |
| D2 the decay set so that `S` = 0.5, 0.9, 1.1 | 0.85 to 1.02 of (1); at 1.1 none | 0.94 to 0.97, 0.89 to 0.95; 0 of 12 | held |
| D3 rates 0.25, 1, 4 | the same to 3% times the rate | to 1.3% | held |
| D4 units put in under a finished table | `S` < 0.9 leaves, > 1.1 not, 95% each; waits 0.9 to 1.5 of (1) | 22 of 23, 0 of 33; waits 2.1 (8 of 22 inside) | half failed |
| D5 decay 2.5e-4 to 2e-3 there | `S` within 1.35; wait · decay within 2 | 0.53 to 0.90, so 1.7 (1.09 without 2e-3); 1.56 | half failed |
| D6 5%, 20%, 40% of the pairs hidden | `S` 1, 1.12, 1.36 | 1, 1.02, 0.99 | failed |
| D7 all stages, half of the triples, `p` = 13 | exit 0.8 to 1.02; ≥ 9 of 12 table first; ≥ 8 end with all hidden pairs right | 0.52 to 0.96; 6; 2 | failed |
| D8 exit with half of the triples, by `Single` | 0.96 to 1.0, 0.93 to 1.0 | 0.979 to 0.989, 0.948 to 0.975 | held |
| D9 first unit to grow 1.5 times under the finished table, `S` 0.75 to 0.97 | median wait 0.95 to 1.25 of `Single`'s; the unit named right in 60% | 1.12 (0.86 to 2.05), 23 of 24 leave; 19 of 24 (chance 1 of 78) | held |
| D10 all stages, `p` = 11, decay 2e-4; decay 0 | exit 0.93 to 1.0; seen before hidden 12 of 12; all hidden right in ≥ 8; ≤ 3 without decay | 0.45 to 0.95; 12 of 12; 7; 0 | two of four failed |
| D11 D10's exit, the units' start put into the formula | 0.93 to 1.06 in 11 of 12 at `p` = 11 and 13 | 12 of 12; 6 of 12 (to 1.15) | half failed |
| A1 to A3 AdamW, time to half of the hidden pairs | goes as 1 / (rate · decay) to 1.6; free of the start to 1.3 and of the batch to 1.5 | 1.9; 16 (starts 0.01 to 0.5); 1.6 | failed |
| A5 4, 16, 47 of 156 pairs hidden, AdamW | grows 1.2 to 2.5 times | 1, 1.3, 11 times, 5 of 12 not by the end | failed: far steeper |
| A6 AdamW without the decay, 20,000 updates | half of the hidden pairs in ≤ 3 of 12 (with it 12 of 12 by 3,000) | 1 of 12 | held |
| N6 AdamW's exit, `p` = 23, batch 8 and 16 | batch 4's curve, `rate · decay` and pace scaled, to 1.3 | batch 8: 0.99, 0.97, 0.86, the wall; 16: 1.00, 0.89, then 0.54 and no wall | 6 of 8 |
| N7 the same at `p` = 47, batch 16 | the curve moved by `p³ / batch`, to 1.6 | 0.93, 0.85, 0.70, the wall | held |
| **Network** | | | |
| R1 first matrices 1/4 and 4 times as large | median ratio to the cohort 0.75 to 1.33 | 1.04 (0.45 to 1.41); 1.36 (0.65 to more than 1.8) | half failed, by a hair |
| R2, first form: decay 0.02, 0.04 | at most 2 and 1 of 4 leave | 4 and 3 of 4 | failed |
| R2, R3 by a law with chance, `K / θ² · e^((θ / θ₁)²)`, `θ² = 2 · rate · decay`, two numbers fitted to recorded medians | decay 0.0025, 0.005, 0.02, 0.04: 40, 24.8, 21.6, 57.5 thousand, to 1.5, in this order | more than 60, 23.75, 23.5, 43.9 | failed at 0.0025 and in the order |
| N1 decay 0.0025, by (2) with two fitted numbers | 27 (18 to 41) thousand | more than 60: 1 of 4 leaves, three learn by rote | failed |
| N2 decay 0.04, the same | at most 1 of 4 by 60,000 | 3 of 4, at 32 to 45 | failed |
| N3 batch 512, plain decay (runs of the track `batch-noise`; foretold before they were made) | at most 1 of 6 above 4% by 60,000 | 0 of 6; the cohort's same seeds all | held |
| N8 batch 4,096, decay 0.02, 8 seeds, nothing fitted | 9.6 (6.4 to 14.3); 23.5 if the batch does not matter | 9.5 (8 to 18.5) | held |
| N9 batch 1,024, decay 0.005, 8 seeds, nothing fitted | 38 (25.5 to 57); 23.75 if not | 46.75 (23.5 to 66) | held |
| N10 batch 8,192, decay 0.04, 8 seeds, nothing fitted | 4.8 (3.2 to 7.2); 44 if not | 5.5 (4.25 to 8) | held |
| N4 batch 8,192, plain decay; N5 rate · decay = 3e-4 and 9e-4 by either | 7 to 12; 21 to 48, at most one in six | not there yet | open |
| R4 the clock's shape `A`: `A^(−1/3)`; then `1 / A` on a line, seeds 111 to 131 | time to `A` = table to 1.5; to 2 and best of five laws | 2.2; 2.16 on the 14 seeds that switch, the share law with 0.63 has 1.66 | failed twice |

*Exit*: the first report above 10% of the other held-out triples, thousands of updates; 2.1% is chance. Everything but the named option is the cohort's; the warmup is 1% of the updates of 2,000 epochs. Runs
stop at the exit or at 60,000 (batch 1,024: 80,000).

| | Seeds 100, 101, ... | Median |
| --- | --- | ---: |
| decay 0.0025 | –, 20.75, –, – | > 60 |
| 0.005 | 26.25, 21.25, 42, 20.25 | 23.75 |
| 0.01, cohort | 32.75, 28.25, 17, 14, 11.75, 19.5, 37.75, 18.75 (all 32 seeds: 11.75 to 38.25, median 19) | 19.1 |
| 0.02 | 43.25, 17.75, 27.5, 19.5 | 23.5 |
| 0.04 | 32, 45, 42.75, – | 43.9 |
| batch 4,096, decay 0.02 | 8.75, 18.5, 9.25, 14.5, 9.75, 8, 9, 14 | 9.5 |
| batch 1,024, decay 0.005 | 42, 30.25, 51.5, 30.25, 58.75, 53.5, 23.5, 66 | 46.75 |
| batch 8,192, decay 0.04 | 4.5, 5.25, 8, 6.5, 4.25, 5.5, 5.5, 6.75 | 5.5 |
| first matrices 1/4; 4 times | 14.75, 22, 22.25, 19.75; –, 18.25, 30, 13.25 | 20.9; 24.1 |

The exit hardly hangs on the decay over four times (0.005 to 0.02), as two things cancel: smaller steps wait longer in the hollow and meet a lower rim. If only the size of the steps counted, the medians
would run from 45 to 11. At 0.0025 the other way not to leave shows: three runs answer 10% of their training triples by 60,000 while the held-out loss rises to 5.15 (a guess costs 4.57). (2) has no rote in it, and so
foretells nothing below 0.005. By N6's rule, batch 8,192 with the plain decay is batch 2,048 at 0.0025: I now expect N4 to fail by rote.

## AdamW's trap in the small model

`p` = 23, 12 products, 23 units, half of the triples, rate = decay, all weights at 0.7. Median (first, last) updates to 10% of the held-out triples, 12 seeds, *never* = more than half not within the limit:

| `rate · decay / batch` · 10⁴ | 2.25 | 5.1 | 9 | 16 |
| --- | --- | --- | --- | --- |
| batch 4 | 760 (540, 860) | 745 (590, 1,100) | 1,470 (800, 3,180) | never in 6,000 |
| batch 8, times 2 | 750 | 720 | 1,270 | never in 6,000 |
| batch 16, times 4 | 760 | 660 | 800 | 1,420 |
| `p` = 47, batch 16, times 0.47, at `(23/47)³` of the first row | 729 | 717 | 834 | never in 2,820 |

Why batch 16 fails at the two fast settings is not known. `1 / (rate · decay)` is only 40 to 70 updates there and AdamW remembers 50, but in the single trained product that makes the exit later (4.6 against 3.1 at `G` = 1, 200 draws), not sooner. In the network `1 / (rate · decay)` is 1,000 to 40,000 updates.

## Limits

- The rule of the batch says that the *draw* rules the exit; batch and decay are what was changed. It does not show that a product of *three* is what is held: any loss whose slope is small under the draw, on weights whose size a
  norm divides out, would obey it. For the rim speak the longer wait at decay 0.04 and at batch 512, and the exits by chance (a seed's exits with other settings are not ordered alike). That is a reading.
- The step from the small model to the network is in the form only. The noise of a wave in the small model puts the network's wall at `rate · decay` near 1e-2, and it is between 4e-4 and 1e-3. `G` = 0.47 and 300 tries, fitted
  there to two recorded medians (18.75 thousand at 1e-4, 33.1 at 3e-4), failed at the ends, and give 14 to 22 thousand for the middle 80% at the plain recipe, where 32 seeds have 15.25 to 29.
- The switch: `S` tells which units can grow under a finished table and not how long they take, and D6, A1 to A3 and A5 failed, so nothing here foretells the network's switch by hidden pairs, decay or step. That more hidden pairs make
  it later (A5, small model, 12 seeds a number) is a cause there and was not tried in the network by this track.
- Descent with no draws and AdamW with them stand still for different reasons. (1) says nothing of the network.
- Choices made after seeing data: `Single` and D8 to D11 came after D1 to D7; (2) after the recorded logs and the runs at decay 0.005 and 0.02; N8 to N10 after N1 to N3. `p` = 47 was given 6,000 updates and not the 12,800
  announced, for the time it took. (2) first had a factor `√(1/19)` for the momentum, which the trained product showed to be wrong.

## Commands

From `experiments/capri_milli_mixed`, each file of `runs/why/small-model/` begins with its own command.

```
capri-milli-mixed why small-model foretell --prime 11 --seed 100 --seeds 12 --rate 2 --hidden 5 --share 1 --start-division 0.05 --start-clock 0.2 --updates 40000 --report 40 --decay 2e-4   # D10
capri-milli-mixed why small-model train --prime 23 --seed 100 --seeds 12 --optimizer adam --rate 0.06 --decay 0.06 --batch 4 --division 12 --clock 23 --start-division 0.7 --start-table 0.7 --start-clock 0.7 --share 0.5 --report 10 --hold 5 --updates 6000   # N6
capri-milli-mixed why small-model trap --tries 300 --gains 0.27,0.33,0.47,0.66,0.94 --draws 100                      # W(G, tries) of (2)
capri-milli-mixed why small-model trap --noise 100 --rates 0.003,0.01,0.03 --decays 0.01,0.1 --last 30             # (2) against the trained product
capri-milli-mixed why small-model scaled FROM TO 4                                                                 # first matrices for R1
capri-milli-mixed why small-model laws 0.1 0.5 runs/why/foretelling/readings/s1{11..31}.jsonl   # R4
capri-milli-mixed recipe --trainer fused --layers 4 --epochs 2000 --rate 1e-2 --hide-pairs 500 --hold 0.1 1 --stop-at 40000 --batch 4096 --decay 0.02 --seed 100   # N8
cargo test --release small_model
```

The card did 1,305,000 updates for this track, 48 runs. No shared source file was changed.

## Design after the review, before its runs

The review found: the wall at `p` = 47 misreported (N7), no setting of the small model with AdamW's standstill, a table and a switch together, no test of the rim, and nothing on the
switch in the network. What follows was explored on seeds 0 to 11 of the small model; the seeds 500 to 511 and the network runs below have not been run.

**One model for all three stages.** `M`: `p` = 13, 12 products, 39 units, 7 of 156 pairs hidden, half of the other triples, AdamW, batch 1, rate = decay, all first weights at 0.7, the size at which they rest. *Exit*:
the first of two reports in a row with 25% of the held-out triples right (chance 7.7%). 12 seeds, 100,000 updates, a report every 100.

- **V1**, rate = decay = 0.01. Median exit 1,500 to 2,500, none before 1,000; in at least 11 of 12 the exit, then 90% of the training triples, then half of the hidden pairs, all by 100,000; all hidden pairs right 5 reports
  in a row in at least 8. (Seen: 1,900; 12 of 12 half; 10 of 12 all.)
- **V2**, the decay 0: half of the hidden pairs in at most 3 of 12, all of them in none. (Seen: 1, 0. At rate 0.02 without decay 5 of 6 got half and none all, so the need of the decay hangs on the rate.)
- **V3**, no units, decay 0.01: half of the hidden pairs in none.
- **V4**, rate = decay = 0.08, 30,000 updates: at most 1 of 12 leaves. (Seen: 0.)
- **V5**, not seen: batch 2 at 0.01414 and batch 4 at 0.02. The exit times the batch within 1.3 of V1's median; the time to half of the hidden pairs times the batch within 2.
- **V6**, from update 5,000 of V1 the decay is 0, 0.0025 or 0.04. The median over the seeds of the wait to half of the hidden pairs over V1's of the same seed, both from 5,000: 0.2 to 0.45 at 0.04, 1.6 to 3.5
  at 0.0025; at 0 at most 5 of 12 come there. (Seen: 0.32, 2.3, 3 of 12.)
- **V7**, not seen: 4, 16 and 47 pairs hidden at the same 894 training triples (shares 0.4901, 0.5321, 0.6835). The median time to half of the hidden pairs grows with their number, by 2 to 8 times from 4 to 47.

**The rim.** `p` = 23, 12 products, 23 units, batch 4, rate = decay, as in N6. `plant.rs` puts at update 300 into one product, or several, a wave of `a / b` with `u = v = w = s`; the sham differs in the table's
part alone, which is another character, so that the loss does not push it. *It holds* if `w` is at least `s` 600 updates later. The equation has its rim at `1 / G`: 2.5, 3.3 and 4.5 at 0.045, 0.06 and 0.08. Seen: `w`
holds from 4 on at 0.045 (12 of 12; 3: 5 of 12), from 6 on at 0.06 (11 of 12; 4: 5 of 12), and at 0.08 not even at 8; shams never. One wave that grows does not end the standstill sooner; twelve do.

- **P1**, 0.045: `s` = 2 holds in at most 4 of 12, 6 in at least 11; the sham of 6 in at most 1. 0.06: 3 in at most 5, 8 in at least 11.
- **P2**, not seen, the noise alone changed: batch 1 at 0.045 is 0.09 at batch 4 to the equation, so 6 holds in at most 3 of 12. Batch 1 at 0.0225, planted at 1,200 and read at 3,600, has the noise of batch 4 at 0.045, so
  6 holds in at least 10 of 12.
- **P3**, 0.06, waves of 6 in 1, 4 and 12 products: the median exit over the sham's 0.85 to 1.15, 0.6 to 0.85, below 0.55. Waves of 3 in 12 products: 0.75 to 1.25. (Seen: 0.99, 0.70, 0.42; 0.91.) If a single crossing ended
  the standstill, one wave of 6 would do what twelve do.

**The network.** Exit by the held-out loss below 4.3 as well as by 10% of the held-out triples.

- **N11**, the rate for the first time: batch 8,192, rate 0.04, decay 0.01, seeds 108 to 117, 10,000 updates at most. If `rate · decay / batch` rules, this is the recipe four times sooner: at least 9 of 10 leave, median to 10% 3.2 to
  7.2 thousand. If the decay by itself is what keeps a run from rote, it goes as the reviewer's six runs at batch 8,192, rate 0.01 and decay 0.01: half of them leave and the others learn by rote.
- **S1**, **S2**, the switch, from V6. Of the cohort the first six seeds, 106, 107, 111, 112, 119, 123, which have 90% of the held-out triples at a saved update `U`, a multiple of 10,000, that is 14,000 or more before their 10% of the
  hidden pairs, the latest such: 70, 120, 50, 80, 50, 100 thousand. From there with the decay 0.04 up to 0.6 of the cohort's wait to half of the hidden pairs, and with the decay 0 up to 1.4 of it. The cohort's own runs are the control; three
  restarts of the track `batch-noise` with other batches and fresh moments came within 1,000 updates of them. Foretold by the small model, nothing fitted: the median ratio of the waits to half of the hidden pairs is 0.32 (0.2 to
  0.45), and without the decay at most 1 of 6 comes there. Known: `capri_milli_mixed/README.md` has seed 4 alone, where the switch stays away without the decay, and a law of the square of the steps, which says 0.32 to 0.37 here.

Order on the card: S1, N11, S2; seeds of S2 are dropped from the last if the total would pass 300,000 updates.
