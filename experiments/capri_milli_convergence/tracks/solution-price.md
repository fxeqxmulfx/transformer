# solution-price: is the clock the cheaper solution?

Hypothesis E of [`task.md`](../task.md). Program: `capri-milli-mixed why solution-price` (`../../capri_milli_mixed/src/why/solution_price.rs`). Runs:
`../../capri_milli_mixed/runs/why/solution-price/`. `K` is the number of values of `c` that are trained on, 97 in the task.

## Answer

- **With all 97 values of `c` the clock is the cheaper one, by every price tried.** At the recipe's steps the table stage pays 6 to 33 times the training loss of the clock stage
  (20 of 21 seeds; 2.7 times in the last). It survives half the blur of the weights (0.06 to 0.11 of their size against 0.18 to 0.22, 7 of 7 seeds), and at one size of the scores its 1% margin is
  1.35 to 2.1 times smaller (7 of 7). It is not cheaper in the size of the weights.
- **Training goes the way the prices point there.** Networks started at the table leave it in 4 of 4 seeds, half of the hidden pairs right after 4,250 to 56,250 updates. Networks started
  at the clock stay in 4 of 4, at 99.5 to 99.8%.
- **With fewer pairs training turns, between `K` = 24 and 12 (2,328 and 1,164 pairs).** At 24 the clock stays (95 to 98% of the hidden pairs) and the table goes over in 3 of 4 seeds, one of them still on the way at 42%. At 12 no table leaves and the clock
  wears down to 34 to 69%. At 6 the clock is lost in 4 of 4, also a clock that training itself had made.
- **The order of the prices was not seen to turn with it.** At 12 the difference is gone: the loss at rest is lower from the table's side in 2 seeds and from the clock's in 2, 95% or more of it is the division's, which
  both solutions need, and both survive the same blur to a quarter. At 6 there may be a turn, a small one: the clock costs what it costs at 97, and what it turns into 9 to 36% less, by 0.0004 to 0.002, where the table at 97 pays 0.02 to 0.19 more.
  Yet the clock at 6 is half gone after 3,000 to 5,000 updates, and a table at 97 stands for 10,000 or more in most seeds.

So E is right about the 97 values and not enough as the reason. Where the prices are level or nearly, the clock should have stood or gone slowly, and it did not. My reading: a clock is kept by the number of
seen pairs that ask for it, and the hidden pairs are forgotten once too few do.

## The prices, defined before any run

The scores do not see the scale of the table, Q, K, V, Out and Down (`src/Transformer/TwoBases/HiddenScale.lean`), and the switch comes also when no weight is shrunk, so long as the steps keep
their size against the weights. So the norm is not the price. What rate and decay set is how far a step moves the weights against their size, and a solution pays by what that costs it:

1. **Rest price**: the mean training loss at rate 0.01 and decay 0.01 while the solution stands. Table: hidden pairs under 10%, the triples trained on at least 95% right. Clock: hidden pairs at least 95%.
2. **Blur price** `B(σ)`: the model is cooled for 2,000 updates, the rate falling to 0, then each weight moves by a normal draw of `σ` times its matrix's root mean square (12 draws). `σ*` is
   where the loss reaches 0.1. `added(σ)` is the loss of the scores averaged over all 96 pairs `(a, b)` of an `(x, c)`, so without the division's own errors.
3. **Margin at one size of the scores**: seen margins over the scores' root mean square, and the loss with the scores scaled to 4.
4. **The seen scales**: the root mean square of each Up.

**Networks.** *Stages*: `U`, the last weights saved with the hidden pairs under 5% and the other held-out triples at least 95% right, and `V`, the first saved 20,000 updates after the hidden pairs pass 99% (18,500 in seed
107, whose run ends there). *Pure*: from `U`, 10,000 updates of `cause refit` to its own scores without the clock's shape, or to `V`'s clock alone; then `cause rescale` to the sizes at `U`. The pure clock is one (table 0.10 to 0.27,
shape 3.2 to 4.5). **The pure table is not pure**: of a shape of 0.8 to 2.1 the refit leaves 0.6 to 1.1.

**Cause and reading.** The start and `K` were changed with all else held, so where a network goes by them is a cause. That the price is *why* it goes there is a reading.

## Predictions and outcomes

Committed before the runs that test them: 1 to 8 in `3159ccfa1`; 9 to 12 after seed 6 of the first design; 13; 14 after the `K` = 24 run of seed 6; 15 and 16 after its `K` = 12 runs; 17 and 18 after seeds 3, 6 and 100 of the long
runs. The logs of 13 seeds had been seen before 1.

| | Predicted | Came |
| --- | --- | --- |
| 1 | rest price of the table at least 3 times the clock's, every seed | **failed** by one: 13 of the 14 cohort seeds from 103 on, 2.7 in seed 123 |
| 2 | cooled, `σ` = 0.03: table at least twice the clock, 4 of 5; `σ*` 1.3 times; one `σ` gives the rest price in both to 1.5 | first two hold, 7 of 7 (`σ*` 1.7 to 3.1 times). **The third failed**: 0.069 to 0.093 for the table, 0.132 to 0.168 for the clock |
| 3 | 1% margin of the clock at least 1.2 times | holds, 7 of 7: 1.35 to 2.14 |
| 4 | Up's size within 20% | 27 of 28 blocks; **failed** in one of seed 9, 32% |
| 5 | `K` = 97: pure tables leave within 60,000, pure clocks stay | holds, 4 of 4 both: half right after 6,750, 10,000, 56,250 and 4,250 updates (seeds 3, 6, 9, 100). The clocks were given 20,000 in seed 6 and 10,000 in the others |
| 6 | the table's price in proportion to `K` to a factor of 2, the clock's level; the order turns between 6 and 24 | **failed**: at 97, 24, 12, 6, 3 the table pays 0.039, 0.019, 0.013, 0.008, 0.008 (seed 6), 2.7 times the rule at 12, 6 times at 3. The clock's is level (`V`, 97 and 6, to 11%). No turn seen at 12 |
| 7 | `K` at least 24: clock stays, table leaves; 3 and 6: table stays, clock under 80% | holds at 6 (at 3 in seed 6, the one run) and for the clock at 24; the table at 24 did not leave in seed 9 |
| 8 | from first weights: hidden pairs never right at 6, right at 24 | holds, one seed (100) |
| 9 | `V` loses the hidden pairs at 6 and 3, keeps them at 24 | holds at 6, 4 of 4. 3 and 24 were cut from the plan |
| 10 | at 6 the clock costs at most 1.25 times the table at rest | holds in the one seed that has both, 0.0041 against 0.0048 |
| 11 | at 6, `B(0.03)` of the two within 1.5 | not read; at 12 both are under 0.00001 |
| 12 | pure table at 24 goes over in 80,000 updates, 2 of 2 | holds in seed 6; seed 3 got 50,000 and was at 42% and rising |
| 13 | `K` = 1: price 0.003 to 0.006, 4 of 4 | **failed**: 0.0034, 0.0015, 0.0044, 0.0028 |
| 14 | `K` = 12: both starts end within 15 points | **failed**: 4% and 40%, updates 70,000 to 80,000 |
| 15 | `K` = 12: table start cheaper by two standard errors, 2 of 3 seeds; its hidden pairs under 10% | **failed**: 1 of 3; the second half holds |
| 16 | `K` = 24: table start above 20% in 2 of 3, clock start above 85% in 3 of 3 | holds |
| 17 | `K` = 97, `σ` = 0.03: `added` at least half of `B` for the table, at most a fifth for the clock | **failed**: 33 to 57%, at least half in 2 of 7; the clock's `B` there is under 0.00001 |
| 18 | `added(0.03)`: table below the clock start at 12, above at 24, 3 of 4 each | **not readable**, all 0 there. At 0.16, chosen after: at 12 the table is below in 1 of 4, by less than the error; at 24 above in 2 of 4 |

## Numbers

**1. `K` = 97, the two stages, seven seeds.** Loss of the cooled models under the blur; `R` is the mean training loss of the 5,000 updates before `U` and `V`.

| Seed | `U`, `V` | `R` table, clock | `B(0.08)` table, clock | `σ*` table, clock | 1% margin over size | Loss at size 4 |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 150,000, 200,000 | 0.033, 0.0067 | 0.014, 0.00001 | 0.106, 0.190 | 1.30, 1.94 | 0.0035, 0.0005 |
| 6 | 100,000, 150,000 | 0.051, 0.0046 | 0.034, 0.00000 | 0.095, 0.222 | 1.10, 2.26 | 0.0068, 0.0001 |
| 9 | 50,000, 150,000 | 0.197, 0.0073 | 0.432, 0.00006 | 0.060, 0.184 | 1.05, 2.24 | 0.0092, 0.0001 |
| 100 | 60,000, 90,000 | 0.070, 0.0063 | 0.101, 0.00006 | 0.080, 0.195 | 1.28, 2.38 | 0.0042, 0.0001 |
| 106 | 80,000, 120,000 | 0.078, 0.0045 | 0.198, 0.00001 | 0.072, 0.192 | 1.15, 1.56 | 0.0048, 0.0012 |
| 107 | 130,000, 160,000 | 0.028, 0.0075 | 0.008, 0.00056 | 0.110, 0.185 | 1.34, 1.81 | 0.0030, 0.0007 |
| 108 | 70,000, 110,000 | 0.068, 0.0043 | 0.048, 0.00008 | 0.090, 0.209 | 1.28, 2.01 | 0.0036, 0.0004 |

The clock is not cheap by nature: in 7 of the 29 seeds that have one (1, 2, 5, 7, 115, 122, 123) it rests at 0.023 to 0.064, where the others are at 0.004 to 0.012.

**2. Where training goes**, the hidden pairs right in the mean of the last 5,000 updates, from the pure table and the pure clock: 50,000 updates, in seed 6 80,000 (the clock at 24: 20,000).

| Seed | `K` = 24: table, clock | `K` = 12: table, clock | their loss at 12 | `K` = 6, from `V`, after 10,000 | its loss: first, last |
| --- | --- | --- | --- | ---: | --- |
| 3 | 42%, 96% | 0.1%, 34% | 0.0115, 0.0097 | 8% | 0.0066, 0.0055 |
| 6 | 89%, 95% | 4%, 38% | 0.0034, 0.0043 | 14% | 0.0041, 0.0037 |
| 9 | 2%, 98% | 3%, 69% | 0.0080, 0.0068 | 23% | 0.0070, 0.0060 |
| 100 | 81%, 95% | 0.4%, 47% | 0.0050, 0.0055 | 8% | 0.0062, 0.0040 |

"First" is up to the last report with the hidden pairs at least 80% right (3 to 6 reports, errors 1 to 10%), "last" the last 4,000 updates; the fall is 1.8 to 3.1 standard errors, in 4 of 4, which level prices would give once in 16. Part of it may be the network settling on fewer values of `c`, whatever it adds with. The losses at 12 are of updates 30,000 to
50,000, in seed 6 60,000 to 80,000, with errors of 0.0001 to 0.0003. Hidden pairs: 28 to 32 at `K` = 6, 47 to 61 at 12, 110 to 126 at 24, so a pair is 2 to 4 points at 6 and 12. Chance is 1%, or `1/K` for a network that knows `x` and guesses `c`.

- At 24 seed 6 goes over with no price to see: from 23% to 51% of the hidden pairs its loss stays at 0.0050 ± 0.0001 (updates 28,000 to 52,000), and it is 0.0043 ± 0.0002 at 86%.
- At 12 the cooled ends survive nearly the same blur: `σ*` of the clock start over that of the table start is 1.25, 1.06, 1.09 and 0.94 (seeds 3, 6, 9, 100).
- Of the loss of the ends as they stood, at 12 and 24, `added` is 0.2 to 6%, but 10 and 15% in two of 16, both at 24. So the total loss compares the state of the division and not table with clock there, and prediction 15 was the wrong test.
- At 97, over seven stages as they stood, `added` is 0.002 to 0.13 for the table (middle 0.012) and 0.0001 to 0.0022 for the clock (middle 0.0005). It rests on 64 pairs and hangs on the few that are wrong.

**3. From first weights**, seed 100, one run each. At `K` = 24 the standstill is over by update 3,000, against some 20,000 at 97, and there is no table stage: the hidden pairs pass 10% at update 4,500 and 50% at 7,250, the seen triples 90% at 6,000. They stand at 94% after 120,000, at a loss of 0.019.
From the pure clock the network comes to 0.006 to 0.007 at 24, so a cheaper place is there and is not reached. At `K` = 6 all other held-out triples come right and no hidden pair does (0.0%), at a loss of 0.0018 after 60,000, a third of what `V`'s clock pays there.
That is the one sign that a table can be the cheaper one at 6; it is one seed, and its division was learned otherwise.

## Limits

- One recipe, four seeds for where training goes, one for the first weights. With seed 6 the plan was made anew twice; the other seeds were run after it.
- `K` changes also how often a pair is met, 97/`K` times as often, and the number of triples. Pairs were not told from triples, nor `x` from `c`.
- The pure table keeps half of the clock's shape or more, and `U` lies 2,000 to 50,000 updates before its seed's own switch. The one furthest from it (seed 9) took longest at 97 and did not move at 24. Its run at 97 is two of 40,000 and 30,000, the moments at 0 between them.
- `σ` is the same in every direction and the steps are not. The rest price asks for 1.4 to 2.0 times the blur in a clock, so steps hit a clock harder than this blur says.
- That too few seen pairs hold the clock is what is left over, not something tested. A test: hold the price and change the number of pairs, or hold the pairs and change the price.

## Commands

From `experiments/capri_milli_mixed`, each run's in its `command.txt`; 1.6 million updates in all.

```sh
B="target/release/capri-milli-mixed"; O=runs/why/solution-price; H=runs/hidden-pairs/l4-w128-f128-b2048-lr1e-2-wd1e-2-hide500
$B why solution-price rest 4410 396942 $H/s*/train.log runs/why/cohort/s*/train.log             # rest prices of the recorded runs
$B cause refit $H/s6 100000 $O/s6/table-raw shape 0                                             # the pure table
$B cause refit $H/s6 100000 $O/s6/clock-raw table 0 simple 0 operands 0 to $H/s6:150000          # the pure clock
$B cause rescale $O/s6/table-raw 100000 $O/s6/table $H/s6:100000                                 # and the clock likewise
$B why solution-price train $O/s6/table 100000 $O/s6/table-c12-long 80000 12                     # 80,000 updates at K = 12
$B why solution-price train $O/s6/table-c12-long 180000 $O/s6/table-c12-long/cooled 2000 12 cool
$B why solution-price read $O/s6/table-c12-long/cooled $O/readings-wide.jsonl 12 182000
cargo test --release solution_price                                                              # seven tests with known answers
```

`train` from `runs/why/cohort/s100` at 0 with `K` = 97 gives the bits of the cohort's own weights at update 1,000.

## After the review: design and predictions

Written on 2026-12-26 after the review and before any run named here. Known by then: the review's runs (seeds 106, 108, 112, 119: `K` = 6, as many pairs scattered over all `c`, as many triples of
all pairs) and the logs, read anew. All runs: the recipe, moments at 0, `added` on up to 1,024 whole pairs in every report. Means leave the first 500 updates out. At most 300,000 updates.

| | Runs | Question |
| --- | --- | --- |
| A | from `V` of seeds 3, 6, 9, 100, 6,000 updates each: 6 values of `c`; `pairs-of:6`; `triples-of:6` | Is it the pairs, the triples or the values of `c` that hold a clock? What does the clock pay on as many triples as the table that replaces it? |
| B | from the same `V`, `pairs-of:6` with steps of 0.5 and 0.25 times the size, 8,000 and 16,000 updates | Is the clock taken away by the noise of the steps or by the slope of the loss? |
| C | 2,000 updates more from `U` and `V` of the seven seeds at 97, and from the ends of both starts at `K` = 12 (3, 6, 9, 100) | How much of a price is the adding's, on 1,024 pairs and six snapshots in place of 64 and one? |
| D | 2,000 updates more from the dear clocks: 1, 2, 5 (200,000), 7 (400,000), 115, 122, 123 (160,000); 7 and 123 cooled and blurred, the review's five read again | Where does a dear clock pay? |

Track `roads` found that seeds 115 and 122 learn the division by rote, as a table of the pairs `(a, b)`, and the adding as a clock. So a dear clock may be a cheap adding beside a dear division.

19. A: in the last 2,000 updates `pairs-of:6` has under 10% of the hidden pairs right, `triples-of:6` over 98%, 4 of 4 each; `K` = 6 has more right than `pairs-of:6`, 4 of 4.
20. A: over the last 2,000 updates the training loss of `pairs-of:6`, where the clock is gone, is between 1/1.5 and 1.5 times that of `triples-of:6`, where it stands, 4 of 4. The clock is lost at no gain in price.
21. B: with `T(F)` the updates until the hidden pairs are under half right, the exponent `ln(T(0.25) / T(1)) / ln 4`, in the mean of four seeds, is between 1.5 and 2.5. A slope alone gives 1, noise 2.
22. C at 97: `added` is at least 5 times larger in the table than in the clock, 7 of 7, and in the table less than half of the loss of the whole pairs, 5 of 7. The rest, which is there because the division errs, is also at
    least twice as large in the table, 7 of 7: the table's dearness is mostly that it stands the division's errors worse.
23. C at 12: the ratio of the two starts' loss, table over clock, has no direction: above 1 in 1 to 3 of 4 seeds, and within 1.5 in the geometric mean.
24. D: `added` is under a tenth of the dear clocks' loss, 7 of 7; 7 and 123 survive a blur of less than 0.139, the least of the cheap clocks.

After A to D were read, one more, committed before it ran. The review's `K` = 24 on scattered pairs was still falling when it was stopped after 7,500 updates.

25. `pairs-of:24` from `V` of seeds 3, 6, 9, 100, 15,000 updates: over the last 5,000 the clock keeps more than 70% of the hidden pairs, 4 of 4, and fewer than the clock start at `K` = 24 did (94 to 98%), 4 of 4.
