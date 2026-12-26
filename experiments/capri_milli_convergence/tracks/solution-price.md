# solution-price: is the clock the cheaper solution?

Hypothesis E of [`task.md`](../task.md). Program: `capri-milli-mixed why solution-price` (`../../capri_milli_mixed/src/why/solution_price.rs` and `solution_price/logs.rs`). Runs:
`../../capri_milli_mixed/runs/why/solution-price/`, those made after the review in `after-review/`, the reviewer's in `review/`. Corrected on 2026-12-26 after a review with runs of its own.

`K` is the number of values of `c` that are trained on, 97 in the task.

## Answer

**At the task's 97 values of `c` the later clock is cheaper than the table it follows. But the price is not what decides.**

- **Cheaper, yes, within a seed.** Just before the switch the table pays 1.2 to 20 times the training loss that the settled clock pays, middle 8.5, 19 seeds of 19. In the 11 seeds measured the clock survives 1.6 to 3.1 times the blur of the weights.
  In the adding alone, with the division averaged out, the table pays 13 to 39 times as much (7 of 7).
- **A clock is not cheap by nature.** Six seeds have a clock that rests at a loss of 0.023 to 0.056, where the others are at 0.004 to 0.012. 99% of it is the division's. These are the seeds that set out to divide by rote (track `roads`). Three of the four that were followed to the end stay
  dear for more than 300,000 updates, though the same recipe has a state at a third of their price or less.
- **The dearer table does not leave first.** Between seeds it is the other way: in 25% of the comparable pairs, where chance is 50%.
- **What holds a finished clock is how many pairs `(x, c)` are trained on.** On as many triples, all pairs keep it (99.3 to 99.8% of the hidden pairs), 552 scattered pairs lose it (2 to 3%), in 8 of 8 seeds with the reviewer's.
- **There it is lost without a price to speak of.** With steps a quarter as long the training loss up to the loss of the clock is 30 to 90 times smaller, and the clock goes all the same, in 4 of 4 seeds, once the weights have walked
  0.26 to 0.30 of their size. With full steps it goes after 0.25 to 0.28.

So the first half of E holds as a description of the task's own switch, and the price fails as the reason: a dear state can stand, and a cheap one can be lost. My reading: the steps carry the weights about, and a clock stays where enough seen pairs pull it back.

## What the review changed

Each objection was checked with my own program first. Its counts came out, but for small differences where my windows are not the same.

| Claim before | Now |
| --- | --- |
| Networks started at the table leave it: a cause | **Narrowed.** The untouched runs from the same `U` are half right after 6,000, 9,250, 56,000 and 3,750 updates, the refitted tables after 6,750, 10,000, 56,250 and 4,250. The refit changed the wait by 250 to 750, so the table start is the recorded run going on |
| The refitted clock stays, 4 of 4 | Three of the four were followed for 10,000 updates and not the 20,000 predicted. The recorded logs say it better: of 15,167 reports after the first with 99% of the hidden pairs, in 28 seeds, 6 are under 95%, all in seed 123 |
| The number of values of `c` decides | **Wrong.** The number of pairs does, a cause now (A below). At one number of pairs, few values of `c` hold a clock better than scattered pairs |
| "Lost" at 12 values of `c` | Partly the noise of the steps: cooled, the clock starts have 59, 61, 96 and 89% of the hidden pairs. At 6 it is lost: 21, 19, 22, 11% |
| The table pays 6 to 33 times as much at rest | **Narrowed** to 1.2 to 20 beside the switch. A table is not at rest, its loss falls through the whole stage; the 33 was seed 118, with one report |
| The clock survives twice the blur | **Narrowed** to seeds with both stages. Seven of seven dear clocks survive 0.059 to 0.107, no more than a table |
| At 12 values the prices are level and almost all is the division's | The comparison is of a table with a network that is a third to two thirds clock. The share is now read on 1,024 pairs and six snapshots, at 97 too (C) |
| At 6 values the clock's successor is 9 to 36% cheaper, once in 16 by chance | **Withdrawn.** It rested on 3 to 6 reports and on spells of loss near 0, and failed on the reviewer's four seeds |
| From the first weights the number of values of `c` decides | 4 seeds of 4 at 24 and 3 of 3 at 6 with the reviewer's, but it is *which part* is seen: track `data-size` has the same numbers of triples and pairs scattered, and they go by rote |
| The price *has to be* what the steps cost | **Withdrawn.** The overall size of the six matrices of hidden scale cannot be the price. Up's can: it is 10% smaller in the clock, in 7 of 7 seeds in block 0 and 6 of 7 in block 1. The blur is a definition of mine |
| The clock at 6 is half gone after 3,000 to 5,000 updates | After 2,000 to 3,000 |

Not accepted, or not as said:

1. *The averaged loss is 370% of the whole in seed 107, so the sample is too small.* The sample was too small, but a share over 1 has another cause: the two losses were of different triples. On the same triples the share cannot pass 1, as the cross-entropy is convex in the scores: the loss of
   a mean is at most the mean of the losses. It is 0.19 in seed 107 now.
2. *That what replaces the clock is cheaper is not shown.* Not within a run. But on as many triples the network without a clock, on 552 pairs, pays less than the one with its clock, on all pairs: 0.53 to 0.87 of it in 8 of 8 seeds without the reports of a loss under 0.001, 0.40 to 1.19 and
   7 of 8 with them. Leaving those out was decided after seeing them. It is a reading, over two sets of data. The order of the prices may turn there after all.
3. *The dearer table stays longer, which is evidence against E.* It comes out (below), and it refutes "the dearer, the sooner". It does not test E within a seed: a dear table is a young one, and in every seed the loss falls up to the switch. What does speak against E are the dear
   clocks that stay and the clocks lost at no price.

## The prices

The scores do not see the scale of the table, Q, K, V, Out and Down (`src/Transformer/TwoBases/HiddenScale.lean`), so the overall size of these cannot be a price. I chose what the steps cost, before any run:

1. **Loss**: the mean training loss at the rate 0.01 and the decay 0.01. *Before*: the last 5,000 updates before the first report with 10% of the hidden pairs right. *After*: 5,000 updates from 20,000 after the first with 99%.
2. **Blur** `σ*`: the model is cooled for 2,000 updates, then each weight moves by a normal draw of `σ` times its matrix's root mean square, 12 draws; `σ*` is where the loss reaches 0.1.
3. **Margin**: the lowest 1% of the seen margins over the root mean square of the scores.
4. **The adding's part**: the loss of the scores averaged over all 96 pairs `(a, b)` of a pair `(x, c)`. *Share*: that over the loss of the same triples one by one. The rest is there because the division errs, but a weak adding makes it larger.

`U` is the last saved model with the hidden pairs under 5% and the others at least 95% right, `V` the first saved 20,000 updates after they pass 99% (18,500 in seed 107).

## After the review: what was run

291,000 updates. A, B, C, D and predictions 19 to 24 were committed before the runs, with the review's own runs known (`004e21714`), and 25 after A to D were read. Moments at 0 at the start, the recipe unchanged but for what is named.

**A and B. What holds a clock**, from `V`. *Pairs*: as many pairs as 6 values of `c` have, 552 or so, scattered over all 97, all of their triples. *Triples*: as many triples, some 28,000, of all 8,909 pairs. Hidden pairs right in the last 2,000 of 6,000 updates:

| Seed | 6 values of `c` | Pairs | Triples | Pairs for 24, updates 10,000 to 15,000 | Loss: pairs, triples (without quiet reports) |
| --- | ---: | ---: | ---: | ---: | --- |
| 3 | 26% | 2.6% | 99.8% | 85% | 0.0051, 0.0064 |
| 6 | 28% | 3.2% | 99.7% | 89% | 0.0039, 0.0045 |
| 9 | 43% | 2.2% | 99.7% | 91% | 0.0055, 0.0073 |
| 100 | 25% | 2.8% | 99.3% | 81% | 0.0042, 0.0059 |
| 106, 108, 112, 119 (review, 10,000 updates) | 10 to 45% | 1.7 to 2.3% | 99.6 to 99.8% | 87 to 93% at 7,500 | 0.0030 to 0.0041, 0.0043 to 0.0062 |

At 2,200 scattered pairs the clock still falls by 3 to 5 points in 5,000 updates; where it ends is not known.

The pairs again, with steps of `F` times the size and the decay `F²` times, so that the weights keep their size:

| Seed | Updates until under half of the hidden pairs are right: `F` = 1, 0.5, 0.25 | How far the weights had gone, of their size | Mean training loss until then |
| --- | --- | --- | --- |
| 3 | 549, 6,414, 6,589 | 0.25, 0.29, 0.30 | 0.0041, 0.00036, 0.00014 |
| 6 | 765, 7,364, 5,259 | 0.28, 0.33, 0.30 | 0.0026, 0.00029, 0.00003 |
| 9 | 892, 5,436, 4,611 | 0.25, 0.27, 0.26 | 0.0032, 0.00053, 0.00006 |
| 100 | 541, 4,991, 3,724 | 0.25, 0.27, 0.26 | 0.0041, 0.00042, 0.00005 |

No power of `F` fits the times. The distance does, to a fifth within each seed, which I saw after the runs. Distance alone is not enough: on the scattered *triples* the weights go 0.41 to 0.48 in 6,000 updates and the clock stays. The decay is too slow to be the cause: at `F` = 1 it takes 1% off a weight in 100 updates without a pull, 5 to 9% by the
time the clock is half gone, and at `F` = 0.25 at most 4%.

**C. The adding's part of the loss**, all 96 triples of 1,024 pairs, six snapshots over 1,500 updates:

| Seeds | Table at 97: whole, adding | Clock at 97: whole, adding | At 12, table start: whole, adding | At 12, clock start: whole, adding |
| --- | --- | --- | --- | --- |
| 3 | 0.035, 0.0098 | 0.0080, 0.0005 | 0.0103, 0.0006 | 0.0065, 0.0002 |
| 6 | 0.051, 0.0107 | 0.0056, 0.0003 | 0.0052, 0.0001 | 0.0032, 0.0001 |
| 9 | 0.100, 0.0309 | 0.0096, 0.0008 | 0.0045, 0.0002 | 0.0046, 0.0002 |
| 100 | 0.038, 0.0096 | 0.0049, 0.0004 | 0.0079, 0.0001 | 0.0063, 0.0001 |
| 106, 107, 108 | 0.031 to 0.061, 0.0060 to 0.0142 | 0.0029 to 0.0073, 0.0005 to 0.0009 | | |

At 97 the adding is 19 to 31% of the table's loss, so 7 of 10 parts of its price are paid for errors of the division that a clock stands better. `U` is also the younger model, with the younger division; I did not hold the division fixed. At 12 the training loss of the table start over that of the clock start is 1.74, 0.86, 1.19 and 1.02:
no direction, and the clock start is a third to two thirds clock there.

**D. The dear clocks.** 2,000 updates more; `σ*` and margin after cooling:

| Seed | Whole | Adding | Share | `σ*` | 1% margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.028 | 0.0001 | 0.4% | 0.107 | 0.89 |
| 2 | 0.025 | 0.0002 | 0.7% | 0.100 | 0.78 |
| 5 | 0.046 | 0.0004 | 0.8% | 0.089 | 0.60 |
| 7 | 0.034 | 0.0002 | 0.7% | 0.096 | 0.73 |
| 115 | 0.042 | 0.0003 | 0.6% | 0.086 | 0.78 |
| 122 | 0.030 | 0.0004 | 1.3% | 0.098 | 0.83 |
| 123 | 0.022 | 0.0032 | 14% | 0.059 | 1.96 |

Their adding is as cheap as that of any clock. `roads` finds that 115 and 122 learn the division as a table of the pairs `(a, b)`, and counts the recorded runs of 1, 2, 5 and 7 to the same road. So a network pays for a table on whichever side it has one. That these still divide by rote at the updates read here is a guess.
Seed 123 is another case: it had a table of the pairs `(x, c)`, and its loss, 0.03 to 0.12 in the cohort, fell to 0 in the last 500 updates here.

Do they leave the dear state? Training loss from 180,000 to 200,000 and from 376,000 to 397,000: 0.027 to 0.004 in seed 1, which comes down between 320,000 and 380,000; 0.028 to 0.016, 0.043 to 0.032 and 0.051 to 0.037 in 2, 5 and 7, which do not arrive before the rate falls.

## The recorded runs

- **Beside the switch**, 19 seeds: 1.2 (123), 2.6, 3.5, 4.6, 5.7, 5.9, 6.2, 6.7, 8.5, 8.5, 8.7, 8.8, 11.1, 11.3, 12.0, 14.4, 16.1, 17.9, 20.1. Of the other 23 logs, 14 had not come to 99% of the hidden pairs, 1 had but not long enough before its end, and 8 had no table for 5,000 updates before the switch.
- **Between seeds the order breaks**: the clocks of 1, 2, 5, 7, 115, 122 and 123 rest at 0.023 to 0.064 in the mean, where the tables of 3, 112 and 128 stand at 0.023 to 0.033 just before they go.
- **When a table goes.** The mean loss 5,000 to 15,000 updates after 90% of the seen triples are right, against the wait until half of the hidden pairs are. Runs that had not switched count as waiting at least to their end. The dearer leaves first in 82 of 332 comparable pairs of 30 tables, 0.25 (losses dealt out at random are
  as far from a half in 0.1% of 20,000 deals). At 60,000 to 70,000 and 80,000 to 90,000 of the run it is 0.15 and 0.20 (9 and 12 tables, 1.5 and 2.1%), at 40,000 to 50,000 0.47 (6 tables). The reviewer's choice of windows, made after seeing the logs, and mine after his.
- **Blur and margin**, cooled, table and clock of the 11 seeds with both stages. The clock survives 1.6 to 3.1 times as much and has 1.35 to 2.1 times the margin, 11 of 11 each:

| Seed | 3 | 6 | 9 | 100 | 106 | 107 | 108 | 111 | 112 | 113 | 119 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `σ*`, table | 0.106 | 0.095 | 0.060 | 0.080 | 0.072 | 0.110 | 0.090 | 0.085 | 0.095 | 0.101 | 0.087 |
| `σ*`, clock | 0.190 | 0.222 | 0.184 | 0.195 | 0.192 | 0.185 | 0.209 | 0.137 | 0.228 | 0.219 | 0.218 |
| margin, table | 1.30 | 1.10 | 1.05 | 1.28 | 1.15 | 1.34 | 1.28 | 1.08 | 1.08 | 1.08 | 1.13 |
| margin, clock | 1.94 | 2.26 | 2.24 | 2.38 | 1.56 | 1.81 | 2.01 | 1.79 | 2.00 | 2.19 | 2.04 |

## Where training goes by the number of values of `c`

As before the review; the hidden pairs right in the mean of the last 5,000 updates, from the refitted table and the refitted clock, 50,000 updates (80,000 in seed 6, the clock at 24 there 20,000):

| Seed | `K` = 24: table, clock | `K` = 12: table, clock | the clock at 12, cooled | `K` = 6, from `V`, after 10,000 | cooled |
| --- | --- | --- | ---: | ---: | ---: |
| 3 | 42%, 96% | 0.1%, 34% | 59% | 8% | 21% |
| 6 | 89%, 95% | 4%, 38% | 61% | 14% | 19% |
| 9 | 2%, 98% | 3%, 69% | 96% | 23% | 22% |
| 100 | 81%, 95% | 0.4%, 47% | 89% | 8% | 11% |

`K` changes the pairs, the triples and how often a pair is met together. By A it is the pairs that count for keeping a clock. For *finding* one from a table the three were not told apart. Hidden pairs: 28 to 32 at `K` = 6, 47 to 61 at 12, 110 to 126 at 24. Chance is 1%, or `1/K` for a network that knows `x` and guesses `c`.

From the first weights: at `K` = 24 the hidden pairs pass 50% at 7,250, 6,750, 5,250 and 6,000 (seeds 100 to 103) with no table stage; at 6 no report has more than 4% of them (100 to 102), and the other held-out triples come to 91 to 100%.

## Predictions and outcomes

1 to 18 are of the first study (`3159ccfa1` and later commits, each before its runs), 19 to 25 of the correction.

| | Predicted | Came |
| --- | --- | --- |
| 1 | loss of the table at least 3 times the clock's, every seed | **failed** in seed 123 |
| 2 | cooled, `σ` = 0.03: table at least twice the clock; `σ*` 1.3 times; one `σ` gives the loss at rest of both to 1.5 | the first two hold, 7 of 7. **The third failed**: 0.069 to 0.093 for the table, 0.132 to 0.168 for the clock |
| 3 | 1% margin of the clock at least 1.2 times | holds, 7 of 7 |
| 4 | Up's size within 20% | **failed** in one of 28 blocks, 32% |
| 5 | `K` = 97: refitted tables leave within 60,000, refitted clocks stay for 20,000 | tables 4 of 4; clocks 1 of 1, three not run to length |
| 6 | the table's price in proportion to `K` to a factor of 2; the order turns between 6 and 24 | **failed**: 0.039, 0.019, 0.013, 0.008, 0.008 at 97, 24, 12, 6, 3 (seed 6) |
| 7 | `K` at least 24: clock stays, table leaves; 3 and 6: table stays, clock under 80% | holds but for the table at 24, which did not leave in seed 9 |
| 8 | from the first weights: hidden pairs never right at 6, right at 24 | holds |
| 9 | `V` loses the hidden pairs at 6 and 3, keeps them at 24 | holds at 6; 3 and 24 cut from the plan |
| 10 | at 6 the clock costs at most 1.25 times the table | holds in the one seed with both |
| 11 | at 6, the blur's price of the two within 1.5 | not read |
| 12 | table at 24 goes over in 80,000, 2 of 2 | seed 6; seed 3 got 50,000 |
| 13 | `K` = 1: loss 0.003 to 0.006, 4 of 4 | **failed**; half of the reports there have next to no loss, so it counts those |
| 14 | `K` = 12: both starts end within 15 points | **failed**: 4% and 40% |
| 15 | `K` = 12: table start cheaper, 2 of 3 seeds | **failed**: 1 of 3 |
| 16 | `K` = 24: table start above 20% in 2 of 3, clock start above 85% in 3 of 3 | holds |
| 17 | `σ` = 0.03: the adding at least half of the table's loss, at most a fifth of the clock's | **failed** in both: read again on 1,024 pairs, 25 to 43% of the table's, 31 to 66% of the clock's next to nothing |
| 18 | the adding's order at 12 and 24, `σ` = 0.03 | not readable, all 0 |
| 19 | *pairs* under 10%, *triples* over 98%, 6 values above *pairs*, 4 of 4 each | holds |
| 20 | loss of *pairs* within 1.5 of *triples*, 4 of 4: lost at no gain in price | **failed** in 2 of 4: 0.61, 0.40, 1.19, 0.71 |
| 21 | the time to half goes by `F` to the power −1.5 to −2.5, by `F` = 0.25, mean of 4 | **failed**, just: 1.79, 1.39, 1.19, 1.39, mean 1.44; by `F` = 0.5 it is 2.6 to 3.5 |
| 22 | at 97 the table's adding at least 5 times the clock's, its share under half in 5 of 7, the rest twice as large | holds, 7 of 7 each: 13 to 39 times, 19 to 31%, 3.4 to 23 times |
| 23 | at 12 the loss of the starts has no direction, within 1.5 in the mean | holds: above 1 in 3 of 4, mean 1.16 |
| 24 | the adding under a tenth of the dear clocks' loss, 7 of 7; `σ*` of 7 and 123 under 0.139 | **failed** in seed 123, 14%; `σ*` holds |
| 25 | 2,200 scattered pairs: over 70%, and under the 94 to 98% of `K` = 24 | holds, 4 of 4 each |
| 26 | control for B, seed 100, after all the others: *triples* with steps a quarter as long, 8,000 updates: over 99% of the hidden pairs in every report from 2,000 on, with the weights past 0.26 of their size | not yet run |

## Limits

- One recipe. A and B are four seeds of mine, A four more of the reviewer's. The clocks are finished ones, `V`; nothing here says how many pairs it takes to *make* a clock out of a table.
- The refitted table keeps half of the clock's shape or more, so no pure table was tried.
- That enough seen pairs pull a clock back is my reading of A and B. What pulls was not measured, nor why few values of `c` hold a clock better than as many scattered pairs.
- `σ` is the same in every direction and the steps are not.

## Commands

From `experiments/capri_milli_mixed`, each run's in its `command.txt`; 1.9 million updates in all, 291,000 of them after the review.

```sh
B="target/release/capri-milli-mixed"; O=runs/why/solution-price; N=$O/after-review; H=runs/hidden-pairs/l4-w128-f128-b2048-lr1e-2-wd1e-2-hide500
$B why solution-price rest 4410 396942 $H/s?/train.log runs/why/cohort/s*/train.log             # the loss beside the switch
$B why solution-price wait 5000 15000 $H/s?/train.log runs/why/cohort/s*/train.log              # does the dearer table leave first?
$B why solution-price train $H/s3 200000 $N/s3-pairs 6000 pairs-of:6 added every:50             # as many pairs as 6 values of c
$B why solution-price train $H/s3 200000 $N/s3-triples 6000 triples-of:6 added                  # as many triples
$B why solution-price train $H/s3 200000 $N/s3-pairs-quarter 16000 pairs-of:6 added step:0.25   # with steps a quarter as long
$B why solution-price span 4000 6000 $N/s*-pairs/train.log                                      # losses, and when the clock was lost
$B why solution-price read $N/s7-cooled $N/readings.jsonl 97 402000                             # blur and margin of a cooled model
$B cause refit $H/s6 100000 $O/s6/table-raw shape 0                                             # the refitted table, and the clock:
$B cause refit $H/s6 100000 $O/s6/clock-raw table 0 simple 0 operands 0 to $H/s6:150000
$B cause rescale $O/s6/table-raw 100000 $O/s6/table $H/s6:100000                                # and the clock likewise
cargo test --release solution_price                                                             # twelve tests with known answers
```

`train` from `runs/why/cohort/s100` at 0 with `K` = 97 gives the bits of the cohort's own weights at update 1,000, after the correction too.
