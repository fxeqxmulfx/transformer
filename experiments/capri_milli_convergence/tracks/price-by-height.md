# Track price-by-height: what a layer pays by how much of a clock it has

## Question

Hypothesis E says that the clock wins because it is cheaper. The theorems of
[`TablePrice`](../../../src/Transformer/TwoBases/TablePrice.lean) compared two ends: the clock, and a layer of product units
that does not lift the hidden answers. The recorded network has a clock beside its table. So what does a layer pay when it has
a part of a clock? Is a layer with wrong answers at the hidden pairs always dearer than the clock? And where do the recorded
networks stand?

The *lift* of an answer is its score less the mean score of the 97 candidates, and the *height* of a layer is the mean lift of
all 9,409 pairs `(x, c)`. By `sum_lift_eq_clockPart` it is what the clock among the terms of the scores lifts each answer by. The
*price* is the sum over the units of the product of their three sizes. All prices are for a lead of `1` at every seen pair, and
the clock that does this has the height `96/97 = 0.990`. The splits are those of the seeds 0 to 9, with 500 hidden pairs.

## What is proved

**By the height.** Real weights unless it says otherwise, prices in units of `96 √194`, the clock with real weights:

| Height | Mean lift of the hidden answers is at most | No layer costs less than | Some layer costs |
| ---: | ---: | ---: | ---: |
| 0 | −17.6 | 2.94 | 8.00 |
| 0.5 | −8.2 | 1.37 | 4.46 |
| 0.7 | −4.5 | 1.12 | 3.05 |
| 0.9 | −0.7 | 1.02 | 1.63 |
| 0.93 | −0.13 | 1.011 | 1.42 |
| 0.937, the height of scores that are the clock's at the seen pairs and zero at the hidden ones | 0 | 1.008 | 1.37 |
| 0.95 | 0.24 | 1.002 | 1.28 |
| `h ≥ 96/97 = 0.990`, the clock's | | `97 h / 96` | `97 h / 96` |

- **Only the rows from 0.93 to 0.95 are near the recorded networks.** A layer that leads by `1` at all seen pairs has a height
  below 0.937 only by hidden answers under the mean candidate (`Layer.Leads.hidden_lift_le`). In the ten recorded files below they
  are near it. So "half a clock beside a table" is no layer of this table: at the height 0.5 the hidden answers stand 8 below the
  mean candidate.
- The bounds from below are those of `recorded_height_le`. The layers in the last column are those of `exists_height_price`, for
  `96 √194 + (96/97 − h) (9409 · 97/96) √(96/97)`: the clock less a multiple of its scores at the hidden pairs. Below the height 0.937
  the multiple is above 1 and turns the hidden answers down.
- **Where the order against the clock is known**: at heights up to 0.95 and from 96/97 on no such layer is cheaper than the clock
  (`recorded_real_clock_le`). Between them the bound is 0.994 clocks (`recorded_real_least`), so a cheaper layer, if there is one, has a
  height there.
- Up to the clock's height the prices fall as the height grows. That adds little to the order: where the clock is cheaper than a layer, so
  are the mixes of the two, and they have the heights between (`recorded_height_falls`, and with real weights for layers up to 0.95
  `recorded_height_falls_real`).
- From the clock's height on the least price is in proportion to the height, that of a clock with larger scores
  (`isLeast_real_price_of_height`). With complex weights only clocks have it (`isClock_of_price_of_height`). With real weights **others
  have it too**, at every height above the clock's: a clock beside one unit of three cosines (`exists_least_price_not_isClock`). An
  earlier version of this page said that the cheapest layer there is the clock alone. That is false.

**Wrong answers at the hidden pairs.** With complex weights the question is settled. On each recorded split the clock is the cheapest
of all layers that lead by `1` at the seen pairs (`recorded_isLeast`), and a layer as cheap leads by exactly `1` everywhere. So one
wrong winner, or one tie, at one hidden pair costs more than the clock (`recorded_wrong_winner_dearer`). This was in
`HiddenPairs/RecordedRuns` already and had not been carried over. Some layer with a wrong winner at all 500 costs less than 1.24 clocks.

With real weights, as in the network, it stays open. Some layer with a wrong winner at each hidden pair costs less than 1.17 clocks, and
each costs more than 0.994, a bound that uses no wrong winner (`recorded_wrong_winner`). The method of these bounds cannot settle it.
Weights on the pairs see the lifts only, and some layer with a wrong winner at every hidden pair has the lifts of the clock. So whatever
the weights are, for some such layer they prove less than one clock (`pair_weights_miss_wrong_winners`).

**Without a lead.** The proofs use the lead at the seen pairs only through the lifts of the seen answers. So a layer may be wrong
anywhere, and is compared with the clock that lifts each answer by the same mean, each seen pair with a weight that belongs to the
split. With complex weights no layer is cheaper than this clock (`recorded_mean_lift_price`). With real weights a layer is dearer than it
if it lifts the hidden answers by at most 0.32 of that mean (`recorded_real_mean_lift_price`).

**The loss in place of the lead.** The second reader asked whether, with real weights, a clock is the best layer for the
cross-entropy of the seen pairs plus a decay times the price. It is not, as soon as one pair is hidden and one is seen, if its scores
are the labels times a positive number (`exists_better_than_clock`). The best layer may be near a clock, and what it does at the hidden
pairs is not known. For squared errors, complex weights and at most 1/700,000 of the price, `HiddenPairs` has that a layer no
worse than the clock is right at every hidden pair (`lead_pos_of_recorded_of_decay`).

## The open question, by a search

A stronger certificate gives weights to the leads of a seen pair over *single* wrong candidates. The clock itself leads at the seen
pairs, so no certificate proves more than one clock. If one is to prove that much, each wave of the clock must be a best unit for it, so
no small change of a wave may gain. For weights `λ` on `(x, c, d)`, `d ≠ 0`, the lead of the pair `(x, c)` over the candidate
`x + c + 2 d`, this comes to the following, worked out on paper:

- For each `d` the weights with one `x` sum to `1`, and so do those with one `c` and with one answer `x + c`.
- Each pair has the same sum of weights in each of the places `(x, c)`, `(x + d, c)`, `(x, c + d)`, `(x + d, c + d)`. A hidden pair
  has none in the first place, for nothing is asked of its leads. So it has none in the other three: no corner of a square with a
  weight may be hidden.

These are 27,936 equations for the lines and 28,227 for the places, for some 726,000 squares. On all ten splits
[`certificate`](../price_by_height/src/bin/certificate.rs) finds weights by iterative scaling, all positive, from 0.75 to 2.54 times
`1/97`, for which the equations hold up to 10⁻¹². **These weights prove one clock if no unit gets more out of them than a wave, `√(97/2)`
times its sizes.** The search for such a unit takes the best left, right and output factor in turn, and found none:

| Starts, for each split | Number | End at a wave |
| --- | ---: | ---: |
| a wave, moved off by half its size in each factor | 192 | all |
| mixes of two waves | 100 | all |
| blocks of equal numbers | 100 | all |
| random | 400 | all |
| random, at most four numbers in each factor | 400 | all |

All 11,920 climbs end with the value `√(97/2)` up to nine digits. In an earlier version the starts near the waves were at them. There the
climb stands still by the equations above, so those starts tested nothing.

If a wave gets the most, no layer with real weights that leads at the seen pairs costs less than the clock. If besides only waves
get it, one wrong winner costs more. So I expect the answer to be yes. **It is not proved**, for a search gives a lower bound of a
maximum. A proof needs that the equations have an exact solution with positive weights, and a bound for all real units that is exact at
the waves. By a rough count on paper the kind of bounds that `RecordedReal` has for the extra weights is too coarse for the second, for a
unit that is about half a wave.

For comparison, balanced weights on the pairs alone, zero at the hidden pairs of seed 4, prove at most 0.9989 clocks: there no climb
ends at a wave, and the units found get 0.07 to 0.11 percent more than one.

## The recorded networks beside the bounds

**The run of the README's table**, seed 4 on the laptop (`../capri_milli_mixed/README.md`, *What the scores are made of*). Its
weight files are not on this machine. The height follows from what the page has: the spike has the share
`height² / (96 · mean square)`, and the mean square is the square of the table's root mean square over the table's share. The page has root
mean squares at three of the updates:

| Update | Spike | Table: root mean square, share | Height | Hidden pairs right |
| ---: | ---: | --- | ---: | ---: |
| 100,000 | 9.9% | 3.50, 50.2% | 15.2 | 0.7% |
| 120,000 | 10.2% | 3.14, 38.6% | 15.8 | 2.8% |
| 130,000 | 14.0% | 0.94, 4.1% | 17.0 | 99.7% |

At 50,000, 115,000 and 123,000 to 125,000 there are shares only. The least lead at the seen pairs was not recorded at any update. So for
this run the comparison that the brief asks for cannot be made.

**The ten seeds on this machine** (`runs/hidden-pairs/l4-w128-f128-b2048-lr1e-2-wd1e-2-hide500`; the same recipe on another card, where
seed 4 comes right by 49,500 updates). [`price-by-height`](../price_by_height) reads the files after 50,000, 100,000, 150,000, 200,000
and 441,047 updates and averages the scores of each pair over the 96 `(a, b)` with `a / b = x`. The ten files in which more than half of
the hidden pairs are wrong:

| Seed, update | Height | Mean lift, seen | hidden | Least lead, seen | Seen pairs wrong | Hidden pairs wrong | Height over the seen lift | Least price by the lifts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0, 50,000 | 13.83 | 14.55 | 1.02 | −5.09 | 246 | 495 | 0.951 | 1.0065 |
| 3, 50,000 | 7.70 | 8.21 | −1.43 | −6.98 | 5,592 | 495 | 0.938 | 1.0127 |
| 3, 100,000 | 16.30 | 17.25 | −0.74 | −12.06 | 39 | 494 | 0.945 | 1.0094 |
| 3, 150,000 | 18.38 | 19.14 | 4.86 | −13.72 | 10 | 472 | 0.960 | 1.0018 |
| 6, 50,000 | 6.20 | 6.59 | −0.75 | −4.18 | 7,142 | 493 | 0.941 | 1.0112 |
| 6, 100,000 | 17.57 | 18.35 | 3.81 | −7.95 | 17 | 486 | 0.958 | 1.0030 |
| 8, 50,000 | 14.04 | 14.90 | −1.35 | −8.86 | 263 | 493 | 0.942 | 1.0106 |
| 8, 100,000 | 12.59 | 13.31 | −0.18 | −5.51 | 258 | 493 | 0.946 | 1.0086 |
| 9, 50,000 | 14.33 | 15.16 | −0.47 | −7.43 | 40 | 498 | 0.945 | 1.0091 |
| 9, 100,000 | 16.56 | 17.17 | 5.62 | −5.98 | 13 | 453 | 0.964 | 0.9999 |

- **By the least lead nothing can be said.** In none of the ten does the network lead at all seen pairs, so there is no lead to divide by.
  In 35 of the other 40 files the least lead is positive. Divided by it the height is 1.56 to 179, always above `96/97`. There the least
  price is that of a clock of the same height, whatever stands beside it.
- **By the lifts something can.** Take a layer of product units with real weights that has the same lifts as the network. The last
  column is the least price that `recorded_real_seen_le` leaves to it, in units of the clock that lifts each answer by the weighed mean of
  the seen lifts. In nine of the ten files such a layer is dearer than this clock, by at least 0.2 to 1.3 percent. In the tenth the
  bound is 0.9999. The weighed mean differs from the plain one in the table by 0.01 at most.
- In the 40 other files the height is 0.996 to 1.000 of the seen lift, the clock's is 1, and the bound is 0.983 to 0.985.

## What the comparison is worth

Little for the question whether the recorded table is dearer than the clock. The last column compares two layers of product units: one that
lifts the answers as the network does, and a clock. At the lifts of nine files the clock is the cheaper one, by about a hundredth of
the price. The network is no such layer: it has attention, rectified units and a normalization that no product of three sizes describes, and
what it pays for its scores was not measured here. So for the trained networks E gets neither support nor refutation. Whether training goes to
the clock because it is cheaper is another question again, and nothing here answers it. The same prices in the plain weight decay belong to
the track `table-at-rest`.

## To repeat

```sh
cd experiments/capri_milli_convergence/price_by_height
cargo test --release
cargo run --release --bin price-by-height -- THREADS RUN/weights-UPDATE.f32...
cargo run --release --bin certificate -- squares 400 0 1 2 3 4 5 6 7 8 9
cargo run --release --bin certificate -- pairs 60 4
```

Everything runs on the processor and nothing is trained.
