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

**By the height**, for real weights unless it says otherwise, in units of `96 √194`, the price of the clock with real weights:

| Height | No layer costs less than | Some layer costs |
| ---: | ---: | ---: |
| 0 | 2.94 | 8.00 |
| 0.5 | 1.37 | 4.46 |
| 0.7 | 1.12 | 3.05 |
| 0.9 | 1.02 | 1.63 |
| 0.937, the height of scores that are the clock's at the seen pairs and zero at the hidden ones | 1.008 | 1.37 |
| 0.95 | 1.002 | 1.28 |
| 0.990, the clock's | 0.994 | 1 |
| `h ≥ 96/97` | `97 h / 96` | `97 h / 96` |

- The bounds from below are `recorded_height_le` and, near the clock, `recorded_real_least`. The layers in the last column are
  those of `exists_height_price`: the clock less a part of its scores at the hidden pairs, for
  `96 √194 + (96/97 − h) (9409 · 97/96) √(96/97)`.
- From the clock's height on the least price is known, and it is in proportion to the height (`isLeast_real_price_of_height`): the
  cheapest layer is the clock with larger scores. Which pairs are seen makes no difference there.
- Below it the prices fall as the height grows. To each layer of at most the height 0.95 there is a cheaper one at any greater
  height up to `96/97` (`recorded_height_falls_real`). With complex weights this holds for every layer below the clock's height
  (`recorded_height_falls`).

**Wrong answers at the hidden pairs.** With complex weights the question is settled. On each recorded split the clock is the cheapest
of all layers that lead by `1` at the seen pairs (`recorded_isLeast`), and a layer as cheap leads by exactly `1` everywhere. So one
wrong winner, or one tie, at one hidden pair costs more than the clock (`recorded_wrong_winner_dearer`). This was in
`HiddenPairs/RecordedRuns` already and had not been carried over. A wrong winner at all 500 costs less than 1.24 clocks.

With real weights, as in the network, it stays open. The least price of a wrong winner at each hidden pair is between 0.994 and 1.17
clocks (`recorded_wrong_winner`; the lower bound was 0.988). The method of these bounds cannot do it: weights on the pairs prove
less than one clock whatever they are, unless all pairs, the hidden ones too, have the same weight (`pair_weights_below_clock`).

## The open question, by a search

A stronger certificate gives weights to the leads of a seen pair over *single* wrong candidates. If it is to prove the whole price of
the clock, each wave of the clock must be a best unit for it, so no small change of a wave may gain. For weights `λ` on
`(x, c, d)`, `d ≠ 0`, the lead of the pair `(x, c)` over the candidate `x + c + 2 d`, this comes to the following, worked out on paper:

- For each `d` the weights with one `x` sum to `1`, and so do those with one `c` and with one answer `x + c`.
- Each pair has the same sum of weights in each of the places `(x, c)`, `(x + d, c)`, `(x, c + d)`, `(x + d, c + d)`. A hidden pair
  has none in the first place, for nothing is asked of its leads. So it has none in the other three: no corner of a square with a
  weight may be hidden.

These are 27,936 equations for the lines and 28,227 for the places, for some 726,000 squares.
[`certificate`](../price_by_height/src/bin/certificate.rs) solves them by iterative scaling and searches for the unit that gets the
most out of the weights: from 4 starts near each of the 48 waves and from 400 random starts for each split, half of them with at most
four numbers in each factor.

- On all ten splits it finds weights, all positive, from 0.75 to 2.54 times `1/97`. The equations hold up to 10⁻¹².
- The most that a unit was found to get is `√(97/2)` up to nine digits, what a wave gets, and every one of the 4,000 random
  starts ended at a wave.

If that is the true maximum, no layer with real weights that leads at the seen pairs costs less than the clock. If besides only waves
reach it, one wrong winner costs more. So I expect the answer to be yes. **It is not proved.** A search gives a lower bound of a maximum.
A proof needs that the equations have an exact solution with positive weights, and a bound for all real units that is exact at the
waves. By a rough count on paper the kind of bounds that `RecordedReal` has for the extra weights is too coarse for the second, for a
unit that is about half a wave.

For comparison, the same search with balanced weights on the pairs alone, zero at the hidden pairs of seed 4, ends at 0.9989 clocks.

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

| Seed, update | Height | Mean lift, seen | hidden | Least lead, seen | Seen pairs wrong | Hidden pairs wrong | Height with the seen lifts at 96/97 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0, 50,000 | 13.83 | 14.55 | 1.02 | −5.09 | 246 | 495 | 0.941 |
| 3, 50,000 | 7.70 | 8.21 | −1.43 | −6.98 | 5,592 | 495 | 0.928 |
| 3, 100,000 | 16.30 | 17.25 | −0.74 | −12.06 | 39 | 494 | 0.935 |
| 3, 150,000 | 18.38 | 19.14 | 4.86 | −13.72 | 10 | 472 | 0.950 |
| 6, 50,000 | 6.20 | 6.59 | −0.75 | −4.18 | 7,142 | 493 | 0.931 |
| 6, 100,000 | 17.57 | 18.35 | 3.81 | −7.95 | 17 | 486 | 0.948 |
| 8, 50,000 | 14.04 | 14.90 | −1.35 | −8.86 | 263 | 493 | 0.932 |
| 8, 100,000 | 12.59 | 13.31 | −0.18 | −5.51 | 258 | 493 | 0.936 |
| 9, 50,000 | 14.33 | 15.16 | −0.47 | −7.43 | 40 | 498 | 0.935 |
| 9, 100,000 | 16.56 | 17.17 | 5.62 | −5.98 | 13 | 453 | 0.954 |

- **In none of the ten does the network lead at all seen pairs.** So there is no lead to divide by, and the bounds say nothing of it.
- In 35 of the other 40 files the least lead is positive. Divided by it the height is 1.56 to 179, always above `96/97`. There the
  cheapest layer of that height is the clock alone, so the bounds say nothing of a table either.
- With the mean lift of the seen answers in place of the least lead the ten files are at 0.928 to 0.954, near the 0.937 of a layer that is
  silent at the hidden pairs, and the 40 others at 0.986 to 0.990, the clock's. That sorts the files, but it is a reading and no
  case of the theorems: these ask for a lead at each seen pair.

## What the comparison is worth

Nothing for the question whether the recorded table is dearer than the clock. The bounds are for a layer that leads everywhere it is
asked, and the network with a table does not. They measure the least size of product units, and the network has attention, rectified
units and a normalization that no product of three sizes describes. What can be said is about the layers alone: a mixture of a clock and
a table that leads at the seen pairs is dearer than the clock when its height is at most 0.95, and some layer with more of the clock is
cheaper. Whether training goes that way because of it is another question, and nothing here answers it. The same prices in the plain weight
decay belong to the track `table-at-rest`.

## To repeat

```sh
cd experiments/capri_milli_convergence/price_by_height
cargo test --release
cargo run --release --bin price-by-height -- THREADS RUN/weights-UPDATE.f32...
cargo run --release --bin certificate -- squares 400 0 1 2 3 4 5 6 7 8 9
cargo run --release --bin certificate -- pairs 60 4
```

Everything runs on the processor and nothing is trained.
