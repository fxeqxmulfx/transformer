# Track leads-by-decay: the cheapest layer that only has to lead

## Question

One layer of product units is given `x = a / b` and `c` and has to answer `x + c`. For scores that are exactly the labels, `1`
and `0`, the clock has the least weight decay among the layers that fit the seen pairs, and so the hidden pairs come out right
([`HiddenPairs`](../../../src/Transformer/TwoBases/HiddenPairs.lean)). The runs are trained with the cross-entropy, which asks
for leads and not for labels. Which layer has the least weight decay among those that lead by 1 at every seen pair, and what
does it answer at the hidden ones?

**In short.** With complex weights and every pair seen it is a clock, and this is proved. With pairs hidden the search found
only clocks at the shares of hidden pairs that the runs have, and right answers at every hidden pair, and that is not proved.
With real weights, which the network has, it can be wrong: modulo 7 with one pair hidden a layer is cheaper than every clock
and wrong at that pair, and this is proved. At the orders 11 to 23, 31 and 97, at the share of the runs, the search found no
such layer.

So weight decay alone does not explain right answers at hidden pairs. In the searches it was enough at larger orders and small
shares of hidden pairs, and for neither is there a proof.

## What is proved

In [`src/Transformer/TwoBases/LeadsByDecay`](../../../src/Transformer/TwoBases/LeadsByDecay.lean). A *clock* is a layer whose
scores are a function of `q - x - c`. The width is any.

| Weights | Seen | What | Lean |
| --- | --- | --- | --- |
| complex | all | beside each layer there is a clock with the same weight decay and the mean of its scores at each distance from the answer | `decay_byWaves`, `scores_byWaves` |
| complex | all | some clock has the least weight decay for leads of 1 | `exists_least_clock` |
| complex | all | for each layer some clock has the same weight decay and at most its cross-entropy | `exists_clock_crossEntropy_le` |
| complex | all but 500 of 9,409 | a layer that leads by 1 there and is not wrong at the 500 has at least 0.964 of the weight decay of some clock with leads of 1 | `exists_clock_of_right_of_few_hidden` |
| real | any, not empty | a clock pays exactly `3^(1/3) = 1.44` times what a complex one pays for the same waves (odd order) | `sum_volumes_real_le_decay`, `exists_real_clock_decay` |
| real | all | some clock has leads of 1 at not more than 1.44 times the weight decay of the layer (odd order) | `exists_real_clock_le` |
| both | all | the least clock with real weights costs exactly `6^(1/3) = 1.817` times the least layer with complex ones (odd order) | `exists_least_real_clock` |
| complex | all, order 7 | the least weight decay is `9 · 28^(1/3) = 27.33` | `isLeast_decay_seven` |
| real | any, not empty, order 7 | the least weight decay of a clock is `18 · 21^(1/3) = 49.66` | `isLeast_real_clock_decay_seven` |
| real | all but (0, 0), order 7 | **a layer with the weight decay 49.545 leads by 1 at the 48 pairs, and at (0, 0) every wrong answer beats the right one** | `real_clock_beaten` |
| real | all but (0, 0), order 7 | the same with the cross-entropy plus a penalty on the weights, for every small enough coefficient | `clocks_beaten_by_wrong_layer` |
| complex | 37 pairs with no carry, order 7 | two units using waves modulo 8 are cheaper than every modulo-7 clock. The right answer ties or loses on all 12 hidden pairs | `exists_cheaper_of_carry` |
| both | a whole row hidden | every least-cost layer assigns zero to every candidate on the hidden row | `silent_of_least_layer`, `silent_of_least_real_layer` |
| complex | all but 500 of 9,409, with each unit's product of three sizes at most `√97` | a clock attains the least cost, `288 · 97^(1/3)`, and every optimum has unit leads on all pairs | `isLeast_decay_of_quiet`, `lead_eq_one_of_quiet` |

Why with every pair seen: a unit is a product of three functions, and each is a sum of waves. Take the unit apart into its
waves, one new unit for each. By Parseval's identity the squares of all weights add up to what they were, and the scores
become their means over all pairs. If all leads are at least 1, so are the means. With hidden pairs the mean takes in the
hidden leads, about which nothing is known. And with real weights the new units are not real.

Why real weights cost more: a real unit holds a wave together with its opposite, and so it writes three waves more, those of
`q - x + c`, `q + x - c` and `q + x + c`. In a clock the units have to cancel them. Two units cannot, three equal ones can,
and no number of units does it for less (`three_units_le`). A layer that is no clock may keep some of them. That is the way of
the wrong layer modulo 7: its six units keep them where they help and put the damage at the hidden pair.

The bound of the coefficient in `clocks_beaten_by_wrong_layer` is `exp(-3000000)`, that of a crude proof. The search finds the
same at usual coefficients, below.

## What the search found

[`leads_by_decay`](../leads_by_decay) starts from random weights, lowers the weight decay with the leads held at 1, and scales
the result to a least seen lead of exactly 1. **These numbers are the best of many local minima and not proofs.** Each is the
weight decay of a layer, so it bounds the least from above, up to rounding.

```sh
cd experiments/capri_milli_convergence/leads_by_decay
cargo test --release
cargo run --release -- 7 real 0,0 18 400 --weights
cargo run --release -- 11 complex random:30:1 12 200
cargo run --release -- 97 complex seed:3 16 8
cargo run --release -- 7 real 0,0 14 60 --coefficient 0.01
```

With every pair seen the best layer was a clock at each prime order:

| Order | 2 | 3 | 5 | 7 | 11 | 13 | 17 | 19 | 23 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Complex | 3.780 | 6.868 | 16.287 | 27.329 | 50.029 | 62.093 | 87.063 | 98.212 | 126.481 |
| Real | 3.780 | 12.481 | 29.595 | 49.661 | 90.908 | 112.831 | 158.203 | 178.462 | 229.832 |
| Pairs of opposite waves used | 1 of 1 | 1 of 1 | 2 of 2 | 3 of 3 | 2 of 5 | 3 of 6 | 3 of 8 | 3 of 9 | 4 of 11 |

From 3 on the second row is `6^(1/3) = 1.817` times the first, as is proved for the least clocks. At the order 8 the best
layer with real weights is no clock. The orders 3, 5 and 7, where hidden answers go wrong with few pairs hidden, are those at
which the least clock uses every wave. Whether that is the reason is not known.

With pairs hidden, *right* means that the answer leads at every hidden pair:

| Order | Hidden | Complex weights | Real weights |
| --- | --- | --- | --- |
| 3 | (0, 0) | the clock, right | 12.300, **wrong** (lead -0.83) |
| 5 | (0, 0) | the clock, right | the clock, right |
| 5 | 2 or 3 pairs | the clock, right | the clock or a little cheaper (29.37 to 29.56), right with leads of 0.48 to 0.88 |
| 5 | 4 to 12 of 25 at random | the clock, right | |
| 5 | 14 of 25 at random, two draws | 14.78, ties at 5 hidden pairs; 15.88, right | |
| 7 | (0, 0) | the clock, right | 49.473, **wrong** (lead -1.46) |
| 7 | 2 or 3 pairs | the clock, right | 49.44 to 49.47, **wrong** at one of them |
| 7 | 4 to 20 of 49 at random | the clock, right | |
| 7 | 25 of 49 at random, two draws | 26.74, right; 27.00, **wrong** at 9 | |
| 11 | 1 to 12 | the clock, right | the clock, right |
| 11 | 20 of 121 at random | the clock, right | a clock, right |
| 11 | 30, 40, 50 and twice 60 of 121 at random | the clock, right | 90.21, 89.89, 87.65, 84.37 and 86.20, **wrong** at 1, 1, 6, 31 and 15 |
| 13 | 30 of 169 at random | | the clock, right |
| 13 | 60 of 169 at random | | 112.69, right with leads of at least 0.75 |
| 13, 17, 19, 23 | one pair, and 5.3% at random as in the runs | the clock, right | the clock, right |
| 31 | one pair, and 51 of 961 at random | 180.42, a clock, right (51 hidden) | 12 starts each, the best 337.19 and 329.60, clocks, right |
| 5, 7, 11 | a row but one pair | the clock, right | |
| 5, 7, 11 | a whole row | cheaper, ties on the row | |
| 97 | the 500 pairs of seed 3 | eight starts, eight clocks (698.8 to 746.5), right | eight starts, 1,346 to 1,692, no clocks (shares of the squares 0.51 to 0.97), right at all 500 with leads of at least 0.70 |

- Where the best layer is a clock its hidden leads are exactly 1, as at the seen pairs. With complex weights one unit for each
  wave writes it, with real weights three.
- At the order 97 the ends are not the least layers. The clock of the waves `8^i mod 97` has at most 689.6 with complex
  weights (`TablePrice.EightWaves`), and by `exists_real_clock_of_leads` there is one with real weights at `6^(1/3)` times
  this, 1,253. With complex weights the eight starts ended at eight clocks with different waves. With real weights they did
  not come to rest in the 80,000 steps that a start has, except at most the first two. So here the search found nothing
  cheaper than a known clock and nothing wrong at a hidden pair, and it says little about the cheapest layer.
- The wrong layer at the order 7 was the end of more than a tenth of 400 starts. Its six units are one unit stretched by 1 to
  6: `f(kx) f(kc) g(kq)`. `SevenWrong` has it with the denominator 500.

With the cross-entropy, the mean over the seen pairs plus a coefficient times the squares of the weights, from 60 starts each,
40 at the order 17:

| Order | Weights | Hidden | Coefficients | Best layer |
| --- | --- | --- | --- | --- |
| 7 | real | (0, 0) | 0.01, 0.003, 0.001, 1e-4, 1e-6 | **wrong**: the lead there is -3.8 to -17.9, those at the seen pairs at least 2.6 to 12.1 |
| 5 | real | (0, 0) | 0.01, 0.001, 1e-4 | **wrong**, -3.5 to -9.6 |
| 7 | real | none | 0.01, 0.001, 1e-4 | a clock |
| 7 | complex | (0, 0) | 0.01, 0.001, 1e-4 | nearly a clock (share of the squares 0.999), right |
| 11, 13, 17 | real | 5% at random | 0.003 or 0.001, and 1e-4 | nearly a clock (0.993 to 0.999), right |

At the order 5 the cross-entropy prefers a wrong layer where the least weight decay for leads of 1 does not. So the order from
which hidden answers come out right depends on the loss too.

## Limits

- What is open: that with complex weights and few hidden pairs the clock is the cheapest layer for leads. The proof for exact
  labels weighs the seen pairs so that each hidden one is made up for. That does not carry over: the lower bounds here come
  from a sum of `2/3`-powers, which favours few loud units, and no weighing of the scores bounds that from below for units of
  every size.
- For real weights also the case with every pair seen is open. A factor of 1.44 is left between the clocks and what is proved
  for all layers.
- That the cheapest layer modulo 7 is itself wrong at (0, 0) is the search's. Proved is that no clock is the cheapest, and
  that a cheaper layer is wrong.
- This is about the cheapest layers for one operation with `x` given. It does not say where training ends, and the network of
  the runs has attention, more layers and AdamW, whose decay is not the penalty of the loss here.
- For hypothesis E of [`task.md`](../task.md): that the clock wins because it is cheaper holds for complex weights and all
  pairs seen, and it fails for real weights in the small cases above.
