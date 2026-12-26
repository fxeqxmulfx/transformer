# Track real-factors: do second-order limits answer the seen questions?

## Question

Full-batch AdamW with a small rate ends, from almost every start, at a point where the energy `loss + count ε Σ h` is still and
bends down nowhere by more than a margin (`adamW_converges_to_second_order`). Does every such point answer the questions that
were trained on? In Lean there are three models of `(a / b + c) mod 97`:

| Model | Proved |
| --- | --- |
| two real matrices, the wave of the answer is given ([`RealFactors`](../../../src/Transformer/Grokking/FlatSpectrum/DivisionSum/RealFactors.lean)) | yes at the width 128, `ε = 10⁻⁸` and the decay `10⁻⁴`, if a question is seen or not according to `a / b` and `c`; no at the width 2 for some of these sets |
| two real matrices, free logits, a trained row for each summand and residue ([`FreeLogits`](../../../src/Transformer/Grokking/FlatSpectrum/DivisionSum/FreeLogits.lean)) | yes from the width 98 on, for decays more than `10¹¹` times smaller than the recorded ones |
| free logits as sums of products of a number for the pair, one for the summand and one for the residue (same folder) | no at every width |

What lies between is open. [`second_order_search`](../second_order_search) looks for points that answer wrongly. It goes down
the energy by L-BFGS from random starts, and ends, for up to 2,400 weights, with steps of Newton. *Surely* in its output means
that a Cholesky factor of the whole second derivative was found, so that in binary64 the energy bends down nowhere by more than
`count ε decay / 100`. It is not AdamW: it says which points there are, and nothing about how often a run comes to them.

At a limit all pairs `(a, b)` with one quotient, seen with the same summands, have one code (`rank_code_le`). So for a set given
by pairs `(a / b, c)` one row of the table stands for `p − 1` pairs, with this weight in the loss and in the penalty. Nothing
is lost by that for the second derivative: a direction that moves the codes of such pairs apart and keeps their sum does not mix
with the others, and the energy bends up along it, because for a fixed readout it is convex in the codes.

```sh
cd experiments/capri_milli_convergence/second_order_search
cargo test --release
cargo run --release -- search wave 3 modulus=7 seen=pairs:0.5 epsilon=1.7e-5 spread=10 seeds=0..64 plain=5000 steps=0 newton=4000
cargo run --release -- search wave 2 seen=apart reflected=true spread=0.01 seeds=0..4 plain=3000 steps=0 newton=60
cargo run --release -- rows
```

The names of the options are in the head of `src/main.rs`. At the modulus 7 `ε = 1.7 · 10⁻⁵` was taken, so that `count ε` is
near `0.005` for the whole table; the recorded runs have `0.0045` to `0.009`. The decay is `0.01` unless a row says otherwise.

## What the search found

**The given wave at the modulus 7**, a random half of the 49 pairs `(a / b, c)` seen, 64 starts for each cell, all of them
settled *surely*. The number of ends with a wrong seen question:

| Real width | 2 | 3 | 4 | 5 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| starts of the size 1 | 20 | 1 | 0 | 0 | 0 | 0 |
| starts of the size 10 | 36 | 10 | 0 | 0 | 0 | 0 |

- Two units hold the whole table (`realOutput_two_units`), and at the widths 2 and 3 there are still points that answer seen
  questions wrongly. So a width that holds the table is not enough. None was found from the width 4 on. That is no proof.
- At the wrong ends the largest weight is between 9 and 39. At the right ones from the width 4 on it is between 0.6 and 1.2.
- What the search finds depends on its steps. With `plain=0 steps=5000` they are scaled by the blocks of the second derivative
  from the first step on, and the same 128 starts at the width 3 give no wrong end instead of 11. Long steps leave the narrow
  basins. So a search that finds nothing says little.

**The set of the theorem at the modulus 97** (`mostPairs`, 9,219 of the 9,409 pairs seen, the recorded `ε`), from the weights
`reflected` with noise of the size 0.01 in all units, 4 starts for each width:

| Real width | 2 | 3 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| ends with a wrong seen pair | 4 | 0 | 0 | 0 |

- At the width 2 all four end at one point, *surely*, with 2 of 9,219 seen and 189 of 190 hidden pairs wrong. That is the basin
  of `exists_starts_never_right`. From the third unit on all seen pairs come right. The descents at the widths 3, 4 and 8
  had not settled when they stopped, at a summed loss below 0.001.
- From random starts at the width 2, with half or 94.7% of the pairs seen and starts of the size 1 and 10, no end of 32 had a
  wrong seen pair, all of them settled *surely*. So at this modulus wrong points were found only where the theorem says to look.

**The width 128 at the modulus 97**, the recorded `ε` and the decay 0.01, 94.7% of the pairs seen: four starts of the size 0.1,
four of the size 5, and four that were first trained on seen questions half of which had random labels. All 12 ends have every
seen pair right. None of them had settled: the gradient was still 5 to 500 times `count ε decay` times the length of the weights,
and at 10 of them the energy still bent down. So this shows no second-order point at the width 128, good or bad. Of the hidden
pairs six were wrong at one end and none at the other eleven.

**A random half of the triples** at the modulus 7, where pairs with one quotient are seen with different summands. All 16 points
are settled *surely*, at the widths 10 and 16, and all seen questions are right. The codes have a rank of 3 to 7 there: the other
singular values are below `10⁻⁶` of the largest one. After 300 steps, not settled, the rank at the width 16 was 15 or 16. So a
rank that is read off a run that has not come to rest means nothing. For the theorem
`exists_rateBound_real_answers_or_rank` these widths are too small to say anything: up to the width 30 its second case always holds.

**Free logits, a row for each summand and residue**, the modulus 7, 80% of the pairs seen, the widths 8 and 12, the decays 0.01 and
`10⁻⁴`, 8 starts for each: all 32 points are settled *surely* with every seen question right. At 31 of them some
hidden pair is wrong: such a readout learns each summand on its own.

**Free logits as sums of three-fold products**, the modulus 7, the whole table seen, 64 starts for each cell. The number of ends
with a wrong answer:

| Size of the starts | `10⁻⁶` | `10⁻⁵` | `10⁻³` | 0.1 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| width 4 | 64 | 0 | 1 | 0 | 1 |
| width 5 | 64 | 0 | 0 | 0 | 0 |
| width 6 | 64 | 0 | 0 | 0 | 0 |
| width 8 | 64 | 0 | 0 | 0 | 0 |

- The starts of the size `10⁻⁶` all end at the empty network, which is a second-order point as proved. Its basin is small here:
  no start of the size `10⁻⁵` or more ended there.
- At the width 4 two starts end *surely* at points that are not empty and have 1 and 2 of 49 answers wrong (seed 62 at the size
  `10⁻³`, which needs `plain=8000` to settle, and seed 14 at the size 1). So a random start can end at a bad point that is not the
  empty network. From the width 5 on it did not happen in 768 starts of the size `10⁻⁵` or more. At the
  modulus 97 the theorem has such points at every width, for a small decay.

**The inequality of the proof.** `rows` tries the six numbers of `RealRowsFit` on a grid, for 9,312 pairs, 31 dimensions and the
gain 1 / 100. The largest quotient of the left side by the right one is

| `count ε / decay` | 100 | 85 | 80 | 75 | 73 | 72 | 60 | 40 | 20 | 9 | 3 | 0.9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| left / right | 0.745 | 0.867 | 0.919 | 0.979 | 1.003 | 1.015 | 1.21 | 1.77 | 4.73 | 20.0 | 165 | 1,794 |

- The theorem asks for 85. The recorded `ε` with the decay 0.01 has at most 0.9. There this proof is far from reaching, and the
  question is open: neither a proof nor a wrong limit at the width 128 is known.

## What this does not say

- Nothing about the network of the recorded runs: it is no product of two or three factors.
- Nothing about AdamW from a given start. The points are ends of another descent on the same energy.
- The points are numbers in binary64. In Lean are the theorems of the two folders and nothing of these tables.
- The modulus 7 is small, and none of its rows carries over to 97 by an argument.
