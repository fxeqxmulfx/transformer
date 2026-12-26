# Track joint-layers: both layers at once

## Question

`JointMain`, `JointCharacters` and `JointTwoBases` in
[`src/Transformer/TwoBases/SelfFound`](../../../src/Transformer/TwoBases/SelfFound.lean) prove where gradient descent on
`(a / b + c) mod 97` *can* end when nothing tells the network to divide first: with one additive wave and a table of the
denominators, with one wave and the characters, with a part of the denominators, or with the two bases. All these starts lie
near the ends. Where do usual random starts go, and how far from the table does a run still end there?

[`joint_layers`](../joint_layers) trains the network of the theorems, not the transformer: products of complex functions of
`a`, `b` and what the second layer reads, and of `c` and the candidate; the squared error over all 903,264 questions and all
candidates, plus `decay / 2` times the squares of all weights.

```sh
cd experiments/capri_milli_convergence/joint_layers
cargo test --release
cargo run --release -- PRIME FIRST_WIDTH SECOND_WIDTH DECAY SIZE STEPS random|table SEED...
```

Below, *error* is the squared error as a share of that of the network without weights. The theorems say that each unit of a
layer can take at most `1 / 97` of it (`le_jointLoss_of_few_first`, `le_jointLoss_of_few_second`), so the network with one
wave has the error `96 / 97 = 0.98969`. A unit is *pure* when over 90% of the squares of its function of `b` belong to one
Dirichlet character, or in the second layer of its function of `c` to one wave.

## First look, seeds 0–3 and 10–13

These runs were made while the program was written, with no predictions.

| Widths | Decay | Start | Steps | Seeds | All answers right | Error | Pure units, first / second layer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 97, 97 | 0.01 | random, 0.8 | 30,000 | 0–3 | 4 of 4 | 0.021 to 0.061 | 93 to 96 / 94 to 97 |
| 97, 97 | 0.01 | random, 0.5 | 6,000 | 10–13 | 4 of 4 | 0.031 to 0.072 | 94 to 96 / 94 to 97 |
| 97, 97 | 0.01 | random, 1.2 | 6,000 | 10–13 | 4 of 4 | 0.041 to 0.051 | 95 to 97 / 92 to 96 |
| 128, 128 | 0.01 | random, 0.8 | 6,000 | 10–13 | 4 of 4 | 0.0103 in 3, 0.0000 in 1 | 115 to 120 / 111 to 117 |
| 97, 97 | 0.01 | random, 0.3 | 6,000 | 10–13 | 0 of 4 | 0.21 in 1, 0.97 to 0.98 in 3 | 87 / 94 in 1, at most 4 in 3 |
| 97, 97 | 0.1 | random, 0.5 | 6,000 | 10–13 | 0 of 4 | 1, no weights left | none |
| 97, 97 | 1 | random, 0.8 | 6,000 | 10–13 | 0 of 4 | 1, no weights left | none |
| 97, 97 | 0.01 | table and 0.02 | 3,000 | 0–3 | 4 of 4 | 0.98969 | 0 / 1 |
| 97, 97 | 0.01 | table and 0.1 | 3,000 | 0–3 | 4 of 4 | 0.98969 | 0 / 1 |
| 97, 97 | 0.01 | table and 0.3 | 3,000 | 0–3 | 3 of 4, one answer wrong in 1 | 0.98969 | 0 / 1 |

## Predictions for seeds 20–23

Written before these runs, all with decay 0.01.

1. *97, 97, random, 0.8, 6,000 steps.* All answers right in 4 of 4, the error between 0.010 and 0.083, at least 88 pure units
   in each layer.
2. *97, 20, random, 0.8, 6,000 steps.* No run can go below `77 / 97 = 0.79381`. The error is at most 0.835 in 4 of 4, and all
   answers are right in at least 3.
3. *97, 97, table and 0.3, 3,000 steps.* The error is within 0.0001 of 0.98969 in 4 of 4, and no unit of the first layer is
   pure.
4. *97, 97, table and 0.6, 3,000 steps.* The random part is now larger than the functions of the table, of size 0.47. At least
   2 of 4 leave the table for an error below 0.9.

## What the runs gave

| Prediction | All answers right | Error, by seed | Pure units, first / second layer | Held? |
| --- | --- | --- | --- | --- |
| 1, random, 0.8 | 4 of 4 | 0.0309, 0.0308, 0.0619, 0.0762 | 94, 96, 96, 91 / 96, 96, 93, 93 | yes |
| 2, 20 units in the second layer | 4 of 4 | 0.80412, 0.79381, 0.79596, 0.79586 | 95, 96, 94, 96 / 20, 20, 20, 20 | yes |
| 3, table and 0.3 | 2 of 4, one answer wrong in the others | 0.98969 in each | 0 / 1 in each | yes |
| 4, table and 0.6 | 2 of 4 | 0.966, 0.134, 0.112, 0.982 | 1, 97, 95, 1 / 4, 91, 91, 1 | yes, by the least margin |

- **Random starts of size 0.5 to 1.2 find nearly all characters and all waves**, with both layers trained at once and nothing
  that tells the network to divide first: at widths 97 and 97 in all 16 runs. They miss a few of each, because some units
  double up. Most errors stand near a multiple of `1 / 97`, the step of the theorem.
- **The bound of the theorem is reached.** With 20 units in the second layer the best run has the error 0.793814, which is
  `77 / 97` to six digits. These runs have the characters too, and all answers right at four fifths of the error.
- **The table has more room than the theorem says.** A random part of size 0.3, against functions of size 0.47 in the first
  layer, does not lead away from it within 3,000 steps in 8 of 8 runs.
- **From further away the characters take the place of the table.** At 0.6 all four runs first come to the error of one
  wave, stand there for about 1,000 steps, and then fall below it. The two that got through in time had more waves and 97
  and 95 of the 97 units of the first layer pure. Run again for 9,000 steps, which was not planned, the third got through
  too (error 0.072, 96 and 95 pure units, all answers right), and the fourth was at 0.930 and falling, with 12 and 11.
  `character_of_two_waves` says why a unit that serves two waves as well as it can must have a character, if the ratio of the
  waves generates the nonzero residues. That the runs change for this reason is a reading: no run was made in which only this
  differs.

## Must a low error bring one character to each unit?

No, not down to half of it. `joint_descent_ends_at_half_the_loss` in
[`EndsMain`](../../../src/Transformer/TwoBases/SelfFound/EndsMain.lean) proves this for the same network modulo 97, at widths
of at least 96 and 48. Open sets of starts lead to local minima with 48 waves, all answers right, an error that comes to
`49 / 97 = 0.505` as the decay goes to zero, and no unit of the first layer with much more than half of one character. The 48
waves are those of the squares. Their ratios are squares again, so these waves cannot tell a character from its product with
the Legendre symbol, and a unit can mix the two. It is a mixture of two characters and not a table, and the loss does not
prefer any proportion: runs end with every choice of them, the pure characters too, at exactly the same loss
(`squares_end_with_any_mixture`). A unit that serves all of these waves can hold nothing else (`two_characters_of_squares`).

These starts lie near the ends. Do random starts come there? Modulo 5 and 7 the same mechanism needs fewer waves: `1` and
`-1` modulo 5, or the three squares modulo 7, have ratios in a proper subgroup. With the constant wave besides them the error
is `2 / 5` and `3 / 7`. These levels follow from the algebra; how often runs stop there was not predicted. Decay 0.01, random
starts of size 0.8, at most 60,000 steps:

```sh
cargo run --release -- 5 10 3 0.01 0.8 60000 random 0 1 2 3
```

| Prime | Widths | Seeds | Ends with all living units of the first layer pure | Ends with some that are not |
| --- | --- | --- | --- | --- |
| 5 | 5, 5 | 0–63 | 64 | 0 |
| 5 | 20, 10 | 0–63 | 64 | 0 |
| 7 | 7, 7 | 0–63 | 63 | 1, at the error 0.571 |
| 7 | 28, 14 | 0–63 | 64 | 0 |
| 5 | 10, 3 | 0–31 | 26 | 6, all at the error 0.400 |
| 7 | 14, 4 | 0–31 | 30 | 2, both at the error 0.429 |

So with just enough units in the second layer for these waves some random starts do end there, with 2 or 4 units that are not
pure and all answers right. With room for all waves only one run of 256 ended with such units, at a higher error. These are
readings at two small primes. The program does not check that such an end is a local minimum, and some runs were still moving
at the last step. No run modulo 97 was made for this question.

### What do the units that are not pure hold?

The theorem allows a unit that serves these waves two characters that differ by the Legendre symbol, which is the frequency
half of the cycle further. Prediction, written before the program printed more than the median of the largest shares: in each
of the 9 runs of the table with units that are not pure, every such unit has over 98% of the square of its function of `b`
in two frequencies that lie half of the cycle apart. A table, or a mixture of other characters, would break it.

It held in all 9 runs, for all 28 such units: each has two frequencies that lie half of the cycle apart, with the whole
square to three digits. The proportions run from `0.52 : 0.48` to `0.82 : 0.18` and differ from pair to pair in one run, so
they are not the even mixtures of `joint_descent_ends_at_half_the_loss` but such as `squares_end_with_any_mixture` allows.
That theorem is about 97 and leaves out the constant wave, so this is a comparison. The units come in pairs, as in the
theorem: one has `0.571` of a character and `0.429` of its partner, another the reverse. The 6 mixed runs modulo 5 end at the
loss 0.403479 of the empty network, the same six digits as 7 runs whose units are pure. The last line of each run shows this:

```sh
cargo run --release -- 5 10 3 0.01 0.8 60000 random 6 22 | grep mixed
```

## Limits

These are readings, and four seeds for each setting but those of the last table. The program adapts the rate at every step, where the
theorems have a constant small one. It stops after a number of steps and not at rest: seed 23 of prediction 1 and seeds 20 and 23
of prediction 4 were still falling. The network multiplies complex functions and sees every question, so nothing here says what
the transformer of `capri_milli_mixed` does or how it answers hidden pairs.
