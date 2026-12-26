# Track joint-layers: both layers at once

## Question

`JointMain`, `JointCharacters` and `JointTwoBases` in [`src/Transformer/TwoBases/SelfFound`](../../../src/Transformer/TwoBases/SelfFound.lean)
prove where gradient descent on `(a / b + c) mod 97` *can* end when nothing tells the network to divide first: with one
additive wave and a table of the denominators, with one wave and the characters, with a part of the denominators, or with the
two bases. All these starts lie near the ends. Where do usual random starts go, and how far from the table does a run still
end there?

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
