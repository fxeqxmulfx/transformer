# What can the decoder learn from eight wrong answers?

Suppose all eight samples for one prompt are `0000` and the reward is zero.
Every leave-one-out advantage is zero. Changing how we center the score
cannot move this prompt's logits directly. Yet we have learned something
useful for the next draw. The decoder keeps trying the same answer.

We tested a rule that pushes the policy toward a uniform distribution
whenever all eight samples fail. With strength 0.3 and selective score
centering, the number of runs passing **all four prompts** rose from 20
to 465 out of 2,048. On another 2,048 seeds it rose from 35 to 509.
The model still missed at least one prompt in about three quarters of runs.

## Which direction should the penalty push?

Keep the [four-prompt transformer](../README.md) and let `U` put probability
1/16 on each complete answer. At prefix `h` of length `d`, the decoder
generates a one with probability `p = sigmoid(z)`. The uniform distribution
reaches this prefix with probability `2⁻ᵈ`, then chooses a fair bit.

Consider the log probability the decoder assigns to a uniformly chosen
answer. Write the log of the sequence probability as a sum over bits.
The contribution from this prefix, averaged over all 16 answers, is

```math
2^{-d}\left(\tfrac12\log p+\tfrac12\log(1-p)\right).
```

Summing over prefixes gives the negative KL divergence from `U` to the
policy up to a constant. Differentiating the two logs gives `1 − p` and
`−p`. With a frozen nonnegative weight `w` the added gradient for ascent is

```math
\partial_z[-wD_{\rm KL}(U\Vert\pi)] = w\,2^{-d}(1/2-p).
```

At the root, if the policy almost always emits a one, the correction
approaches `−w/2`. Even a prefix rarely sampled by the decoder gets its
uniform weight. This requires access to all 15 conditional logits here.
The correction has no information about which answer would win.

How does this interact with [score centering](../../../README.md)?
Write `M` for the sum of advantages through the prefix divided by eight.
Selective centering freezes the score distribution where `M < 0`.
Elsewhere the policy gradient contains `−M p`. Using `dp/dz = p(1−p)`,
the second derivative of the combined per-prompt objective is

```math
-\left(\max(M,0)+w\,2^{-d}\right)p(1-p)\le 0.
```

There are no mixed partials between independent logits for this penalty.
When we intervene only on failed groups, `M = 0` wherever `w > 0`.
The penalty supplies curvature precisely on a group with no reward
gradient. This is a deliberately regularized update. It generally changes
the expected gradient even on the first pass. Concavity for frozen samples
and weights gives no bound on the movement of a shared neural network.

We also tested the other direction, `−w D_KL(π ∥ U)`, which rewards
entropy up to a constant. Let `H₀` and `H₁` be the remaining sequence
entropies after each bit. The entropy from this prefix equals the binary
entropy plus `(1−p) H₀ + p H₁`. The derivative of binary entropy with
respect to `p` is `log((1−p)/p) = −z`. Multiplying by the probability
of reaching the prefix gives

```math
\partial_z[-wD_{\rm KL}(\pi\Vert U)]
= w\,\pi(h)\,p(1-p)(H_1-H_0-z).
```

At a saturated logit the factor `p(1−p)` drives this correction to zero.
Both penalties have zero gradient at the initial uniform policy.

## How did we choose when to intervene?

Each run uses 64 rounds, four prompts and eight draws per prompt per round,
or 2,048 sampled rewards. The decoder takes eight ascent steps of size 1/8
per batch, averaging over the four prompts. We use `2(Rᵢ − mean₋ᵢ)` and
freeze each prompt's weight `w` across the eight passes. We recompute the
penalty gradient at the current policy on each pass. Every method samples
and evaluates its own policy with no temperature change. Extra backward
passes on groups with zero reward gradient can increase computation.

| Schedule | When the prompt gets weight β, otherwise zero |
| --- | --- |
| Always | Every round |
| Early | The first 48 rounds |
| AllFailed | All eight draws for this prompt earned zero |

On seeds 14000–14255 we tested both KL directions, these three schedules
and β in {0.03, 0.1, 0.3, 1}, plus a control. A run passes if the final
probability of a correct answer is at least 50% **on each prompt**. We
ranked by the number passing, breaking ties by mean final reward. The
uniform-first penalty after eight failures with β = 1 led with 58/256.
The same rule with β = 0.3 had the highest mean final reward at 63.52%
and passed 55/256. Applying β = 1 throughout training gave zero passes
in either direction despite averaging over six distinct draws out of eight
in the final 16 rounds.

## What changed on fresh seeds?

On seeds 15000–17047 each row starts from the same weights and random
draw stream per seed. We evaluate reward exactly by summing probabilities
of accepted answers. **Final** averages the endpoint across prompts and
seeds. **Across rounds** averages the same quantity after each of 64 rounds.
**No late success** is the fraction of prompt and seed pairs with zero
correct samples in the final 128 draws for that prompt. **Distinct** counts
different answers per group in those last 16 rounds.

| Penalty and schedule, exact answers | All pass / 2048 | Final | Across rounds | No late success | Distinct |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 20 | 50.55% | 35.26% | 35.73% | 1.44 |
| Uniform first, all failed, 1 | 544 | 58.94% | 27.90% | 0.31% | 3.44 |
| Policy first, all failed, 1 | 472 | 61.10% | 29.29% | 2.95% | 3.08 |
| Uniform first, all failed, 0.3 | 465 | 64.19% | 37.07% | 3.71% | 2.58 |
| Uniform first, always, 0.3 | 388 | 51.61% | 27.13% | 0.37% | 3.90 |
| Uniform first, early, 0.3 | 433 | 62.04% | 30.35% | 5.20% | 2.24 |

The selected β = 1 gained 25.59 ± 0.98 percentage points in the pass
rate over the control but lost 7.36 ± 0.28 points averaged across rounds.
At β = 0.3 after eight failures, final reward gained 13.64 ± 0.61 points
and the average across rounds gained 1.81 ± 0.25. The fraction of groups
containing both successes and failures rose from 33.69% to 48.03%.
The mean KL from sampling to the end of replay on prefixes where success
was already impossible also rose, from 0.03092 to 0.09047 nats. Restoring
exploration can involve **larger** policy changes during replay.

Does this require selective centering? Each cell below gives final reward
and the count passing out of 2,048 on these same seeds. Both penalty columns
use the uniform distribution first and apply only after eight failures.
The suffix task accepts either first bit and checks the last three bits.

| Score and task | None | β = 0.3 | β = 1 |
| --- | ---: | ---: | ---: |
| REINFORCE, exact | 44.85% / 10 | 54.89% / 204 | 47.48% / 228 |
| Capri, exact | 45.44% / 12 | 58.10% / 318 | 49.96% / 308 |
| Selective, exact | 50.55% / 20 | 64.19% / 465 | 58.94% / 544 |
| Selective, suffix | 56.21% / 134 | 76.30% / 946 | 76.74% / 1094 |

All three scores benefited at β = 0.3. The penalty here acts on complete
failure. Selective centering can change the reward update only when
outcomes are mixed.

## Can repeated answers tell us how hard to push?

After seeing the first comparison we tested a new rule on seeds
18000–20047. If four answers are `0000` and four are `1111`, there are
six identical pairs of each kind among 28 pairs. After eight failures,
use the fraction `12/28 = 3/7` as the weight. In general, if `nₐ` is the
number of occurrences of answer `a`, the weight is

```math
w=\mathbf{1}_{\text{all failed}}\frac{\sum_a n_a(n_a-1)}{8\cdot7}.
```

This ranges from zero for distinct answers to one when all eight are
the same and all fail. For independent draws with success probability `s`,
a particular pair must match on a failed answer and the other six must
fail. Averaging over pairs gives `E[w] = (1−s)⁶ Σₐ π(a)²` with the sum
restricted to failed answers. The fixed rule has `E[w] = β(1−s)⁸`.

| Task and weight after eight failures | All pass / 2048 | Final | Across rounds | No late success |
| --- | ---: | ---: | ---: | ---: |
| Exact, none | 35 | 50.85% | 35.84% | 36.13% |
| Exact, 1 | 505 | 58.24% | 28.12% | 0.32% |
| Exact, 0.3 | 509 | 65.31% | 37.35% | 3.53% |
| Exact, matching pairs | 479 | 64.59% | 39.29% | 5.20% |
| Suffix, none | 116 | 55.84% | 45.06% | 21.86% |
| Suffix, 1 | 1129 | 77.96% | 50.85% | 0.02% |
| Suffix, 0.3 | 965 | 76.75% | 52.38% | 0.87% |
| Suffix, matching pairs | 1028 | 77.48% | 53.47% | 1.32% |

On exact answers the pass rate advantage of 1 over 0.3 changed from
+3.86 ± 1.19 points on the first set to −0.20 ± 1.16 on the second.
We would use 0.3 for mean final reward on this task. Compared with 0.3,
weighting by matching pairs gained 1.94 ± 0.20 points across rounds on
exact answers and 1.10 ± 0.27 on suffixes. At the endpoint the changes
were −0.72 ± 0.65 and +0.72 ± 0.69 points respectively.

Each ± gives one paired standard error in percentage points. For any two
rows, subtract their measurements at matching seeds, take the sample
standard deviation of the differences and divide by √2048. Use the
complement of `any_failure` for pass rates. These descriptive comparisons
cover new random seeds on the same four training prompts. They give no
evidence about unseen prompts. Exact evaluation of every prefix would
also be expensive for longer answers or a larger vocabulary.

The [prefix sampling follow-up](../sampling/README.md) measures how much
of this result survives when the decoder evaluates only four prefixes
per penalty step. It also tests using the observed failures themselves.

## Reproduce

Run in `experiments/capri_group_replay` with the [parent checks](../README.md#reproduce).

```sh
cargo run --locked --offline --release --example transformer -- runs/exploration_selection 14000 256 --exploration
cargo run --locked --offline --release --example transformer -- runs/exploration_confirmation 15000 2048 --exploration-confirmation
cargo run --locked --offline --release --example transformer -- runs/exploration_repetitions 18000 2048 --exploration-repetitions
```

Each `seeds.csv` has one row per setting and seed. In `summary.csv`,
`Difference` and `PairedStandardError` use the unregularized row for
the same task and score as reference. `distinct` and `entropy` average
the number of distinct sampled answers and the exact sampling entropy
in nats per group. The `late_` versions restrict them to the last 16
rounds. `application_fraction` counts the fraction of groups assigned
positive weight, including cases where the gradient itself is zero.
For `MatchingPairs` the recorded strength is the multiplier of the
observed pair fraction.

Tests differentiate both objectives numerically by enumerating all 16
answers, check the combined logit curvature at all 15 prefixes, and
cover saturation, schedule boundaries and repeated draws.
