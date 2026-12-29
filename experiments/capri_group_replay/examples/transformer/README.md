# Does selective score centering survive shared attention?

A four-bit decoder learned to produce `1010` with probability 98.02% on average.
Give the same decoder four prompts with different answers and the mean falls
to 51.32%. Only 43 of 2,048 runs put at least half the probability on the
right answer for **each** prompt.

Both numbers use leave-one-out advantages, eight passes per group, a step of
1/8 and centering only at negative prefix sums. This rule improved the mean
over full Capri in both settings. The single prompt hides how easily the
decoder can lose the reward signal on other prompts.

The [next experiment](exploration/README.md) tests two directions of KL
regularization when all eight draws fail on a prompt. A uniform target
at strength 0.3 raised mean final reward from 50.55% to 64.19% on a new
set of 2,048 seeds with the same draw budget.

The [prefix sampling study](sampling/README.md) replaces the full tree
with one path per gradient step. It compares drawing fair bits to reusing
the paths of answers that already failed.

The [length study](length/README.md) times both implementations and
checks the reward at lengths up to 12 bits. On a fixed eight-bit decoder,
checking six leading bits instead of four reversed the benefit of the
exploration penalty at strength 0.3.

## What is held fixed?

We use the [same group objectives and diagnostics](../../README.md) as the
earlier study. A prefix includes its prompt. For each prompt separately,
write `M` for the sum of the advantages passing through the prefix divided
by eight. The four scores differ only in which distribution is subtracted
from the one-hot next token in the policy gradient.

| Method | When to use the frozen sampling distribution instead of the current one |
| --- | --- |
| REINFORCE | Never |
| Capri | Always |
| Negative | At prefixes with M < 0 |
| Positive | At prefixes with M > 0 |

The sign is computed from the sampled answers. It requires no knowledge of
which continuations can still earn reward. The methods match on the first
step of each fresh batch at the same weights. For a fixed batch, Negative
keeps the concave part of the logit objective and replaces the convex part
with its tangent at sampling. The neural network still changes its Jacobian.

The model is a one-block causal transformer in Rust using double precision.
A sequence starts with one prompt token followed by up to three generated
bits. Each position can attend to itself and all earlier positions. At width
eight we use one scaled dot-product attention head and a width-16 tanh
feed-forward layer, each with pre-RMS normalization and a residual connection.
The final RMS-normalized row is dotted with the readout and divided by √8,
giving the log odds of bit one. RMS normalization uses ε = 10⁻⁵ and no gain.
Six token and four position vectors, four attention matrices, two feed-forward
matrices and the readout give 10 × 8 + 4 × 64 + 2 × 128 + 8 = 600 trainable
scalars. The embeddings start uniform on [−1,1), the matrices uniform with
variance 1/fan-in, and the readout at zero, so initially each answer has
probability 1/16.

* One prompt pays for `1010`. Four prompts pay respectively for `1010`,
  `0101`, `1100` and `0011`. All four positions are balanced across prompts.
* Every round draws eight independent answers per prompt at the current
  weights. Each step averages the group gradients over all prompts, including
  groups with zero gradient. After the last step on that batch we resample.
  In 64 rounds each prompt gets 512 draws, giving four times as many total
  draws in the four-prompt task. The tasks have different training budgets.
* Each seed fixes initial weights and the stream of uniform draws. These
  are paired across scores and step sizes. After a policy changes, replies
  can differ. We sum conditional probabilities of all rewarded leaves for
  evaluation, so the only sampling noise is in training.
* We report the mean final reward across prompts, then across seeds. Paired
  standard errors use the sample standard deviation of within-seed differences
  divided by the square root of the seed count. A prompt passes if its final
  reward is at least 0.5. These are training prompts throughout.

## How much does the step size matter?

A pilot on 16 seeds (6000–6015) motivated measuring loss of reward signal.
The main sweep used 512 different seeds (10000–10511). Here are the mean
final probabilities in percent with leave-one-out advantages (RLOO). Each
cell gives the one-prompt result followed by the four-prompt result.

| Passes | Step | REINFORCE | Capri | Negative | Positive |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 74.1 / 32.5 | 74.1 / 32.5 | 74.1 / 32.5 | 74.1 / 32.5 |
| 2 | 1 | 65.4 / 32.1 | 73.5 / 33.0 | 78.6 / 37.0 | 59.9 / 29.4 |
| 4 | 1 | 64.2 / 29.1 | 75.1 / 29.6 | 85.5 / 35.9 | 54.3 / 23.4 |
| 8 | 1 | 68.5 / 25.9 | 75.9 / 25.6 | 84.3 / 32.7 | 57.2 / 18.2 |
| 8 | 1/2 | 76.5 / 32.5 | 86.6 / 31.9 | 96.3 / 38.0 | 61.6 / 23.4 |
| 8 | 1/4 | 87.5 / 38.0 | 89.5 / 37.1 | 96.9 / 43.5 | 73.4 / 31.4 |
| 8 | 1/8 | 92.1 / 45.6 | 93.3 / 46.9 | 97.3 / 50.8 | 78.8 / 39.2 |
| 8 | 1/16 | 94.4 / 46.5 | 95.7 / 47.7 | 97.6 / 50.4 | 89.1 / 43.2 |

Holding the step at one, more replay can lower reward. Eight steps of 1/8
have the same nominal sum of step sizes as one step of one and require eight
gradient evaluations per informative batch.

## What replicated?

We repeated the eight-pass comparisons at steps 1 and 1/8 on 2,048 fresh
seeds (11000–13047). Standardized advantages divide the centered rewards by
the population standard deviation plus 10⁻⁸. Each row gives final reward in
percent, followed by the paired gain of Negative over Capri in percentage
points with one standard error.

| Prompts | Advantage | Step | REINFORCE | Capri | Negative | Positive | Gain ± error |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | RLOO | 1 | 70.33 | 75.93 | 86.87 | 60.66 | 10.95 ± 1.15 |
| 1 | RLOO | 1/8 | 93.33 | 93.26 | 98.02 | 82.98 | 4.76 ± 0.56 |
| 4 | RLOO | 1 | 26.02 | 25.15 | 31.89 | 17.06 | 6.74 ± 0.47 |
| 4 | RLOO | 1/8 | 45.11 | 46.43 | 51.32 | 38.88 | 4.89 ± 0.53 |
| 1 | Standardized | 1 | 71.79 | 76.23 | 86.75 | 64.57 | 10.52 ± 1.13 |
| 1 | Standardized | 1/8 | 91.37 | 91.33 | 98.09 | 79.00 | 6.76 ± 0.64 |
| 4 | Standardized | 1 | 24.46 | 24.65 | 31.56 | 16.01 | 6.91 ± 0.47 |
| 4 | Standardized | 1/8 | 44.90 | 45.26 | 50.94 | 37.99 | 5.68 ± 0.58 |

The first round containing a mixed-reward group compares exactly the same
trajectories at identical weights. On one prompt with RLOO at step 1 the
mean KL on dead prefixes after that round was 0.9191 nats with Capri and
0.5494 with Negative. Reward at that moment was also lower with Negative
(57.91% versus 64.65%). Its lead emerged later.

## Can this decoder fit four answers?

Here are the four-prompt RLOO runs at step 1/8. Dead KL averages the local
KL from the sampling policy to the final replay policy, uniformly across
dead prefixes and rounds. The next column counts prompt and seed pairs
without a single correct sample in the last 16 rounds (128 attempts per
prompt). The final two columns use a separate control with 32 supervised
steps before the same reinforcement learning schedule.

| Method | Dead KL | No recent success | All four pass | After warm start, reward | After warm start, all pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| REINFORCE | 0.03801 | 40.49% | 22/2048 | 46.64% | 47/2048 |
| Capri | 0.03850 | 37.84% | 28/2048 | 48.76% | 101/2048 |
| Negative | 0.03158 | 35.86% | 43/2048 | 53.77% | 136/2048 |
| Positive | 0.04702 | 43.87% | 5/2048 | 40.62% | 30/2048 |

The control maximizes the log probability of each correct sequence at
step 1/8, averaging over prompts. All 2,048 confirmation seeds were reused.
After 32 supervised steps the mean reward was 21.57% and 66 runs passed
all four prompts. Continuing supervision alone to 512 steps reached 94.91%
and 1,835 runs passed all four. The decoder can therefore fit all four
answers in many runs. Direct supervision supplies a target even on a prompt
that would have drawn eight failures. The control changes the information
available for training and cannot by itself identify the cause of failures.

## What if either first token can win?

With a single correct answer, every winning sample passes through every
viable prefix. Suppose a group of eight contains `m` winners, and `n`
answers pass through a viable prefix. Both advantage rules scale each
`8Rᵢ − m` by a common positive factor. Summing these numerators on the
prefix gives `8m − nm = m(8 − n) ≥ 0`. A negative sum can occur only on a
dead branch. This makes it hard to tell how the rule behaves when low
sampled returns are a poor guide to what is possible.

We therefore kept all four targets but paid for matching only their final
three bits. Now both `0010` and `1010` win on the first prompt. If a group
contains one `0010`, three `1010` and four `0000`, the zero branch has a
winner but its sum is negative, since `8 × 1 − 5 × 4 = −12`.

This follow-up reused the 2,048 confirmation seeds, the four methods and
eight passes. The table uses the same units as above. The initial success
probability doubles to 1/8, so compare methods within a row.

| Prompts | Advantage | Step | REINFORCE | Capri | Negative | Positive | Gain ± error |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | RLOO | 1 | 71.18 | 74.23 | 89.26 | 58.56 | 15.03 ± 1.15 |
| 1 | RLOO | 1/8 | 95.80 | 95.43 | 98.36 | 88.34 | 2.93 ± 0.45 |
| 4 | RLOO | 1 | 23.91 | 22.64 | 30.11 | 16.15 | 7.47 ± 0.49 |
| 4 | RLOO | 1/8 | 48.28 | 49.01 | 56.54 | 41.22 | 7.53 ± 0.68 |
| 1 | Standardized | 1 | 72.14 | 72.34 | 89.45 | 57.40 | 17.11 ± 1.16 |
| 1 | Standardized | 1/8 | 95.19 | 94.09 | 98.46 | 85.75 | 4.37 ± 0.51 |
| 4 | Standardized | 1 | 22.78 | 22.24 | 29.26 | 15.27 | 7.02 ± 0.49 |
| 4 | Standardized | 1/8 | 47.51 | 46.74 | 54.99 | 39.64 | 8.25 ± 0.71 |

With four prompts, RLOO and step 1/8, all prompts passed in 154 runs with
Negative and 75 with Capri. Selective centering still led in mean reward
when either first token could win. Even here, most runs missed the threshold
on at least one prompt. These short exact-match tasks leave open how the
effect changes with vocabulary size, longer contexts and unseen prompts.

The [multiple-answer study](branches/README.md) isolates the effect of
centering on viable negative prefixes. It compares these suffixes with
two different winning continuations, an uneven split of four answers
and a task where every nonterminal prefix can win.

## Reproduce

Run from `experiments/capri_group_replay`. The two numbers after the output
directory are the first seed and seed count.

```sh
cargo fmt --all --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline --release --all-targets
cargo run --locked --offline --release --example transformer -- runs/transformer_sweep 10000 512
cargo run --locked --offline --release --example transformer -- runs/transformer_confirmation 11000 2048 --confirmation
cargo run --locked --offline --release --example transformer -- runs/transformer_control 11000 2048 --warm-start
cargo run --locked --offline --release --example transformer -- runs/transformer_suffixes 11000 2048 --suffixes
```

The CPU implementation uses six threads over seeds and aggregates in seed
order. Each directory has `seeds.csv` and `summary.csv`. The control also
writes `supervised.csv` with one row per seed and supervised checkpoint.
In each summary, `final_reward` is the endpoint, `mean_reward` averages the
64 post-replay rewards, and `any_failure` is the fraction of seeds missing
at least one prompt. Multiply its complement by the seed count for the
number passing all prompts. `informative_fraction` counts groups containing
both outcomes. The three `first_` columns measure the first informative
round averaged over prompts, with zero recorded if there is none. Check
`ever_informative` for that case. The remaining KL and preference columns
follow the [parent experiment](../../README.md).

The tests compare all 60 conditional logits to separate causal sequences,
all 600 parameter derivatives to central differences, and outcome-weighted
KL to enumeration of all 16 leaves. The sweep checks exact one-pass
agreement across scores at every seed.
