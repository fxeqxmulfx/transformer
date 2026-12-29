# When do repeated failures justify an exploration penalty?

Take an eight-bit decoder and pay for getting the first four bits right.
Pushing the policy toward a fair coin on one failed path raised the final
probability of success from 45.77% to 64.44%. Require the first **six**
bits to be right and the same update drove success from 34.09% to 2.58%.

The number of tokens, model, prompts and sampling budget stayed fixed in
this comparison. The reward rule alone was enough to reverse the result.
We would keep the strength 0.3 for the tested four-bit targets and leave
the penalty off for the longer exact answers under this budget.

## What changed when we extended the answers?

We repeated the four patterns `1010`, `0101`, `1100` and `0011` and cut
them to length `L`. For example, the third six-bit target is `110011`.
A model emits all `L` bits and receives one binary reward per answer.
In the main sweep every bit must match. We retained the [causal decoder](../README.md)
and added one learned width-eight position vector for each extra token,
giving `600 + 8(L − 4)` parameters. Each length has its own initialization.

Each round samples eight answers for each of four prompts, takes eight
steps of size 1/8 on the same groups and averages the gradient across
prompts. Over 64 rounds this gives 512 rewarded draws per prompt, or
2,048 per run. Longer runs in tokens therefore use more computation.
We use twice the difference between a reward and the mean of the other
seven rewards. The score is centered only at negative prefix sums.
All methods below use this same reward update.

When all eight answers to a prompt fail, every advantage is zero. We
compared the following [exploration rules](../sampling/README.md).
In the last three rows each visited prefix gets a logit gradient
`β Wₕ (1/2 − pₕ)` with β = 0.3 and current next-bit probability `pₕ`.

| Method | How we choose the prefix weight Wₕ on each pass |
| --- | --- |
| None | Zero at every prefix |
| ObservedFresh | Pick one of the eight failed answers uniformly with replacement and use weight one on its path |
| Fresh | Draw an independent fair path and use weight one on it |
| Exact | Use weight 2⁻ᵈ at every prefix of depth d, the exact gradient for the uniform-first KL penalty |

No extra paths are scored for reward. The two sampled corrections have
different conditional means. Fresh averages to Exact. ObservedFresh
weights a prefix by its empirical frequency among the failures.

Each method shares initial weights and rollout random numbers within a
seed and length. The tables report the exact final probability of success
averaged over four training prompts and then over seeds. Each ± gives one
paired standard error in percentage points, computed as the sample standard
deviation of within-seed differences divided by the square root of the seed
count. Comparisons are descriptive, with no adjustment for multiple tests.

### Length sweep on 1,024 seeds, 30000–31023

The last column gives the share of all groups with eight failures under
ObservedFresh. This includes groups where the penalty gradient is zero.

| Bits | None | ObservedFresh | Fresh | ObservedFresh minus None, points | All failed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 50.965% | 65.220% | 65.260% | +14.26 ± 0.88 | 36.08% |
| 6 | 35.348% | 3.742% | 3.716% | −31.61 ± 0.56 | 85.75% |
| 8 | 7.090% | 0.407% | 0.407% | −6.68 ± 0.45 | 96.86% |
| 10 | 0.253% | 0.099% | 0.099% | −0.154 ± 0.062 | 99.25% |
| 12 | 0.065% | 0.025% | 0.025% | −0.041 ± 0.039 | 99.80% |

At four bits, 256 runs with ObservedFresh and 18 without the penalty put
at least half the mass on the correct answer for every prompt. At six
bits neither method achieved that in any of the 1,024 runs. The four-bit
advantage of ObservedFresh over Fresh in the previous experiment also
did not recur here. Fresh minus ObservedFresh was +0.04 ± 0.95 points.

We ran the expensive Exact control on the first 256 of those seeds.
Below, each pair gives Exact followed by ObservedFresh on that same subset.

| Bits | Exact | ObservedFresh |
| ---: | ---: | ---: |
| 4 | 64.321% | 66.183% |
| 6 | 4.448% | 3.946% |
| 8 | 0.406% | 0.406% |

The drop is present even when the penalty integrates every path.
At eight bits, a uniform policy already earns 100/256 = 0.390625%.

## How often can a reward move the model?

The decoder starts with a zero readout. Every bit has probability 1/2,
so the regularizer's gradient is zero for any choice of path. Until some
group contains both a success and a failure, no parameter can change.
This lets us calculate the probability that training gets started.

If `r` bits must match, one initially uniform draw succeeds with
probability `s = 2⁻ʳ`. Eight independent draws all fail with probability
`f = (1−s)⁸` and all succeed with probability `s⁸`. The remaining
probability `m = 1 − f − s⁸` is the chance of a mixed group. There are
4 × 64 = 256 groups. Along the event of no mixed group so far, the policy
is still uniform, so the probability of any mixed group is

```math
1-(1-m)^{256}=1-\left[(1-2^{-r})^8+2^{-8r}\right]^{256}.
```

| Required bits | Mixed at initialization | Predicted any mixed group | Runs with any mixed group |
| ---: | ---: | ---: | ---: |
| 4 | 40.33% | ≈100% | 1,024/1,024 |
| 6 | 11.84% | ≈100% | 1,024/1,024 |
| 8 | 3.08% | 99.97% | 1,023/1,024 |
| 10 | 0.779% | 86.48% | 860/1,024 |
| 12 | 0.195% | 39.35% | 420/1,024 |

At 12 bits, 604 runs had no opportunity to learn. At six bits, every
run got a signal. A plausible explanation for the six-bit collapse is
that frequent corrections toward uniform erase progress between scarce
successes. Group frequencies alone cannot establish that mechanism.
For a fixed group with total prefix advantage divided by eight `Mₕ`,
the logit curvature still equals
`−(max(Mₕ,0) + β Wₕ) pₕ(1−pₕ) ≤ 0`. This says nothing about whether the
regularizer helps maximize terminal reward across newly sampled groups.

## Can we reduce the penalty when the reward is rare?

After seeing the length sweep, we tested three ways of scaling the
ObservedFresh update. These use different seeds, 32000–33023. In
each case we multiply 0.3 by a nonnegative factor fixed for eight passes.

| Method | Multiplier on a failed group |
| --- | --- |
| InitialOdds | Initial ratio `m/f` for this exact length divided by the same ratio at four bits |
| MatchingPairs | Number of identical pairs of complete answers divided by 28 |
| MixedBudget | Minimum of one and the number of mixed groups divided by the number of failed groups among the four prompts this round |

At six bits InitialOdds gives β ≈ 0.0596. MatchingPairs uses zero if
all eight answers differ. MixedBudget uses zero when the entire round
has no mixed groups. All three can reduce the correction.

| Bits | None | Fixed 0.3 | InitialOdds | MatchingPairs | MixedBudget |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 50.971% | 64.394% | 64.394% | 61.876% | 64.432% |
| 6 | 36.198% | 3.509% | 28.491% | 35.585% | 26.061% |
| 8 | 5.967% | 0.407% | 3.544% | 5.029% | 1.371% |
| 10 | 0.293% | 0.099% | 0.229% | 0.264% | 0.119% |
| 12 | 0.027% | 0.025% | 0.026% | 0.026% | 0.026% |

MatchingPairs came closest to the unregularized reward at six and eight
bits, with differences of −0.61 ± 0.42 and −0.94 ± 0.13 points.
At six bits, fixed strength cut the fraction of prompts without a
success in the final 128 draws from 39.16% to 12.60%. At the same time
mean reward fell by 32.69 ± 0.57 points. Seeing occasional successes on
more prompts can coexist with a much worse final policy.

## What if the length stays fixed?

We drew eight-bit answers on 1,024 new seeds, 35000–36023, and changed
the number of leading bits needed for reward. We kept all eight positions
in the reward update and in the penalty, even when the last few bits were
irrelevant. Evaluation uses the exact probability of the required prefix,
which sums over all accepted endings. The fourth column uses the matching
fraction of entire eight-bit answers.

| Bits checked | None | Fixed 0.3 | MatchingPairs | Fixed minus None, points |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 45.77% | 64.44% | 59.99% | +18.67 ± 0.96 |
| 6 | 34.09% | 2.58% | 35.02% | −31.51 ± 0.54 |
| 8 | 6.76% | 0.41% | 5.71% | −6.35 ± 0.43 |

The sign changed even at a fixed output length. Checking more bits both
reduces initial success probability and changes which actions influence
reward. This control cannot apportion the effect between them. The
conclusion is limited to these periodic targets, architecture and budget.

## How much does a single path save?

A full tree has `1 + 2 + … + 2^(L−1) = 2^L − 1` prefixes. The sampled
penalty uses `L`. To make that difference measurable, we replaced the
fixed tree allocation in this experiment with a compact list of prefixes
and their ancestor indices. We share states within each prompt, visit
parents before children on the forward pass and reverse that order on the
backward pass. The original and compact caches call the same decoder
operations. During training the latter rebuilds activations after drawing
the group and on every replay pass.

We timed a single prompt's **eight replay steps on an all-failed group**
on one CPU thread, using an AMD Ryzen 5 5600H and Rust 1.100.1 in release mode.
For each length and seed the two methods get identical starting parameters
and group. We set a nonzero readout to measure actual corrections and draw
groups until one has eight failures. The timer starts after sampling. Each
repetition resets the weights, computes gradients and updates this prompt's
contribution at the usual rate divided by four. Other prompts are absent
from this isolated timing.

| Bits | Exact, µs | ObservedFresh, µs | Exact cache, bytes | ObservedFresh cache, bytes | Peak resident memory in KiB, Exact / ObservedFresh |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 83.42 | 23.48 | 11,520 | 3,072 | 3,376 / 3,356 |
| 6 | 369.26 | 35.89 | 49,392 | 4,704 | 3,384 / 3,356 |
| 8 | 1,527.69 | 47.57 | 204,000 | 6,400 | 3,664 / 3,476 |
| 12 | 27,181.03 | 70.81 | 3,407,040 | 9,984 | 6,748 / 3,392 |
| 16 | 543,622.59 | 96.98 | 56,622,240 | 13,824 | 58,752 / 3,464 |

Cache bytes sum the allocated capacities of the activation, source gradient
and logit derivative buffers times their respective element sizes. They
exclude the separate rollout cache, paths, parameters and allocator overhead.
Each node stores `L` attention probabilities, so the sampled cache has
a quadratic term in `L`. Each length and method runs in a fresh process.
The last column reads Linux `VmHWM` after replay and before timing full
training. It includes the rest of the process and can vary between runs.

Times are medians over seeds 34000–34008. After one warm-up per process
each seed averages `max(1, floor(8192 / (8 × prefixes)))` repetitions.
We also timed **complete training** once per seed for lengths up to eight,
including initialization, generation, all four prompts and evaluation.
These runs use the original zero readout. Median times in milliseconds
were 16.95 / 10.54 for four bits, 88.48 / 15.91 for six, and 370.18 /
19.05 for eight, in Exact / ObservedFresh order. These are local timings
for this implementation. A streamed exact traversal could trade recomputation
for lower memory. GPU throughput and language model scaling remain untested.

## Reproduce

Run in `experiments/capri_group_replay`. The two numbers after each output
directory are the first seed and seed count. The timing command uses Linux.

```sh
cargo fmt --all --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline --release --all-targets
cargo run --offline --locked --release --example transformer -- runs/length_sweep 30000 1024 --lengths
cargo run --offline --locked --release --example transformer -- runs/length_exact 30000 256 --lengths-exact
cargo run --offline --locked --release --example transformer -- runs/length_adaptive 32000 1024 --lengths-adaptive
cargo run --offline --locked --release --example transformer -- runs/length_prefix 35000 1024 --reward-prefix
cargo run --offline --locked --release --example transformer -- runs/length_timing 34000 9 --replay-timing
```

Each training mode writes `seeds.csv` and `summary.csv`. Differences and
paired standard errors use the first method at each setting as reference,
ObservedFresh for the sweep and exact control, None for the adaptive and
prefix experiments. The reference for the first results table is reversed
to show the effect of adding the penalty. `ever_informative` records any
mixed group in a run. The remaining metrics follow the [original
experiment](../README.md#reproduce). The timing command writes `timing.csv`.

Tests compare four-bit training with the earlier decoder, sum the accepted
leaves for partial rewards, integrate single-path gradients over all
six-bit answers and check derivatives against central differences.
