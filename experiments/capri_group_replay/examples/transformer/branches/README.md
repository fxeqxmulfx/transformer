# What if a negative prefix can still win?

Pay for either `0010` or `1010`. Suppose the decoder draws one `0010`, three
`1010` and four `0000`. Four of eight draws win, but after the first zero
only one of five wins. Should we freeze the distribution in the score on
that branch, even though we just saw a correct answer there?

**Centering on viable negative prefixes helped final reward in three of
four tasks.** The clearest case was Copy. Every nonterminal prefix has a
winning continuation. With 4,096 paired seeds, centering negative sums
raised mean success from 86.95% to 91.60%. Yet on viable negative prefixes
where no winner was sampled, centering reduced the immediate conditional
success probability relative to ordinary replay in all four tasks.

The [follow-up](conflict/README.md) measures gradient interference
between prefixes and switches the score rule after round 64 to test
how much of the difference survives another 192 rounds.

## One logit that moves the wrong way

At a prefix `h` let `n` draws pass through and `w` of them win. Write `m`
for the number of wins in the group. With eight draws and the
[scaled leave-one-out advantage](../../../README.md), each answer contributes
`(8Rᵢ − m)/28` to its chosen token's weight. The signed sum at `h` is
`M = (8w − nm)/28`. On the zero branch it is `(8 × 1 − 5 × 4)/28 = −3/7`.
The prefix can win and has already done so. With a single accepted answer,
all winners would have to pass through each viable prefix, giving
`w = m` and `M = m(8 − n)/28 ≥ 0`.

What happens if we change only the logit of the second bit after zero?
All five sampled continuations took another zero, so the weight on one
is zero. The ordinary gradient of the logit of one is `0 − M p = 3p/7`,
where `p` is its current probability. Starting from a fair coin, centering
holds the gradient at `3/14`. Both push toward `01`, which cannot win.

Keep the other logits at zero. Starting at `z = 0`, eight steps of size
`1/8` give `z = 3/14` with centering. Repeating
`z ← z + 3 sigmoid(z)/56` eight times gives `0.224585` with the ordinary score.
The conditional success probability is `sigmoid(−z)/4`, since the last
two bits must be `10`. It falls from 12.50% to **11.17% with centering**
and **11.10% without it**. A [test](tests.rs) reproduces the calculation.
Limiting the increase in the gradient can still leave its direction wrong.

## Four ways to have more than one correct answer

Each task has four training prompts. The original answers in prompt order
are `1010`, `0101`, `1100` and `0011`. In the first three rows XOR each
original with each listed mask to get all accepted answers. The final row
specifies a fresh rule for each prompt.

| Family | Winning rule | Winners after each first bit | Initial success |
| --- | --- | --- | ---: |
| Suffix | XOR with `0000` or `1000` | 1 and 1, same suffix | 2/16 |
| Fork | XOR with `0000` or `1110` | 1 and 1, different suffixes | 2/16 |
| Uneven | XOR with `0000`, `1001`, `1010` or `1100` | 1 on the original side and 3 opposite | 4/16 |
| Copy | Last bit equals the first, its complement, the second, or its complement, respectively | 4 and 4, every nonterminal prefix can win | 8/16 |

We used the [same one-block decoder](../README.md) with 600 parameters,
four prompts, eight draws per prompt, 64 rounds and eight replay steps
of size 1/8. Every step averages the four prompt gradients, including
zero contributions. There is no exploration bonus. Only the oracle
control uses knowledge of unobserved answers to select its training
gradient. Within each family 4,096 seeds (40000–44095) pair the starting
weights and random number streams across five methods. Answers can differ
after policies diverge. The starting readout is zero, hence all 16 leaves
initially have equal probability.

| Method | Where the score uses the frozen distribution |
| --- | --- |
| Negative (Capri-RL v2) | Every `M < 0` prefix |
| DeadOnly | `M < 0` and no winning continuation exists, using an oracle |
| NoWinner | `M < 0` and no winner passed through in this group |
| REINFORCE | Nowhere |
| Capri | Everywhere, still with RLOO |

The primary comparison is Negative minus DeadOnly. The two methods agree
on every dead prefix and every nonnegative prefix at the same logits and
group. Their only difference is centering on viable negative prefixes.
With Copy there are no dead prefixes, so DeadOnly must match REINFORCE
exactly. NoWinner is a second control available from sampled rewards alone.
It differs from Negative only on negative prefixes with a sampled winner.

## Does the decoder end up winning more often?

For each prompt, sum the probabilities of every correct leaf after
training. Average over the four prompts and then over seeds. Compare
methods within rows because the number and arrangement of accepted
answers change the difficulty. All differences use unrounded values.

| Task | REINFORCE | Capri | NoWinner | DeadOnly | v2 | v2 − DeadOnly (points) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Suffix | 48.29% | 48.41% | 55.60% | 55.30% | 55.46% | +0.16 ± 0.46 |
| Fork | 51.60% | 51.59% | 59.83% | 57.63% | 60.24% | +2.61 ± 0.47 |
| Uneven | 87.79% | 89.04% | 91.06% | 88.80% | 91.10% | +2.30 ± 0.29 |
| Copy | 86.95% | 88.60% | 90.99% | 86.95% | 91.60% | +4.65 ± 0.33 |

With Suffix, the estimated gain over DeadOnly is smaller than one
standard error. The two winning answers have exactly the same remaining
bits. In Fork they have different remaining bits and the gain is 2.61
points at the same initial success rate. In Copy the gain is 4.65 points
even though there is no dead branch to stabilize. These results rule out
an explanation based entirely on centering dead branches in these runs.

What if the decoder already saw a winner? Compare v2 with NoWinner.
We also count runs in which all four prompts reach at least 50% success
and measure the probability assigned to correct answers other than the
most likely correct answer. For each prompt subtract the probability of
that one leaf from total success before averaging.

| Task | v2 − NoWinner (points) | Other winners (v2) | All pass (v2) | All pass (DeadOnly) |
| --- | ---: | ---: | ---: | ---: |
| Suffix | -0.14 ± 0.45 | 0.342% | 253 | 236 |
| Fork | +0.41 ± 0.46 | 0.112% | 496 | 389 |
| Uneven | +0.04 ± 0.26 | 0.263% | 3042 | 2766 |
| Copy | +0.61 ± 0.29 | 2.422% | 3175 | 2597 |

NoWinner comes within 0.61 points of v2 in each row. On Copy it reaches
90.99% by centering only negative prefixes with no observed win, even
though all of them could have won. The additional 0.61 ± 0.29 points
from also centering prefixes with a sampled winner are smaller than the
overall 4.65-point gain. The three other estimates of this additional
effect are within one standard error of zero.

The model concentrated on one solution. On Fork the two correct answers
together get 60.24%, but the less likely one gets only 0.112% on average.
A higher chance of generating any correct answer tells us little about
how many distinct solutions remain in use.

## What changes on the same group?

Count each distinct negative prefix once per prompt and round on the v2
training trajectory. Different depths on the same path can both count.
A **dead** prefix has no possible winning continuation. A **missed** prefix
can win but no winning draw in that group went through it. A **seen**
prefix can win and at least one winning draw went through it.

| Task | Dead | Missed | Seen | Viable share |
| --- | ---: | ---: | ---: | ---: |
| Suffix | 1,400,631 | 375,677 | 101,242 | 25.40% |
| Fork | 1,391,179 | 447,841 | 76,152 | 27.36% |
| Uneven | 819,047 | 721,890 | 128,873 | 50.95% |
| Copy | 0 | 1,334,859 | 684,035 | 100.00% |

For each category of viable negative prefixes, clone the pre-update
weights whenever that category occurs. Replay the same four groups for
eight steps with the ordinary score on exactly that category and v2
everywhere else. Switch all matching prefixes across the four prompts
together. The clones consume no new draws, and only the original v2 model
continues training. The first gradient agrees because the sampling and
current distributions coincide. Further passes can move every logit in
the shared decoder, so the contrast includes interactions across prefixes.

Evaluate `V(h) = P(win | h)` by assigning 0 or 1 to every leaf and
averaging the two child values using the policy at each node. Also measure
`P(h) V(h)`, the probability of both reaching this prefix and winning.
Report one observation per matching prefix. Gains are centered minus
ordinary after replay, in percentage points. The two columns of gains use
the same prefixes, selected before the intervention.

| Task and category | Before | Centered | Ordinary | Conditional gain | Joint gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Suffix · missed | 24.183% | 26.323% | 26.353% | -0.031 ± 0.012 | +0.001 ± 0.005 |
| Suffix · seen | 46.296% | 49.156% | 48.872% | +0.284 ± 0.027 | +0.316 ± 0.026 |
| Fork · missed | 19.263% | 19.913% | 20.022% | -0.108 ± 0.012 | +0.018 ± 0.004 |
| Fork · seen | 31.234% | 34.373% | 34.241% | +0.132 ± 0.030 | +0.199 ± 0.025 |
| Uneven · missed | 23.418% | 23.972% | 24.113% | -0.141 ± 0.010 | +0.007 ± 0.002 |
| Uneven · seen | 37.426% | 40.116% | 40.075% | +0.040 ± 0.015 | +0.061 ± 0.010 |
| Copy · missed | 36.684% | 37.715% | 38.273% | -0.558 ± 0.014 | -0.002 ± 0.002 |
| Copy · seen | 53.163% | 55.389% | 55.453% | -0.064 ± 0.007 | +0.087 ± 0.005 |

Look at the two Copy rows. After a missed win the conditional probability
rises from 36.684% to 37.715% with v2, but ordinary replay on that
category reaches 38.273%. The −0.558 points measure the gap between
the two updates. Even with a sampled winner, the conditional gain is
negative on Copy while the joint gain is positive.

On Fork the missed category also gives opposite signs. The average
conditional probability is 19.913% with centering and 20.022% without.
The average joint probability is 4.374% and 4.356%, respectively. The
joint metric weights each prefix by its own updated reach probability.
Changing that weight and how it covaries with the continuation value
can reverse the comparison. These are averages over nested prefixes,
so adding them would count some successes multiple times.

The matched replays measure a single round along the v2 trajectory.
Over 64 rounds, different policies visit different prefixes and collect
different rewards. A short-term conditional advantage cannot by itself
explain the final training result.

## Reproduce

From `experiments/capri_group_replay` run

```sh
cargo fmt --all --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline --release --all-targets
cargo run --locked --offline --release --example transformer -- runs/viable_branches 40000 4096 --viable-branches
```

The Rust example uses six CPU workers over independent seeds. The files
in `runs/viable_branches/` contain probabilities as fractions.

* `seeds.csv` and `summary.csv` give training metrics, event counts and
  paired differences. For differences `d` between methods within each
  seed the standard error is the sample standard deviation of `d` divided
  by `√4096`.
* `events.csv` gives the number of events and sums of measurements per seed
  and category. `branches.csv` gives pooled event means and standard errors.
  For seed totals `Tᵢ`, counts `nᵢ`, and `S` seeds, the mean is
  `μ = Σ Tᵢ / Σ nᵢ`. The estimated standard error is
  `√(S/(S−1) × Σ (Tᵢ − μ nᵢ)²) / Σ nᵢ`. This linearizes the ratio of
  totals and clusters observations by seed, including seeds with no events.

The first 16 training seeds and their branch totals reproduced byte for
byte in a separate run. The final rewards and pass decisions for Suffix
on seeds 11000–11011 also matched the earlier `--suffixes` experiment for
Negative, REINFORCE and Capri. The verification runs use the same command
with `runs/viable_branches_verification 40000 16` and
`runs/viable_branches_regression 11000 12` in place of the main directory
and seed range.

Each ± is one standard error. Comparisons are descriptive, without an
adjustment for multiple comparisons. All results concern these four-bit
tasks, training prompts and replay budget.
