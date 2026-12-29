# Do gradients from different branches interfere less under Capri-RL v2?

Consider two prefixes with opposite signs of `M`. If we take a small
ascent step on one prefix, does the other prefix lose more or less score?
And if there is less interference early on, does that predict which runs
will do better 240 rounds later?

**The size and frequency of conflicts give different answers.** In rounds
17–64 of Fork, switching from REINFORCE to v2 on the same weights and
answers reduced the mean negative part of the dot product from 0.03738
to 0.01154. The share of negative dot products went from 69.81% to 70.00%.
Full centering had the smallest mean negative part, 0.00900, yet v2
finished 6.73 ± 0.67 percentage points ahead of full centering at round 256.

## Which gradients did we measure?

A branch here is one nonterminal prefix including its prompt. With one
trainable logit `zₕ` per binary decision, write `pₕ = sigmoid(zₕ)` for the
current probability of one and `qₕ` for its frozen value at sampling.
At each prefix, add the RLOO advantages of the visiting answers and divide
by eight to get `Mₕ`. Restrict the same sum to answers that took a one to
get `bₕ`. Each draw has advantage twice its reward minus twice the mean
reward of the other seven. The group and its advantages stay fixed through
all eight replay passes.

For a reference probability `rₕ`, the gradient in the full decoder is

```math
g_h=\nabla_\theta J_h=(b_h-M_h r_h)\,u_h,
\qquad u_h=\nabla_\theta z_h.
```

| Method | Reference for negative M | Reference otherwise |
| --- | --- | --- |
| REINFORCE (R) | Current | Current |
| Full centering (Capri) | Frozen | Frozen |
| Capri-RL v2 (Negative) | Frozen | Current |

A step of size `η` on `gₕ` changes `Jₖ` to first order by `η Dₕₖ`, where

```math
D_{hk}=\langle g_h,g_k\rangle
=(b_h-M_h r_h)(b_k-M_k r_k)\langle u_h,u_k\rangle.
```

We backpropagate a unit derivative at one logit at a time through all
600 parameters, including shared embeddings and attention. The dot
product uses all nine parameter blocks. Each `Jₕ` carries the 1/8 group
average. The training loop averages four prompt gradients and multiplies
by the step size after summing the prefix gradients. Neither extra factor
is in these dot products. A [test](tests.rs) independently differentiates
the three scalar objectives in all weights by central differences.

The two signs of `M` do not determine the sign of `D`. At fixed weights,
the vectors `uₕ` are identical across scores. Changing a scalar multiplier
can shorten, reverse or zero a gradient. Whenever both gradients are
nonzero the absolute cosine stays fixed. This last fact uses the single
binary logit and need not hold with a larger vocabulary.

## How did we compare scores?

We repeated the [four multiple-answer tasks](../README.md) with 2,048
fresh paired seeds (50000–52047), four prompts, eight draws per prompt
and eight steps of size 1/8 per group. Suffix and Fork have two solutions
with identical and different suffixes respectively. Uneven splits four
solutions 1 to 3 at the first bit. Copy has eight solutions and no dead
prefix. We used the same 600-parameter causal decoder, RLOO and no extra
exploration. Each policy trained for 256 rounds, four times the previous
budget. Initial weights and streams of uniform random numbers match by
seed. The actual answers may diverge as soon as the policies do.

We measured **before step eight**, after seven updates on the same draws.
At step one all references coincide, which the tests check. We used two
comparisons throughout the run.

* **Matched.** Pause training, hold the current parameters, sampling
  policy and draws fixed, then compute the gradients for all three scores.
  Only the actual training method takes the eighth step. We repeated this
  on each method's trajectory. The main tables use the v2 trajectory.
* **Own.** Compare each method on its own trajectory, with the same
  starting seed. This includes changes in the policy, Jacobians, draws
  and number of pairs.

We count unordered pairs once per round. The primary comparison pairs
one positive and one negative prefix in the same prompt. We pool pairs
within a window, including zero gradients in the mean signed product
and in the mean negative part `C = mean(max(0, −D))`. This avoids letting
positive products cancel negative ones. For angles and sign frequencies
we use a common subset where both gradients are nonzero under all three
scores at those weights. Zero dot products of nonzero vectors count as
nonnegative.

## What changed during the original training budget?

First take the signed mean dot product on the same v2 weights and
draws in rounds 17–64, after the initial 16 rounds used for prediction.
Entries are `1,000 × mean(D)` for opposite signs within a prompt.

| Task | REINFORCE | Full | v2 | v2 − REINFORCE |
| --- | ---: | ---: | ---: | ---: |
| Suffix | −15.90 ± 3.81 | 3.55 ± 3.81 | 3.31 ± 4.54 | 19.21 ± 2.38 |
| Fork | −26.38 ± 2.01 | −2.24 ± 0.23 | −4.16 ± 0.40 | 22.22 ± 1.81 |
| Uneven | −14.23 ± 3.23 | −2.06 ± 0.29 | −3.31 ± 0.73 | 10.92 ± 2.90 |
| Copy | −25.70 ± 3.84 | −2.01 ± 0.30 | −6.02 ± 0.54 | 19.68 ± 3.47 |

On Suffix a positive mean can coexist with many conflicting pairs.
Keep only the negative contribution of each pair and average over
all pairs as before. Here is `1,000 × C` in the same window. Smaller
values mean less negative interference per pair. All reported
differences use the unrounded values.

| Task | REINFORCE | Full | v2 | v2 − REINFORCE | v2 − full |
| --- | ---: | ---: | ---: | ---: | ---: |
| Suffix | 33.56 | 9.43 | 11.13 | −22.42 ± 1.92 | 1.70 ± 0.17 |
| Fork | 37.38 | 9.00 | 11.54 | −25.84 ± 1.82 | 2.54 ± 0.21 |
| Uneven | 20.85 | 6.12 | 7.76 | −13.09 ± 2.89 | 1.65 ± 0.47 |
| Copy | 37.34 | 11.80 | 15.45 | −21.90 ± 3.47 | 3.65 ± 0.31 |

The ordering of the three estimates of `C` was the same in all 48
matched comparisons across four tasks, four time windows and three
choices of training trajectory. Several late estimates have large
errors. These repeated comparisons share seeds and are dependent.

Did the gradients point in different directions? A flip below means
that the dot product changed sign between the named method and v2 on
the same pair. The first numeric column gives the frequency of `D < 0`.

| Task | Negative % (R / full / v2) | Sign flips % (R / full) | Mean cosine (R / full / v2) |
| --- | ---: | ---: | ---: |
| Suffix | 64.90 / 65.03 / 65.03 | 1.13 / 0.00 | −0.155 / −0.156 / −0.156 |
| Fork | 69.81 / 70.00 / 70.00 | 1.08 / 0.00 | −0.223 / −0.225 / −0.225 |
| Uneven | 76.55 / 76.66 / 76.66 | 0.52 / 0.34 | −0.318 / −0.319 / −0.319 |
| Copy | 60.86 / 60.79 / 60.90 | 0.60 / 1.35 | −0.137 / −0.136 / −0.138 |

On Fork only 1.08% of pairs changed sign relative to REINFORCE.
The change in negative frequency was even smaller because flips can
go both ways. Relative to full centering no signs changed on Fork.
The reduction in `C` relative to REINFORCE came with much smaller
gradient magnitudes.

### Were these really separate branches?

Fork, rounds 17–64, matched on v2. Each cell lists **R / full / v2**.
The first three numeric columns are multiplied by 1,000. Relative
conflict divides the sum of negative parts by the sum of products of
norms. It gives larger gradients more weight than the mean cosine does.

| Pair type | Mean dot | Negative part | Mean product of norms | Relative conflict (%) |
| --- | ---: | ---: | ---: | ---: |
| Opposite | −26.38 / −2.24 / −4.16 | 37.38 / 9.00 / 11.54 | 91.70 / 35.56 / 40.44 | 40.77 / 25.31 / 28.54 |
| DisjointOpposite | −28.67 / −2.09 / −3.97 | 38.37 / 8.24 / 10.80 | 87.49 / 31.71 / 36.74 | 43.86 / 25.97 / 29.40 |
| Positive | −0.84 / −5.25 / −0.84 | 16.74 / 14.07 / 16.74 | 80.77 / 63.16 / 80.77 | 20.72 / 22.28 / 20.72 |
| Negative | 25.61 / −0.17 / −0.17 | 6.47 / 3.24 / 3.24 | 77.79 / 15.07 / 15.07 | 8.31 / 21.49 / 21.49 |
| ZeroMass | −10.20 / −7.16 / −15.06 | 34.28 / 19.46 / 27.47 | 151.53 / 80.69 / 94.54 | 22.62 / 24.11 / 29.06 |
| AcrossPrompts | −6.84 / −0.99 / −1.75 | 18.95 / 8.21 / 9.46 | 92.29 / 46.41 / 50.62 | 20.53 / 17.69 / 18.69 |

DisjointOpposite excludes ancestor–descendant pairs, so its two
prefixes cannot occur in one answer. Positive and Negative mean both
masses have that sign. ZeroMass includes a prefix whose mass vanishes
but whose chosen-token weight does not. We omit nodes with both weights
zero. AcrossPrompts only counts opposite signs in different prompts.
These rows overlap and should not be added.

The two same-sign rows are useful controls. On positive pairs v2
matches R exactly, and on negative pairs it matches full centering.
On opposite pairs the relative conflict drops from 40.77% to 28.54%
against R. A single uniform shrinkage applied to all pairs would
leave that ratio unchanged.

## Do conflicts last?

The next table follows Fork on each policy's **own** trajectory. Entries
again list **R / full / v2**. The two negative-part columns are multiplied
by 1,000. The per-round sum counts all four prompts and includes rounds
without a single pair.

| Rounds | Pairs per round | Negative per pair | Negative per round | Negative (%) |
| --- | ---: | ---: | ---: | ---: |
| 1–16 | 61.71 / 61.76 / 62.37 | 7.93 / 4.66 / 4.82 | 489.61 / 287.55 / 300.47 | 51.53 / 51.95 / 51.89 |
| 17–64 | 8.97 / 8.91 / 9.57 | 49.25 / 7.91 / 11.54 | 441.69 / 70.43 / 110.46 | 69.62 / 69.64 / 70.00 |
| 65–128 | 1.26 / 1.26 / 1.23 | 54.74 / 4.28 / 6.97 | 68.74 / 5.41 / 8.60 | 86.54 / 85.14 / 86.59 |
| 129–256 | 0.55 / 0.54 / 0.51 | 139.26 / 4.37 / 6.00 | 76.44 / 2.37 / 3.05 | 88.17 / 87.17 / 89.38 |

For v2 the fraction of negative pairs rose from 51.89% to 89.38%.
Meanwhile the average number of opposite-sign pairs per round fell
from 62.37 to 0.51, and the negative sum per round fell from 0.30047 to
0.00305. A uniform-reward group has no such pairs. Both eight wins
and eight losses are possible reasons for its absence.

### Do most seeds show the same effect?

We checked the concentration of the negative parts after seeing the
late standard errors. Return to matched scores on the v2 trajectory.
Count a seed as lower when its mean negative part per opposite-sign pair
is strictly smaller for v2 than for R. The last column ranks seeds by
their sum of negative parts under v2 and gives the fraction contributed
by the largest 21 of 2,048 (the top 1% rounded up).

| Task | Lower in rounds 17–64 | Lower in rounds 129–256 | Median late difference per pair (v2 − R) | Late top 21 share |
| --- | ---: | ---: | ---: | ---: |
| Suffix | 1,829 / 2,048 | 911 / 2,048 | +3.34 × 10⁻⁹ | 55.58% |
| Fork | 1,798 / 2,048 | 887 / 2,047 | +2.36 × 10⁻⁹ | 57.66% |
| Uneven | 1,416 / 2,048 | 562 / 2,048 | +3.10 × 10⁻⁹ | 98.15% |
| Copy | 1,905 / 2,048 | 760 / 2,048 | +8.87 × 10⁻⁹ | 71.51% |

One Fork seed had no late pairs. On Fork, the late pooled mean per pair
was 0.00600 under v2 and 0.04553 under R, a paired difference of
−0.03953 ± 0.01173. Yet the median within-seed difference was positive
and tiny. The late pooled result is dominated by a small number of seeds.
It would be misleading to promise a large reduction in a typical late run.

## What happens to success after a longer run?

Reward here is the exact final probability of any accepted answer,
averaged over four training prompts and then over seeds. The last two
columns compare methods at round 256.

| Task | v2 at 16 / 64 / 128 / 256 (%) | REINFORCE at 256 (%) | Full at 256 (%) | v2 − R (points) | v2 − full (points) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Suffix | 35.79 / 55.36 / 55.93 / 55.66 | 49.91 | 50.30 | 5.75 ± 0.64 | 5.36 ± 0.66 |
| Fork | 36.99 / 60.15 / 61.52 / 61.79 | 53.30 | 55.06 | 8.48 ± 0.68 | 6.73 ± 0.67 |
| Uneven | 70.84 / 90.93 / 91.90 / 92.18 | 89.20 | 89.80 | 2.98 ± 0.43 | 2.38 ± 0.42 |
| Copy | 63.03 / 91.50 / 93.60 / 94.41 | 91.36 | 92.51 | 3.05 ± 0.42 | 1.90 ± 0.42 |

Does the early change in conflict predict that advantage? For each seed
we sum the negative parts over opposite-sign pairs in rounds 1–16 on the
v2 trajectory, divide by 16 and subtract the v2 value from the baseline
value. Positive means v2 avoided more negative interference on those
draws. We correlate this saving across seeds with the v2 minus baseline
reward gap at 256. The second outcome subtracts the gap already present
at round 16. These are Pearson correlations, with a separate comparison
for each baseline.

| Task | R gap | R change in gap | Full gap | Full change in gap |
| --- | ---: | ---: | ---: | ---: |
| Suffix | −0.003 ± 0.025 | −0.002 ± 0.038 | 0.048 ± 0.026 | 0.038 ± 0.028 |
| Fork | 0.003 ± 0.021 | −0.046 ± 0.025 | 0.023 ± 0.029 | 0.026 ± 0.025 |
| Uneven | −0.003 ± 0.017 | −0.011 ± 0.023 | −0.030 ± 0.028 | −0.043 ± 0.033 |
| Copy | −0.014 ± 0.017 | −0.063 ± 0.021 | −0.010 ± 0.029 | −0.007 ± 0.039 |

Every absolute correlation with the final gap is below 0.05. This
offers little evidence for a linear prediction from that particular
early measurement. The change in gap is also sensitive to any association
with the initial gap. None of these correlations identifies a cause.

## Can we turn v2 off after 64 rounds?

At the original stopping point we copied the weights and random number
stream. Each copy took 192 further rounds with fresh draws under its own
policy. In each row B is the indicated baseline. The arrow separates the
first 64 rounds from the remaining 192. The last two columns give the
effect of using v2 in the second phase in percentage points. They hold the
first phase fixed to B and v2, respectively.

| Task | B | B → B | B → v2 | v2 → B | v2 → v2 | Switch to v2 | Keep v2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Suffix | R | 49.91% | 54.10% | 50.04% | 55.66% | 4.18 ± 0.44 | 5.62 ± 0.51 |
| Suffix | Full | 50.30% | 54.00% | 52.84% | 55.66% | 3.70 ± 0.43 | 2.82 ± 0.43 |
| Fork | R | 53.30% | 57.95% | 55.79% | 61.79% | 4.65 ± 0.45 | 5.99 ± 0.54 |
| Fork | Full | 55.06% | 58.45% | 58.48% | 61.79% | 3.39 ± 0.43 | 3.31 ± 0.44 |
| Uneven | R | 89.20% | 90.28% | 89.07% | 92.18% | 1.08 ± 0.21 | 3.11 ± 0.31 |
| Uneven | Full | 89.80% | 90.76% | 91.53% | 92.18% | 0.96 ± 0.20 | 0.64 ± 0.20 |
| Copy | R | 91.36% | 94.04% | 91.11% | 94.41% | 2.69 ± 0.33 | 3.29 ± 0.35 |
| Copy | Full | 92.51% | 94.03% | 93.51% | 94.41% | 1.52 ± 0.29 | 0.90 ± 0.29 |

On Fork, starting with REINFORCE and switching to v2 recovered 4.65
points over staying with REINFORCE. Starting with v2 and keeping it
preserved 5.99 points over switching it off. Using full centering after
v2 also cost 3.31 points even though full centering produced a smaller
mean negative part on matched pairs.

The intervention changes the whole score rule. It shows that late
updates matter here. It does not isolate the contribution of conflict
from changes in useful gradients, policy drift or the answers that are
eventually sampled. The results concern this small binary decoder and
these training prompts.

## Reproduce

Run from `experiments/capri_group_replay`. Both commands use six CPU
workers and reduce results in seed order.

```sh
cargo fmt --all --check
cargo clippy --offline --locked --all-targets -- -D warnings
cargo test --offline --locked --release --all-targets
cargo run --offline --locked --release --example transformer -- runs/gradient_conflict 50000 2048 --gradient-conflict
cargo run --offline --locked --release --example transformer -- runs/gradient_continuation 50000 2048 --gradient-continuation
```

* `seeds.csv` contains per-seed totals. `trajectory` determines the
  training method and checkpoint reward. `score` determines the probed
  gradients. `through` is the end of a disjoint window (16, 64, 128 or
  256). The checkpoint reward repeats across probe scores and pair types.
* `geometry.csv` contains unscaled measurements and paired contrasts.
  `Own` selects the diagonal where trajectory and score agree.
  `SignDisagreement` always compares to v2 at the same weights.
  `distribution.csv` checks concentration and the direction of seed-level
  changes on the v2 trajectory. Undefined ratios are omitted.
* `rewards.csv` and `associations.csv` report checkpoint rewards and
  early correlations. `continuation_seeds.csv` and `continuation.csv`
  report the handoff study. The 24,576 uninterrupted schedules matched
  the main experiment at all three common checkpoints. A second full
  gradient run reproduced the per-seed totals, geometry, rewards and
  correlations byte for byte.

For any pooled ratio `μ = Σ xᵢ / Σ nᵢ` use the seed contribution
`aᵢ = (xᵢ − μ nᵢ) / Σ nᵢ`. For a paired difference subtract the two
contributions within each seed, accounting for different pair counts on
different trajectories. The standard error is `√(S/(S−1) Σ aᵢ²)` for
`S` seeds. For rewards set each denominator to one. Correlation errors
use the delete-one-seed jackknife. Each ± is one standard error and the
comparisons are descriptive, with no adjustment for multiple comparisons.
