# How many prefixes does the exploration penalty need?

A four-bit decoder can give 16 answers. To push all of them toward equal
probability we evaluated the next bit at 15 different prefixes. What if
we pick three fair bits, say `101`, and visit only the root, `1`, `10`
and `101`?

On the [four-prompt transformer](../README.md) one fresh path per replay
step reduced the mean number of training prefix evaluations from 20,117
to 12,651. Mean final reward on exact answers moved from 64.66% to 64.11%.
Each method passed all four prompts in 458 of 2,048 runs. The equal counts
leave room for differences between the methods.

The [length follow-up](../length/README.md) measures runtime and memory
with a compact cache. The computational savings extend to longer answers.
The reward benefit of strength 0.3 reverses on six-bit and eight-bit
exact targets in the same sampling budget.

## Why are three bits enough?

As in the [exploration experiment](../exploration/README.md), a prompt
gets a penalty only when all eight sampled answers fail. Let `pₕ` be
the current probability of a one at prefix `h`. The gradient for ascent
on `−β D_KL(U ∥ π)` is `β 2⁻ᵈ (1/2 − pₕ)` where `d` is the prefix length.
The factor `1/2 − pₕ` already averages the derivatives for both possible
next bits. In particular, we need no draw of the fourth bit.

A fair path visits `10` with probability 1/4. Using weight one on visits
and zero otherwise gives the same average weight as using 1/4 every
time. In general, for a fresh uniform path `B`, put `Wₕ = 1` if `h` is a
prefix of `B` and zero otherwise. At fixed logits, for an all-failed group,

```math
\widehat g_h=\beta W_h(1/2-p_h),\qquad
\mathbb E[\widehat g_h]=\beta 2^{-d}(1/2-p_h),\qquad
\operatorname{Var}(\widehat g_h)=
\beta^2 (1/2-p_h)^2 2^{-d}(1-2^{-d}).
```

The variance follows from `Wₕ² = Wₕ`. A new independent path on each
pass keeps the conditional mean correct even after earlier updates.
Replaying one fixed path correlates its indicator with the current
logits. Its unbiasedness at the initial weights need not persist.

Does sampling bring back the sign-dependent curvature? Write `Mₕ` for
the sum of advantages through a prefix divided by eight. Under selective
centering the score contributes curvature `−max(Mₕ,0) pₕ(1−pₕ)`. Freeze
the chosen nonnegative weights for one step and set them to zero unless
all answers failed. Differentiating the added term gives

```math
\partial^2_{z_h} J =
-\big(\max(M_h,0)+\beta W_h\big)p_h(1-p_h)\le 0.
```

The result holds for every path choice below. The logits are independent
coordinates in this calculation. Shared transformer weights can couple all
prefixes, and changing paths can change the objective between passes.

## What did we compare?

The 600-parameter causal decoder uses leave-one-out advantages and centers
only at negative prefix sums. Each of 64 rounds draws eight answers per
prompt and takes eight steps of size 1/8 on the group. This gives 2,048
sampled rewards per run. We kept β = 0.3 from the previous experiment.
All methods share initialization and random numbers for sampling answers
within a seed. A separate stream chooses penalty paths. These paths require
no rewards. Neither task uses supervised training.

For exact answers, each of the four prompts has one winning four-bit
sequence. The suffix task accepts either first bit and checks the last
three. Final reward sums the policy probabilities of winning answers,
then averages over prompts and seeds. A run passes if **each** prompt
reaches probability 0.5 or higher. All prompts are training prompts.

| Method | Prefix weights on a failed group | Prefixes per penalty step |
| --- | --- | ---: |
| None | Zero | 0 |
| Exact | All eight paths with equal weight | 15 |
| Root | Only the next bit at the empty prefix | 1 |
| Frozen | One uniform path for all eight passes | 4 |
| Fresh | One independent uniform path per pass | 4 |
| Balanced | One path per pass, visiting all eight in a random shift of bit-reversed order | 4 |
| StratifiedPair | One fresh path per first bit, averaged | 7 |
| StratifiedFour | One fresh path per first two bits, averaged | 11 |
| Observed | Average over the eight failed answers, retaining duplicates | Varies |

For Balanced, reverse the three bits of the zero-based pass index and
take the bitwise exclusive or with one uniform three-bit offset. This
permutes the eight paths and alternates the first bit. The average weights
over eight passes are exact. The average gradient would be exact if the
logits stayed fixed.

### First comparison on seeds 21000–23047

Each task column gives final reward and runs passing out of 2,048.
The last two columns refer to exact answers. **Outside** counts penalty
prefixes absent from the eight sampled answers per failed group per pass.
**Forward** counts actual prefix computations per training run.

| Method | Exact answers | Suffix | Outside | Forward |
| --- | ---: | ---: | ---: | ---: |
| None | 50.12% / 31 | 56.53% / 133 | 0 | 7,230 |
| Exact | 64.66% / 458 | 76.31% / 964 | 4.57 | 20,117 |
| Root | 55.50% / 60 | 63.36% / 204 | 0 | 8,574 |
| Frozen | 63.77% / 466 | 75.41% / 924 | 0.72 | 12,617 |
| Fresh | 64.11% / 458 | 75.54% / 907 | 0.72 | 12,651 |
| Balanced | 64.20% / 457 | 76.22% / 922 | 0.71 | 12,655 |
| StratifiedPair | 64.65% / 487 | 76.78% / 954 | 1.43 | 14,636 |
| StratifiedFour | 64.90% / 479 | 76.67% / 954 | 2.78 | 17,362 |
| Observed | 66.57% / 510 | 77.28% / 975 | 0 | 16,597 |

Our primary comparison was Fresh minus Exact. The final reward difference
was −0.55 ± 0.64 percentage points on exact answers and −0.77 ± 0.69
on suffixes. The suffix pass rate was 2.78 ± 1.41 points lower. These
measurements do not establish equivalence.

## What if the paths come from the failures themselves?

Observed gained 1.90 ± 0.63 points in mean final reward on exact answers
relative to Exact. It also left more prompts without a single success in
the last 128 draws, 4.60% versus 3.75%. We used a fresh set of seeds to
check this finding and try replaying one failed answer per step.

If six of the eight failed answers start with `1`, Observed uses weight
6/8 at that prefix. The uniform penalty would give it 1/2. More generally
write `q` for the rollout policy and `F` for a failed answer. Conditional
on eight failures, independent draws each have distribution `q(· | F)`.
Averaging their visit indicators gives

```math
\mathbb E[W_h\mid F_1,\ldots,F_8]=q(h\mid F)
=\frac{\sum_{a\text{ fails and extends }h}q(a)}{q(F)}
\quad\text{when }q(F)>0.
```

This changes the penalty. It favors prefixes common among failures and
can miss branches the policy rarely reaches. At each visited prefix the
target for the next bit is still a fair coin. The sampled wrong answer
only chooses where to apply that target.

For a failed group let `nₕ` count its answers passing through prefix
`h`. Averaging the fair-coin log likelihoods along these paths gives
the following per-prompt objective, up to a constant.

```math
J_{\text{observed}}=
\beta\sum_h\frac{n_h}{8}
\left(\tfrac12\log p_h+\tfrac12\log(1-p_h)\right).
```

We hold the counts fixed throughout replay. Its logit gradient is
`β (nₕ/8)(1/2 − pₕ)`. It vanishes at a fair bit even if every sampled
answer had the same next bit.

### Follow-up on seeds 24000–28095

We kept β and all training settings fixed. ObservedFrozen picks one
uniformly random index in the failed group and reuses it for all eight
passes. ObservedFresh picks an index independently on each pass,
with replacement. Its expected gradient given the group and the current
logits equals the gradient for Observed, since each index has probability
1/8. ObservedInOrder uses answer one on pass one, answer two on pass two,
and so on. Each of these three schedules uses four prefixes per penalty
step, all present in the group.

The table reports final reward, the count passing out of 4,096, and
the mean number of training prefix evaluations. **No late success** is
the fraction of prompt and seed pairs without a correct sample in the
final 16 rounds of eight draws.

| Task | Method | Final | All pass | No late success | Forward |
| --- | --- | ---: | ---: | ---: | ---: |
| Exact | None | 50.56% | 87 | 35.79% | 7,239 |
| Exact | Exact | 64.85% | 936 | 3.86% | 20,123 |
| Exact | Fresh | 64.52% | 944 | 3.71% | 12,633 |
| Exact | Observed | 66.50% | 1,044 | 4.30% | 16,574 |
| Exact | ObservedFrozen | 66.67% | 1,029 | 4.82% | 12,354 |
| Exact | ObservedFresh | 66.50% | 1,010 | 4.47% | 12,395 |
| Exact | ObservedInOrder | 66.29% | 1,014 | 4.35% | 12,423 |
| Suffix | None | 56.35% | 292 | 20.76% | 8,094 |
| Suffix | Exact | 77.36% | 1,950 | 0.87% | 15,932 |
| Suffix | Fresh | 76.06% | 1,877 | 1.08% | 11,921 |
| Suffix | Observed | 77.89% | 2,015 | 1.14% | 13,534 |
| Suffix | ObservedFrozen | 78.13% | 1,996 | 1.28% | 11,656 |
| Suffix | ObservedFresh | 78.20% | 1,994 | 1.01% | 11,694 |
| Suffix | ObservedInOrder | 78.45% | 2,040 | 1.10% | 11,662 |

The original Observed gain over Exact replicated on exact answers
at +1.66 ± 0.47 points. For the two methods drawing one fresh path,
ObservedFresh gained 1.98 ± 0.46 points over Fresh on exact answers
and 2.13 ± 0.49 on suffixes. Both visit four prefixes per penalty step.

Compared with Exact, ObservedFresh used 38.41% fewer forward prefix
evaluations on exact answers and 26.60% fewer on suffixes. It gained
1.65 ± 0.46 and 0.83 ± 0.47 points in final reward respectively.
The exact-answer fraction with no late success increased by 0.61 ± 0.19
points. Reusing a failure can improve mean reward while a few more prompts
stop producing correct samples. Even with ObservedFresh, only 1,010 of
4,096 runs passed all four exact answers.

## How were costs and uncertainty measured?

The decoder computes a prefix and its missing ancestors on demand. It
shares activations between rollouts and the first update, then discards
them after each step. Later passes rebuild the prefixes needed for the
current gradient. Forward counts include drawing the answers and training,
excluding the separate evaluation on winning paths. Visits shared within
a prompt at one step count once. Total work varies when methods induce
different numbers of failed and mixed groups. The percentage reduction
is one minus the ratio of mean counts, before rounding.

These counts measure decoder prefix evaluations. They omit backward cost
and differences in attention cost by depth. The implementation still uses
fixed arrays for the small binary tree and scans their indices. We have
no timing or memory scaling result for long sequences. The four training
prompts also leave generalization to unseen prompts open.

Each ± is one paired standard error, without adjustment for multiple
comparisons. To reproduce it, subtract the two measurements for matching
seeds within a task, then divide their sample standard deviation by the
square root of the seed count. For pass rates use `1 − any_failure`.
All differences use unrounded values.

## Reproduce

Run from `experiments/capri_group_replay`.

```sh
cargo fmt --all --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline --release --all-targets
cargo run --locked --offline --release --example transformer -- runs/sampled_prefixes 21000 2048 --sampled-prefixes
cargo run --locked --offline --release --example transformer -- runs/observed_prefixes 24000 4096 --observed-prefixes
```

`seeds.csv` records each run. `summary.csv` gives means and paired
differences and errors against the Exact penalty for the same task.
`mean_reward` averages post-update reward over rounds, `minimum_reward`
is the smallest final reward over prompts, and `informative_fraction`
and `failed_fraction` count mixed and all-failed groups respectively.
`penalty_prefixes` and `outside_group` average visits per failed pass
within a run, taking zero for runs with no failed groups. `forward_prefixes`
is the training count for the whole run.

Tests enumerate the path weights, compare the sparse and full decoder's
parameter gradients and check full training against the earlier code
for both tasks with and without the exact penalty.
