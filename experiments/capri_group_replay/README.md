# Which part of score centering helps when we reuse a group?

An answer gets one point for `11` and zero for everything else. After the first
zero, changing the next token cannot change the reward. Will eight passes over
the same eight answers make the policy prefer one of those useless tokens?

**Yes, even with Capri.** On this branch, centering reduced the mean absolute
deviation from a fair coin from 0.1222 to 0.0977 after eight passes on one group
with leave-one-out advantages. The signed mean was zero by symmetry. The
difference is in how strongly each run takes a side.

The [transformer follow-up](examples/transformer/README.md) tests the same
four scores with causal attention, four simultaneous prompts and a second
reward rule where either first token can win. At eight steps of 1/8, centering
negative prefix sums raised mean four-prompt RLOO reward from 46.43% with
full Capri to 51.32%. Only 43 of 2,048 runs passed all four prompts.

The [multiple-answer study](examples/transformer/branches/README.md)
separates negative prefixes where winning is impossible from those where
a winning continuation exists. On a task with eight valid answers and
no dead prefixes, centering negative sums raised mean final success from
86.95% to 91.60% on 4,096 paired seeds. The study also replays identical
groups to measure what changes on the very next update cycle.

The [gradient experiment](examples/transformer/branches/conflict/README.md)
measures dot products across all 600 decoder weights and extends training
to 256 rounds. On matched pairs with opposite signs of M, v2 reduced
the mean negative part relative to REINFORCE while the frequency of
negative products barely changed. Full centering reduced the negative
part further but finished with lower reward on all four tasks.

The [exploration experiment](examples/transformer/exploration/README.md)
asks what to do when every advantage is zero. On fresh seeds, adding a
penalty toward a uniform policy after eight failures raised the number
passing all four prompts from 20 to 465 out of 2,048 at strength 0.3.

In the [prefix sampling study](examples/transformer/sampling/README.md),
one randomly selected failed answer per replay step required 38.41% fewer
training prefix evaluations than the exact penalty on the four exact
answers. This changes which prefixes receive the penalty. Across 4,096
fresh seeds, final reward rose from 64.85% to 66.50%.

The [length study](examples/transformer/length/README.md) found a limit
to that result. On eight-bit answers, regularizing a failed path at
strength 0.3 helped when four leading bits had to match and hurt when
six or eight had to match. All these runs used selective score centering.

## Where the curvature enters

We maximize the policy objective, with fixed sampled actions and advantages.
Let `h` be a prefix. Sum over the answers passing through it, retaining the
denominator of the whole group of size `K`. Write

```math
M_h = \frac1K \sum_{i\in I_h} A_i, \qquad
b_h = \frac1K \sum_{i\in I_h} A_i e_{a_i}.
```

Here `M` is the total signed weight at this prefix and each coordinate of `b`
is the weight on one next token. The logits are `z`, the current distribution
is `p = softmax(z)`, and the frozen sampling distribution is `q`.
Expanding each log probability gives the following objectives and gradients.

| Score | Objective at this prefix | Gradient in logits |
| --- | --- | --- |
| REINFORCE | `b·z − M log Σ exp(z)` | `b − M p` |
| [Capri](../rotate90_analytic/blog/src/capri-rl.ts) | `b·z − M q·z` | `b − M q` |

The derivative of `p` is `diag(p) − p pᵀ`. Its quadratic form on any vector
is the variance of the vector's coordinates under `p`, hence nonnegative.
The two Hessians are therefore

```math
H_{\rm REINFORCE}=-M_h(\operatorname{diag}p-pp^\top),\qquad H_{\rm Capri}=0.
```

At the root `M = 0` for both advantage rules below. At a later prefix the
**sum** of advantages determines the sign. For the binary policy we train
one logit against a fixed zero. After a step of size η the derivative of
the REINFORCE update map is `1 − η M p(1−p)`. When `M < 0` it exceeds one.
When `M > 0` a sufficiently small step damps a perturbation. The centered
map has derivative one with the group and `q` frozen. It removes both effects.

This suggests a more selective experiment. Use Capri only where `M < 0`
and leave all other prefixes alone. The resulting logit Hessian is
`−max(M, 0) (diag(p) − p pᵀ)`, so the fixed-group objective is concave
in the logits. Its linear terms can still grow without bound. The network
also has its own curvature in weight space.

## What we ran

Every group contains eight independent draws from one policy on one prompt.
The terminal reward `R` is either zero or one. Each answer's weight applies to
every token, summing across tokens and averaging over eight answers.

| Factor | Choices |
| --- | --- |
| Score | REINFORCE using the current distribution, Capri using the frozen distribution |
| Advantage | Leave-one-out (RLOO) `2(Rᵢ − mean of the other seven)`, or standardized `(Rᵢ − mean)/(population standard deviation + 10⁻⁸)` |
| Passes per group | 1, 2, 4, 8 full-group gradient ascent steps before resampling |
| Step size | 1 per pass, plus a control at 1 divided by the number of passes |
| Extra comparisons | On the shared network at eight passes, center only negative or only positive prefix sums |

The standardized variant borrows group normalization from GRPO. All variants
omit importance ratios, clipping, KL penalties, momentum, and value training.
For binary rewards and `m` successes, both advantage rules multiply `8Rᵢ − m`
by a group-wide factor. A uniform-reward group gives zero update and still
consumes its full budget.

* **Exhaustive** starts the three independent logits for `11` at zero.
  Each of the 4⁸ = 65,536 ordered groups is equally likely. We reset before
  each group and average the post-replay measurements over them all.
* **Separate** trains those same three logits for 64 freshly sampled groups.
* **Shared** pays only for `1010`. Its 15 prefixes share an eight-unit network
  with logit `0.5 vᵀ tanh(W x)`. The input concatenates a one-hot depth of
  width four and up to three previous tokens encoded as ±1, padded with zeros
  and normalized together to unit length. The matrix starts uniform on
  [−1, 1), the readout at zero. Both are trained on 64 groups.

Each training run draws 512 answers. Seeds 0 through 1023 pair the initial
weights and uniform draws across methods and pass counts within each task.
Once policies diverge the same draws can produce different answers. A single
pass must agree exactly between scores at fixed advantage, checked for every
seed. Matching the sum of step sizes controls for the larger nominal step
of repeated passes. It does not equalize the number of gradient evaluations.

## What the measurements mean

Reward is the exact probability of the target, multiplying conditional
probabilities along it. We report its final value and its average after each
group. Local KL is `D(q ‖ p)` in nats from the draw to the last pass on the
group. We compute log probabilities directly from logits to handle saturation.

* **Viable** prefixes can still earn reward. **Dead** prefixes cannot.
  Average uniformly within each class, including unvisited prefixes, with
  the root reported separately. The final preference measures the mean
  absolute deviation of the dead prefixes' token-one probabilities from 0.5.
  The signed version omits the absolute value.
* **Success** and **failure** sum the local KLs along an answer, including
  the root, then take the conditional expectation under the sampling policy
  given its outcome. A failed answer can visit viable prefixes. These sums
  differ from the KL between two outcome-conditioned distributions.

Each KL measure is averaged over rounds and then over seeds. These are small
synthetic tasks. The architecture and target both change between tasks, so
their difference cannot isolate the effect of sharing weights.

## Does centering reduce drift in both branches?

With one group at the uniform policy, the prefix `0` has nonpositive
weight because every answer through it loses. Prefix `1` has the opposite
weight since the two sums add to zero. Here is the exhaustive RLOO average
at step size 1. In each pair REINFORCE comes first and Capri second.

| Passes | Root KL, both | KL after 0 | KL after 1 | Probability of 11 after replay |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.01026 | 0.00070 / 0.00070 | 0.00958 / 0.00958 | 0.3163 / 0.3163 |
| 2 | 0.04029 | 0.00304 / 0.00278 | 0.03519 / 0.03777 | 0.3845 / 0.3872 |
| 4 | 0.15112 | 0.01429 / 0.01099 | 0.11840 / 0.14338 | 0.5107 / 0.5245 |
| 8 | 0.50479 | 0.07378 / 0.04219 | 0.34541 / 0.49020 | 0.6866 / 0.7204 |

Capri reduces the dead branch KL by 42.8% at eight passes, while allowing
a larger move toward the target on the other branch. Even the sum on failed
paths grows from 0.6691 to 0.6963 because `10` passes through `1`. The
exhaustive test checks the direction of the logit comparisons on every group
for both advantage rules. After 64 groups on Separate, dead KL still falls
from 0.00552 to 0.00387 with RLOO and from 0.00664 to 0.00470 with
standardization. Final rewards agree to within 0.0001 in each pair.

## Do shared weights change the picture?

The main Shared runs below use step size 1 and 1,024 paired seeds. Each cell
again gives REINFORCE / Capri. The first two columns of measurements are
averages over all 64 rounds, the last is the endpoint.

| Advantage | Passes | Dead KL | Viable KL | Final reward |
| --- | ---: | ---: | ---: | ---: |
| RLOO | 1 | 0.00273 / 0.00273 | 0.00198 / 0.00198 | 0.9796 / 0.9796 |
| RLOO | 2 | 0.00812 / 0.00720 | 0.00490 / 0.00474 | 0.9945 / 0.9945 |
| RLOO | 4 | 0.02434 / 0.01785 | 0.01610 / 0.01405 | 0.9982 / 0.9982 |
| RLOO | 8 | 0.07478 / 0.04416 | 0.04682 / 0.04514 | 0.9907 / 0.9896 |
| Standardized | 1 | 0.00339 / 0.00339 | 0.00204 / 0.00204 | 0.9856 / 0.9856 |
| Standardized | 2 | 0.01024 / 0.00883 | 0.00529 / 0.00503 | 0.9958 / 0.9959 |
| Standardized | 4 | 0.03068 / 0.02102 | 0.01764 / 0.01464 | 0.9986 / 0.9984 |
| Standardized | 8 | 0.08040 / 0.05013 | 0.05183 / 0.05167 | 0.9831 / 0.9849 |

Dead KL grows with replay even under Capri. Its reduction relative to
REINFORCE persists, while the viable branch can move less as well. A step
on any prefix can move all fifteen logits through the shared weights.

## Which sign matters?

After seeing the primary comparison we added the two sign controls at eight
passes. The number of RLOO runs ending below 0.5 reward was 9 for REINFORCE,
10 for full Capri, 1 for centering negative sums and 188 for centering
positive sums. We repeated the step-size-1 comparison on 4,096 fresh seeds
(1024 through 5119), retaining the same task, settings and threshold.

| Advantage | Prefixes centered | Dead KL | Success path sum | Failure path sum | Mean reward | Final reward | Final below 0.5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RLOO | None | 0.07420 | 0.15854 | 0.32773 | 0.92265 | 0.98949 | 41 |
| RLOO | All | 0.04441 | 0.14592 | 0.20434 | 0.92796 | 0.99591 | 14 |
| RLOO | Negative sums | 0.03964 | 0.09440 | 0.15598 | 0.93482 | 0.99811 | 5 |
| RLOO | Positive sums | 0.07259 | 0.27512 | 0.38578 | 0.73238 | 0.81399 | 760 |
| Standardized | None | 0.08264 | 0.17195 | 0.36123 | 0.92743 | 0.98483 | 60 |
| Standardized | All | 0.05050 | 0.16365 | 0.23259 | 0.93020 | 0.99193 | 31 |
| Standardized | Negative sums | 0.04490 | 0.10221 | 0.17413 | 0.93974 | 0.99663 | 11 |
| Standardized | Positive sums | 0.08609 | 0.34195 | 0.46878 | 0.72172 | 0.81143 | 771 |

Keeping damping where the prefix sum is positive gave the highest mean
reward here. Against full Capri the RLOO endpoint gain was 0.00220 with
paired standard error 0.00106. The standardized gain was 0.00470 with
standard error 0.00158. The standard error is the sample standard deviation
of seed-by-seed differences divided by √4096.

Rare failures matter. Centering only negative sums beat full Capri on just
2,009 of the 4,096 RLOO endpoints. Among the 4,077 pairs where both rewards
reached 0.5 its mean advantage was only 0.000002. That subset describes
the tail's contribution to the overall mean and depends on both outcomes.

**Step size limits the conclusion.** At eight steps of 1/8 on the original
1,024 seeds, RLOO dead KL fell from 0.00299 to 0.00265 with full Capri and
to 0.00263 with negative sums only. The corresponding final rewards were
0.98161, 0.98165 and 0.98131. At this step size even positive-only centering
reached 0.98188. Removing expansive logit curvature helps explain the smaller
drift here. It gives no general guarantee of higher reward or stable network
training. The [next experiment](examples/transformer/README.md) asks how
these effects change when a transformer has to answer several prompts.

## Reproduce

From this directory with Rust and Cargo (tested with 1.100.1), run

```sh
cargo fmt --all --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline --release
cargo run --locked --offline --release -- runs/full
cargo run --locked --offline --release -- runs/confirmation --confirmation
```

The dependency-free CPU runs write `summary.csv` and `seeds.csv` under each
label. The main sweep has 65,536 training rows, the confirmation has 32,768.
In the summary, differences subtract REINFORCE unless marked `AgainstCapri`.
The exhaustive rows average all groups directly. To count the low endpoints
and check the paired RLOO comparison in the confirmation file, run

```sh
awk -F, 'NR > 1 {
    method = $2 " " $5
    failures[method] += ($7 < 0.5)
    if ($2 != "LeaveOneOut") next
    if ($5 == "Capri") centered[$6] = $7
    if ($5 == "CenterNegative") {
        wins += ($7 > centered[$6])
        if ($7 >= 0.5 && centered[$6] >= 0.5) {
            pairs++
            gain += $7 - centered[$6]
        }
    }
} END {
    for (method in failures) print method, failures[method]
    print "wins", wins, "pairs above threshold", pairs, "mean difference", gain / pairs
}' runs/confirmation/seeds.csv
```
