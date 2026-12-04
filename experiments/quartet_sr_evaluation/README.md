# Unbiased NVFP4 backward products

Source: arXiv:2601.22813v2, §3.1, §3.3, Algorithm 1, and Table 1. The
original upward-scale repair is formalized in
`src/Transformer/Quartet/Section3_SRCeilScale.lean`.

## Choosing between two E4M3 scales

Can we keep one random draw per group and bring the error closer to MS-EDEN?
Consider an entry equal to `17/16` with tensor scale 1. At group scale 1,
unbiased FP4 rounding uses the neighbors 1 and 1.5, giving MSE `7/256`.
At group scale `9/8`, the neighbors are `9/16` and `9/8`, giving `8/256`.
Choose either scale with probability one half and emit FP4 code 1 in both
branches. The mean is exactly `17/16` and the MSE falls to `1/256`.

All 16 entries have to agree on the scale. Given two candidate scales and
a probability `w` for the first, a pair of codes represents two dequantized
values `a,b` with mean `m = w a + (1−w)b` and variance `w(1−w)(a−b)²`.
For each entry, find two such pairs with means `L ≤ x ≤ H`. Use the upper
pair with probability `p = (x−L)/(H−L)`, taking `p=0` for coincident means.
One group uniform draw implements both choices. Its branch at `w` sets
the common scale. Within that branch, its fractional position selects each
entry's code using that entry's own threshold. The output stores one E4M3
scale and sixteen E2M1 codes.

The mean is `(1−p)L + pH = x`. The exact squared-error objective is
`(x−L)(H−x) + (1−p)V_L + p V_H`, where the two variances come from the scale
choice at the endpoints. Selection minimizes the group sum of these expected
errors **before** the draw. The ordinary upward-scale repair is among the
candidates, so total expected squared vector error is no greater on any
input in exact arithmetic. Dot-product variance depends on within-group
correlations. With independent draws for the two operands and a common
fixed rotation, the expected dot product is exact for the inputs supplied
to the backward multiplication.
[Mean and MSE proofs](../../src/Transformer/Quartet/Section3_ScaleMixture.lean)
and [coverage and backward-product proofs](../../src/Transformer/Quartet/Section3_ScaleMixtureGemm.lean).

### Matched Gaussian comparison

The Rust evaluation used 20,000 independent pairs of 128-dimensional standard
Gaussian vectors, seed `20261204`. It samples the vectors in rotated
coordinates, which have the same joint Gaussian law under any fixed common
orthogonal rotation. Coordinate MSE integrates the rounding moments for
each input. Dot-product MSE uses one rounded product per pair against the
full-precision product. Parentheses give standard errors across independent
pairs. Each method sees the same inputs and the same underlying uniforms.

| Backward quantizer | Coordinate MSE (SE) | Dot-product MSE (SE) |
| --- | ---: | ---: |
| Original MS-EDEN | 0.009298 (0.000008) | 2.355 (0.025) |
| Previous repair, upward scale | 0.021283 (0.000015) | 5.580 (0.059) |
| Best single scale searched | 0.017725 (0.000012) | 4.640 (0.050) |
| Two scales, equal probabilities | 0.012790 (0.000009) | 3.250 (0.034) |
| Two scales, searched probabilities | **0.012372 (0.000008)** | **3.188 (0.033)** |

Relative to the previous repair, the last row reduces coordinate MSE by
41.9% and dot-product MSE by 42.9%. The paired reductions are
`0.008911 ± 0.000009` and `2.392 ± 0.065` (one SE). Its coordinate MSE
is 1.33 times that of MS-EDEN on these inputs. On the aligned example below
with entries 6 and 0.75, the search can represent both exactly using
dequantization scale 1.5. Here even the single-scale search eliminates the
previous repair's dot-product variance.

### Search and reproduction

The candidate tensor scales for a nonzero chunk are `max|y|/(6C)` for
`C ∈ {448,256}`. Within each group let `k` be the first positive E4M3 code
whose scaled FP4 maximum reaches the largest entry magnitude. Search high
scale codes from `k` to `k+6` and low codes from `k−4` to the high code,
clamped to the positive finite E4M3 range. The first scale has probability
1/4, 1/2, or 3/4. Discard pairs whose weighted maximum misses the group peak.
Choose one tensor scale for the whole chunk by summing the best group scores.
The search considers up to 154 distinct candidates per group per tensor
scale before the range check. A single-scale candidate uses the original
signed SR threshold directly.

For a fixed candidate, increasing one branch's output from `a` to `b`
increases its second moment by `(b−a)(a+b)` and its mean by `b−a`, both
weighted by that branch's probability. Thus the cost per unit increase in
mean is `a+b`. Starting at zero, the evaluator merges the two branches'
successive FP4 steps in order of increasing cost to obtain the lower convex
hull for each magnitude. It interpolates on this hull and restores the
sign. Tests check the hull against exhaustive enumeration and independently
integrate the emitted codes over the coin intervals.

The proof uses real tensor scales, continuous uniforms, and real accumulation.
The Rust reference uses binary64. Candidate enumeration adds encoder work.
Training loss and packed Blackwell throughput for this variant remain unmeasured.
Run the reference and its checks from this directory.

```sh
rustc --edition=2024 -O scale_mixture.rs -o /tmp/quartet-scale-mixture
/tmp/quartet-scale-mixture 20000
rustc --edition=2024 -O --test scale_mixture.rs -o /tmp/quartet-mixture-tests
/tmp/quartet-mixture-tests
```

## Scale policy and guarantee

For each rotated chunk `y` of 128 values, choose the FP32 tensor scale
`T = max|y|/(6·448)` when `y ≠ 0` (and `1/448` otherwise). For each group of
16 values, choose the smallest E4M3 value at least `max_g|y|/(6T)`; a zero
group uses the representable E4M3 value `1`. Round **every FP4 element**
stochastically with its own coin. The Lean theorem
`integral_rhtInv_qSRCeilScale` proves that, for every input and every fixed
RHT seed, the expected inverse-rotated vector equals the input. The tensor
scale is an exact real in the Lean model, as in the paper formalization.

## Error measurement

The reference evaluator computes the exact rounding-coin moments from the two
adjacent grid values. If `z = y/(gT)` lies between FP4 values `a ≤ z ≤ b`,
then the dequantized SR value has mean `y` and expected squared error
`(y − gTa)(gTb − y)`. For MS-EDEN, the evaluator uses Algorithm 1's RTN FP4,
per-group EDEN factor, and SR FP8 correction, then adds squared conditional
bias and variance. It samples only the Gaussian input vectors. Orthogonality
and rotation invariance of a standard Gaussian make the rotated-input MSE
equal to the inverse-rotated MSE.

The run used 100,000 independent `N(0,1)` vectors of dimension 128, seed
`20260929`. Entries are per-coordinate MSE; `SE` is the standard error across
sampled vectors. Table 1's values are included as a cross-check.

| Method | MSE | SE | Table 1 MSE |
| --- | ---: | ---: | ---: |
| Paper `Q_SR`, RTN E4M3 groups | 0.023611 | 0.000010 | 0.0235 |
| Corrected SR, upward E4M3 groups | 0.021283 | 0.000010 | — |
| SR, constant E4M3 group scale `1` | 0.024048 | 0.000011 | — |
| MS-EDEN, paper clipping factor | 0.009295 | 0.000005 | 0.0094 |

The corrected SR policy reduces Gaussian MSE by about 9.9% relative to the
paper's `Q_SR` baseline, while its MSE is 2.29 times that of MS-EDEN. The
MS-EDEN row measures error, not the validity of its exact unbiasedness claim:
the same reference evaluator reproduces the formal counterexample's mean
first coordinate `101/102` for `e₀ + e₁/10` at dimension 128.

## One draw per group on the backward pass

For a fixed rotation, Algorithm 1 chooses the FP4 codes before it draws
the FP8 scale. Every possible output of one group therefore points along
the same line. With a nonzero EDEN denominator and a corrected scale in
`[0,448]`, the mean has exactly the right projection along the input group.
It recovers the whole group at that rotation precisely when the RTN vector
and the input group are collinear. At dimension 128, with the paper's
clipping factor and independent scale draws for the two operands, the
expected MS-EDEN dot product of `e₀ + e₁/10` with `e₁` is `101/510`.
Their exact dot product is `1/10`.
[Projection proof](../../src/Transformer/Quartet/Section3_EdenProjection.lean)
and [dot-product witness](../../src/Transformer/Quartet/Section3_EdenGemm.lean).

Use the upward group scales above and draw one uniform number for each group.
Each of its 16 entries uses that same number to choose between its own FP4
neighbors. At a fixed rotation each entry has the correct mean. Give the
two operands independent rounding draws and the expected product of each
pair of entries factors. Summing yields the original dot product, including
`1/10` on the witness. The proof covers the operands presented to the
backward GEMM and models the tensor scale and accumulation in real arithmetic.
[Group rounding and GEMM proof](../../src/Transformer/Quartet/Section3_GroupSR.lean)

Sharing a draw preserves each entry's squared error **in expectation**.
Consequently the corrected SR row above also gives the shared-draw policy's
Gaussian per-coordinate MSE. Dot-product variance can change. For example,
take a single rotated group with one entry equal to 6 and fifteen equal to
0.75. Its dequantization scale is 1. Each 0.75 rounds to 0.5 or 1 with
equal probability. Against an all-ones operand, which is reproduced exactly,
the variance is `15/16` for independent entry draws. A shared draw moves all
fifteen together, giving variance `225/16`. This tradeoff matters even
though both dot products have the correct mean.

## Speed and cost

Each 128-entry chunk uses 128 random draws in the independently rounded SR
evaluator. Both Algorithm 1 and the shared-draw variant use 8 draws. The
variant still makes 128 FP4 rounding decisions. The timings below cover
the independently rounded evaluator and the original baselines.

The NumPy reference measured median **host CPU quantizer-stage** times on
4,096 chunks (7 repetitions): 40.94 ms for corrected SR, 40.71 ms for the
paper's SR, and 44.64 ms for MS-EDEN. These timings include NumPy allocation
and grid lookups; they exclude RHT, GEMM, transfers, and GPU kernels. They do
not predict Blackwell throughput. Packed NVFP4 kernel speed and training
loss for the shared-draw variant remain unmeasured.

## Reproduction

Check the projection identity, vector mean, entry MSE comparison, and
backward dot-product repair from the repository root.

```sh
LAKE_ARTIFACT_CACHE=false lake build Transformer.Quartet
```

The archived Gaussian measurements used this command.

```sh
python3 experiments/quartet_sr_evaluation/quartet_sr_evaluation.py \
  --samples 100000 --batch 4096 --repeats 7 \
  --json experiments/quartet_sr_evaluation/quartet_sr_evaluation.json
```

The script checks the FP4 SR moment at `0.75`, zero and underflowing groups,
FP8 representability and non-clipping of the corrected scales, and the
MS-EDEN `101/102` witness before printing the results. The output is stored
in [`quartet_sr_evaluation.json`](quartet_sr_evaluation.json). The script
needs only NumPy and predates the lab (`fb8d3dc51:python/README.md`).
