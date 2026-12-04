# FP4 stochastic rounding with upward E4M3 scales

Source: arXiv:2601.22813v2, §3.1, §3.3, Algorithm 1, and Table 1. The
corrected scale policy is formalized in
`src/Transformer/Quartet/Section3_SRCeilScale.lean`.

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
