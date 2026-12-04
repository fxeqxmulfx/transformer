module

public import Transformer.Quartet.SeedSums
public import Transformer.Quartet.Walsh
public import Transformer.Quartet.Hadamard
public import Transformer.Quartet.Section3_Grids
public import Transformer.Quartet.Fp8Grid
public import Transformer.Quartet.Section3_NVFP4
public import Transformer.Quartet.Section3_NonClipping
public import Transformer.Quartet.Section3_Unbiased
public import Transformer.Quartet.Section3_SRCoinCube
public import Transformer.Quartet.Section3_SRRotation
public import Transformer.Quartet.Section3_SRConcrete
public import Transformer.Quartet.Section3_SRCeilScale
public import Transformer.Quartet.Section3_Eden
public import Transformer.Quartet.Section3_EdenFalse
public import Transformer.Quartet.Fp4Grid
public import Transformer.Quartet.Section3_EdenPair
public import Transformer.Quartet.Section3_EdenTwoValued
public import Transformer.Quartet.Section3_EdenCoins
public import Transformer.Quartet.Section3_EdenMean
public import Transformer.Quartet.Section3_EdenBias
public import Transformer.Quartet.Section3_EdenVectorCore
public import Transformer.Quartet.Section3_EdenVectorBias
public import Transformer.Quartet.Section3_EdenVectorNorm
public import Transformer.Quartet.Section3_EdenUnitOne
public import Transformer.Quartet.Section3_EdenGemm
public import Transformer.Quartet.Section3_EdenProjection
public import Transformer.Quartet.Section3_GroupSR
public import Transformer.Quartet.Section3_ScaleMixtureGemm
public import Transformer.Quartet.Section3_Codebook
public import Transformer.Quartet.Section4_Regrouping
public import Transformer.Quartet.Section4_Coupling
public import Transformer.Quartet.Section4_Sequential
public import Transformer.Quartet.Section4_Pivotal
public import Transformer.Quartet.Section4_FourOverSix
public import Transformer.Quartet.Section4_Witness
public import Transformer.Quartet.Section4_Rounding
public import Transformer.Quartet.Section4_Bias
public import Transformer.Quartet.AppendixA_Concentration

/-!
# Quartet II: accurate LLM pre-training in NVFP4

Formalization of Panferov, Schultheis, Tabesh, Alistarh — arXiv:2601.22813v2,
"Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient
Estimation" (ICML 2026).

NVFP4 is the 4-bit micro-scaling format of the NVIDIA Blackwell GPUs: one E2M1
number per entry, one E4M3 scale per `16` entries, and one FP32 scale per
tensor. Quartet II uses MS-EDEN in the backward pass. It rounds each rotated
group to FP4, then stochastically rounds a scalar correction into its E4M3
scale. Table 1 reports low Gaussian mean-square error for this procedure.
With an in-range corrected scale and a nonzero EDEN denominator, the original
algorithm preserves the projection along the input group in expectation.
Corollary 3.1 claims the whole vector. The counterexample below has a
perpendicular error that survives averaging over rotation seeds.

An alternative keeps the NVFP4 layout and the draw count of Algorithm 1.
It rounds group scales upward and uses the group's uniform draw for sixteen
FP4 rounding decisions. The expected backward dot product is then exact for
each common rotation seed when the operands have independent rounding draws.

| Module | Contents |
| --- | --- |
| `Quartet.Walsh` | the Walsh characters on `(ℤ/2)^n` and their orthogonality |
| `Quartet.Hadamard` | the randomized Hadamard transform, its inverse, and inner-product preservation |
| `Quartet.Section3_Grids` | the E2M1 and E4M3 grids, `RTN`, and `SR` with its coin |
| `Quartet.Fp8Grid` | how far `RTN_FP8` can move a group scale: the factor `16/17` of §3.1 |
| `Quartet.Section3_NVFP4` | the two quantizers: unbiased `Q_SR`, and the clipping `Q_RTN` of `MS-EDEN` |
| `Quartet.Section3_NonClipping` | scale and group-range conditions that keep both quantizers inside `[-6, 6]` |
| `Quartet.Section3_Unbiased` | `E_ω Q_SR(x) = x`, one entry at a time |
| `Quartet.Section3_SRCoinCube` | one independent FP4 SR coin per entry and unbiasedness with fixed non-clipping scales |
| `Quartet.Section3_SRRotation` | exact vector-level SR unbiasedness after a fixed RHT, including a scale choice valid for every input |
| `Quartet.Section3_SRConcrete` | the §3.1 `Q_SR` scales preserve that result under the necessary FP8 group-range condition |
| `Quartet.Section3_SRCeilScale` | E4M3 group scales rounded upward give exact SR unbiasedness for every input |
| `Quartet.Section3_Eden` | the EDEN correction and `MS-EDEN` |
| `Quartet.Section3_EdenFalse` | the Corollary of §3.3 fails for large `s` |
| `Quartet.Fp4Grid` | `RTN_FP4` at the top of the E2M1 grid: above `5` to `6`, between `4` and `5` to `4` |
| `Quartet.Section3_EdenPair` | the vector `e₀ + e₁/10` and its rotation, which takes two values |
| `Quartet.Section3_EdenTwoValued` | `MS-EDEN` on a two-valued rotation, in closed form |
| `Quartet.Section3_EdenCoins` | integrating one stochastic-rounding coin out of the cube of coins |
| `Quartet.Section3_EdenMean` | the mean of `MS-EDEN` over the coins on a two-valued rotation |
| `Quartet.Section3_EdenBias` | the Corollary of §3.3 fails at every dimension, inside the paper's window of `s` |
| `Quartet.Section3_EdenVectorCore` | integration and a two-coordinate RHT formula for the full-vector mean |
| `Quartet.Section3_EdenVectorBias` | the exact expected vector of the counterexample |
| `Quartet.Section3_EdenVectorNorm` | its relative bias and preserved projection |
| `Quartet.Section3_EdenUnitOne` | the second operand `e₁` is reproduced in expectation |
| `Quartet.Section3_EdenGemm` | a biased inner product with a common RHT and independent FP8 coins |
| `Quartet.Section3_EdenProjection` | the projection identity for an arbitrary rotated MS-EDEN group |
| `Quartet.Section3_GroupSR` | exact vector and dot-product means with one FP4 rounding draw per group |
| `Quartet.Section3_ScaleMixture` | the mean and squared error of a draw from two NVFP4 scales |
| `Quartet.Section3_ScaleMixtureGemm` | coverage by the upward-scale fallback and exact backward products for covering scale pairs |
| `Quartet.Section3_Codebook` | unbiased finite block distributions, squared-error lower bounds, optimality and backward products |
| `Quartet.Section4_Regrouping` | a common permutation preserves every expected backward product and can strictly improve block error |
| `Quartet.Section4_Coupling` | stratified slot matching preserves block laws and backward means and bounds contraction loss |
| `Quartet.Section4_Sequential` | conditional word laws, unbiased sequential products, their squared error and an exact adaptive cancellation |
| `Quartet.Section4_Pivotal` | mean-preserving paired moves, their projected variance bound and scalar cancellation |
| `Quartet.Section4_FourOverSix` | the two-branch grid choice, unbiased branch by branch |
| `Quartet.Section4_Witness` | the tensor that catches the bias, and its two scales |
| `Quartet.Section4_Rounding` | what Four Over Six returns on it, coin by coin |
| `Quartet.Section4_Bias` | the mean over the coins is `65/64`, not `1`: the scheme is biased |
| `Quartet.AppendixA_Concentration` | what the concentration plot measures: the `1/B` slope, and the plateau of a bias |

Most of the paper is experimental: the pre-training loss gaps of §5 and the
kernel benchmarks of §6 are measurements, not statements, and are not
formalized. What is formalized is the arithmetic the guarantees rest on, and
— for Appendix A — what its plot would have to show.
-/

@[expose] public section
