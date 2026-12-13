module

public import Transformer.AdamWImplicitBias.Section1_Introduction
public import Transformer.AdamWImplicitBias.Section2_Preliminaries
public import Transformer.AdamWImplicitBias.Section2_SteepestDescent
public import Transformer.AdamWImplicitBias.Section3_ConvexSetting
public import Transformer.AdamWImplicitBias.Section3_ConvexRates
public import Transformer.AdamWImplicitBias.Section3_DescentLemma
public import Transformer.AdamWImplicitBias.Section3_DiagonalQuadratic
public import Transformer.AdamWImplicitBias.Section3_SyntheticExample
public import Transformer.AdamWImplicitBias.Section3_KKT
public import Transformer.AdamWImplicitBias.Section3_RunBounds
public import Transformer.AdamWImplicitBias.Section3_WeightedAverage
public import Transformer.AdamWImplicitBias.Section4_Algorithm
public import Transformer.AdamWImplicitBias.Section4_Coordinate
public import Transformer.AdamWImplicitBias.Section4_EpsilonRemark
public import Transformer.AdamWImplicitBias.Section4_UpdateBound
public import Transformer.AdamWImplicitBias.Section4_IterateBound
public import Transformer.AdamWImplicitBias.Section4_IterateRemarks
public import Transformer.AdamWImplicitBias.Section4_IterateSums
public import Transformer.AdamWImplicitBias.Section4_Limit
public import Transformer.AdamWImplicitBias.Section4_MomentumEMA
public import Transformer.AdamWImplicitBias.Section4_Restart
public import Transformer.AdamWImplicitBias.Section4_TailBound
public import Transformer.AdamWImplicitBias.Section5_Experiments
public import Transformer.AdamWImplicitBias.SectionA_RateLemma
public import Transformer.AdamWImplicitBias.SectionB_Counterexample
public import Transformer.AdamWImplicitBias.SectionB_OutsideBall

/-!
Formalization of:
  Xie, Li,
  "Implicit Bias of AdamW: ℓ∞ Norm Constrained Optimization",
  arXiv:2404.04454.

Full-batch AdamW, if it converges, converges to a KKT point of `min_{‖x‖_∞ ≤ 1/λ} L(x)`
(Theorem 1.1). The proof runs through normalized steepest descent with weight decay for an
arbitrary norm (§2, §3), whose limits are KKT points of the matching ball constraint, and through
a bound on the average size of Adam's updates (Lemma 4.2).

Deviations from the source, each recorded in the docstring of the file that makes it:
* Lemma 2.1 fails at `x = 0` and Lemma A.1 for sequences that are not nonnegative; both are
  refuted as stated and proved in corrected form;
* Lemma 4.2 holds for nonnegative coefficients, not "any"; signed ones refute it;
* the remark after Lemma 4.3 that `T = Ω(log‖x_0‖_∞/(λη))` puts `x_T` in the ball for
  `β₁ = β₂` is refuted; `x_T` approaches the ball at rate `(1 − λη)^T`;
* the example of Appendix B.3 starts from nonzero buffers, outside Algorithm 1; a run of
  Algorithm 1 itself shows that `β₁ ≤ β₂` cannot be dropped from Lemma 4.1;
* the hypotheses the source leaves implicit (`λ > 0`, `η_t ≥ 0`, `0 ≤ β₁`, `β₂ < 1`, a `C¹`
  loss) are stated.
-/
