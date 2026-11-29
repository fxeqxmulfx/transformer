module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.SGDCoordinates
import Mathlib.MeasureTheory.Integral.Lebesgue.Markov

/-!
# Mean-square and almost-sure convergence on fresh batches

Independence over training steps factors the expectation of the product
of the coordinate errors. A summable second-moment bound forces the error
to vanish almost surely.
-/

public section

open Filter Finset MeasureTheory ProbabilityTheory Set
open scoped ENNReal Topology

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local notation "Weights97" => EuclideanSpace ℂ (MulChar (ZMod 97) ℂ)

attribute [local instance] unitQuotientMeasurableSpace97
local instance : MeasurableSingletonClass Units97 := ⟨fun _ => trivial⟩

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {m : ℕ}

private theorem measurable_primeBatchMultiplierSq (q : Units97) :
    Measurable (fun batch : Fin m → Units97 => (1 - 96 * primeDivisionBatchFrequency97 batch q) ^ 2) :=
  measurable_of_countable _

omit [IsProbabilityMeasure μ] in
/-- The expected squared value error is the initial squared error times
the exact class multiplier raised to the number of independent epochs. -/
theorem integral_sq_norm_primeDivisionSGD97_value_sub
    (batches : ℕ → Ω → Fin m → Units97) (hindep : iIndepFun batches μ)
    (hbatch : ∀ i, Measurable (batches i)) (wStar w₀ : Weights97) (q : Units97) (t : ℕ)
    {R : ℝ} (hR : ∀ i, (∫ ω, (1 - 96 * primeDivisionBatchFrequency97 (batches i ω) q) ^ 2 ∂μ) = R) :
    (∫ ω, ‖primeDivisionValueEquiv97
        (primeDivisionSGD97 (fun i => batches i ω) wStar w₀ t - wStar) q‖ ^ 2 ∂μ) =
      R ^ t * ‖primeDivisionValueEquiv97 (w₀ - wStar) q‖ ^ 2 := by
  let F (i : ℕ) (ω : Ω) := (1 - 96 * primeDivisionBatchFrequency97 (batches i ω) q) ^ 2
  have hF : ∀ i, Measurable (F i) := fun i => (measurable_primeBatchMultiplierSq q).comp (hbatch i)
  have hInd : iIndepFun F μ := hindep.comp
    (fun _ batch => (1 - 96 * primeDivisionBatchFrequency97 batch q) ^ 2)
    (fun _ => measurable_primeBatchMultiplierSq q)
  have hp := (hInd.precomp (Fin.val_injective (n := t))).integral_fun_prod_eq_prod_integral
    (fun i => (hF i.val).aestronglyMeasurable)
  have hprod (ω : Ω) : (∏ i : Fin t, F i ω) = ∏ i ∈ Finset.range t, F i ω :=
    Fin.prod_univ_eq_prod_range (fun i : ℕ => F i ω) t
  simp only [hprod, show ∀ i, (∫ ω, F i ω ∂μ) = R from hR,
    Finset.prod_const, Finset.card_univ, Fintype.card_fin] at hp
  simp_rw [sq_norm_primeDivisionSGD97_value_sub]
  change (∫ ω, (∏ i ∈ Finset.range t, F i ω) * ‖primeDivisionValueEquiv97 (w₀ - wStar) q‖ ^ 2 ∂μ) = _
  rw [integral_mul_const, hp]

private theorem integrable_sq_norm_primeDivisionSGD97_value_sub
    (batches : ℕ → Ω → Fin m → Units97) (hbatch : ∀ i, Measurable (batches i))
    (wStar w₀ : Weights97) (q : Units97) (t : ℕ) :
    Integrable (fun ω => ‖primeDivisionValueEquiv97
      (primeDivisionSGD97 (fun i => batches i ω) wStar w₀ t - wStar) q‖ ^ 2) μ := by
  let K (u : Fin t → Fin m → Units97) :=
    (∏ i : Fin t, (1 - 96 * primeDivisionBatchFrequency97 (u i) q) ^ 2) *
      ‖primeDivisionValueEquiv97 (w₀ - wStar) q‖ ^ 2
  let f (ω : Ω) (i : Fin t) := batches i ω
  have hf : Measurable f := Measurable.of_eval (fun i => hbatch i)
  have hK : Measurable K := measurable_of_countable _
  obtain ⟨B, hB⟩ := (Set.finite_range (fun u => ‖K u‖)).bddAbove
  simp_rw [sq_norm_primeDivisionSGD97_value_sub, ← Fin.prod_univ_eq_prod_range]
  exact (MemLp.of_bound (p := 1) (hK.comp hf).aestronglyMeasurable B
    (Filter.Eventually.of_forall (fun ω => hB (Set.mem_range_self (f ω))))).integrable le_rfl

omit [IsProbabilityMeasure μ] in
private theorem ae_tendsto_zero_of_summable_integrals {e : ℕ → Ω → ℝ}
    (hI : ∀ t, Integrable (e t) μ) (hN : ∀ t ω, 0 ≤ e t ω)
    (hE : Summable (fun t => ∫ ω, e t ω ∂μ)) :
    ∀ᵐ ω ∂μ, Tendsto (fun t => e t ω) atTop (𝓝 0) := by
  let E (t : ℕ) (ω : Ω) := ENNReal.ofReal (e t ω)
  have hMeas (t : ℕ) : AEMeasurable (E t) μ := (hI t).aemeasurable.ennreal_ofReal
  have hSigma : ∫⁻ ω, ∑' t, E t ω ∂μ ≠ ⊤ := by
    rw [lintegral_tsum hMeas]
    have hEq (t : ℕ) : (∫⁻ ω, E t ω ∂μ) = ENNReal.ofReal (∫ ω, e t ω ∂μ) :=
      (ofReal_integral_eq_lintegral_ofReal (hI t) (Filter.Eventually.of_forall (hN t))).symm
    simp only [hEq]
    rw [← ENNReal.ofReal_tsum_of_nonneg (fun t => integral_nonneg (hN t)) hE]
    exact ENNReal.ofReal_ne_top
  filter_upwards [ae_lt_top' (AEMeasurable.tsum hMeas) hSigma] with ω hω
  have hs := ENNReal.summable_toReal hω.ne
  simpa only [E, ENNReal.toReal_ofReal (hN _ _)] using hs.tendsto_atTop_zero

/-- Uniform mean-square contraction in quotient coordinates gives both
geometric expected coefficient error and almost sure convergence. -/
theorem primeDivisionSGD97_secondMoment_and_ae_converges
    (batches : ℕ → Ω → Fin m → Units97) (hindep : iIndepFun batches μ)
    (hbatch : ∀ i, Measurable (batches i)) (wStar w₀ : Weights97)
    (R : Units97 → ℝ) {ρ : ℝ} (hρ : ρ < 1)
    (hR : ∀ q, 0 ≤ R q ∧ R q ≤ ρ)
    (hex : ∀ i q, (∫ ω, (1 - 96 * primeDivisionBatchFrequency97 (batches i ω) q) ^ 2 ∂μ) = R q) :
    (∀ t, (∫ ω, ‖
        (primeDivisionSGD97 (fun i => batches i ω) wStar w₀ t - wStar)‖ ^ 2 ∂μ) ≤
      ρ ^ t * ‖w₀ - wStar‖ ^ 2) ∧
    ∀ᵐ ω ∂μ, Tendsto (primeDivisionSGD97 (fun i => batches i ω) wStar w₀) atTop (𝓝 wStar) := by
  let e (t : ℕ) (ω : Ω) := ‖primeDivisionValueEquiv97
    (primeDivisionSGD97 (fun i => batches i ω) wStar w₀ t - wStar)‖ ^ 2
  have hI (t : ℕ) : Integrable (e t) μ := by
    simp_rw [e, EuclideanSpace.norm_sq_eq]
    exact integrable_finsetSum _ fun q _ =>
      integrable_sq_norm_primeDivisionSGD97_value_sub batches hbatch wStar w₀ q t
  have hN (t : ℕ) (ω : Ω) : 0 ≤ e t ω := sq_nonneg _
  have hle (t : ℕ) :
      (∫ ω, e t ω ∂μ) ≤ ρ ^ t * ‖primeDivisionValueEquiv97 (w₀ - wStar)‖ ^ 2 := by
    simp_rw [e, EuclideanSpace.norm_sq_eq]
    rw [integral_finsetSum _ (fun q _ =>
      integrable_sq_norm_primeDivisionSGD97_value_sub batches hbatch wStar w₀ q t), Finset.mul_sum]
    refine Finset.sum_le_sum fun q _ => ?_
    rw [integral_sq_norm_primeDivisionSGD97_value_sub batches hindep hbatch wStar w₀ q t
      (fun i => hex i q)]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (hR q).1 (hR q).2 _) (sq_nonneg _)
  have hweights (t : ℕ) :
      (∫ ω, ‖primeDivisionSGD97 (fun i => batches i ω) wStar w₀ t - wStar‖ ^ 2 ∂μ) ≤
        ρ ^ t * ‖w₀ - wStar‖ ^ 2 := by
    have h := hle t
    simp only [e, norm_sq_primeDivisionValueEquiv97, integral_const_mul] at h
    linarith only [h]
  refine ⟨hweights, ?_⟩
  have hρ₀ : 0 ≤ ρ := (hR 1).1.trans (hR 1).2
  have hs : Summable (fun t => ∫ ω, e t ω ∂μ) :=
    Summable.of_nonneg_of_le (fun t => integral_nonneg (hN t)) hle
      ((hasSum_geometric_of_lt_one hρ₀ hρ).summable.mul_right
        (‖primeDivisionValueEquiv97 (w₀ - wStar)‖ ^ 2))
  filter_upwards [ae_tendsto_zero_of_summable_integrals hI hN hs] with ω hω
  have hv : Tendsto (fun t => primeDivisionValueEquiv97
      (primeDivisionSGD97 (fun i => batches i ω) wStar w₀ t - wStar)) atTop (𝓝 0) := by
    apply tendsto_zero_iff_norm_tendsto_zero.mpr
    simpa only [Function.comp_def, e, Real.sqrt_sq (norm_nonneg _), Real.sqrt_zero] using
      (Real.continuous_sqrt.continuousAt (x := 0)).tendsto.comp hω
  have hw := primeDivisionValueEquiv97.symm.continuous.continuousAt.tendsto.comp hv
  simp only [Function.comp_def, ContinuousLinearEquiv.symm_apply_apply, map_zero] at hw
  simpa only [zero_add, sub_add_cancel] using hw.add_const wStar

end Transformer.Grokking.FiniteRecovery
