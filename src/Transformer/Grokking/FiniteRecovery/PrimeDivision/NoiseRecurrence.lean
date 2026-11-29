module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.UniformSGD
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.Probability.Independence.Integration

/-!
# Second moments of a noisy quotient update

In each quotient coordinate the readout follows an affine recursion.
Fresh batches separate the old error from the random multiplier and
innovation. Centering the innovation removes the cross term.
-/

@[expose] public section

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

namespace Transformer.Grokking.FiniteRecovery

/-- The error recurrence in a real quotient coordinate with noisy labels. -/
def noisyQuotientError97 {Ω : Type*} (A Z : ℕ → Ω → ℝ) (e₀ : ℝ) : ℕ → Ω → ℝ
  | 0 => fun _ => e₀
  | t + 1 => fun ω => A t ω * noisyQuotientError97 A Z e₀ t ω + Z t ω

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- A bounded multiplier preserves square integrability in the affine recurrence. -/
theorem memLp_noisyQuotientError97 (A Z : ℕ → Ω → ℝ) (e₀ : ℝ)
    (hA : ∀ t, MemLp (A t) ⊤ μ) (hZ : ∀ t, MemLp (Z t) 2 μ) (t : ℕ) :
    MemLp (noisyQuotientError97 A Z e₀ t) 2 μ := by
  induction t with
  | zero => exact memLp_const _
  | succ t ih => exact ((hA t).fun_mul ih).add (hZ t)

private theorem integral_noisyQuotientError97_succ (A Z : ℕ → Ω → ℝ) (e₀ : ℝ)
    (hA : ∀ t, MemLp (A t) ⊤ μ) (hZ : ∀ t, MemLp (Z t) 2 μ)
    (hInd : ∀ t, IndepFun (noisyQuotientError97 A Z e₀ t) (fun ω => (A t ω, Z t ω)) μ)
    (hCross : ∀ t, (∫ ω, A t ω * Z t ω ∂μ) = 0) (t : ℕ) :
    (∫ ω, noisyQuotientError97 A Z e₀ (t + 1) ω ^ 2 ∂μ) =
      (∫ ω, A t ω ^ 2 ∂μ) * (∫ ω, noisyQuotientError97 A Z e₀ t ω ^ 2 ∂μ) +
      (∫ ω, Z t ω ^ 2 ∂μ) := by
  let e := noisyQuotientError97 A Z e₀ t
  have he := memLp_noisyQuotientError97 A Z e₀ hA hZ t
  have hAz : MemLp (fun ω => A t ω * Z t ω) 2 μ := (hA t).fun_mul (hZ t)
  have hAe : MemLp (fun ω => A t ω * e ω) 2 μ := (hA t).fun_mul he
  have hI₁ : Integrable (fun ω => A t ω ^ 2 * e ω ^ 2) μ := by
    simpa only [mul_pow] using hAe.integrable_sq
  have hI₂ : Integrable (fun ω => (A t ω * Z t ω) * e ω) μ :=
    memLp_one_iff_integrable.mp (hAz.fun_mul he)
  have hZsq := (hZ t).integrable_sq
  have hMe : AEMeasurable e μ := he.aemeasurable
  have hF : IndepFun (fun ω => A t ω ^ 2) (fun ω => e ω ^ 2) μ :=
    (hInd t).symm.comp (measurable_fst.pow_const 2) (measurable_id.pow_const 2)
  have hG : IndepFun (fun ω => A t ω * Z t ω) e μ :=
    (hInd t).symm.comp (measurable_fst.mul measurable_snd) measurable_id
  have hEq : (fun ω => noisyQuotientError97 A Z e₀ (t + 1) ω ^ 2) =
      (fun ω => A t ω ^ 2 * e ω ^ 2 + 2 * ((A t ω * Z t ω) * e ω) + Z t ω ^ 2) := by
    funext ω
    rw [noisyQuotientError97]
    dsimp [e]
    ring
  have hIAdd : Integrable (fun ω => A t ω ^ 2 * e ω ^ 2 + 2 * (A t ω * Z t ω * e ω)) μ :=
    hI₁.add (hI₂.const_mul 2)
  rw [hEq, integral_add hIAdd hZsq, integral_add hI₁ (hI₂.const_mul 2),
    integral_const_mul,
    hF.integral_fun_mul_eq_mul_integral (((hA t).aemeasurable.pow_const _).aestronglyMeasurable)
      ((hMe.pow_const _).aestronglyMeasurable),
    hG.integral_fun_mul_eq_mul_integral hAz.aestronglyMeasurable he.aestronglyMeasurable,
    hCross]
  ring

/-- The squared error approaches the noise floor geometrically whenever
the squared multiplier has mean R below one. -/
theorem integral_sq_noisyQuotientError97_eq (A Z : ℕ → Ω → ℝ) (e₀ : ℝ)
    (hA : ∀ t, MemLp (A t) ⊤ μ) (hZ : ∀ t, MemLp (Z t) 2 μ)
    (hInd : ∀ t, IndepFun (noisyQuotientError97 A Z e₀ t) (fun ω => (A t ω, Z t ω)) μ)
    (hCross : ∀ t, (∫ ω, A t ω * Z t ω ∂μ) = 0) {R N : ℝ}
    (hR : R < 1) (hRlaw : ∀ t, (∫ ω, A t ω ^ 2 ∂μ) = R)
    (hNlaw : ∀ t, (∫ ω, Z t ω ^ 2 ∂μ) = N) (t : ℕ) :
    (∫ ω, noisyQuotientError97 A Z e₀ t ω ^ 2 ∂μ) =
      N / (1 - R) + (e₀ ^ 2 - N / (1 - R)) * R ^ t := by
  have hfix : R * (N / (1 - R)) + N = N / (1 - R) := by
    field_simp [show 1 - R ≠ 0 by linarith]
    ring
  induction t with
  | zero =>
    simp [noisyQuotientError97]
  | succ t ih =>
    rw [integral_noisyQuotientError97_succ A Z e₀ hA hZ hInd hCross, hRlaw, hNlaw, ih, pow_succ]
    rw [mul_add, add_right_comm, hfix]
    ring

/-- At constant step size the limit in mean square is the variance of the
innovation divided by one minus the mean squared multiplier. -/
theorem tendsto_integral_sq_noisyQuotientError97 (A Z : ℕ → Ω → ℝ) (e₀ : ℝ)
    (hA : ∀ t, MemLp (A t) ⊤ μ) (hZ : ∀ t, MemLp (Z t) 2 μ)
    (hInd : ∀ t, IndepFun (noisyQuotientError97 A Z e₀ t) (fun ω => (A t ω, Z t ω)) μ)
    (hCross : ∀ t, (∫ ω, A t ω * Z t ω ∂μ) = 0) {R N : ℝ}
    (hR : R < 1) (hRlaw : ∀ t, (∫ ω, A t ω ^ 2 ∂μ) = R)
    (hNlaw : ∀ t, (∫ ω, Z t ω ^ 2 ∂μ) = N) :
    Tendsto (fun t => ∫ ω, noisyQuotientError97 A Z e₀ t ω ^ 2 ∂μ) atTop (𝓝 (N / (1 - R))) := by
  have hR₀ : 0 ≤ R := by
    rw [← hRlaw 0]
    exact integral_nonneg fun _ => sq_nonneg _
  simp_rw [integral_sq_noisyQuotientError97_eq A Z e₀ hA hZ hInd hCross hR hRlaw hNlaw]
  simpa only [mul_zero, add_zero] using
    ((tendsto_pow_atTop_nhds_zero_of_lt_one hR₀ hR).const_mul
      (e₀ ^ 2 - N / (1 - R))).const_add (N / (1 - R))

example := memLp_noisyQuotientError97 (μ := Measure.dirac (0 : ℝ))
  (fun _ _ => 0) (fun _ _ => 1) 2 (fun _ => memLp_const 0) (fun _ => memLp_const 1) 3

example := integral_sq_noisyQuotientError97_eq (μ := Measure.dirac (0 : ℝ)) (N := 1)
  (fun _ _ => 0) (fun _ _ => 1) 2 (fun _ => memLp_const 0) (fun _ => memLp_const 1)
  (fun _ => indepFun_const_right _ ((0 : ℝ), (1 : ℝ))) (by simp)
  (by norm_num : (0 : ℝ) < 1) (by simp) (by simp) 3

example := tendsto_integral_sq_noisyQuotientError97 (μ := Measure.dirac (0 : ℝ)) (N := 1)
  (fun _ _ => 0) (fun _ _ => 1) 2 (fun _ => memLp_const 0) (fun _ => memLp_const 1)
  (fun _ => indepFun_const_right _ ((0 : ℝ), (1 : ℝ))) (by simp)
  (by norm_num : (0 : ℝ) < 1) (by simp) (by simp)

end Transformer.Grokking.FiniteRecovery
