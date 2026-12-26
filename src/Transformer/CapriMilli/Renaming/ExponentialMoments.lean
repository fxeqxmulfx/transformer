module

public import Mathlib.Analysis.Calculus.ParametricIntegral
public import Mathlib.Analysis.Complex.CauchyIntegral
public import Transformer.Grokking.Protocol.AdamConvergence.RegionDefs

/-!
# The start of the program has all exponential moments

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`. The theorems are not in the
source.

The numbers of the start are independent, each a centered Gaussian or fixed, so the mean of `exp` of
any linear function of them is finite (`integrable_exp_initialLaw`). When `B` has all exponential
moments, the mean of `exp (i (A - rate · B))` is an entire function of the rate
(`differentiable_integral_exp`). `EntireRate` uses both.
-/

@[expose] public section

open Complex Filter MeasureTheory ProbabilityTheory Topology

namespace Transformer.CapriMilli.Renaming

open Grokking.Protocol.AdamConvergence (initialLaw)

/-- **A characteristic function along a line is entire** when the slope has all exponential
moments. -/
theorem differentiable_integral_exp {space : Type*} [MeasurableSpace space] {law : Measure space}
    {origin slope : space → ℝ} (origin_measurable : Measurable origin)
    (slope_measurable : Measurable slope)
    (tails : ∀ size : ℝ, Integrable (fun point => Real.exp (size * slope point)) law) :
    Differentiable ℂ fun rate : ℂ =>
      ∫ point, cexp ((origin point - rate * slope point) * I) ∂law := by
  intro rate
  have size (other : ℂ) (point : space) :
      ‖cexp ((origin point - other * slope point) * I)‖ = Real.exp (other.im * slope point) := by
    rw [norm_exp]
    simp
  have measurable (other : ℂ) :
      Measurable fun point => cexp ((origin point - other * slope point) * I) := by
    fun_prop
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (Metric.ball_mem_nhds rate one_pos)
    (F := fun other point => cexp ((origin point - other * slope point) * I))
    (F' := fun other point => cexp ((origin point - other * slope point) * I) *
      (-(slope point) * I))
    (bound := fun point => Real.exp ((‖rate‖ + 2) * slope point) +
      Real.exp (-(‖rate‖ + 2) * slope point))
    (.of_forall fun other => (measurable other).aestronglyMeasurable)
    (((tails rate.im).congr (.of_forall fun point => (size rate point).symm)).mono'
      (measurable rate).aestronglyMeasurable (.of_forall fun point => le_rfl))
    ((measurable rate).mul (by fun_prop)).aestronglyMeasurable
    (.of_forall fun point other near => ?_) ((tails _).add (tails _))
    (.of_forall fun point other _ => ?_)).2.differentiableAt
  · have height : |other.im| ≤ ‖rate‖ + 1 := by
      have := norm_add_le rate (other - rate)
      rw [add_sub_cancel] at this
      rw [Metric.mem_ball, dist_eq_norm] at near
      exact (abs_im_le_norm other).trans (this.trans (by linarith))
    rw [norm_mul, size]
    have factor : ‖-(slope point : ℂ) * I‖ = |slope point| := by simp
    rw [factor]
    calc Real.exp (other.im * slope point) * |slope point|
        ≤ Real.exp ((‖rate‖ + 1) * |slope point|) * Real.exp |slope point| := by
          refine mul_le_mul (Real.exp_le_exp.2 ?_) ((le_add_of_nonneg_right zero_le_one).trans
            (Real.add_one_le_exp _)) (abs_nonneg _) (Real.exp_pos _).le
          exact (le_abs_self _).trans ((abs_mul _ _).trans_le
            (mul_le_mul_of_nonneg_right height (abs_nonneg _)))
      _ = Real.exp ((‖rate‖ + 2) * |slope point|) := by
          rw [← Real.exp_add]
          congr 1
          ring
      _ ≤ _ := by
          rcases abs_cases (slope point) with ⟨same, _⟩ | ⟨same, _⟩
          · rw [same]
            exact le_add_of_nonneg_right (Real.exp_pos _).le
          · rw [same, mul_neg, ← neg_mul]
            exact le_add_of_nonneg_left (Real.exp_pos _).le
  · have line : HasDerivAt (fun other : ℂ => (origin point - other * slope point) * I)
        (-(slope point) * I) other := by
      simpa using (((hasDerivAt_id other).mul_const (slope point : ℂ)).const_sub
        (origin point : ℂ)).mul_const I
    exact line.cexp

variable {index : Type*} [Fintype index]

/-- The start of the program has all exponential moments. -/
theorem integrable_exp_initialLaw (decays : index → Bool) (variance : index → NNReal)
    (fixed : index → ℝ) (functional : StrongDual ℝ (index → ℝ)) :
    Integrable (fun start => Real.exp (functional start)) (initialLaw decays variance fixed) := by
  classical
  have parts (start : index → ℝ) : Real.exp (functional start) =
      ∏ place, Real.exp (functional (Pi.single place 1) * start place) := by
    rw [← Real.exp_sum]
    congr 1
    conv_lhs => rw [← Finset.univ_sum_single start]
    rw [map_sum]
    refine Finset.sum_congr rfl fun place _ => ?_
    rw [mul_comm, ← smul_eq_mul, ← map_smul, ← Pi.single_smul, smul_eq_mul, mul_one]
  have finite (place : index) : IsProbabilityMeasure (if decays place then
      gaussianReal 0 (variance place) else Measure.dirac (fixed place)) := by
    split_ifs <;> infer_instance
  rw [funext parts]
  refine Integrable.fintype_prod (μ := fun place => if decays place then
    gaussianReal 0 (variance place) else Measure.dirac (fixed place))
      (f := fun place value => Real.exp (functional (Pi.single place 1) * value)) fun place => ?_
  split_ifs
  · exact integrable_exp_mul_gaussianReal _
  · exact integrable_dirac (by simp)

/-! The witnesses: a standard Gaussian. -/

example := differentiable_integral_exp (law := gaussianReal 0 1) (origin := fun _ => 0)
  (slope := fun point => point) measurable_const measurable_id fun size =>
    integrable_exp_mul_gaussianReal size

example (functional : StrongDual ℝ (Fin 1 → ℝ)) :=
  integrable_exp_initialLaw (fun _ => true) 1 0 functional

end Transformer.CapriMilli.Renaming
