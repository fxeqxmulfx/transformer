module

public import Mathlib.Probability.Distributions.Gaussian.Real

/-!
# The exponential of a square as a mean over a normal draw

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. The bound of
`HasTail` is for exponentials of the noise, and `Never` needs one for the exponential of a square. A
normal draw turns the one into the other.

* `ofReal_exp_sq`: `exp (weight * value ^ 2)` is the mean of `exp (√(2 * weight) * value * draw)`.
* `lintegral_exp_quadratic`: the mean of `exp (slope * draw + bend * draw ^ 2)` for `bend < 1 / 2`.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

/-- The mean of an exponential of a normal draw of mean `0`. -/
lemma lintegral_exp_mul_gaussian (slope : ℝ) (variance : ℝ≥0) :
    ∫⁻ draw, ENNReal.ofReal (Real.exp (slope * draw)) ∂gaussianReal 0 variance =
      ENNReal.ofReal (Real.exp (variance * slope ^ 2 / 2)) := by
  rw [← ofReal_integral_eq_lintegral_ofReal (integrable_exp_mul_gaussianReal slope)
    (.of_forall fun _ => (Real.exp_pos _).le)]
  have moment := congrFun (mgf_id_gaussianReal (μ := 0) (v := variance)) slope
  rw [mgf, zero_mul, zero_add] at moment
  exact congrArg _ moment

/-- **The exponential of a square is a mean of exponentials.** -/
lemma ofReal_exp_sq {weight : ℝ} (nonneg : 0 ≤ weight) (value : ℝ) :
    ENNReal.ofReal (Real.exp (weight * value ^ 2)) =
      ∫⁻ draw, ENNReal.ofReal (Real.exp (√(2 * weight) * value * draw)) ∂gaussianReal 0 1 := by
  rw [lintegral_exp_mul_gaussian, mul_pow, Real.sq_sqrt (by positivity)]
  congr 2
  rw [NNReal.coe_one]
  ring

/-- **The mean of the exponential of a parabola** in a normal draw. -/
lemma lintegral_exp_quadratic (slope : ℝ) {bend : ℝ} (small : bend < 1 / 2) :
    ∫⁻ draw, ENNReal.ofReal (Real.exp (slope * draw + bend * draw ^ 2)) ∂gaussianReal 0 1 =
      ENNReal.ofReal ((√(1 - 2 * bend))⁻¹ * Real.exp (slope ^ 2 / (2 * (1 - 2 * bend)))) := by
  have rest_pos : 0 < 1 - 2 * bend := by linarith
  set variance : ℝ≥0 := ⟨(1 - 2 * bend)⁻¹, (inv_pos.2 rest_pos).le⟩ with variance_eq
  have variance_coe : (variance : ℝ) = (1 - 2 * bend)⁻¹ := rfl
  have variance_ne : variance ≠ 0 := by
    intro zero
    have := congrArg NNReal.toReal zero
    rw [variance_coe, NNReal.coe_zero] at this
    exact (inv_pos.2 rest_pos).ne' this
  have density : ∀ draw : ℝ, gaussianPDF 0 1 draw *
      ENNReal.ofReal (Real.exp (slope * draw + bend * draw ^ 2)) =
        ENNReal.ofReal (√(1 - 2 * bend))⁻¹ * (gaussianPDF 0 variance draw *
          ENNReal.ofReal (Real.exp (slope * draw))) := fun draw => by
    rw [gaussianPDF, gaussianPDF, ← ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _),
      ← ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _), ← ENNReal.ofReal_mul (by positivity)]
    congr 1
    rw [gaussianPDFReal, gaussianPDFReal, variance_coe, NNReal.coe_one, mul_one, mul_one, sub_zero,
      Real.sqrt_mul (x := 2 * Real.pi) (by positivity), Real.sqrt_inv, mul_inv, inv_inv]
    have root_ne : √(1 - 2 * bend) ≠ 0 := (Real.sqrt_pos.2 rest_pos).ne'
    calc (√(2 * Real.pi))⁻¹ * Real.exp (-draw ^ 2 / 2) * Real.exp (slope * draw + bend * draw ^ 2)
        = (√(2 * Real.pi))⁻¹ * Real.exp (-draw ^ 2 / (2 * (1 - 2 * bend)⁻¹) + slope * draw) := by
          rw [mul_assoc, ← Real.exp_add]
          congr 2
          field_simp
          ring
      _ = _ := by
          rw [Real.exp_add]
          field_simp
  rw [gaussianReal_of_var_ne_zero 0 one_ne_zero, lintegral_withDensity_eq_lintegral_mul _
    (measurable_gaussianPDF 0 1) (by fun_prop)]
  simp only [Pi.mul_apply, density]
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  have back := lintegral_exp_mul_gaussian slope variance
  rw [gaussianReal_of_var_ne_zero 0 variance_ne, lintegral_withDensity_eq_lintegral_mul _
    (measurable_gaussianPDF 0 variance) (by fun_prop)] at back
  simp only [Pi.mul_apply] at back
  rw [back, ← ENNReal.ofReal_mul (by positivity), variance_coe]
  congr 3
  field_simp

end Transformer.TwoBases.AdaptiveStandstill
