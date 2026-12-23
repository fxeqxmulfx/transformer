module

public import Mathlib.Probability.Distributions.Gaussian.Real
public import Mathlib.Probability.Independence.Integration

/-!
# Exponentials of quadratic functions under Gaussian laws

For a centered Gaussian number `y` of variance `v` and `1 + 2 q v > 0`,

  `E exp (l y - q y²) = exp (l² v / (2 (1 + 2 q v))) / √(1 + 2 q v)`

(`lintegral_tilt`): the integrand times the density is a multiple of another Gaussian density. A row
of independent numbers gives the product (`lintegral_tilt_row`).

`lintegral_cone` is the same for `rate * ((aim · y)² - share * |y|²)` with a unit vector `aim`.
The square of the product mixes the coordinates. It is taken apart by one more Gaussian number `g`:
`exp (r² / 2) = E exp (g r)`. `GrowthCosine.lean` turns these numbers into bounds of probabilities.

The computation is the usual one of large deviations for Gaussian vectors, written out here because
the table of Capri-Milli starts from Gaussian rows (`experiments/capri_milli_v2/capri_milli_v2.cu`,
`initial`).
-/

@[expose] public section

open MeasureTheory ProbabilityTheory

namespace Transformer.CapriMilli.Wide

/-- **The exponential of a quadratic function under a centered Gaussian law.** -/
theorem lintegral_tilt {variance : NNReal} (variance_pos : 0 < variance) {quadratic : ℝ}
    (spread : 0 < 1 + 2 * quadratic * variance) (linear : ℝ) :
    ∫⁻ value, ENNReal.ofReal (Real.exp (linear * value - quadratic * value ^ 2))
        ∂gaussianReal 0 variance =
      ENNReal.ofReal ((√(1 + 2 * quadratic * variance))⁻¹ *
        Real.exp (linear ^ 2 * variance / (2 * (1 + 2 * quadratic * variance)))) := by
  set width := 1 + 2 * quadratic * variance with width_eq
  have cast_pos : (0 : ℝ) < variance := by exact_mod_cast variance_pos
  set narrowed : NNReal := ⟨variance / width, by positivity⟩
  have narrowed_eq : (narrowed : ℝ) = variance / width := rfl
  have narrowed_ne : narrowed ≠ 0 := by
    rw [← NNReal.coe_ne_zero, narrowed_eq]
    positivity
  have density (value : ℝ) : gaussianPDFReal 0 variance value *
      Real.exp (linear * value - quadratic * value ^ 2) =
      (√width)⁻¹ * Real.exp (linear ^ 2 * variance / (2 * width)) *
        gaussianPDFReal (linear * narrowed) narrowed value := by
    have roots : √(2 * Real.pi * variance) = √width * √(2 * Real.pi * narrowed) := by
      rw [← Real.sqrt_mul spread.le, narrowed_eq]
      congr 1
      field_simp
    have exponents : -(value - 0) ^ 2 / (2 * variance) +
        (linear * value - quadratic * value ^ 2) =
        linear ^ 2 * variance / (2 * width) +
          -(value - linear * narrowed) ^ 2 / (2 * narrowed) := by
      rw [narrowed_eq]
      field_simp
      rw [width_eq]
      ring
    simp only [gaussianPDFReal]
    rw [mul_assoc, ← Real.exp_add, exponents, Real.exp_add, roots, mul_inv]
    ring
  rw [gaussianReal_of_var_ne_zero 0 variance_pos.ne', lintegral_withDensity_eq_lintegral_mul _
    (measurable_gaussianPDF 0 variance) (by fun_prop)]
  simp only [Pi.mul_apply, gaussianPDF, ← ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _),
    density]
  simp only [ENNReal.ofReal_mul (show 0 ≤ (√width)⁻¹ *
    Real.exp (linear ^ 2 * variance / (2 * width)) by positivity)]
  rw [lintegral_const_mul _ (by fun_prop)]
  exact (congrArg _ (lintegral_gaussianPDF_eq_one _ narrowed_ne)).trans (mul_one _)

variable {channel : Type*} [Fintype channel]

/-- **The same for a row of independent numbers.** -/
theorem lintegral_tilt_row {variance : NNReal} (variance_pos : 0 < variance) {quadratic : ℝ}
    (spread : 0 < 1 + 2 * quadratic * variance) (linear : channel → ℝ) :
    ∫⁻ row, ENNReal.ofReal (Real.exp (∑ index, (linear index * row index -
        quadratic * row index ^ 2))) ∂Measure.pi (fun _ : channel => gaussianReal 0 variance) =
      ENNReal.ofReal ((√(1 + 2 * quadratic * variance))⁻¹ ^ Fintype.card channel *
        Real.exp ((∑ index, linear index ^ 2) * variance /
          (2 * (1 + 2 * quadratic * variance)))) := by
  set factor : channel → ℝ → ENNReal := fun index value =>
    ENNReal.ofReal (Real.exp (linear index * value - quadratic * value ^ 2))
  have measurable (index : channel) : Measurable (factor index) := by fun_prop
  have independent := iIndepFun_pi (μ := fun _ : channel => gaussianReal 0 variance)
    (X := factor) fun index => (measurable index).aemeasurable
  have split := lintegral_prod_eq_prod_lintegral_of_indepFun Finset.univ _ independent
    fun index => (measurable index).comp (measurable_pi_apply index)
  have each (index : channel) : ∫⁻ row, factor index (row index)
      ∂Measure.pi (fun _ : channel => gaussianReal 0 variance) = _ :=
    ((measurePreserving_eval (fun _ : channel => gaussianReal 0 variance) index).lintegral_comp
      (measurable index)).trans (lintegral_tilt variance_pos spread (linear index))
  simp only [each] at split
  simp only [Real.exp_sum, ENNReal.ofReal_prod_of_nonneg fun _ _ => (Real.exp_pos _).le]
  refine split.trans ?_
  rw [← ENNReal.ofReal_prod_of_nonneg fun _ _ => by positivity, Finset.prod_mul_distrib,
    Finset.prod_const, Finset.card_univ, ← Real.exp_sum, Finset.sum_mul, Finset.sum_div]

/-- **The product of a Gaussian row with a unit vector against the length of the row.** `strength`
is the rate of the exponential in units of `1 / variance`, and `share` is the part of the squared
length that is taken off. -/
theorem lintegral_cone {variance : NNReal} (variance_pos : 0 < variance) {strength share : ℝ}
    (strength_nonneg : 0 ≤ strength) (share_nonneg : 0 ≤ share)
    (finite : 2 * strength < 1 + 2 * (strength * share)) {aim : channel → ℝ}
    (unit : ∑ index, aim index ^ 2 = 1) :
    ∫⁻ row, ENNReal.ofReal (Real.exp (strength / variance *
        ((∑ index, aim index * row index) ^ 2 - share * ∑ index, row index ^ 2)))
        ∂Measure.pi (fun _ : channel => gaussianReal 0 variance) =
      ENNReal.ofReal ((√(1 + 2 * (strength * share)))⁻¹ ^ Fintype.card channel *
        (√(1 - 2 * strength / (1 + 2 * (strength * share))))⁻¹) := by
  have cast_pos : (0 : ℝ) < variance := by exact_mod_cast variance_pos
  have spread_pos : 0 < 1 + 2 * (strength * share) := by positivity
  have scaled : 1 + 2 * (strength * share / variance) * variance =
      1 + 2 * (strength * share) := by field_simp
  set root := √(2 * strength / variance) with root_eq
  have root_sq : root ^ 2 = 2 * strength / variance := Real.sq_sqrt (by positivity)
  have apart (row : channel → ℝ) : ENNReal.ofReal (Real.exp (strength / variance *
      ((∑ index, aim index * row index) ^ 2 - share * ∑ index, row index ^ 2))) =
      ∫⁻ mixed, ENNReal.ofReal (Real.exp (∑ index, (root * mixed * aim index * row index -
        strength * share / variance * row index ^ 2))) ∂gaussianReal 0 1 := by
    have single := lintegral_tilt one_pos (quadratic := 0) (by norm_num)
      (root * ∑ index, aim index * row index)
    simp only [zero_mul, sub_zero, mul_zero, add_zero, Real.sqrt_one, inv_one, one_mul, mul_one,
      NNReal.coe_one, mul_pow, root_sq] at single
    have value (mixed : ℝ) : ∑ index, (root * mixed * aim index * row index -
        strength * share / variance * row index ^ 2) =
        root * (∑ index, aim index * row index) * mixed +
          -(strength * share / variance * ∑ index, row index ^ 2) := by
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum, sub_eq_add_neg]
      congr 1
      rw [Finset.mul_sum, Finset.sum_mul]
      exact Finset.sum_congr rfl fun _ _ => by ring
    simp only [value, Real.exp_add, ENNReal.ofReal_mul (Real.exp_pos _).le]
    rw [lintegral_mul_const _ (by fun_prop), single, ← ENNReal.ofReal_mul (Real.exp_pos _).le,
      ← Real.exp_add]
    congr 2
    field_simp
    ring
  simp only [apart]
  rw [lintegral_lintegral_swap (by fun_prop)]
  have inner (mixed : ℝ) := lintegral_tilt_row variance_pos (scaled.symm ▸ spread_pos)
    fun index => root * mixed * aim index
  simp only [scaled, mul_pow, ← Finset.mul_sum, unit, mul_one, root_sq] at inner
  simp only [inner, ENNReal.ofReal_mul (show 0 ≤ (√(1 + 2 * (strength * share)))⁻¹ ^
    Fintype.card channel by positivity)]
  rw [lintegral_const_mul _ (by fun_prop)]
  congr 1
  have outer := lintegral_tilt one_pos
    (quadratic := -(strength / (1 + 2 * (strength * share)))) (by
      rw [NNReal.coe_one, mul_one, mul_neg, ← sub_eq_add_neg, sub_pos, mul_div_assoc',
        div_lt_one spread_pos]
      exact finite) 0
  simp only [NNReal.coe_one, mul_one, zero_mul, zero_pow two_ne_zero, zero_div, Real.exp_zero,
    zero_sub, neg_mul, neg_neg, mul_neg, ← sub_eq_add_neg, mul_div_assoc'] at outer
  rw [← outer]
  refine lintegral_congr fun mixed => ?_
  congr 2
  field_simp

/-! The witnesses, for the variance `1` and rows of two channels. -/

example := lintegral_tilt one_pos (quadratic := 1) (by norm_num) 2

example := lintegral_tilt_row one_pos (quadratic := 1) (by norm_num) ![(1 : ℝ), 2]

example := lintegral_cone one_pos (strength := 1 / 2) (share := 1 / 2) (by norm_num) (by norm_num)
  (by norm_num) (aim := ![1, 0]) (by simp)

end Transformer.CapriMilli.Wide
