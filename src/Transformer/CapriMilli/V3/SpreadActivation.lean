module

public import Transformer.CapriMilli.V3.SpreadNorm
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.Complex.ExponentialBounds
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

/-!
# The activation of Capri-Milli v3 stretches distances by at most `11 / 10`

Source: `experiments/capri_milli_v3/README.md`, *The model*: `f(x) = c tanh(x / c) σ(x)`, which near
`0` is SiLU, `x σ(x)`. The bound on the slope is not in the source.

The slope of `f` is `(1 - tanh² (x / c)) σ(x) + c tanh (x / c) σ(x) (1 - σ(x))`. For `x ≥ 0` it lies
between `0` and the slope of SiLU, `σ(x) + x σ(x) (1 - σ(x))`, because `c tanh (x / c) ≤ x`; for
`x ≤ 0` its two terms are in size at most those at `-x`. SiLU's slope is at most
`11 / 10` (`sigmoid_add_le`): with `u = exp (-x)` this is `(1 - 11 u)² ≥ 0` after
`x ≤ log 11 - 1 + exp x / 11` and `log 11 < 12 / 5`. SiLU's true maximum is about `1.0998`.
So `f` is Lipschitz with the constant `11 / 10` for every bound `c > 0` (`abs_boundedSilu_sub_le`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

theorem tanh_hasDerivAt (value : ℝ) :
    HasDerivAt Real.tanh (1 - Real.tanh value ^ 2) value := by
  have positive := Real.cosh_pos value
  have quotient := (Real.hasDerivAt_sinh value).fun_div (Real.hasDerivAt_cosh value) positive.ne'
  have slope : (Real.cosh value * Real.cosh value - Real.sinh value * Real.sinh value) /
      Real.cosh value ^ 2 = 1 - Real.tanh value ^ 2 := by
    rw [Real.tanh_eq_sinh_div_cosh]
    field_simp
  rw [slope] at quotient
  exact quotient.congr_of_eventuallyEq (.of_forall Real.tanh_eq_sinh_div_cosh)

/-- `|c tanh (x / c)| ≤ |x|`. -/
theorem abs_mul_tanh_le {activationBound : ℝ} (bound_pos : 0 < activationBound) (value : ℝ) :
    |activationBound * Real.tanh (value / activationBound)| ≤ |value| := by
  have slope (point : ℝ) : ‖1 - Real.tanh point ^ 2‖ ≤ 1 := by
    have small := (sq_lt_one_iff_abs_lt_one (Real.tanh point)).2 (Real.abs_tanh_lt_one point)
    rw [Real.norm_eq_abs, abs_le]
    exact ⟨by linarith, by linarith [sq_nonneg (Real.tanh point)]⟩
  have flat := (convex_univ (𝕜 := ℝ) (E := ℝ)).norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun point _ => (tanh_hasDerivAt point).hasDerivWithinAt) (fun point _ => slope point)
    (Set.mem_univ 0) (Set.mem_univ (value / activationBound))
  rw [Real.tanh_zero, sub_zero, sub_zero, one_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_div,
    abs_of_pos bound_pos, le_div_iff₀ bound_pos] at flat
  rwa [abs_mul, abs_of_pos bound_pos, mul_comm]

/-- `log 11 < 12 / 5`. -/
theorem eleven_lt_exp : 11 < Real.exp (12 / 5) := by
  have fifth : Real.exp (12 / 5) ^ 5 = Real.exp 1 ^ 12 := by
    rw [← Real.exp_natCast_mul, ← Real.exp_natCast_mul]
    norm_num
  have power : (11 : ℝ) ^ 5 < Real.exp 1 ^ 12 :=
    lt_of_lt_of_le (by norm_num : (11 : ℝ) ^ 5 < 2.7182818283 ^ 12)
      (pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_d9.le 12)
  exact lt_of_pow_lt_pow_left₀ 5 (Real.exp_pos _).le (fifth ▸ power)

/-- **The slope of SiLU is at most `11 / 10`** on the positive half-line. -/
theorem sigmoid_add_le (value : ℝ) : Real.sigmoid value +
    value * (Real.sigmoid value * (1 - Real.sigmoid value)) ≤ 11 / 10 := by
  have small_pos := Real.exp_pos (-value)
  have large_pos := Real.exp_pos value
  have product : Real.exp (-value) * Real.exp value = 1 := by
    rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
  have below : value ≤ 7 / 5 + Real.exp value / 11 := by
    have tangent := Real.add_one_le_exp (value - 12 / 5)
    have split : Real.exp (value - 12 / 5) ≤ Real.exp value / 11 := by
      rw [Real.exp_sub]
      exact div_le_div_of_nonneg_left large_pos.le (by norm_num) eleven_lt_exp.le
    linarith
  have scaled : value * Real.exp (-value) ≤ 7 / 5 * Real.exp (-value) + 1 / 11 := by
    calc value * Real.exp (-value) ≤ (7 / 5 + Real.exp value / 11) * Real.exp (-value) :=
          mul_le_mul_of_nonneg_right below small_pos.le
      _ = 7 / 5 * Real.exp (-value) + 1 / 11 := by linear_combination product / 11
  have closed : Real.sigmoid value + value * (Real.sigmoid value * (1 - Real.sigmoid value)) =
      (1 + Real.exp (-value) + value * Real.exp (-value)) / (1 + Real.exp (-value)) ^ 2 := by
    rw [Real.sigmoid_def]
    field_simp
    ring
  rw [closed, div_le_iff₀ (by positivity)]
  nlinarith [sq_nonneg (1 - 11 * Real.exp (-value))]

/-- The two terms of the slope together, in size: at a negative number they are at most those at its
opposite. -/
theorem sigmoid_add_abs_le (value : ℝ) : Real.sigmoid value +
    |value| * (Real.sigmoid value * (1 - Real.sigmoid value)) ≤ 11 / 10 := by
  rcases le_total 0 value with positive | negative
  · rw [abs_of_nonneg positive]
    exact sigmoid_add_le value
  · have opposite := sigmoid_add_le (-value)
    have order := Real.sigmoid_monotone (negative.trans (neg_nonneg.2 negative))
    rw [Real.sigmoid_neg] at opposite order
    rw [abs_of_nonpos negative]
    linarith

/-- The slope of the activation, by the product rule. -/
theorem boundedSilu_hasDerivAt {activationBound : ℝ} (bound_pos : 0 < activationBound)
    (value : ℝ) : HasDerivAt (boundedSilu activationBound)
      ((1 - Real.tanh (value / activationBound) ^ 2) * Real.sigmoid value +
        activationBound * Real.tanh (value / activationBound) *
          (Real.sigmoid value * (1 - Real.sigmoid value))) value := by
  have inner := (tanh_hasDerivAt (value / activationBound)).comp value
    ((hasDerivAt_id value).div_const activationBound)
  have product := (inner.const_mul activationBound).mul (Real.hasDerivAt_sigmoid value)
  refine product.congr_deriv ?_
  simp only [Function.comp_apply, id]
  field_simp

/-- **The slope of the activation is at most `11 / 10` in size**, for every bound `c > 0`. -/
theorem abs_boundedSilu_slope_le {activationBound : ℝ} (bound_pos : 0 < activationBound)
    (value : ℝ) : |(1 - Real.tanh (value / activationBound) ^ 2) * Real.sigmoid value +
        activationBound * Real.tanh (value / activationBound) *
          (Real.sigmoid value * (1 - Real.sigmoid value))| ≤ 11 / 10 := by
  have positive := Real.sigmoid_pos value
  have below := Real.sigmoid_lt_one value
  have small := (sq_lt_one_iff_abs_lt_one (Real.tanh (value / activationBound))).2
    (Real.abs_tanh_lt_one _)
  have square := sq_nonneg (Real.tanh (value / activationBound))
  have weight_nonneg : 0 ≤ Real.sigmoid value * (1 - Real.sigmoid value) :=
    mul_nonneg positive.le (by linarith)
  have both := sigmoid_add_abs_le value
  have first_nonneg : 0 ≤ (1 - Real.tanh (value / activationBound) ^ 2) * Real.sigmoid value :=
    mul_nonneg (by linarith) positive.le
  have first_le : (1 - Real.tanh (value / activationBound) ^ 2) * Real.sigmoid value ≤
      Real.sigmoid value := mul_le_of_le_one_left positive.le (by linarith)
  have second_le := mul_le_mul_of_nonneg_right (abs_mul_tanh_le bound_pos value) weight_nonneg
  refine (abs_add_le _ _).trans ?_
  rw [abs_of_nonneg first_nonneg, abs_mul, abs_of_nonneg weight_nonneg]
  linarith

/-- **The activation stretches distances by at most `11 / 10`.** -/
theorem abs_boundedSilu_sub_le {activationBound : ℝ} (bound_pos : 0 < activationBound)
    (first second : ℝ) : |boundedSilu activationBound first - boundedSilu activationBound second| ≤
      11 / 10 * |first - second| := by
  have bound := (convex_univ (𝕜 := ℝ) (E := ℝ)).norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun point _ => (boundedSilu_hasDerivAt bound_pos point).hasDerivWithinAt)
    (fun point _ => abs_boundedSilu_slope_le bound_pos point) (Set.mem_univ second)
    (Set.mem_univ first)
  simpa only [Real.norm_eq_abs] using bound

/-- The same for a row, unit by unit. -/
theorem rowDistance_boundedSilu_le {unit : Type*} [Fintype unit] {activationBound : ℝ}
    (bound_pos : 0 < activationBound) (first second : unit → ℝ) :
    rowDistance (fun place => boundedSilu activationBound (first place))
        (fun place => boundedSilu activationBound (second place)) ≤
      11 / 10 * rowDistance first second := by
  refine le_of_sq_le_sq ?_ (mul_nonneg (by norm_num) (rowDistance_nonneg _ _))
  rw [mul_pow, rowDistance_sq, rowDistance_sq, Finset.mul_sum]
  refine Finset.sum_le_sum fun place _ => ?_
  rw [← mul_pow]
  refine sq_le_sq.2 ?_
  rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 11 / 10)]
  exact abs_boundedSilu_sub_le bound_pos _ _

example := abs_mul_tanh_le (activationBound := 6) (by norm_num) 1

example := boundedSilu_hasDerivAt (activationBound := 6) (by norm_num) 1

example := abs_boundedSilu_slope_le (activationBound := 6) (by norm_num) 1

example : |boundedSilu 6 1 - boundedSilu 6 0| ≤ 11 / 10 * |(1 : ℝ) - 0| :=
  abs_boundedSilu_sub_le (by norm_num) 1 0

example := rowDistance_boundedSilu_le (activationBound := 6) (by norm_num) (fun _ : Fin 2 => 1)
  fun _ => 0

end Transformer.CapriMilli.V3
