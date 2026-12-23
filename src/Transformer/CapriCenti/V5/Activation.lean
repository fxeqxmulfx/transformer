module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.Analysis.SpecialFunctions.Sigmoid

/-!
# Capri-Centi v5: the activation

Source: the capri_centi notes, `model_v5.md` §3. v5 is v4 with `bounded-silu` of Capri-Milli v3 in
place of SiLU, `f(x) = c·tanh(x/c)·σ(x)` with `c = 6` and the logistic `σ`. SiLU grows as `x`;
`|f(x)| < 6` at every `x` (`abs_boundedSilu_lt`). It is differentiable
(`boundedSilu_differentiable`), which is all that v4's gradients ask of an activation.
-/

@[expose] public section

namespace Transformer.CapriCenti.V5

/-- §3: `f(x) = c·tanh(x/c)·σ(x)`, `c = 6`. -/
noncomputable def boundedSilu (value : ℝ) : ℝ := 6 * Real.tanh (value / 6) * Real.sigmoid value

/-- §3: `|f(x)| < c` at every `x`. -/
theorem abs_boundedSilu_lt (value : ℝ) : |boundedSilu value| < 6 := by
  have positive := Real.sigmoid_pos value
  have below := Real.sigmoid_lt_one value
  have bound := Real.abs_tanh_lt_one (value / 6)
  rw [boundedSilu, abs_mul, abs_mul, abs_of_pos positive, abs_of_pos (by norm_num : (0 : ℝ) < 6)]
  nlinarith [abs_nonneg (Real.tanh (value / 6))]

theorem boundedSilu_differentiable : Differentiable ℝ boundedSilu := by
  have hyperbolic : Differentiable ℝ Real.tanh := by
    have quotient : Real.tanh = fun value => Real.sinh value / Real.cosh value :=
      funext Real.tanh_eq_sinh_div_cosh
    rw [quotient]
    exact Real.differentiable_sinh.div Real.differentiable_cosh fun value => (Real.cosh_pos
      value).ne'
  exact ((hyperbolic.comp (differentiable_id.div_const 6)).const_mul 6).mul differentiable_sigmoid

end Transformer.CapriCenti.V5
