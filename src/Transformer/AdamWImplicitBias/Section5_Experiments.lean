module

public import Transformer.AdamWImplicitBias.Section3_SyntheticExample

/-!
# §5 The hyperparameters of the experiments

Xie and Li, arXiv:2404.04454, §5. The measurements themselves are not formalized; what is
checked is the arithmetic the text and the caption of Figure 1 rest on.

* §5.1 trains with `η = √10·10⁻³` and `λ ∈ {1, 2}`. For the default `β₁ = 0.9`, `β₂ = 0.999`,
  "`1 − β₂ < λη < 1 − β₁`" (`default_betas`). For `β₁ = 0.9`, `β₂ = 0.95`, the caption's
  "`λη ≪ 1 − β₂ < 1 − β₁`" holds with a factor above `7` (`small_rate_betas`).
* §5.2 takes `x* ∈ ℝ^100` with `‖x*‖_∞ ≤ 1`, whose `ℓ2` norm "can be as large as `10`"
  (`isGreatest_norm_l2_hundred`).
-/

@[expose] public section

noncomputable section

open Real

namespace Transformer.AdamWImplicitBias

theorem three_point_one_six_lt_sqrt_ten : (3.16 : ℝ) < √10 :=
  (Real.lt_sqrt (by norm_num)).2 (by norm_num)

theorem sqrt_ten_lt_three_point_one_seven : √10 < (3.17 : ℝ) :=
  (Real.sqrt_lt' (by norm_num)).2 (by norm_num)

/-- §5.1 and Figure 1: with `η = √10·10⁻³`, `λ ∈ {1, 2}` and the default `β₁ = 0.9`,
`β₂ = 0.999`, `1 − β₂ < λη < 1 − β₁`. -/
theorem default_betas {decay : ℝ} (h : decay = 1 ∨ decay = 2) :
    1 - 0.999 < decay * (√10 / 1000) ∧ decay * (√10 / 1000) < 1 - 0.9 := by
  have h1 := three_point_one_six_lt_sqrt_ten
  have h2 := sqrt_ten_lt_three_point_one_seven
  rcases h with rfl | rfl <;> constructor <;> nlinarith

example := default_betas (decay := 2) (Or.inr rfl)

/-- §5.1 and Figure 1: with `η = √10·10⁻³`, `λ ∈ {1, 2}`, `β₁ = 0.9` and `β₂ = 0.95`,
`7λη < 1 − β₂ < 1 − β₁`. -/
theorem small_rate_betas {decay : ℝ} (h : decay = 1 ∨ decay = 2) :
    7 * (decay * (√10 / 1000)) < 1 - 0.95 ∧ (1 - 0.95 : ℝ) < 1 - 0.9 := by
  have h2 := sqrt_ten_lt_three_point_one_seven
  rcases h with rfl | rfl <;> constructor <;> nlinarith

example := small_rate_betas (decay := 1) (Or.inl rfl)

/-- §5.2: over the unit `ℓ∞` ball of `ℝ^100`, the largest `ℓ2` norm is `10`. -/
theorem isGreatest_norm_l2_hundred :
    IsGreatest {r : ℝ | ∃ xstar : Fin 100 → ℝ, ‖xstar‖ ≤ 1 ∧
      r = ‖(WithLp.toLp 2 xstar : EuclideanSpace ℝ (Fin 100))‖} 10 := by
  have h : √(100 : ℝ) = 10 := by
    rw [show (100 : ℝ) = 10 ^ 2 by norm_num]
    exact Real.sqrt_sq (by norm_num)
  simpa [h] using isGreatest_norm_l2 100

end Transformer.AdamWImplicitBias
