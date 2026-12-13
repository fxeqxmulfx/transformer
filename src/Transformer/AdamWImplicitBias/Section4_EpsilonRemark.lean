module

public import Transformer.AdamWImplicitBias.Section4_UpdateBound
public import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# §4.1 The remark on `ε` after Lemma 4.2

Xie and Li, arXiv:2404.04454, §4.1, the paragraph on adding `ε` to `√v_t`.

* With `ε` added to `√v_t`, `v'_t = (√v_t + ε)²` still satisfies the hypothesis
  `v'_t − β₂v'_{t−1} ≥ (1 − β₂)g_t²` of Lemma 4.2 (`sq_add_sub_le`). The middle line of the
  source's chain reads `= (1 − β₂)g_t² + 2ε(√(β₂²v_{t−1} + (1 − β₂)g_t²) − √(β₂²v_{t−1}))`; the
  first `β₂²` should be `β₂` and the `=` a `≥`. The conclusion holds.
* With gradients bounded by `G`, `|ln(v'_t/v'_1)| ≤ 2 ln((G + ε)/ε)`, logarithmic in `1/ε`
  (`abs_log_ratio_le`).
-/

@[expose] public section

noncomputable section

open Real

namespace Transformer.AdamWImplicitBias

/-- §4.1, the remark on `ε`: with `v_t = β₂v_{t−1} + (1 − β₂)g_t²` as in Algorithm 1,
`(√v_t + ε)² − β₂(√v_{t−1} + ε)² ≥ (1 − β₂)g_t²` for `ε ≥ 0`. -/
theorem sq_add_sub_le {β₂ v₀ g ε : ℝ} (hβ₀ : 0 ≤ β₂) (hβ₁ : β₂ ≤ 1) (hv₀ : 0 ≤ v₀)
    (hε : 0 ≤ ε) :
    (1 - β₂) * g ^ 2 ≤
      (√(β₂ * v₀ + (1 - β₂) * g ^ 2) + ε) ^ 2 - β₂ * (√v₀ + ε) ^ 2 := by
  have hnn : 0 ≤ β₂ * v₀ + (1 - β₂) * g ^ 2 := by
    have := sq_nonneg g
    nlinarith [mul_nonneg hβ₀ hv₀, mul_nonneg (sub_nonneg.2 hβ₁) this]
  have h1 : β₂ * √v₀ ≤ √(β₂ * v₀ + (1 - β₂) * g ^ 2) := by
    rw [Real.le_sqrt (mul_nonneg hβ₀ (Real.sqrt_nonneg _)) hnn, mul_pow, Real.sq_sqrt hv₀]
    nlinarith [mul_le_mul_of_nonneg_right (pow_le_of_le_one hβ₀ hβ₁ two_ne_zero) hv₀,
      sq_nonneg g, sub_nonneg.2 hβ₁, pow_le_of_le_one hβ₀ hβ₁ two_ne_zero]
  have h2 := Real.sq_sqrt hnn
  have h3 := Real.sq_sqrt hv₀
  nlinarith [mul_nonneg hε (sub_nonneg.2 h1), mul_nonneg (sq_nonneg ε) (sub_nonneg.2 hβ₁)]

example := sq_add_sub_le (β₂ := 1 / 2) (v₀ := 1) (g := 1) (ε := 1) (by norm_num) (by norm_num)
  zero_le_one zero_le_one

/-- §4.1, after the remark on `ε`: with `|g_t| ≤ G`, both `v_t` and `v_1` in `[0, G²]`, the
logarithms in Lemma 4.2 for `v'_t = (√v_t + ε)²` are at most `2 ln((G + ε)/ε)`, logarithmic in
`1/ε`. -/
theorem abs_log_ratio_le {G ε a b : ℝ} (hε : 0 < ε) (ha : 0 ≤ a) (haG : a ≤ G ^ 2)
    (hb : 0 ≤ b) (hbG : b ≤ G ^ 2) (hG : 0 ≤ G) :
    |log ((√a + ε) ^ 2 / (√b + ε) ^ 2)| ≤ 2 * log ((G + ε) / ε) := by
  sorry

example := abs_log_ratio_le (G := 1) (a := 1) (b := 0) one_pos zero_le_one (by norm_num)
  le_rfl (by norm_num) zero_le_one

end Transformer.AdamWImplicitBias
