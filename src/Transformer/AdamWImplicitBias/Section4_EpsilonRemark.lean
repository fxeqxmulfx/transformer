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

/-- §4.1, after the remark on `ε`: with `|g_t| ≤ G`, so `v_t, v_1 ≤ G²`, the
logarithms in Lemma 4.2 for `v'_t = (√v_t + ε)²` are at most `2 ln((G + ε)/ε)`, logarithmic in
`1/ε`. The source has `v_t ≥ 0` as well; the bound does not need it. -/
theorem abs_log_ratio_le {G ε a b : ℝ} (hε : 0 < ε) (haG : a ≤ G ^ 2) (hbG : b ≤ G ^ 2)
    (hG : 0 ≤ G) :
    |log ((√a + ε) ^ 2 / (√b + ε) ^ 2)| ≤ 2 * log ((G + ε) / ε) := by
  have hp : ε ≤ √a + ε := by linarith [Real.sqrt_nonneg a]
  have hq : ε ≤ √b + ε := by linarith [Real.sqrt_nonneg b]
  have hpG : √a + ε ≤ G + ε := by linarith [Real.sqrt_le_sqrt haG, Real.sqrt_sq hG]
  have hqG : √b + ε ≤ G + ε := by linarith [Real.sqrt_le_sqrt hbG, Real.sqrt_sq hG]
  have hp0 : 0 < √a + ε := hε.trans_le hp
  have hq0 : 0 < √b + ε := hε.trans_le hq
  rw [Real.log_div (by positivity) (by positivity), Real.log_pow, Real.log_pow,
    Real.log_div (by linarith) hε.ne']
  have h1 := Real.log_le_log hp0 hpG
  have h2 := Real.log_le_log hε hp
  have h3 := Real.log_le_log hq0 hqG
  have h4 := Real.log_le_log hε hq
  push_cast
  rw [abs_le]
  constructor <;> linarith

example := abs_log_ratio_le (G := 1) (a := 1) (b := 0) one_pos (by norm_num)
  (by norm_num) zero_le_one

end Transformer.AdamWImplicitBias
