module

public import Transformer.AdamWImplicitBias.Section4_Algorithm
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# §4.1 The average update size of Adam

Xie and Li, arXiv:2404.04454, §4.1, with the proof of Appendix B.1, on scalar sequences.

* Lemma 4.2 (`abs_weighted_sum_le`) bounds `|∑_{t=1}^T η_tΔ_t| / ∑_{t=1}^T η_t` by
  `averageUpdateBound`. The source says "for any coefficients `η_t`"; the proof applies
  Cauchy–Schwarz with the weights `η_t`, and the claim fails for signed coefficients
  (`not_abs_weighted_sum_le`). It is stated for `η_t ≥ 0`, and for `0 ≤ β₁`, which
  Algorithm 1 assumes (`β₁ > 0`) and the proof uses for the weights `β₁^i`.
* For `β₁ = β₂`, `|Δ_t| ≤ 1` (`abs_div_sqrt_le_one`).
* With `ε` added to `√v_t`, `v'_t = (√v_t + ε)²` still satisfies the hypothesis
  `v'_t − β₂v'_{t−1} ≥ (1 − β₂)g_t²` (`sq_add_sub_le`). The middle line of the source's chain
  reads `= (1 − β₂)g_t² + 2ε(√(β₂²v_{t−1} + (1 − β₂)g_t²) − √(β₂²v_{t−1}))`; the first `β₂²`
  should be `β₂` and the `=` a `≥`. The conclusion holds.
* With gradients bounded by `G`, `|ln(v'_t/v'_1)| ≤ 2 ln((G + ε)/ε)`, logarithmic in `1/ε`
  (`abs_log_ratio_le`).
-/

@[expose] public section

noncomputable section

open Finset Real

namespace Transformer.AdamWImplicitBias

/-- The right side of eq. (4), Lemma 4.2:
`(1 + (β₂ − β₁)/(1 − β₂) · ∑_{t=1}^T η_tβ₁^{t−1} / ∑_{t=1}^T η_t
  + (β₂ − β₁)(1 − β₁)/((1 − β₂)∑_{t=1}^T η_t)
    · ∑_{t=2}^T (η_t(1 − β₁^{t−1})/(1 − β₁) − ∑_{i=1}^{T−t} η_{t+i}β₁^{i−1}) ln(v_t/v_1))^{1/2}`. -/
def averageUpdateBound (β₁ β₂ : ℝ) (η v : ℕ → ℝ) (T : ℕ) : ℝ :=
  √(1 + (β₂ - β₁) / (1 - β₂) * (∑ t ∈ Icc 1 T, η t * β₁ ^ (t - 1)) / ∑ t ∈ Icc 1 T, η t +
    (β₂ - β₁) * (1 - β₁) / ((1 - β₂) * ∑ t ∈ Icc 1 T, η t) *
      ∑ t ∈ Icc 2 T, (η t * (1 - β₁ ^ (t - 1)) / (1 - β₁) -
        ∑ i ∈ Icc 1 (T - t), η (t + i) * β₁ ^ (i - 1)) * log (v t / v 1))

/-- Lemma 4.2: for `0 ≤ β₁ ≤ β₂ < 1`, `v_0 ≥ 0`, `v_1 > 0`,
`v_t − β₂v_{t−1} ≥ (1 − β₂)g_t²`, `|m_0| ≤ √v_0`, `m_t = β₁m_{t−1} + (1 − β₁)g_t` and
`Δ_t = m_t/√v_t`, every `T` and nonnegative `η_t` have
`|∑_{t=1}^T η_tΔ_t| / ∑_{t=1}^T η_t ≤ averageUpdateBound β₁ β₂ η v T`. -/
theorem abs_weighted_sum_le {β₁ β₂ : ℝ} {g m v η : ℕ → ℝ} (hβ₁ : 0 ≤ β₁) (hβ : β₁ ≤ β₂)
    (hβ₂ : β₂ < 1) (hv0 : 0 ≤ v 0) (hv1 : 0 < v 1)
    (hv : ∀ t, (1 - β₂) * g (t + 1) ^ 2 ≤ v (t + 1) - β₂ * v t) (hm0 : |m 0| ≤ √(v 0))
    (hm : ∀ t, m (t + 1) = β₁ * m t + (1 - β₁) * g (t + 1)) (hη : ∀ t, 0 ≤ η (t + 1))
    (T : ℕ) :
    |∑ t ∈ Icc 1 T, η t * (m t / √(v t))| / ∑ t ∈ Icc 1 T, η t ≤
      averageUpdateBound β₁ β₂ η v T := by
  sorry

example := abs_weighted_sum_le (β₁ := 0) (β₂ := 0) (g := fun _ => 0) (m := fun _ => 0)
  (v := fun _ => 1) (η := fun _ => 1) le_rfl le_rfl zero_lt_one zero_le_one zero_lt_one
  (fun _ => by norm_num) (by simp) (fun _ => by simp) (fun _ => zero_le_one) 3

/-- Lemma 4.2 fails for signed coefficients: with `β₁ = β₂ = 0`, `g = (1, −1)`, `v_t = 1`,
`η = (1, −1/2)` and `T = 2`, the left side is `3` and the bound `1`. -/
theorem not_abs_weighted_sum_le :
    ∃ g m v η : ℕ → ℝ, (∀ t, (1 - 0) * g (t + 1) ^ 2 ≤ v (t + 1) - 0 * v t) ∧
      0 ≤ v 0 ∧ 0 < v 1 ∧ |m 0| ≤ √(v 0) ∧ (∀ t, m (t + 1) = 0 * m t + (1 - 0) * g (t + 1)) ∧
      averageUpdateBound 0 0 η v 2 <
        |∑ t ∈ Icc 1 2, η t * (m t / √(v t))| / ∑ t ∈ Icc 1 2, η t := by
  refine ⟨fun t => if t = 2 then -1 else if t = 1 then 1 else 0,
    fun t => if t = 2 then -1 else if t = 1 then 1 else 0, fun t => if t = 0 then 0 else 1,
    fun t => if t = 2 then -1 / 2 else 1, fun t => ?_, le_rfl, by simp, by simp,
    fun t => by simp, ?_⟩
  · rcases t with _ | _ | t <;> simp
  · simp [averageUpdateBound, Finset.sum_Icc_succ_top]
    norm_num

/-- Lemma 4.2, `β₁ = β₂`: then `|Δ_t| ≤ 1` for every `t`, since `m_t² ≤ v_t`. -/
theorem abs_div_sqrt_le_one {β : ℝ} {g m v : ℕ → ℝ} (hβ₀ : 0 ≤ β) (hβ₁ : β ≤ 1)
    (hv0 : 0 ≤ v 0) (hv : ∀ t, (1 - β) * g (t + 1) ^ 2 ≤ v (t + 1) - β * v t)
    (hm0 : |m 0| ≤ √(v 0)) (hm : ∀ t, m (t + 1) = β * m t + (1 - β) * g (t + 1)) (t : ℕ) :
    |m t / √(v t)| ≤ 1 := by
  have key : ∀ t, m t ^ 2 ≤ v t := by
    intro t
    induction t with
    | zero => simpa [sq_abs, Real.sq_sqrt hv0] using pow_le_pow_left₀ (abs_nonneg _) hm0 2
    | succ t ih =>
      rw [hm t]
      have hc : (β * m t + (1 - β) * g (t + 1)) ^ 2 ≤ β * m t ^ 2 + (1 - β) * g (t + 1) ^ 2 := by
        nlinarith [sq_nonneg (m t - g (t + 1)), mul_nonneg hβ₀ (sub_nonneg.2 hβ₁)]
      nlinarith [hv t]
  rw [abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
  rcases (Real.sqrt_nonneg (v t)).eq_or_lt with h | h
  · rw [← h, div_zero]
    exact zero_le_one
  · rw [div_le_one h, ← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt (key t)

example := abs_div_sqrt_le_one (β := 1 / 2) (g := fun _ => 0) (m := fun _ => 0)
  (v := fun _ => 1) (by norm_num) (by norm_num) zero_le_one (fun _ => by norm_num) (by simp)
  (fun _ => by norm_num) 5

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
