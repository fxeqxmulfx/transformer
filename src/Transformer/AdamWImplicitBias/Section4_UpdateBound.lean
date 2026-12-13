module

public import Transformer.AdamWImplicitBias.Section4_Algorithm
public import Transformer.AdamWImplicitBias.Section4_MomentumEMA
public import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# §4.1 The average update size of Adam

Xie and Li, arXiv:2404.04454, §4.1, with the proof of Appendix B.1, on scalar sequences.

* Lemma 4.2 (`abs_weighted_sum_le`) bounds `|∑_{t=1}^T η_tΔ_t| / ∑_{t=1}^T η_t` by
  `averageUpdateBound`. The source says "for any coefficients `η_t`"; the proof applies
  Cauchy–Schwarz with the weights `η_t`, and the claim fails for signed coefficients
  (`not_abs_weighted_sum_le`). It is stated for `η_t ≥ 0`, and for `0 ≤ β₁`, which
  Algorithm 1 assumes (`β₁ > 0`) and the proof uses for the weights `β₁^i`. The steps on one
  coordinate are in `Section4_MomentumEMA`.
* For `β₁ = β₂`, `|Δ_t| ≤ 1` (`abs_div_sqrt_le_one`).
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
  have hηI : ∀ t ∈ Icc 1 T, 0 ≤ η t := fun t ht => by
    obtain ⟨k, rfl⟩ : ∃ k, t = k + 1 := ⟨t - 1, by have := (mem_Icc.1 ht).1; omega⟩
    exact hη k
  have hS0 : 0 ≤ ∑ t ∈ Icc 1 T, η t := sum_nonneg hηI
  rcases hβ.eq_or_lt with rfl | hlt
  · have hb : averageUpdateBound β₁ β₁ η v T = 1 := by simp [averageUpdateBound]
    rw [hb]
    refine div_le_one_of_le₀ ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun t ht => ?_)) hS0
    rw [abs_mul, abs_of_nonneg (hηI t ht)]
    exact mul_le_of_le_one_right (hηI t ht) (abs_div_sqrt_le_one hβ₁ hβ₂.le hv0 hv hm0 hm t)
  have h1β₂ : 0 < 1 - β₂ := sub_pos.2 hβ₂
  have hvpos : ∀ t, 0 < v (t + 1) := by
    intro t
    induction t with
    | zero => exact hv1
    | succ t ih =>
      nlinarith [hv (t + 1), mul_nonneg h1β₂.le (sq_nonneg (g (t + 1 + 1))),
        mul_pos (hβ₁.trans_lt hlt) ih]
  have hm0' : m 0 ^ 2 ≤ v 0 := by
    simpa [sq_abs, Real.sq_sqrt hv0] using pow_le_pow_left₀ (abs_nonneg _) hm0 2
  -- The bound on `Δ_t² = m_t²/v_t` from the source's second chain, one `t` at a time.
  have hB : ∀ t ∈ Icc 1 T, (m t / √(v t)) ^ 2 ≤ 1 + (β₂ - β₁) / (1 - β₂) *
      (β₁ ^ (t - 1) + (1 - β₁) * ∑ j ∈ range (t - 1), β₁ ^ j * log (v t / v (t - 1 - j))) := by
    intro t ht
    obtain ⟨n, rfl⟩ : ∃ n, t = n + 1 := ⟨t - 1, by have := (mem_Icc.1 ht).1; omega⟩
    have h1 := sq_momentum_le hβ₁ (hβ.trans hβ₂.le) hβ₂.le hv hm0' hm n
    have h2 := one_sub_div_le_log hβ₁ (hβ.trans hβ₂.le) hv0 hvpos n
    have hvn := hvpos n
    simp only [Nat.add_sub_cancel]
    rw [div_pow, Real.sq_sqrt hvn.le, div_le_iff₀ hvn]
    generalize β₁ ^ n * v 0 + (1 - β₁) * ∑ j ∈ range n, β₁ ^ j * v (n - j) = A at h1 h2
    generalize β₁ ^ n + (1 - β₁) * ∑ j ∈ range n, β₁ ^ j * log (v (n + 1) / v (n - j)) = D
      at h2 ⊢
    have h2' : v (n + 1) - A ≤ D * v (n + 1) := by
      have := mul_le_mul_of_nonneg_right h2 hvn.le
      rwa [sub_mul, one_mul, div_mul_cancel₀ _ hvn.ne'] at this
    refine le_of_mul_le_mul_left ?_ h1β₂
    rw [show (1 - β₂) * ((1 + (β₂ - β₁) / (1 - β₂) * D) * v (n + 1)) =
      (1 - β₂) * v (n + 1) + (β₂ - β₁) * (D * v (n + 1)) by field_simp]
    nlinarith [mul_le_mul_of_nonneg_left h2' (sub_nonneg.2 hβ)]
  -- Cauchy–Schwarz with the weights `η_t`.
  have hCS := sum_sq_le_sum_mul_sum_of_sq_le_mul (Icc 1 T) (r := fun t => η t * (m t / √(v t)))
    hηI (fun t ht => mul_nonneg (hηI t ht) ((sq_nonneg _).trans (hB t ht))) fun t ht => by
      rw [mul_pow, ← mul_assoc, ← sq]
      exact mul_le_mul_of_nonneg_left (hB t ht) (sq_nonneg _)
  have hsum : ∑ t ∈ Icc 1 T, η t * (1 + (β₂ - β₁) / (1 - β₂) * (β₁ ^ (t - 1) +
      (1 - β₁) * ∑ j ∈ range (t - 1), β₁ ^ j * log (v t / v (t - 1 - j)))) =
      ∑ t ∈ Icc 1 T, η t + (β₂ - β₁) / (1 - β₂) * ∑ t ∈ Icc 1 T, η t * β₁ ^ (t - 1) +
        (β₂ - β₁) / (1 - β₂) * (1 - β₁) * ∑ t ∈ Icc 1 T,
          η t * ∑ j ∈ range (t - 1), β₁ ^ j * log (v t / v (t - 1 - j)) := by
    rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun t _ => by ring
  rw [hsum, sum_log_triangle (hβ.trans_lt hβ₂).ne hvpos] at hCS
  unfold averageUpdateBound
  generalize ∑ t ∈ Icc 1 T, η t * (m t / √(v t)) = X at hCS ⊢
  generalize ∑ t ∈ Icc 1 T, η t = S at hS0 hCS ⊢
  generalize ∑ t ∈ Icc 1 T, η t * β₁ ^ (t - 1) = P at hCS ⊢
  generalize ∑ t ∈ Icc 2 T, (η t * (1 - β₁ ^ (t - 1)) / (1 - β₁) -
    ∑ i ∈ Icc 1 (T - t), η (t + i) * β₁ ^ (i - 1)) * log (v t / v 1) = Q at hCS ⊢
  rcases hS0.eq_or_lt with rfl | hS
  · rw [div_zero]
    exact Real.sqrt_nonneg _
  refine Real.le_sqrt_of_sq_le ?_
  rw [div_pow, sq_abs, div_le_iff₀ (by positivity)]
  have : (1 + (β₂ - β₁) / (1 - β₂) * P / S + (β₂ - β₁) * (1 - β₁) / ((1 - β₂) * S) * Q) *
      S ^ 2 = S * (S + (β₂ - β₁) / (1 - β₂) * P + (β₂ - β₁) / (1 - β₂) * (1 - β₁) * Q) := by
    field_simp
  rw [this]
  exact hCS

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

end Transformer.AdamWImplicitBias
