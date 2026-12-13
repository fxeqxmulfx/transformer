module

public import Transformer.AdamWImplicitBias.SectionA_RateLemma
public import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# §4.1 Moving averages behind Lemma 4.2

Xie and Li, arXiv:2404.04454, Appendix B.1: the steps of the proof of Lemma 4.2 that concern
one coordinate, for `t = n + 1`. Write `A_t = β₁^{t−1}v_0 + (1 − β₁)∑_{i=1}^{t−1}β₁^{i−1}v_{t−i}`
for the `β₁`-average of `v_0, …, v_{t−1}`.

* `sq_momentum_le`: if `v_t − β₂v_{t−1} ≥ (1 − β₂)g_t²` and `m_0² ≤ v_0`, then
  `(1 − β₂)m_t² ≤ (1 − β₁)v_t − (β₂ − β₁)A_t`. This is the source's bound by Cauchy–Schwarz
  and its first three lines of algebra, for one `t`, multiplied by `(1 − β₂)v_t`.
* `one_sub_div_le_log`: `1 − A_t/v_t ≤ β₁^{t−1} + (1 − β₁)∑_{i=1}^{t−1}β₁^{i−1}ln(v_t/v_{t−i})`,
  the fourth and fifth lines.
* `sum_triangle`, `sum_log_triangle`: the exchange of summation in the last two lines.
-/

@[expose] public section

noncomputable section

open Finset Real

namespace Transformer.AdamWImplicitBias

/-- Appendix B.1, per coordinate: with `0 ≤ β₁ ≤ 1`, `β₂ ≤ 1`, `m_0² ≤ v_0`,
`v_t − β₂v_{t−1} ≥ (1 − β₂)g_t²` and `m_t = β₁m_{t−1} + (1 − β₁)g_t`,
`(1 − β₂)m_{n+1}² ≤ (1 − β₁)v_{n+1} − (β₂ − β₁)(β₁^n v_0 + (1 − β₁)∑_{j<n}β₁^j v_{n−j})`. -/
theorem sq_momentum_le {β₁ β₂ : ℝ} {g m v : ℕ → ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1)
    (hβ₂ : β₂ ≤ 1) (hv : ∀ t, (1 - β₂) * g (t + 1) ^ 2 ≤ v (t + 1) - β₂ * v t)
    (hm0 : m 0 ^ 2 ≤ v 0) (hm : ∀ t, m (t + 1) = β₁ * m t + (1 - β₁) * g (t + 1)) (n : ℕ) :
    (1 - β₂) * m (n + 1) ^ 2 ≤ (1 - β₁) * v (n + 1) -
      (β₂ - β₁) * (β₁ ^ n * v 0 + (1 - β₁) * ∑ j ∈ range n, β₁ ^ j * v (n - j)) := by
  have h1β₂ : 0 ≤ 1 - β₂ := sub_nonneg.2 hβ₂
  have h1β₁ : 0 ≤ 1 - β₁ := sub_nonneg.2 hβ₁'
  have hc (t : ℕ) : (1 - β₂) * m (t + 1) ^ 2 ≤
      β₁ * ((1 - β₂) * m t ^ 2) + (1 - β₁) * ((1 - β₂) * g (t + 1) ^ 2) := by
    rw [hm t]
    nlinarith [mul_nonneg (mul_nonneg hβ₁ h1β₁) (mul_nonneg h1β₂ (sq_nonneg (m t - g (t + 1))))]
  induction n with
  | zero =>
    simp only [pow_zero, one_mul, range_zero, sum_empty, mul_zero, add_zero]
    nlinarith [hc 0, mul_le_mul_of_nonneg_left hm0 (mul_nonneg hβ₁ h1β₂),
      mul_le_mul_of_nonneg_left (hv 0) h1β₁]
  | succ n ih =>
    have hA : β₁ ^ (n + 1) * v 0 + (1 - β₁) * ∑ j ∈ range (n + 1), β₁ ^ j * v (n + 1 - j) =
        β₁ * (β₁ ^ n * v 0 + (1 - β₁) * ∑ j ∈ range n, β₁ ^ j * v (n - j)) +
          (1 - β₁) * v (n + 1) := by
      rw [sum_range_succ']
      simp only [Nat.add_sub_add_right, Nat.sub_zero, pow_zero, one_mul]
      have : ∑ i ∈ range n, β₁ ^ (i + 1) * v (n - i) =
          β₁ * ∑ i ∈ range n, β₁ ^ i * v (n - i) := by
        rw [mul_sum]
        exact sum_congr rfl fun i _ => by ring
      rw [this]
      ring
    rw [hA]
    nlinarith [hc (n + 1), mul_le_mul_of_nonneg_left ih hβ₁,
      mul_le_mul_of_nonneg_left (hv (n + 1)) h1β₁]

/-- Appendix B.1, fourth and fifth lines of the second chain, for `t = n + 1`: if `v_0 ≥ 0` and
`v_1, …, v_t > 0`, then `1 − (β₁^n v_0 + (1 − β₁)∑_{j<n}β₁^j v_{n−j})/v_t` is at most
`β₁^n + (1 − β₁)∑_{j<n}β₁^j ln(v_t/v_{n−j})`. -/
theorem one_sub_div_le_log {β₁ : ℝ} {v : ℕ → ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) (hv0 : 0 ≤ v 0)
    (hv : ∀ t, 0 < v (t + 1)) (n : ℕ) :
    1 - (β₁ ^ n * v 0 + (1 - β₁) * ∑ j ∈ range n, β₁ ^ j * v (n - j)) / v (n + 1) ≤
      β₁ ^ n + (1 - β₁) * ∑ j ∈ range n, β₁ ^ j * log (v (n + 1) / v (n - j)) := by
  have hvt := hv n
  have hterm : ∀ j ∈ range n, β₁ ^ j - β₁ ^ j * v (n - j) / v (n + 1) ≤
      β₁ ^ j * log (v (n + 1) / v (n - j)) := by
    intro j hj
    have hpos : 0 < v (n - j) := by
      obtain ⟨k, hk⟩ : ∃ k, n - j = k + 1 := ⟨n - j - 1, by have := mem_range.1 hj; omega⟩
      rw [hk]
      exact hv k
    have := Real.one_sub_inv_le_log_of_pos (div_pos hvt hpos)
    rw [inv_div] at this
    have := mul_le_mul_of_nonneg_left this (pow_nonneg hβ₁ j)
    rwa [mul_sub, mul_one, ← mul_div_assoc] at this
  have hsum := sum_le_sum hterm
  rw [sum_sub_distrib, ← sum_div] at hsum
  have hgeom := mul_neg_geom_sum β₁ n
  have h0 : 0 ≤ β₁ ^ n * v 0 / v (n + 1) := div_nonneg (mul_nonneg (pow_nonneg hβ₁ n) hv0) hvt.le
  have e : (β₁ ^ n * v 0 + (1 - β₁) * ∑ j ∈ range n, β₁ ^ j * v (n - j)) / v (n + 1) =
      β₁ ^ n * v 0 / v (n + 1) + (1 - β₁) * ((∑ j ∈ range n, β₁ ^ j * v (n - j)) / v (n + 1)) := by
    ring
  rw [e]
  nlinarith [mul_le_mul_of_nonneg_left hsum (sub_nonneg.2 hβ₁')]

/-- The exchange of summation in the last two lines of Appendix B.1:
`∑_{t=1}^T η_t ∑_{j<t−1} b_j ℓ_{t−1−j} = ∑_{s=1}^T (∑_{i=1}^{T−s} η_{s+i}b_{i−1}) ℓ_s`. -/
theorem sum_triangle (η b ℓ : ℕ → ℝ) (T : ℕ) :
    ∑ t ∈ Icc 1 T, η t * ∑ j ∈ range (t - 1), b j * ℓ (t - 1 - j) =
      ∑ s ∈ Icc 1 T, (∑ i ∈ Icc 1 (T - s), η (s + i) * b (i - 1)) * ℓ s := by
  simp only [mul_sum, sum_mul]
  rw [sum_sigma', sum_sigma']
  refine sum_nbij' (fun p => ⟨p.1 - 1 - p.2, p.2 + 1⟩) (fun p => ⟨p.1 + p.2, p.2 - 1⟩)
    ?_ ?_ ?_ ?_ ?_
  · rintro ⟨t, j⟩ h
    simp only [mem_sigma, mem_Icc, mem_range] at h ⊢
    omega
  · rintro ⟨s, i⟩ h
    simp only [mem_sigma, mem_Icc, mem_range] at h ⊢
    omega
  · rintro ⟨t, j⟩ h
    simp only [mem_sigma, mem_Icc, mem_range, Sigma.mk.injEq] at h ⊢
    exact ⟨by omega, heq_of_eq (by omega)⟩
  · rintro ⟨s, i⟩ h
    simp only [mem_sigma, mem_Icc, Sigma.mk.injEq] at h ⊢
    exact ⟨by omega, heq_of_eq (by omega)⟩
  · rintro ⟨t, j⟩ h
    simp only [mem_sigma, mem_Icc, mem_range] at h
    simp only [Nat.add_sub_cancel, show t - 1 - j + (j + 1) = t by omega]
    ring
/-- The last two lines of Appendix B.1: for `β₁ ≠ 1` and `v_1, v_2, … > 0`,
`∑_{t=1}^T η_t ∑_{i=1}^{t−1} β₁^{i−1} ln(v_t/v_{t−i})` equals
`∑_{t=2}^T (η_t(1 − β₁^{t−1})/(1 − β₁) − ∑_{i=1}^{T−t} η_{t+i}β₁^{i−1}) ln(v_t/v_1)`. -/
theorem sum_log_triangle {β₁ : ℝ} {η v : ℕ → ℝ} (hβ₁ : β₁ ≠ 1) (hv : ∀ t, 0 < v (t + 1))
    (T : ℕ) :
    ∑ t ∈ Icc 1 T, η t * ∑ j ∈ range (t - 1), β₁ ^ j * log (v t / v (t - 1 - j)) =
      ∑ t ∈ Icc 2 T, (η t * (1 - β₁ ^ (t - 1)) / (1 - β₁) -
        ∑ i ∈ Icc 1 (T - t), η (t + i) * β₁ ^ (i - 1)) * log (v t / v 1) := by
  have hne (s : ℕ) (hs : 1 ≤ s) : v s ≠ 0 := by
    obtain ⟨k, rfl⟩ : ∃ k, s = k + 1 := ⟨s - 1, by omega⟩
    exact (hv k).ne'
  have hsplit : ∀ t ∈ Icc 1 T,
      η t * ∑ j ∈ range (t - 1), β₁ ^ j * log (v t / v (t - 1 - j)) =
        η t * (1 - β₁ ^ (t - 1)) / (1 - β₁) * log (v t / v 1) -
          η t * ∑ j ∈ range (t - 1), β₁ ^ j * log (v (t - 1 - j) / v 1) := by
    intro t ht
    have ht1 := (mem_Icc.1 ht).1
    have hg : ∑ j ∈ range (t - 1), β₁ ^ j = (1 - β₁ ^ (t - 1)) / (1 - β₁) := by
      rw [eq_div_iff (sub_ne_zero.2 hβ₁.symm), mul_comm]
      exact mul_neg_geom_sum β₁ (t - 1)
    have hl : ∀ j ∈ range (t - 1), β₁ ^ j * log (v t / v (t - 1 - j)) =
        β₁ ^ j * log (v t / v 1) - β₁ ^ j * log (v (t - 1 - j) / v 1) := by
      intro j hj
      have := mem_range.1 hj
      rw [Real.log_div (hne t ht1) (hne _ (by omega)), Real.log_div (hne t ht1) (hne 1 le_rfl),
        Real.log_div (hne _ (by omega)) (hne 1 le_rfl)]
      ring
    rw [sum_congr rfl hl, sum_sub_distrib, ← sum_mul, hg]
    ring
  rw [sum_congr rfl hsplit, sum_sub_distrib,
    sum_triangle η (fun j => β₁ ^ j) (fun s => log (v s / v 1)) T, ← sum_sub_distrib]
  refine (sum_subset (Icc_subset_Icc_left one_le_two) fun t ht ht' => ?_).symm.trans
    (sum_congr rfl fun t _ => by ring)
  have : t = 1 := by
    simp only [mem_Icc] at ht ht'
    omega
  subst this
  simp [div_self (hne 1 le_rfl)]


example := sq_momentum_le (β₁ := 1 / 2) (β₂ := 1 / 2) (g := fun _ => 0) (m := fun _ => 0)
  (v := fun _ => 1) (by norm_num) (by norm_num) (by norm_num) (fun _ => by norm_num) (by simp)
  (fun _ => by norm_num) 3

example := one_sub_div_le_log (β₁ := 1 / 2) (v := fun _ => 1) (by norm_num) (by norm_num)
  zero_le_one (fun _ => one_pos) 3

example := sum_log_triangle (β₁ := 1 / 2) (η := fun _ => 1) (v := fun _ => 1) (by norm_num)
  (fun _ => one_pos) 3

end Transformer.AdamWImplicitBias
