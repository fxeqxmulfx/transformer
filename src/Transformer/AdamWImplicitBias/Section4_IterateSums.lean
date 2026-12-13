module

public import Transformer.AdamWImplicitBias.SectionA_RateLemma

/-!
# §4.1 Geometric sums behind Lemma 4.3

Xie and Li, arXiv:2404.04454, Appendix B.4, for a constant learning rate `η` and `r = 1 − λη`:

* `iterate_eq_sum`: `x_T = r^T x_0 − ∑_{t=1}^T η r^{T−t}Δ_t` for `x_t = r x_{t−1} − ηΔ_t`;
* `one_sub_mul_sum_pow`, `sub_mul_sum_pow_mul_pow`: the sums `∑_{t=1}^T r^{T−t}` and
  `∑_{t=1}^T r^{T−t}β₁^{t−1}` of the source, in closed form;
* `sum_abs_coeff_le`: with the weights `η_t = η r^{T−t}`, the coefficients `α_t` of Lemma 4.2
  have `∑_{t=2}^T |α_t| ≤ 2η/((1 − β₁)|r − β₁|)`, the source's bound on the last term.
-/

@[expose] public section

noncomputable section

open Finset

namespace Transformer.AdamWImplicitBias

/-- Appendix B.4: `x_T = r^T x_0 − ∑_{t=1}^T η r^{T−t}Δ_t` for `x_t = r x_{t−1} − ηΔ_t`. -/
theorem iterate_eq_sum {r η : ℝ} {y Δ : ℕ → ℝ} (hy : ∀ t, y (t + 1) = r * y t - η * Δ (t + 1))
    (T : ℕ) : y T = r ^ T * y 0 - ∑ t ∈ Icc 1 T, η * r ^ (T - t) * Δ t := by
  induction T with
  | zero => simp
  | succ T ih =>
    have h : ∑ t ∈ Icc 1 T, η * r ^ (T + 1 - t) * Δ t =
        r * ∑ t ∈ Icc 1 T, η * r ^ (T - t) * Δ t := by
      rw [mul_sum]
      refine sum_congr rfl fun t ht => ?_
      rw [show T + 1 - t = T - t + 1 by have := (mem_Icc.1 ht).2; omega, pow_succ]
      ring
    rw [hy, ih, sum_Icc_succ_top (by omega), h, Nat.sub_self, pow_zero, pow_succ]
    ring

/-- `(1 − r)∑_{t=1}^T r^{T−t} = 1 − r^T`. -/
theorem one_sub_mul_sum_pow (r : ℝ) (T : ℕ) :
    (1 - r) * ∑ t ∈ Icc 1 T, r ^ (T - t) = 1 - r ^ T := by
  rw [sum_Icc_one_eq_sum_range]
  have : ∑ t ∈ range T, r ^ (T - (t + 1)) = ∑ t ∈ range T, r ^ (T - 1 - t) :=
    sum_congr rfl fun t _ => by rw [show T - (t + 1) = T - 1 - t by omega]
  rw [this, sum_range_reflect (fun t => r ^ t) T, mul_neg_geom_sum]

/-- `(r − β)∑_{t=1}^T r^{T−t}β^{t−1} = r^T − β^T`. -/
theorem sub_mul_sum_pow_mul_pow (r β : ℝ) (T : ℕ) :
    (r - β) * ∑ t ∈ Icc 1 T, r ^ (T - t) * β ^ (t - 1) = r ^ T - β ^ T := by
  rw [sum_Icc_one_eq_sum_range]
  have : ∑ t ∈ range T, r ^ (T - (t + 1)) * β ^ (t + 1 - 1) =
      ∑ t ∈ range T, β ^ t * r ^ (T - 1 - t) :=
    sum_congr rfl fun t _ => by rw [show T - (t + 1) = T - 1 - t by omega, Nat.add_sub_cancel,
      mul_comm]
  rw [this, mul_comm, show r - β = -(β - r) by ring, mul_neg, geom_sum₂_mul]
  ring

/-- `∑_{t=2}^{N+1} f_t = ∑_{k<N} f_{k+2}`. -/
theorem sum_Icc_two {M : Type*} [AddCommMonoid M] (f : ℕ → M) (N : ℕ) :
    ∑ t ∈ Icc 2 (N + 1), f t = ∑ k ∈ range N, f (k + 2) := by
  induction N with
  | zero => simp
  | succ N ih => rw [sum_Icc_succ_top (by omega), ih, sum_range_succ]

/-- Appendix B.4: with `η_t = η r^{T−t}`, `T = N + 1`, `0 ≤ r ≤ 1`, `0 ≤ β₁ < 1` and `r ≠ β₁`,
the coefficients `α_t = η_t(1 − β₁^{t−1})/(1 − β₁) − ∑_{i=1}^{T−t} η_{t+i}β₁^{i−1}` of Lemma 4.2
have `∑_{t=2}^T |α_t| ≤ 2η/((1 − β₁)|r − β₁|)`. -/
theorem sum_abs_coeff_le {β₁ r η : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hr : 0 ≤ r) (hr' : r ≤ 1)
    (hne : r - β₁ ≠ 0) (hη : 0 ≤ η) (N : ℕ) :
    ∑ t ∈ Icc 2 (N + 1), |η * r ^ (N + 1 - t) * (1 - β₁ ^ (t - 1)) / (1 - β₁) -
      ∑ i ∈ Icc 1 (N + 1 - t), η * r ^ (N + 1 - (t + i)) * β₁ ^ (i - 1)| ≤
      2 * η / ((1 - β₁) * |r - β₁|) := by
  have h1β : 0 < 1 - β₁ := sub_pos.2 hβ₁'
  have hD : 0 < (1 - β₁) * |r - β₁| := mul_pos h1β (abs_pos.2 hne)
  set B : ℕ → ℝ := fun k => (1 - r) * r ^ (N - 1 - k) +
    β₁ * |r - β₁| * (β₁ ^ k * r ^ (N - 1 - k)) + (1 - β₁) * β₁ ^ (N - 1 - k)
  have hterm : ∀ k ∈ range N, |η * r ^ (N + 1 - (k + 2)) * (1 - β₁ ^ (k + 2 - 1)) / (1 - β₁) -
      ∑ i ∈ Icc 1 (N + 1 - (k + 2)), η * r ^ (N + 1 - (k + 2 + i)) * β₁ ^ (i - 1)| ≤
        η * B k / ((1 - β₁) * |r - β₁|) := by
    intro k hk
    set n := N - 1 - k with hn
    have e1 : N + 1 - (k + 2) = n := by omega
    have e2 : k + 2 - 1 = k + 1 := by omega
    have hinner : ∑ i ∈ Icc 1 n, η * r ^ (N + 1 - (k + 2 + i)) * β₁ ^ (i - 1) =
        η * ∑ i ∈ range n, β₁ ^ i * r ^ (n - 1 - i) := by
      rw [sum_Icc_one_eq_sum_range, mul_sum]
      refine sum_congr rfl fun i _ => ?_
      rw [show N + 1 - (k + 2 + (i + 1)) = n - 1 - i by omega, Nat.add_sub_cancel]
      ring
    rw [e1, e2, hinner]
    set G := ∑ i ∈ range n, β₁ ^ i * r ^ (n - 1 - i)
    have hG := geom_sum₂_mul β₁ r n
    set α := η * r ^ n * (1 - β₁ ^ (k + 1)) / (1 - β₁) - η * G
    have key : α * ((1 - β₁) * (r - β₁)) =
        η * ((r - 1) * r ^ n + -(β₁ ^ (k + 1) * r ^ n) * (r - β₁) + (1 - β₁) * β₁ ^ n) := by
      have h1 : η * r ^ n * (1 - β₁ ^ (k + 1)) / (1 - β₁) * ((1 - β₁) * (r - β₁)) =
          η * r ^ n * (1 - β₁ ^ (k + 1)) * (r - β₁) := by
        field_simp
      simp only [α]
      rw [sub_mul, h1]
      linear_combination (η * (1 - β₁)) * hG
    have hE : |η * ((r - 1) * r ^ n + -(β₁ ^ (k + 1) * r ^ n) * (r - β₁) +
        (1 - β₁) * β₁ ^ n)| ≤ η * B k := by
      rw [abs_mul, abs_of_nonneg hη]
      refine mul_le_mul_of_nonneg_left ((abs_add_three _ _ _).trans (le_of_eq ?_)) hη
      rw [abs_mul, abs_mul, abs_mul, abs_neg, abs_mul, abs_of_nonpos (by linarith : r - 1 ≤ 0),
        abs_of_nonneg (pow_nonneg hr n), abs_of_nonneg (pow_nonneg hβ₁ _),
        abs_of_nonneg h1β.le, abs_of_nonneg (pow_nonneg hβ₁ n)]
      simp only [B, ← hn, pow_succ]
      ring
    rw [← key, abs_mul, abs_mul, abs_of_pos h1β, ← mul_assoc] at hE
    rw [le_div_iff₀ hD, ← mul_assoc]
    exact hE
  have hS1 : (1 - r) * ∑ k ∈ range N, r ^ (N - 1 - k) = 1 - r ^ N := by
    rw [sum_range_reflect (fun k => r ^ k) N, mul_neg_geom_sum]
  have hS3 : (1 - β₁) * ∑ k ∈ range N, β₁ ^ (N - 1 - k) = 1 - β₁ ^ N := by
    rw [sum_range_reflect (fun k => β₁ ^ k) N, mul_neg_geom_sum]
  have hS2 : |r - β₁| * ∑ k ∈ range N, β₁ ^ k * r ^ (N - 1 - k) ≤ β₁ ^ N + r ^ N := by
    have hnn : 0 ≤ ∑ k ∈ range N, β₁ ^ k * r ^ (N - 1 - k) :=
      sum_nonneg fun k _ => mul_nonneg (pow_nonneg hβ₁ k) (pow_nonneg hr _)
    rw [abs_sub_comm, ← abs_of_nonneg hnn, ← abs_mul, mul_comm, geom_sum₂_mul]
    refine (abs_sub _ _).trans (le_of_eq ?_)
    rw [abs_of_nonneg (pow_nonneg hβ₁ N), abs_of_nonneg (pow_nonneg hr N)]
  have hB : ∑ k ∈ range N, B k ≤ 2 := by
    simp only [B, sum_add_distrib, ← mul_sum]
    rw [hS1, hS3, mul_assoc]
    nlinarith [mul_le_mul_of_nonneg_left hS2 hβ₁, mul_nonneg h1β.le (pow_nonneg hr N),
      mul_nonneg h1β.le (pow_nonneg hβ₁ N)]
  rw [sum_Icc_two]
  calc _ ≤ ∑ k ∈ range N, η * B k / ((1 - β₁) * |r - β₁|) := sum_le_sum hterm
    _ = η * (∑ k ∈ range N, B k) / ((1 - β₁) * |r - β₁|) := by rw [mul_sum, sum_div]
    _ ≤ 2 * η / ((1 - β₁) * |r - β₁|) :=
        div_le_div_of_nonneg_right (by linarith [mul_le_mul_of_nonneg_left hB hη]) hD.le

example := iterate_eq_sum (r := 1 / 2) (η := 1) (y := fun _ => 0) (Δ := fun _ => 0)
  (fun _ => by ring) 3

example := sum_abs_coeff_le (β₁ := 1 / 2) (r := 1 / 4) (η := 1) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) zero_le_one 3

end Transformer.AdamWImplicitBias
