module

public import Transformer.Grokking.AdamW.PeriodicWindowDerivative

/-!
# Norm bounds for variance derivatives

Source: `review/flat_spectrum.md`, *A finite-history bound for the cycle Jacobian*.
Cauchy–Schwarz controls the gradient-weighted derivative sum by the
variance root times a common input derivative bound.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset

variable {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- A weighted variance derivative is bounded by twice the variance
root times a common input derivative bound. The weight mass can be
one for a periodic moment or less than one for a finite window. -/
theorem norm_weightedVarianceDerivative_le {I : Type*} (S : Finset I)
    (weight g : I → ℝ) (G : I → F) {L : ℝ} (hL₀ : 0 ≤ L)
    (hw : ∀ k ∈ S, 0 ≤ weight k) (hmass : ∑ k ∈ S, weight k ≤ 1)
    (hL : ∀ k ∈ S, ‖G k‖ ≤ L) :
    ‖∑ k ∈ S, weight k • ((2 * g k) • G k)‖ ≤
      2 * Real.sqrt (∑ k ∈ S, weight k * g k ^ 2) * L := by
  let f (k : I) := Real.sqrt (weight k) * |g k|
  let a (k : I) := Real.sqrt (weight k)
  have hf : (∑ k ∈ S, f k ^ 2) = ∑ k ∈ S, weight k * g k ^ 2 := by
    apply sum_congr rfl
    intro k hk
    simp only [f, mul_pow, Real.sq_sqrt (hw k hk), sq_abs]
  have ha : (∑ k ∈ S, a k ^ 2) = ∑ k ∈ S, weight k := by
    exact sum_congr rfl fun k hk => Real.sq_sqrt (hw k hk)
  have hprod : (∑ k ∈ S, f k * a k) = ∑ k ∈ S, weight k * |g k| := by
    apply sum_congr rfl
    intro k hk
    dsimp only [f, a]
    rw [show Real.sqrt (weight k) * |g k| * Real.sqrt (weight k) =
      Real.sqrt (weight k) ^ 2 * |g k| by ring, Real.sq_sqrt (hw k hk)]
  have hsum : (∑ k ∈ S, weight k * |g k|) ≤ Real.sqrt (∑ k ∈ S, weight k * g k ^ 2) := by
    have hc := Real.sum_mul_le_sqrt_mul_sqrt S f a
    rw [hprod, hf, ha] at hc
    exact hc.trans (by simpa only [Real.sqrt_one, mul_one] using
      mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hmass) (Real.sqrt_nonneg _))
  calc
    _ ≤ ∑ k ∈ S, ‖weight k • ((2 * g k) • G k)‖ := norm_sum_le _ _
    _ ≤ ∑ k ∈ S, (2 * L) * (weight k * |g k|) := by
      apply sum_le_sum
      intro k hk
      rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (hw k hk),
        abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
      have h := mul_le_mul_of_nonneg_left (hL k hk) (mul_nonneg (hw k hk) (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) (abs_nonneg (g k))))
      nlinarith only [h]
    _ ≤ _ := by
      rw [← mul_sum]
      exact (mul_le_mul_of_nonneg_left hsum (by positivity)).trans_eq (by ring)

/-- The total coefficient of the inputs in a window is at most one. -/
theorem sum_windowMomentWeight_le_one {beta : ℝ} (hb : 0 ≤ beta) (length : ℕ) :
    (∑ k ∈ range length, (1 - beta) * beta ^ (length - 1 - k)) ≤ 1 := by
  have he := momentAt_eq_input_sum beta (fun _ => 1) 0 length
  rw [moment_constant, mul_zero, zero_add, mul_one] at he
  simp only [zero_add, mul_one] at he
  rw [← he]
  exact sub_le_self _ (pow_nonneg hb _)

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- A finite window's first-moment derivative obeys the same input
norm bound as the periodic first moment. -/
theorem norm_windowMomentDerivative_le {beta L : ℝ} (hb : 0 ≤ beta) (hb' : beta ≤ 1)
    (hL₀ : 0 ≤ L) (G : ℕ → E →L[ℝ] ℝ) (hL : ∀ k, ‖G k‖ ≤ L) (start length : ℕ) :
    ‖windowMomentDerivative beta G start length‖ ≤ L := by
  let b (k : ℕ) := (1 - beta) * beta ^ (length - 1 - k)
  change ‖∑ k ∈ range length, b k • G (start + k)‖ ≤ L
  calc
    _ ≤ ∑ k ∈ range length, ‖b k • G (start + k)‖ := norm_sum_le _ _
    _ ≤ ∑ k ∈ range length, b k * L := by
      apply sum_le_sum
      intro k _
      have h : 0 ≤ b k := mul_nonneg (sub_nonneg.mpr hb') (pow_nonneg hb _)
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg h]
      exact mul_le_mul_of_nonneg_left (hL (start + k)) h
    _ ≤ L := by
      rw [← sum_mul]
      exact (mul_le_mul_of_nonneg_right (sum_windowMomentWeight_le_one hb length) hL₀).trans_eq (one_mul _)

end Transformer.Grokking.AdamW
