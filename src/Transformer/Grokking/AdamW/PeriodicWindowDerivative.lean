module

public import Transformer.Grokking.AdamW.PeriodicMomentDerivative
public import Transformer.Grokking.AdamW.PeriodicWindowDirection

/-!
# Derivatives of short AdamW histories

Source: `review/flat_spectrum.md`, *A finite history for each selected phase*.
The old buffer and its derivative enter with the same memory power.
This yields bounds on both derivatives needed by the normalized phase
Jacobian.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Phase derivative assembled from the input derivatives with the
coefficients of the exact periodic moment. -/
noncomputable def periodicMomentDerivative (beta : ℝ) (p : ℕ) (G : ℕ → E →L[ℝ] ℝ)
    (t : ℕ) : E →L[ℝ] ℝ :=
  ∑ k ∈ range p, periodicMomentWeight beta p k • G (t + k)

/-- Derivative of the moment contributed by the inputs in the window. -/
noncomputable def windowMomentDerivative (beta : ℝ) (G : ℕ → E →L[ℝ] ℝ)
    (start length : ℕ) : E →L[ℝ] ℝ :=
  ∑ k ∈ range length, ((1 - beta) * beta ^ (length - 1 - k)) • G (start + k)

/-- A zero-buffer insertion window has the stated finite linear
combination of the input derivatives. -/
theorem hasFDerivAt_momentAt_zero_window (beta : ℝ) {g : ℕ → E → ℝ}
    {G : ℕ → E →L[ℝ] ℝ} {center : E} (hg : ∀ k, HasFDerivAt (g k) (G k) center)
    (start length : ℕ) :
    HasFDerivAt (fun w => momentAt beta (fun k => g (start + k) w) 0 length)
      (windowMomentDerivative beta G start length) center := by
  simp only [momentAt_eq_input_sum, mul_zero, zero_add, windowMomentDerivative]
  exact HasFDerivAt.fun_sum fun k _ => (hg (start + k)).const_mul _

/-- The exact derivative error has the same old-buffer formula as the
value error. This identity uses the periodic stream at nearby weights. -/
theorem periodicMomentDerivative_sub_window {beta : ℝ} {p : ℕ} {g : ℕ → E → ℝ}
    {G : ℕ → E →L[ℝ] ℝ} {center : E} (hp : 0 < p) (hb : 0 ≤ beta) (hb' : beta < 1)
    (hperiod : ∀ w, Function.Periodic (fun k => g k w) p)
    (hg : ∀ k, HasFDerivAt (g k) (G k) center) (phase length : ℕ) :
    let start := periodicWindowStart p phase length
    periodicMomentDerivative beta p G (phase + 1) - windowMomentDerivative beta G start length =
      beta ^ length • periodicMomentDerivative beta p G start := by
  let start := periodicWindowStart p phase length
  have hcut := hasFDerivAt_momentAt_zero_window beta hg start length
  have hfull := hasFDerivAt_periodicMoment hp hb hb' hperiod hg (phase + 1)
  have hbefore := hasFDerivAt_periodicMoment hp hb hb' hperiod hg start
  have he :
      (fun w => periodicMoment beta p (fun k => g k w) (phase + 1) -
        momentAt beta (fun k => g (start + k) w) 0 length) =
      fun w => beta ^ length * periodicMoment beta p (fun k => g k w) start :=
    funext fun w => periodicMoment_sub_window hp hb hb' (hperiod w) phase length
  have hd := hfull.fun_sub hcut
  rw [he] at hd
  exact hd.unique (hbefore.const_mul (beta ^ length))

/-- The geometric weights of a periodic moment sum to one. -/
theorem sum_periodicMomentWeight_eq_one {beta : ℝ} {p : ℕ}
    (hp : 0 < p) (hb : 0 ≤ beta) (hb' : beta < 1) :
    ∑ k ∈ range p, periodicMomentWeight beta p k = 1 := by
  have hm : periodicMoment beta p (fun _ => 1) 0 = 1 := by
    change momentAt beta (fun _ => 1) 0 p / (1 - beta ^ p) = 1
    rw [moment_constant, mul_zero, zero_add, mul_one,
      div_self (bias_correction_positive beta p hb hb' hp).ne']
  rw [periodicMoment_eq_weighted_sum hp hb hb' (fun _ => rfl)] at hm
  simpa only [mul_one] using hm

/-- The derivative of a periodic moment is bounded by a common bound
on its input derivatives. -/
theorem norm_periodicMomentDerivative_le {beta L : ℝ} {p : ℕ} (hp : 0 < p)
    (hb : 0 < beta) (hb' : beta < 1) (G : ℕ → E →L[ℝ] ℝ) (hL : ∀ k, ‖G k‖ ≤ L) (t : ℕ) :
    ‖periodicMomentDerivative beta p G t‖ ≤ L := by
  unfold periodicMomentDerivative
  calc
    _ ≤ ∑ k ∈ range p, ‖periodicMomentWeight beta p k • G (t + k)‖ := norm_sum_le _ _
    _ ≤ ∑ k ∈ range p, periodicMomentWeight beta p k * L := by
      apply sum_le_sum
      intro k _
      have hk := (periodicMomentWeight_pos hp hb hb' k).le
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hk]
      exact mul_le_mul_of_nonneg_left (hL (t + k)) hk
    _ = _ := by rw [← sum_mul, sum_periodicMomentWeight_eq_one hp hb.le hb', one_mul]

/-- A window discards at most the derivative bound times one memory
power. Apply this also to the squared-gradient stream for AdamW. -/
theorem norm_periodicMomentDerivative_sub_window_le {beta L : ℝ} {p : ℕ} {g : ℕ → E → ℝ}
    {G : ℕ → E →L[ℝ] ℝ} {center : E} (hp : 0 < p) (hb : 0 < beta) (hb' : beta < 1)
    (hperiod : ∀ w, Function.Periodic (fun k => g k w) p)
    (hg : ∀ k, HasFDerivAt (g k) (G k) center) (hL : ∀ k, ‖G k‖ ≤ L) (phase length : ℕ) :
    ‖periodicMomentDerivative beta p G (phase + 1) -
        windowMomentDerivative beta G (periodicWindowStart p phase length) length‖ ≤ beta ^ length * L := by
  rw [periodicMomentDerivative_sub_window hp hb.le hb' hperiod hg, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (pow_nonneg hb.le _)]
  exact mul_le_mul_of_nonneg_left (norm_periodicMomentDerivative_le hp hb hb' G hL _) (pow_nonneg hb.le _)

/-- The squared-gradient moment derivative has the same truncation
bound, with input bound twice the product of the two original bounds. -/
theorem norm_periodicVarianceDerivative_sub_window_le {beta B L : ℝ} {p : ℕ} {g : ℕ → E → ℝ}
    {G : ℕ → E →L[ℝ] ℝ} {center : E} (hp : 0 < p) (hb : 0 < beta) (hb' : beta < 1)
    (hperiod : ∀ w, Function.Periodic (fun k => g k w) p)
    (hg : ∀ k, HasFDerivAt (g k) (G k) center) (hB : ∀ k, |g k center| ≤ B)
    (hL : ∀ k, ‖G k‖ ≤ L) (phase length : ℕ) :
    let Gsq (k : ℕ) := (2 * g k center) • G k
    ‖periodicMomentDerivative beta p Gsq (phase + 1) -
      windowMomentDerivative beta Gsq (periodicWindowStart p phase length) length‖ ≤
      beta ^ length * (2 * B * L) := by
  dsimp only
  have hp' (w : E) : Function.Periodic (fun k => g k w ^ 2) p :=
    fun k => congrArg (fun x => x ^ 2) (hperiod w k)
  apply norm_periodicMomentDerivative_sub_window_le (center := center) hp hb hb' hp' _ _ phase length
  · intro k
    rw [two_mul, add_smul]
    simpa only [pow_two] using (hg k).fun_mul (hg k)
  · intro k
    rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
    exact mul_le_mul (mul_le_mul_of_nonneg_left (hB k) (by norm_num)) (hL k) (norm_nonneg _)
      (mul_nonneg (by norm_num) ((abs_nonneg _).trans (hB k)))

end Transformer.Grokking.AdamW
