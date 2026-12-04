module

public import Transformer.Grokking.AdamW.PeriodicMoments
public import Mathlib.Analysis.Calculus.FDeriv.Add
public import Mathlib.Analysis.Calculus.FDeriv.Mul
public import Mathlib.Algebra.BigOperators.Ring.Finset

/-!
# Closed form for an exponential moment on a periodic input

Source: `review/flat_spectrum.md`, *Differentiating the native cycle target*.
The affine return map expresses each frozen moment as a positive sum of
the inputs in a period. The same coefficients apply to perturbations
of the inputs.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset

/-- Weight of an input at offset `k` in an interval of length `p`
starting at the phase of the moment. The most recent input is last. -/
noncomputable def periodicMomentWeight (beta : ℝ) (p k : ℕ) : ℝ :=
  (1 - beta) * beta ^ (p - 1 - k) / (1 - beta ^ p)

/-- All inputs have strictly positive weight when the memory is in `(0,1)`. -/
theorem periodicMomentWeight_pos {beta : ℝ} {p : ℕ} (hp : 0 < p)
    (hb : 0 < beta) (hb' : beta < 1) (k : ℕ) : 0 < periodicMomentWeight beta p k :=
  div_pos (mul_pos (sub_pos.mpr hb') (pow_pos hb _)) (bias_correction_positive beta p hb.le hb' hp)

/-- Expand the buffer into its retained initial value and a weighted sum
of the inputs it has consumed. -/
theorem momentAt_eq_input_sum (beta : ℝ) (g : ℕ → ℝ) (initial : ℝ) (n : ℕ) :
    momentAt beta g initial n =
      beta ^ n * initial + ∑ k ∈ range n, ((1 - beta) * beta ^ (n - 1 - k)) * g k := by
  induction n with
  | zero => simp [momentAt]
  | succ n ih =>
    rw [momentAt, ih, pow_succ, mul_add, mul_sum, sum_range_succ]
    have hsum : (∑ k ∈ range n, beta * ((1 - beta) * beta ^ (n - 1 - k) * g k)) =
        ∑ k ∈ range n, (1 - beta) * beta ^ (n + 1 - 1 - k) * g k := by
      apply sum_congr rfl
      intro k hk
      rw [show n + 1 - 1 - k = n - 1 - k + 1 by have := mem_range.mp hk; omega, pow_succ]
      ring
    rw [hsum, show n + 1 - 1 - n = 0 by omega, pow_zero]
    ring

/-- Evaluating the recurrent fixed point over one shifted period gives
a finite sum, with the most recent gradient at offset `p - 1`. -/
theorem periodicMoment_eq_weighted_sum {beta : ℝ} {p : ℕ} {g : ℕ → ℝ}
    (hp : 0 < p) (hb : 0 ≤ beta) (hb' : beta < 1) (hg : Function.Periodic g p) (t : ℕ) :
    periodicMoment beta p g t = ∑ k ∈ range p, periodicMomentWeight beta p k * g (t + k) := by
  have hcycle := periodicMoment_periodic beta p g hp hb hb' hg t
  change momentAt beta g _ (t + p) = periodicMoment beta p g t at hcycle
  rw [moment_continue, momentAt_eq_input_sum] at hcycle
  change beta ^ p * periodicMoment beta p g t +
    (∑ k ∈ range p, ((1 - beta) * beta ^ (p - 1 - k)) * g (t + k)) =
      periodicMoment beta p g t at hcycle
  have hden : 1 - beta ^ p ≠ 0 := (bias_correction_positive beta p hb hb' hp).ne'
  calc
    _ = (∑ k ∈ range p, ((1 - beta) * beta ^ (p - 1 - k)) * g (t + k)) / (1 - beta ^ p) :=
      (eq_div_iff hden).mpr (by linarith only [hcycle])
    _ = _ := by
      rw [sum_div]
      apply sum_congr rfl
      intro k _
      unfold periodicMomentWeight
      rw [div_mul_eq_mul_div]

/-- A zero second moment forces each gradient in that period to vanish. -/
theorem periodicMoment_sq_eq_zero_iff {beta : ℝ} {p : ℕ} {g : ℕ → ℝ}
    (hp : 0 < p) (hb : 0 < beta) (hb' : beta < 1) (hg : Function.Periodic g p) (t : ℕ) :
    periodicMoment beta p (fun k => g k ^ 2) t = 0 ↔ ∀ k < p, g (t + k) = 0 := by
  rw [periodicMoment_eq_weighted_sum hp hb.le hb' (fun n => congrArg (fun x => x ^ 2) (hg n))]
  rw [sum_eq_zero_iff_of_nonneg (fun k _ =>
    mul_nonneg (periodicMomentWeight_pos hp hb hb' k).le (sq_nonneg _))]
  constructor
  · intro h k hk
    have hsq := (mul_eq_zero.mp (h k (mem_range.mpr hk))).resolve_left
      (periodicMomentWeight_pos hp hb hb' k).ne'
    rw [pow_two] at hsq
    exact (mul_eq_zero.mp hsq).elim id id
  · intro h k hk
    rw [h k (mem_range.mp hk), zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero]

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Differentiating the periodic moment uses the same coefficients as
the original return map. -/
theorem hasFDerivAt_periodicMoment {beta : ℝ} {p : ℕ} {g : ℕ → E → ℝ}
    {G : ℕ → E →L[ℝ] ℝ} {center : E} (hp : 0 < p) (hb : 0 ≤ beta) (hb' : beta < 1)
    (hperiod : ∀ w, Function.Periodic (fun k => g k w) p)
    (hg : ∀ k, HasFDerivAt (g k) (G k) center) (t : ℕ) :
    HasFDerivAt (fun w => periodicMoment beta p (fun k => g k w) t)
      (∑ k ∈ range p, periodicMomentWeight beta p k • G (t + k)) center := by
  simp only [periodicMoment_eq_weighted_sum hp hb hb' (hperiod _) t]
  exact HasFDerivAt.fun_sum fun k _ => (hg (t + k)).const_mul _

example : periodicMoment (9 / 10) 1 (fun _ => 2) 3 = 2 := by
  rw [periodicMoment_eq_weighted_sum (by decide) (by norm_num) (by norm_num) (fun _ => rfl)]
  norm_num [periodicMomentWeight]

end Transformer.Grokking.AdamW
