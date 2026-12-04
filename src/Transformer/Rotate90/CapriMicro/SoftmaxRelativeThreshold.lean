module

public import Transformer.Rotate90.CapriMini.SoftmaxSecantBounds
public import Transformer.Landscape.Neural.Loss

/-!
# Thresholds for a softmax-weighted contrast

Source: `review/flat_spectrum.md`, *Testing the training budget from
relative odds*. Comparing the normalized contrast with a threshold
shifts the coefficient of each wrong-class odds by that threshold.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset
open CapriMini (softmaxValue)
open Landscape.Neural (sum_exp_pos)

/-- Moving a threshold through the softmax denominator replaces it by
a signed shift of the relative-odds weights. The reference class has
contrast zero. Splitting the shifted weights allows nonnegative odds bounds. -/
theorem softmax_contrast_threshold_iff_relative_odds {Q : Type*} [Fintype Q] [DecidableEq Q]
    (z weight : Q → ℝ) (correct : Q) (hcorrect : weight correct = 0) (threshold : ℝ) :
    threshold ≤ ∑ q, softmaxValue z q * weight q ↔
      threshold + ∑ q ∈ univ.erase correct, max 0 (threshold - weight q) *
          Real.exp (z q - z correct) ≤
        ∑ q ∈ univ.erase correct, max 0 (weight q - threshold) * Real.exp (z q - z correct) := by
  let t (q : Q) := z q - z correct
  let odds q := Real.exp (t q)
  let s := univ.erase correct
  have hself : odds correct = 1 := by simp [odds, t]
  have hshift : softmaxValue t = softmaxValue z := CapriMini.softmaxValue_shift z (z correct)
  have hden : ∑ q, odds q = 1 + ∑ q ∈ s, odds q := by
    rw [← sum_erase_add _ _ (mem_univ correct), hself, add_comm]
  have hnum : ∑ q, odds q * weight q = ∑ q ∈ s, odds q * weight q := by
    rw [← sum_erase_add _ _ (mem_univ correct), hcorrect, mul_zero, add_zero]
  have hsum :
      (∑ q, softmaxValue t q * weight q) = (∑ q, odds q * weight q) / ∑ q, odds q := by
    simp only [softmaxValue, odds, div_mul_eq_mul_div, sum_div]
  have hbalance :
      (∑ q ∈ s, odds q * weight q) - threshold * (∑ q ∈ s, odds q) =
        (∑ q ∈ s, max 0 (weight q - threshold) * odds q) -
          ∑ q ∈ s, max 0 (threshold - weight q) * odds q := by
    rw [mul_sum, ← sum_sub_distrib, ← sum_sub_distrib]
    apply sum_congr rfl
    intro q _
    rcases le_total (weight q) threshold with h | h
    · rw [max_eq_left (sub_nonpos.mpr h), max_eq_right (sub_nonneg.mpr h)]
      ring
    · rw [max_eq_right (sub_nonneg.mpr h), max_eq_left (sub_nonpos.mpr h)]
      ring
  rw [← hshift, hsum, le_div_iff₀ (sum_exp_pos t correct), hden, hnum]
  change threshold * (1 + ∑ q ∈ s, odds q) ≤ (∑ q ∈ s, odds q * weight q) ↔
    threshold + (∑ q ∈ s, max 0 (threshold - weight q) * odds q) ≤
      (∑ q ∈ s, max 0 (weight q - threshold) * odds q)
  rw [mul_add, mul_one]
  constructor <;> intro h <;> linarith only [h, hbalance]

example (z : Bool → ℝ) :=
  softmax_contrast_threshold_iff_relative_odds z (fun _ => 0) false rfl 0

end Transformer.Rotate90.CapriMicro
