module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersFrame
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersRowEnergy
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSpread

/-!
# The energy of a row bounds what it sends to the kernel at a limit of AdamW

Source: `review/flat_spectrum.md`, items WD10, WD13 and WD20; openai/grok at 3d64b1d8,
`grok/training.py`, `CustomAdamW.step`, for the identity of a limit. The statement is not there.

At a limit of gradient descent with weight decay a row `u` of `U` is a multiple of its gradient, a
row of `G V`, so it is orthogonal to the kernel of `V`. At a limit of AdamW it is not. The squares
of its products with a frame of the kernel (`AnswersFrame`) are at most its squared distance from
the line of the gradient, and `AnswersSpread` bounds that distance by the energy `-g · u` of the row
(`IsKernelFrame.exists_peak_escape_le`). The bound is of the third order in the energy, over the
squares of the gradient, which are of the first order or more. So rows of a small energy send next
to nothing to the kernel, however small `ε` is.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {n k : Type*} [Fintype k]

/-- The squares of the real and imaginary parts of a row. -/
lemma sum_reIm_sq (row : k → ℂ) :
    ∑ place : k × Bool, reIm (row place.1) place.2 ^ 2 = ∑ j, ‖row j‖ ^ 2 := by
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Fintype.sum_bool, reIm, Bool.cond_true, Bool.cond_false, Complex.sq_norm,
    Complex.normSq_apply]
  ring

namespace IsKernelFrame

variable {index : Type*} [Fintype index] {V : Matrix n k ℂ} {frame : index → k → ℂ}

/-- **What a row of weights sends to the kernel at a limit of AdamW** (`review/flat_spectrum.md`,
item WD20, for the energy). Let the real and imaginary parts of `row` satisfy
`decay · θ = -g / (|g| + ε)` for those of `slope`, and let the frame not see `slope`. In the units
of the penalty let `middle = decay / ε · (-∑ g θ)` be the energy of the row, `high = ∑ g² / ε²`, and
`escape` be `decay²` times the squares of the products of the row with the frame. Then
`escape · high` is at most `middle² · peak / 4` and at most `4 / 27 · middle³`, where
`peak ≤ middle` bounds every single gradient, `g² ≤ peak · ε (ε + |g|)`, and
`middle + peak² ≤ high ≤ middle² + 2 middle`. Where the row has a coordinate, one of them attains
the bound, so `peak` is the largest single energy. The number of the columns does not enter. -/
theorem exists_peak_escape_le (isFrame : IsKernelFrame V frame) {row slope : k → ℂ}
    {eps decay middle : ℝ} (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (limit : ∀ place : k × Bool, decay * reIm (row place.1) place.2 =
      -(reIm (slope place.1) place.2 / (|reIm (slope place.1) place.2| + eps)))
    (unseen : ∀ i, ∑ j, slope j * frame i j = 0)
    (middle_eq : middle * eps =
      decay * -∑ place : k × Bool, reIm (slope place.1) place.2 * reIm (row place.1) place.2) :
    ∃ peak : ℝ, 0 ≤ peak ∧
      (∀ place : k × Bool, reIm (slope place.1) place.2 ^ 2 ≤
        peak * (eps * (eps + |reIm (slope place.1) place.2|))) ∧
      (Nonempty k → ∃ place : k × Bool, reIm (slope place.1) place.2 ^ 2 =
        peak * (eps * (eps + |reIm (slope place.1) place.2|))) ∧
      peak ≤ middle ∧ middle + peak ^ 2 ≤ (∑ j, ‖slope j‖ ^ 2) / eps ^ 2 ∧
      (∑ j, ‖slope j‖ ^ 2) / eps ^ 2 ≤ middle ^ 2 + 2 * middle ∧
      decay ^ 2 * ∑ j, ‖row j‖ ^ 2 ≤ middle ∧
      decay ^ 2 * (∑ i, ‖∑ j, row j * frame i j‖ ^ 2) * ((∑ j, ‖slope j‖ ^ 2) / eps ^ 2) ≤
        middle ^ 2 * peak / 4 ∧
      decay ^ 2 * (∑ i, ‖∑ j, row j * frame i j‖ ^ 2) * ((∑ j, ‖slope j‖ ^ 2) / eps ^ 2) ≤
        4 / 27 * middle ^ 3 := by
  set ratio : k × Bool → ℝ := fun place => |reIm (slope place.1) place.2| / eps with ratio_def
  have ratio_nonneg (place : k × Bool) : 0 ≤ ratio place := by positivity
  have low_eq : ∑ place, (ratio place / (1 + ratio place)) ^ 2 = decay ^ 2 * ∑ j, ‖row j‖ ^ 2 := by
    rw [← sum_reIm_sq, Finset.mul_sum]
    refine Finset.sum_congr rfl fun place _ => ?_
    rw [← mul_pow, limit place, neg_sq, ← sq_abs (reIm _ _ / _), abs_div,
      abs_of_pos (by positivity : 0 < |reIm (slope place.1) place.2| + eps)]
    congr 1
    simp only [ratio_def]
    field_simp
    ring
  have middle_sum : ∑ place, ratio place ^ 2 / (1 + ratio place) = middle := by
    refine mul_right_cancel₀ eps_pos.ne' (Eq.trans ?_ middle_eq.symm)
    rw [← Finset.sum_neg_distrib, Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun place _ => ?_
    have split : decay * -(reIm (slope place.1) place.2 * reIm (row place.1) place.2) =
        -reIm (slope place.1) place.2 * (decay * reIm (row place.1) place.2) := by ring
    have square := sq_abs (reIm (slope place.1) place.2)
    rw [split, limit place, neg_mul_neg, ← mul_div_assoc, ← sq, ← square]
    simp only [ratio_def]
    field_simp
    ring
  have high_eq : ∑ place, ratio place ^ 2 = (∑ j, ‖slope j‖ ^ 2) / eps ^ 2 := by
    rw [← sum_reIm_sq, Finset.sum_div]
    exact Finset.sum_congr rfl fun place _ => by rw [ratio_def, div_pow, sq_abs]
  obtain ⟨peak, peak_nonneg, single, attained, peak_le, above, quarter, cubic⟩ :=
    exists_peak_spread_le ratio_nonneg
  rw [middle_sum, high_eq, low_eq] at quarter cubic
  rw [middle_sum] at peak_le
  rw [middle_sum, high_eq] at above
  have energy_eq : -∑ place : k × Bool, reIm (slope place.1) place.2 *
      reIm (row place.1) place.2 = middle * eps / decay := by
    rw [middle_eq, mul_div_cancel_left₀ _ decay_pos.ne']
  have below := sum_slope_sq_le eps_pos decay_pos limit energy_eq.le
  have escaped := isFrame.sum_norm_sq_mul_le row slope unseen
  have cross : ∑ j, ((slope j).re * (row j).re + (slope j).im * (row j).im) =
      -(middle * eps / decay) := by
    rw [← energy_eq, neg_neg, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [Fintype.sum_bool, reIm, Bool.cond_true, Bool.cond_false]
    ring
  rw [cross] at escaped
  have scaled : decay ^ 2 * (∑ i, ‖∑ j, row j * frame i j‖ ^ 2) *
      ((∑ j, ‖slope j‖ ^ 2) / eps ^ 2) ≤
        decay ^ 2 * (∑ j, ‖row j‖ ^ 2) * ((∑ j, ‖slope j‖ ^ 2) / eps ^ 2) - middle ^ 2 := by
    have := mul_le_mul_of_nonneg_left escaped (by positivity : 0 ≤ decay ^ 2 / eps ^ 2)
    refine le_trans (le_of_eq ?_) (this.trans_eq ?_) <;> field_simp
  refine ⟨peak, peak_nonneg, fun place => ?_, fun inhabited => ?_, peak_le, above, ?_, ?_,
    scaled.trans quarter, scaled.trans cubic⟩
  · have bounded := mul_le_mul_of_nonneg_left (single place) (sq_nonneg eps)
    refine le_trans (le_of_eq ?_) (bounded.trans_eq ?_) <;> simp only [ratio_def]
    · rw [div_pow, sq_abs]
      field_simp
    · field_simp
  · obtain ⟨place, highest⟩ := attained inferInstance
    refine ⟨place, ?_⟩
    have value : reIm (slope place.1) place.2 ^ 2 = eps ^ 2 * ratio place ^ 2 := by
      simp only [ratio_def]
      rw [div_pow, sq_abs]
      field_simp
    rw [value, highest]
    simp only [ratio_def]
    field_simp
  · rw [sum_reIm_sq] at below
    rw [div_le_iff₀ (by positivity)]
    refine below.trans_eq ?_
    field_simp
  · rw [← low_eq, ← middle_sum]
    refine Finset.sum_le_sum fun place _ => ?_
    have room : 0 < 1 + ratio place := by linarith [ratio_nonneg place]
    rw [div_pow, div_le_div_iff₀ (by positivity) room]
    nlinarith [mul_nonneg (sq_nonneg (ratio place)) (mul_nonneg room.le (ratio_nonneg place))]

end IsKernelFrame


/-- The row `(1 / 2, 0)` with the gradient `(-1, 0)`, at `ε = decay = 1`; the frame is `(0, 1)`. -/
example := IsKernelFrame.exists_peak_escape_le (V := !![(1 : ℂ), 0]) (index := Fin 1)
  (frame := fun _ => ![0, 1])
  ⟨fun _ => by ext; simp [Matrix.mulVec, dotProduct], by simp, fun row => by simp⟩
  (row := ![1 / 2, 0]) (slope := ![-1, 0]) (eps := 1) (decay := 1) (middle := 1 / 2) one_pos one_pos
  (fun ⟨column, part⟩ => by fin_cases column <;> cases part <;> norm_num [reIm])
  (by simp) (by norm_num [Fintype.sum_prod_type, reIm])

end Transformer.Grokking.Protocol.AdamConvergence
