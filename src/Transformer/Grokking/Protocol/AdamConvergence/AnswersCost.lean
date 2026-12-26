module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersEscape

/-!
# What the penalty of AdamW charges for a direction, row by row

Source: `review/flat_spectrum.md`, items WD13, WD17 and WD20, for the weights
`decay (|g| + ε)² / ε` of the second-order form. The statements are not there.

* `rowCost` is the part of the form that one row of the direction pays. For the row `a zᴴ` the two
  turns `z` and `i z` together pay `|a|²` times a sum in which the real and the imaginary part of a
  column have the same factor `|z j|²` (`rowCost_add_rowCost_turn`).
* `frameCost` sums it over a frame of `count` vectors. A few large gradients do not make it large:
  it is at most `decay / ε` times `(1 + share) ∑ g² + (1 + 1 / share) · 2 count ε²`
  (`frameCost_le`), where the first sum does not depend on the frame.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {n k index : Type*} [Fintype k] [Fintype index]

/-- The weight of a coordinate with the gradient `slope` in the second-order form at a limit of
AdamW, and the margin by which the form may be negative. -/
noncomputable def coordinateWeight (eps decay margin slope : ℝ) : ℝ :=
  decay * ((|slope| + eps) ^ 2 / eps) + margin

/-- What a row of a direction pays when its coordinates have the weights `weight`. -/
noncomputable def rowCost (weight : k → Bool → ℝ) (direction : k → ℂ) : ℝ :=
  ∑ j, ∑ part, weight j part * reIm (direction j) part ^ 2

/-- What the vectors of a frame pay together, each with both turns. -/
noncomputable def frameCost (weight : k → Bool → ℝ) (frame : index → k → ℂ) : ℝ :=
  ∑ i, ∑ j, ‖frame i j‖ ^ 2 * ∑ part, weight j part

lemma coordinateWeight_nonneg {eps decay margin : ℝ} (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (margin_nonneg : 0 ≤ margin) (slope : ℝ) : 0 ≤ coordinateWeight eps decay margin slope := by
  unfold coordinateWeight
  positivity

/-- The rows `a zᴴ` and `a (i z)ᴴ` pay together `|a|² |z j|²` times both weights of a column. -/
lemma rowCost_add_rowCost_turn (weight : k → Bool → ℝ) (size : ℂ) (vector : k → ℂ) :
    rowCost weight (fun j => size * star (vector j)) +
        rowCost weight (fun j => size * star (Complex.I * vector j)) =
      ‖size‖ ^ 2 * ∑ j, ‖vector j‖ ^ 2 * ∑ part, weight j part := by
  rw [rowCost, rowCost, ← Finset.sum_add_distrib, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Fintype.sum_bool, reIm, Bool.cond_true, Bool.cond_false, Complex.star_def, map_mul,
    Complex.conj_I, Complex.mul_re, Complex.mul_im, Complex.neg_re, Complex.neg_im, Complex.I_re,
    Complex.I_im, Complex.conj_re, Complex.conj_im, Complex.sq_norm, Complex.normSq_apply]
  ring

/-- A sum of two rows pays at most twice what both pay. -/
lemma rowCost_add_le {weight : k → Bool → ℝ} (weight_nonneg : ∀ j part, 0 ≤ weight j part)
    (first second : k → ℂ) : rowCost weight (fun j => first j + second j) ≤
      2 * rowCost weight first + 2 * rowCost weight second := by
  simp only [rowCost, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun part _ => ?_
  have split : reIm (first j + second j) part = reIm (first j) part + reIm (second j) part := by
    cases part <;> simp [reIm]
  rw [split]
  nlinarith [mul_nonneg (weight_nonneg j part) (sq_nonneg (reIm (first j) part -
    reIm (second j) part))]

/-- A multiple of a row pays at most the largest weight for each of its squares. -/
lemma rowCost_mul_le {weight : k → Bool → ℝ} {most : ℝ} (weight_le : ∀ j part, weight j part ≤ most)
    (size : ℂ) (row : k → ℂ) :
    rowCost weight (fun j => size * row j) ≤ most * (‖size‖ ^ 2 * ∑ j, ‖row j‖ ^ 2) := by
  rw [rowCost, Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_le_sum fun j _ => ?_
  refine (Finset.sum_le_sum fun part _ =>
    mul_le_mul_of_nonneg_right (weight_le j part) (sq_nonneg _)).trans_eq ?_
  rw [← Finset.mul_sum, ← mul_pow, ← norm_mul]
  congr 1
  simp only [Fintype.sum_bool, reIm, Bool.cond_true, Bool.cond_false, Complex.sq_norm,
    Complex.normSq_apply]
  ring

/-- **A frame pays little for a few large gradients.** The first sum on the right does not depend on
the frame, and `share` is any positive number. -/
theorem frameCost_le {V : Matrix n k ℂ} {frame : index → k → ℂ} (isFrame : IsKernelFrame V frame)
    {eps decay share : ℝ} (eps_pos : 0 < eps) (decay_pos : 0 < decay) (share_pos : 0 < share)
    (margin : ℝ) (slope : k → ℂ) :
    frameCost (fun j part => coordinateWeight eps decay margin (reIm (slope j) part)) frame ≤
      decay / eps * ((1 + share) * ∑ j, ‖slope j‖ ^ 2 +
        (1 + 1 / share) * (2 * Fintype.card index * eps ^ 2)) + 2 * Fintype.card index * margin := by
  have pair (j : k) : ∑ part, coordinateWeight eps decay margin (reIm (slope j) part) ≤
      decay / eps * ((1 + share) * ‖slope j‖ ^ 2) +
        (decay / eps * ((1 + 1 / share) * (2 * eps ^ 2)) + 2 * margin) := by
    have each (value : ℝ) : coordinateWeight eps decay margin value ≤
        decay / eps * ((1 + share) * value ^ 2 + (1 + 1 / share) * eps ^ 2) + margin := by
      have expand : (1 + share) * value ^ 2 + (1 + 1 / share) * eps ^ 2 - (|value| + eps) ^ 2 =
          (share * |value| - eps) ^ 2 / share := by
        rw [← sq_abs value]
        field_simp
        ring
      have gap : 0 ≤ (share * |value| - eps) ^ 2 / share := by positivity
      have scaled := mul_le_mul_of_nonneg_left (by linarith : (|value| + eps) ^ 2 ≤
        (1 + share) * value ^ 2 + (1 + 1 / share) * eps ^ 2) (by positivity : 0 ≤ decay / eps)
      have value_eq : decay * ((|value| + eps) ^ 2 / eps) = decay / eps * (|value| + eps) ^ 2 := by
        ring
      rw [coordinateWeight, value_eq]
      linarith
    have total := add_le_add (each (reIm (slope j) true)) (each (reIm (slope j) false))
    rw [Fintype.sum_bool]
    refine total.trans_eq ?_
    simp only [reIm, Bool.cond_true, Bool.cond_false, Complex.sq_norm, Complex.normSq_apply]
    ring
  rw [frameCost]
  refine (Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
    mul_le_mul_of_nonneg_left (pair j) (sq_nonneg _)).trans ?_
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, isFrame.unit, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul, one_mul]
  have slopes : ∑ i, ∑ j, ‖frame i j‖ ^ 2 * (decay / eps * ((1 + share) * ‖slope j‖ ^ 2)) ≤
      decay / eps * ((1 + share) * ∑ j, ‖slope j‖ ^ 2) := by
    rw [Finset.sum_comm, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [← Finset.sum_mul]
    exact mul_le_of_le_one_left (by positivity) (isFrame.sum_norm_sq_le_one j)
  refine (add_le_add_left slopes _).trans_eq ?_
  ring

example := coordinateWeight_nonneg (eps := 1) (decay := 2) (margin := 3) one_pos two_pos
  (by norm_num) (-4)

example := rowCost_add_rowCost_turn (fun _ _ => 1) 2 ![1, Complex.I]

example := rowCost_add_le (weight := fun _ _ => 1) (fun _ _ => zero_le_one) ![1, 2] ![3, 4]

example := rowCost_mul_le (weight := fun _ _ => 1) (fun _ _ => le_rfl) 2 ![1, Complex.I]

/-- The kernel of `(1, 0)` and the slope `(-1, 0)`. -/
example := frameCost_le (V := !![(1 : ℂ), 0]) (index := Fin 1) (frame := fun _ => ![0, 1])
  ⟨fun _ => by ext; simp [Matrix.mulVec, dotProduct], by simp, fun row => by simp⟩ (eps := 1)
  (decay := 1) (share := 1) one_pos one_pos one_pos 0 ![-1, 0]

end Transformer.Grokking.Protocol.AdamConvergence
