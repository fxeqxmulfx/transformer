module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersTurn

/-!
# The second-order form of AdamW summed over a frame of the kernel

Source: `review/flat_spectrum.md`, items WD10, WD17 and WD20, for the directions `(a zᴴ, b zᴴ)`. The
statements are not there.

`turn_nonneg` has the form along one vector `z` of the kernel of `V`. Summed over a frame of `count`
vectors and both turns `z` and `i z` it splits into a sum over the rows of `U` and a sum over the
rows of `V` (`frame_nonneg`). The row `i` of `U` contributes, with `h = G b`,

`4 count Re (conj (h i) · a i) + 2 (∑ |U i · z|²) · ‖scale i · X i + bᴴ‖²_Ω + turnCost`.

`turnCost_zero` and `turnCost_le` have its last term, without and with a rescaling of the row.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

section Rows

variable {k index : Type*} [Fintype k] [Fintype index]

/-- What the row `size · zᴴ + scale · (row · z) · row` pays, summed over a frame and both turns. -/
noncomputable def turnCost (weight : k → Bool → ℝ) (frame : index → k → ℂ) (row : k → ℂ)
    (size scale : ℂ) : ℝ :=
  ∑ i, (rowCost weight (fun j => size * star (frame i j) +
      scale * (∑ l, row l * frame i l) * row j) +
    rowCost weight fun j => size * star (Complex.I * frame i j) +
      scale * (∑ l, row l * (Complex.I * frame i l)) * row j)

/-- Without a rescaling a row pays `|size|²` times the cost of the frame. -/
lemma turnCost_zero (weight : k → Bool → ℝ) (frame : index → k → ℂ) (row : k → ℂ) (size : ℂ) :
    turnCost weight frame row size 0 = ‖size‖ ^ 2 * frameCost weight frame := by
  rw [turnCost, frameCost, Finset.mul_sum]
  simp only [zero_mul, add_zero, rowCost_add_rowCost_turn]

/-- With a rescaling it pays at most twice that, and twice the largest weight for each square of the
rescaled row. -/
lemma turnCost_le {weight : k → Bool → ℝ} {most : ℝ} (weight_nonneg : ∀ j part, 0 ≤ weight j part)
    (weight_le : ∀ j part, weight j part ≤ most) (frame : index → k → ℂ) (row : k → ℂ)
    (size scale : ℂ) :
    turnCost weight frame row size scale ≤ 2 * (‖size‖ ^ 2 * frameCost weight frame) +
      4 * (most * (‖scale‖ ^ 2 * (∑ i, ‖∑ l, row l * frame i l‖ ^ 2) * ∑ j, ‖row j‖ ^ 2)) := by
  have turned (i : index) : ∑ l, row l * (Complex.I * frame i l) =
      Complex.I * ∑ l, row l * frame i l := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by ring
  have each (i : index) : rowCost weight (fun j => size * star (frame i j) +
        scale * (∑ l, row l * frame i l) * row j) +
      rowCost weight (fun j => size * star (Complex.I * frame i j) +
        scale * (∑ l, row l * (Complex.I * frame i l)) * row j) ≤
      2 * (‖size‖ ^ 2 * ∑ j, ‖frame i j‖ ^ 2 * ∑ part, weight j part) +
        4 * (most * (‖scale‖ ^ 2 * ‖∑ l, row l * frame i l‖ ^ 2 * ∑ j, ‖row j‖ ^ 2)) := by
    have first := rowCost_add_le weight_nonneg (fun j => size * star (frame i j))
      fun j => scale * (∑ l, row l * frame i l) * row j
    have second := rowCost_add_le weight_nonneg (fun j => size * star (Complex.I * frame i j))
      fun j => scale * (∑ l, row l * (Complex.I * frame i l)) * row j
    have third := rowCost_mul_le weight_le (scale * ∑ l, row l * frame i l) row
    have fourth := rowCost_mul_le weight_le (scale * ∑ l, row l * (Complex.I * frame i l)) row
    have both := rowCost_add_rowCost_turn weight size (frame i)
    rw [turned, norm_mul, norm_mul, Complex.norm_I, one_mul, ← turned] at fourth
    rw [norm_mul] at third
    rw [mul_pow] at third fourth
    linarith
  refine (Finset.sum_le_sum fun i _ => each i).trans_eq ?_
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, frameCost]

end Rows

variable {m n k index : Type*} [Fintype m] [Fintype n] [Fintype k] [Fintype index]
  {Ω : Set (m × n)} {K : Matrix m n ℂ} {eps decay margin : ℝ} {U : Matrix m k ℂ} {V : Matrix n k ℂ}

/-- **The second-order form over a frame of the kernel of `V`** is nonnegative up to the margin,
which stands in the weights. The rows of `U` and of `V` contribute separately, and the product of
the rescaling with the second factor is gone: the turns `z` and `i z` give it opposite signs. -/
theorem frame_nonneg {frame : index → k → ℂ} (isFrame : IsKernelFrame V frame)
    (curved : ∀ direction, -margin * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - K)) eps decay (pairCoords U V) direction)
    (a scale : m → ℂ) (b : n → ℂ) :
    0 ≤ ∑ i, (4 * Fintype.card index * (star (∑ c, mask Ω (U * Vᴴ - K) i c * b c) * a i).re +
        2 * (∑ l, ‖∑ j, U i j * frame l j‖ ^ 2) *
          ∑ c, ‖mask Ω (of fun i c => scale i * (U * Vᴴ) i c + star (b c)) i c‖ ^ 2 +
        turnCost (firstWeight eps decay margin (mask Ω (U * Vᴴ - K)) V i) frame (U i) (a i)
          (scale i)) +
      ∑ c, ‖b c‖ ^ 2 * frameCost (secondWeight eps decay margin (mask Ω (U * Vᴴ - K)) U c)
        frame := by
  have single (l : index) := add_nonneg
    (turn_nonneg curved (isFrame.kernel l) (isFrame.unit l) a scale b)
    (turn_nonneg curved (z := fun j => Complex.I * frame l j)
      (by
        have turned : (fun j => Complex.I * frame l j) = Complex.I • frame l := rfl
        rw [turned, mulVec_smul, isFrame.kernel l, smul_zero])
      (by simpa using isFrame.unit l) a scale b)
  refine (Finset.sum_nonneg fun l (_ : l ∈ Finset.univ) => single l).trans_eq ?_
  have turned (l : index) (i : m) : ∑ j, U i j * (Complex.I * frame l j) =
      Complex.I * ∑ j, U i j * frame l j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  have columns (l : index) (c : n) :
      rowCost (secondWeight eps decay margin (mask Ω (U * Vᴴ - K)) U c)
          (fun j => b c * star (frame l j)) +
        rowCost (secondWeight eps decay margin (mask Ω (U * Vᴴ - K)) U c)
          (fun j => b c * star (Complex.I * frame l j)) =
      ‖b c‖ ^ 2 * ∑ j, ‖frame l j‖ ^ 2 *
        ∑ part, secondWeight eps decay margin (mask Ω (U * Vᴴ - K)) U c j part :=
    rowCost_add_rowCost_turn _ _ _
  have rows (l : index) (i : m) :
      2 * (star (∑ c, mask Ω (U * Vᴴ - K) i c * b c) *
          (a i + scale i * (∑ j, U i j * frame l j) ^ 2)).re +
        2 * (star (∑ c, mask Ω (U * Vᴴ - K) i c * b c) *
          (a i + scale i * (∑ j, U i j * (Complex.I * frame l j)) ^ 2)).re =
      4 * (star (∑ c, mask Ω (U * Vᴴ - K) i c * b c) * a i).re := by
    rw [turned, mul_pow, Complex.I_sq, ← mul_add, ← Complex.add_re]
    have opposite (first second third : ℂ) : first * (second + third) + first * (second + -third) =
        (2 : ℝ) * (first * second) := by
      push_cast
      ring
    rw [neg_one_mul, mul_neg, opposite, Complex.re_ofReal_mul]
    ring
  have sizes (l : index) (i : m) : ‖∑ j, U i j * (Complex.I * frame l j)‖ ^ 2 =
      ‖∑ j, U i j * frame l j‖ ^ 2 := by
    rw [turned, norm_mul, Complex.norm_I, one_mul]
  have joined (l : index) := congrArg₂ (· + ·)
    (Finset.sum_congr rfl fun i (_ : i ∈ Finset.univ) => rows l i)
    (Finset.sum_congr rfl fun c (_ : c ∈ Finset.univ) => columns l c)
  simp only [Finset.sum_add_distrib] at joined
  simp only [Finset.sum_add_distrib, sizes, turnCost]
  have constant : ∑ i, 4 * Fintype.card index *
      (star (∑ c, mask Ω (U * Vᴴ - K) i c * b c) * a i).re =
        ∑ _l : index, ∑ i, 4 * (star (∑ c, mask Ω (U * Vᴴ - K) i c * b c) * a i).re := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  have levels : ∑ i, 2 * (∑ l, ‖∑ j, U i j * frame l j‖ ^ 2) *
      ∑ c, ‖mask Ω (of fun i c => scale i * (U * Vᴴ) i c + star (b c)) i c‖ ^ 2 =
        2 * ∑ l, ∑ i, ‖∑ j, U i j * frame l j‖ ^ 2 *
          ∑ c, ‖mask Ω (of fun i c => scale i * (U * Vᴴ) i c + star (b c)) i c‖ ^ 2 := by
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_mul, mul_assoc]
  have paid : ∑ c, ‖b c‖ ^ 2 * frameCost (secondWeight eps decay margin (mask Ω (U * Vᴴ - K)) U c)
      frame = ∑ l, ∑ c, ‖b c‖ ^ 2 * ∑ j, ‖frame l j‖ ^ 2 *
        ∑ part, secondWeight eps decay margin (mask Ω (U * Vᴴ - K)) U c j part := by
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun c _ => by rw [frameCost, Finset.mul_sum]
  have summed := Finset.sum_congr rfl fun l (_ : l ∈ (Finset.univ : Finset index)) => joined l
  simp only [Finset.sum_add_distrib] at summed
  have firstCosts := Finset.sum_comm (s := (Finset.univ : Finset m))
    (t := (Finset.univ : Finset index)) (f := fun i l =>
      rowCost (firstWeight eps decay margin (mask Ω (U * Vᴴ - K)) V i) fun j =>
        a i * star (frame l j) + scale i * (∑ j, U i j * frame l j) * U i j)
  have secondCosts := Finset.sum_comm (s := (Finset.univ : Finset m))
    (t := (Finset.univ : Finset index)) (f := fun i l =>
      rowCost (firstWeight eps decay margin (mask Ω (U * Vᴴ - K)) V i) fun j =>
        a i * star (Complex.I * frame l j) +
          scale i * (∑ j, U i j * (Complex.I * frame l j)) * U i j)
  rw [constant, levels, paid, firstCosts, secondCosts]
  linarith

/-- Equal weights `1`, one vector and a row that is rescaled by `-1`. -/
example := turnCost_le (weight := fun _ _ => 1) (fun _ _ => zero_le_one) (fun _ _ => le_rfl)
  (fun (_ : Fin 1) => ![0, Complex.I]) ![1, 2] 1 (-1)

end Transformer.Grokking.Protocol.AdamConvergence
