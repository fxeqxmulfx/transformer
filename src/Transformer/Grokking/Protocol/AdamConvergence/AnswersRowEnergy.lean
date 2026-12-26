module

public import Transformer.Grokking.FlatSpectrum.Training.AdamCoords
public import Transformer.Grokking.FlatSpectrum.Training.SquaredLoss

/-!
# The gradients at a limit of AdamW, row by row

Source: `review/flat_spectrum.md`, items WD13 and WD20; openai/grok at 3d64b1d8,
`grok/training.py`, `CustomAdamW.step`, for the identity `decay · θ = -g / (|g| + ε)` of a limit.
Item WD20 sums the energy over all coordinates; here it is summed over one row of a factor.

The second-order form at a limit has the weight `decay (|g| + ε)² / ε` at a coordinate, and nothing
keeps one of these weights small: a coordinate near the wall `decay |θ| = 1` has a large `|g| / ε`.
But the products `|g θ|` of one row have a bounded sum.

* `-g θ ≥ 0` in every coordinate, and for the squared loss the sum of `-g θ` over the row `i` of `U`
  is `-Re ⟨G i, X i⟩ ≤ ‖K i‖² / 4`; the same holds for the rows of `V` and the columns of the table
  (`neg_sum_slope_mul_row_le`, `neg_sum_slope_mul_column_le`).
* `g² ≤ decay² (g θ)² + 2 decay ε |g θ|`, so the squares of the gradients of one row have a sum of
  at most `decay² energy² + 2 decay ε energy`, whatever the width is (`sum_slope_sq_le`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

/-- **Small products leave small gradients**: where `decay · θ = -g / (|g| + ε)` in every
coordinate of a family and `-∑ g θ ≤ energy`, the squares of the gradients have a sum of at most
`decay² energy² + 2 decay ε energy`, however many coordinates there are. -/
theorem sum_slope_sq_le {index : Type*} [Fintype index] {slope point : index → ℝ}
    {eps decay energy : ℝ} (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (balance : ∀ i, decay * point i = -(slope i / (|slope i| + eps)))
    (bounded : -∑ i, slope i * point i ≤ energy) :
    ∑ i, slope i ^ 2 ≤ decay ^ 2 * energy ^ 2 + 2 * decay * eps * energy := by
  have square (i : index) : slope i ^ 2 = decay * -(slope i * point i) * (|slope i| + eps) := by
    have denominator : 0 < |slope i| + eps := by positivity
    have solved : decay * point i * (|slope i| + eps) = -slope i := by
      rw [balance i, neg_mul, div_mul_cancel₀ _ denominator.ne']
    linear_combination slope i * solved
  have products_nonneg (i : index) : 0 ≤ -(slope i * point i) := by
    have : 0 ≤ decay * -(slope i * point i) * (|slope i| + eps) := square i ▸ sq_nonneg _
    exact nonneg_of_mul_nonneg_right (nonneg_of_mul_nonneg_left this (by positivity)) decay_pos
  have each (i : index) : slope i ^ 2 ≤
      decay ^ 2 * (-(slope i * point i)) ^ 2 + 2 * decay * eps * -(slope i * point i) := by
    have cross := sq_nonneg (|slope i| - decay * -(slope i * point i))
    have := square i
    nlinarith [sq_abs (slope i)]
  have sum_eq : ∑ i, -(slope i * point i) = -∑ i, slope i * point i := Finset.sum_neg_distrib _
  have sum_nonneg : 0 ≤ ∑ i, -(slope i * point i) := Finset.sum_nonneg fun i _ => products_nonneg i
  have squares : ∑ i, (-(slope i * point i)) ^ 2 ≤ energy ^ 2 :=
    (Finset.sum_sq_le_sq_sum_of_nonneg fun i _ => products_nonneg i).trans
      (pow_le_pow_left₀ sum_nonneg (sum_eq.trans_le bounded) 2)
  calc ∑ i, slope i ^ 2 ≤ ∑ i, (decay ^ 2 * (-(slope i * point i)) ^ 2 +
        2 * decay * eps * -(slope i * point i)) := Finset.sum_le_sum fun i _ => each i
    _ = decay ^ 2 * ∑ i, (-(slope i * point i)) ^ 2 +
        2 * decay * eps * ∑ i, -(slope i * point i) := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left squares (sq_nonneg _))
        (mul_le_mul_of_nonneg_left (sum_eq.trans_le bounded) (by positivity))

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k]

omit [Fintype m] in
/-- One row of the gradient of the squared loss against the same row of the first factor. -/
lemma neg_row_energy_le (Ω : Set (m × n)) (K : Matrix m n ℂ) (U : Matrix m k ℂ) (V : Matrix n k ℂ)
    (row : m) : -((∑ column, ‖K row column‖ ^ 2) / 4) ≤ ∑ index,
      (((mask Ω (U * Vᴴ - K) * V) row index).re * (U row index).re +
        ((mask Ω (U * Vᴴ - K) * V) row index).im * (U row index).im) := by
  let select : Unit → m := fun _ => row
  have bound := neg_le_pairing_mask_sub {cell : Unit × n | (row, cell.2) ∈ Ω}
    (K.submatrix select id) (U.submatrix select id * Vᴴ)
  have product : mask {cell : Unit × n | (row, cell.2) ∈ Ω}
      (U.submatrix select id * Vᴴ - K.submatrix select id) =
        (mask Ω (U * Vᴴ - K)).submatrix select id := by
    ext
    simp only [mask, of_apply, submatrix_apply, Set.mem_ofPred_eq, Matrix.sub_apply]
    rfl
  rw [product, ← pairing_mul_right, pairing_eq_sum, Fintype.sum_unique] at bound
  simp only [frobeniusSq, Fintype.sum_unique] at bound
  exact bound

/-- **The energy of a row of the first factor** (`review/flat_spectrum.md`, item WD20, row by row):
for the squared loss `-∑ g θ` over the row is at most a quarter of the squared row of the table. -/
theorem neg_sum_slope_mul_row_le (Ω : Set (m × n)) (K : Matrix m n ℂ) (U : Matrix m k ℂ)
    (V : Matrix n k ℂ) (row : m) :
    -∑ place : k × Bool, pairField (fun X => mask Ω (X - K)) (pairCoords U V)
        (Sum.inl (row, place.1), place.2) * pairCoords U V (Sum.inl (row, place.1), place.2) ≤
      (∑ column, ‖K row column‖ ^ 2) / 4 := by
  have bound := neg_row_energy_le Ω K U V row
  rw [pairField_pairCoords, Fintype.sum_prod_type]
  simp only [Fintype.sum_bool, pairCoords, reIm, Sum.elim_inl, Bool.cond_true, Bool.cond_false]
  simp only [add_comm (Complex.re _ * _)] at bound
  linarith

/-- **The energy of a row of the second factor**: `-∑ g θ` over the row is at most a quarter of the
squared column of the table. -/
theorem neg_sum_slope_mul_column_le (Ω : Set (m × n)) (K : Matrix m n ℂ) (U : Matrix m k ℂ)
    (V : Matrix n k ℂ) (column : n) :
    -∑ place : k × Bool, pairField (fun X => mask Ω (X - K)) (pairCoords U V)
        (Sum.inr (column, place.1), place.2) * pairCoords U V (Sum.inr (column, place.1), place.2) ≤
      (∑ row, ‖K row column‖ ^ 2) / 4 := by
  have bound := neg_row_energy_le {cell : n × m | (cell.2, cell.1) ∈ Ω} Kᴴ V U column
  have flipped : mask {cell : n × m | (cell.2, cell.1) ∈ Ω} (V * Uᴴ - Kᴴ) =
      (mask Ω (U * Vᴴ - K))ᴴ := by
    ext first second
    have entry : (V * Uᴴ - Kᴴ) first second = star ((U * Vᴴ - K) second first) := by
      rw [← conjTranspose_apply, conjTranspose_sub, conjTranspose_mul, conjTranspose_conjTranspose]
    simp only [mask, of_apply, conjTranspose_apply, Set.mem_ofPred_eq, entry]
    split_ifs <;> simp
  rw [flipped] at bound
  simp only [conjTranspose_apply, norm_star] at bound
  rw [pairField_pairCoords, Fintype.sum_prod_type]
  simp only [Fintype.sum_bool, pairCoords, reIm, Sum.elim_inr, Bool.cond_true, Bool.cond_false]
  simp only [add_comm (Complex.re _ * _)] at bound
  linarith


/-- The coordinate `1/2` with the gradient `-1/2`, `ε = 1/2` and decay `1`. -/
example := sum_slope_sq_le (index := Unit) (slope := fun _ => -1 / 2) (point := fun _ => 1 / 2)
  (eps := 1 / 2) (decay := 1) (energy := 1 / 4) (by norm_num) one_pos
  (fun _ => by norm_num [abs_of_neg]) (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
