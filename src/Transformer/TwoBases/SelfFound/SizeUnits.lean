module

public import Transformer.TwoBases.SelfFound.SizePairing
public import Transformer.TwoBases.SelfFound.SizeVolume
public import Transformer.Grokking.FlatSpectrum.SeenShare

/-!
# How much volume a layer of product units can add for its weight decay

Source: the question whether weight decay makes product units find their bases by themselves. The
weight decay adds squares: a unit costs `size left² + size right² + size out²`. A layer of product
units is a product of three matrices, `(left j / size left_j · right j) · diag (size left_j) · out`,
and the squared norms of the three sum to at most the weight decay.

* `weightDecay` is the sum of the squares of all weights of a layer.
* `unitTable` is the matrix that a layer of product units applies to a function of its answers. The
  two inputs and the answer may range over any finite sets.
* `volume_three_le`: three matrices of total squared norm `total` multiply the volume of `|ι|`
  columns by at most `(total / (3 |ι|)) ^ (3 |ι|)`.
* `unitTable_eq_mul`, `frobeniusSq_units_le`: a layer of product units is such a product, with its
  weight decay for `total`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open Transformer.Grokking.FlatSpectrum

section Three

variable {a b c d ι : Type*} [Fintype a] [Fintype b] [Fintype c] [Fintype d] [Fintype ι]
  [DecidableEq ι]

omit [Fintype a] [DecidableEq ι] in
/-- If the columns stay independent after a matrix, they were independent before it. -/
lemma independent_of_mul (layer : Matrix a b ℂ) {frame : Matrix b ι ℂ}
    (independent : Function.Injective (layer * frame).mulVec) :
    Function.Injective frame.mulVec := fun x y h =>
  independent (by simp only [← mulVec_mulVec, h])

/-- The mean of three nonnegative numbers, cubed, is at least their product. -/
lemma mul_le_mean_cube {x y z : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hz : 0 ≤ z) :
    x * y * z ≤ ((x + y + z) / 3) ^ 3 := by
  nlinarith [mul_nonneg hx (sq_nonneg (y - z)), mul_nonneg hy (sq_nonneg (x - z)),
    mul_nonneg hz (sq_nonneg (x - y)), mul_nonneg hx (sq_nonneg (x - y)),
    mul_nonneg hx (sq_nonneg (x - z)), mul_nonneg hy (sq_nonneg (y - x)),
    mul_nonneg hy (sq_nonneg (y - z)), mul_nonneg hz (sq_nonneg (z - x)),
    mul_nonneg hz (sq_nonneg (z - y))]

/-- **Three matrices of total squared norm `total`** multiply the volume of a frame by at most
`(total / (3 |ι|)) ^ (3 |ι|)`. If they attain this, then the rows of each lie in the span of the
frame that it receives. -/
theorem volume_three_le [Nonempty ι] (first : Matrix a b ℂ) (second : Matrix b c ℂ)
    (third : Matrix c d ℂ) {frame : Matrix d ι ℂ} {total : ℝ}
    (independent : Function.Injective (first * (second * (third * frame))).mulVec)
    (budget : frobeniusSq first + frobeniusSq second + frobeniusSq third ≤ total) :
    volume (first * (second * (third * frame))) ≤
      volume frame * ((total / (3 * Fintype.card ι)) ^ 3) ^ Fintype.card ι ∧
    (volume frame * ((total / (3 * Fintype.card ι)) ^ 3) ^ Fintype.card ι ≤
        volume (first * (second * (third * frame))) →
      (∃ combination, secondᴴ = third * frame * combination) ∧
        ∃ combination, thirdᴴ = frame * combination) := by
  have hsecond := independent_of_mul first independent
  have hthird := independent_of_mul second hsecond
  have hframe := independent_of_mul third hthird
  obtain ⟨x, hx, hxle, hxvolume, -⟩ := exists_seen first hsecond
  obtain ⟨y, hy, hyle, hyvolume, hyall⟩ := exists_seen second hthird
  obtain ⟨z, hz, hzle, hzvolume, hzall⟩ := exists_seen third hframe
  have hcard : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  set count : ℝ := (Fintype.card ι : ℝ)
  have hpower : volume (first * (second * (third * frame))) ≤
      volume frame * (((x + y + z) / (3 * count)) ^ 3) ^ Fintype.card ι := by
    calc _ ≤ volume frame * (z / count) ^ Fintype.card ι * (y / count) ^ Fintype.card ι *
          (x / count) ^ Fintype.card ι := by
          refine hxvolume.trans (mul_le_mul_of_nonneg_right (hyvolume.trans
            (mul_le_mul_of_nonneg_right hzvolume ?_)) ?_) <;> positivity
      _ = volume frame * (x / count * (y / count) * (z / count)) ^ Fintype.card ι := by
          rw [mul_pow, mul_pow]; ring
      _ ≤ _ := by
          refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _)
            (volume_nonneg _)
          refine (mul_le_mean_cube (by positivity) (by positivity) (by positivity)).trans_eq ?_
          congr 1
          field_simp
  have htotal : 0 ≤ total := by linarith
  refine ⟨hpower.trans (mul_le_mul_of_nonneg_left ?_ (volume_nonneg _)), fun attained => ?_⟩
  · gcongr
    linarith
  · have h := le_of_mul_le_mul_left (attained.trans hpower) (volume_pos hframe)
    have h' := le_of_pow_le_pow_left₀ three_ne_zero (by positivity)
      (le_of_pow_le_pow_left₀ Fintype.card_ne_zero (by positivity) h)
    rw [div_le_div_iff_of_pos_right (by positivity)] at h'
    exact ⟨hyall (by linarith), hzall (by linarith)⟩

/-- Three identity matrices of squared norm `2` each. -/
example := volume_three_le (1 : Matrix (Fin 2) (Fin 2) ℂ) (1 : Matrix (Fin 2) (Fin 2) ℂ)
  (1 : Matrix (Fin 2) (Fin 2) ℂ) (frame := (1 : Matrix (Fin 2) (Fin 2) ℂ)) (total := 6)
  (fun _ _ h => by simpa using h) (by norm_num [frobeniusSq_one])

end Three

section Units

variable {A B C k : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype k]

/-- The weight decay of a layer of product units: the sum of the squares of its weights. -/
noncomputable def weightDecay (left : k → A → ℂ) (right : k → B → ℂ) (out : k → C → ℂ) : ℝ :=
  ∑ j, (size (left j) ^ 2 + size (right j) ^ 2 + size (out j) ^ 2)

/-- The table that a layer of product units writes: a row for each pair of inputs, a column for
each answer. -/
def unitTable (left : k → A → ℂ) (right : k → B → ℂ) (out : k → C → ℂ) : Matrix (A × B) C ℂ :=
  Matrix.of fun inputs answer => ∑ j, left j inputs.1 * right j inputs.2 * out j answer

variable [DecidableEq k]

/-- The products of the two inputs, with the size of `left` taken out. -/
noncomputable def unitProducts (left : k → A → ℂ) (right : k → B → ℂ) : Matrix (A × B) k ℂ :=
  Matrix.of fun inputs j => ((size (left j) : ℂ))⁻¹ * (left j inputs.1 * right j inputs.2)

/-- The sizes of `left`, on the diagonal. -/
noncomputable def unitSizes (left : k → A → ℂ) : Matrix k k ℂ :=
  diagonal fun j => (size (left j) : ℂ)

omit [Fintype B] in
/-- The size that was taken out of the products comes back through the diagonal. -/
lemma unitProducts_mul_unitSizes (left : k → A → ℂ) (right : k → B → ℂ) :
    unitProducts left right * unitSizes left =
      Matrix.of fun inputs j => left j inputs.1 * right j inputs.2 := by
  ext inputs j
  simp only [unitProducts, unitSizes, mul_diagonal, of_apply]
  by_cases h : left j = 0
  · simp [h]
  · have : (size (left j) : ℂ) ≠ 0 := by exact_mod_cast size_ne_zero.mpr h
    field_simp

omit [Fintype B] [Fintype C] in
/-- **A layer of product units is a product of three matrices.** -/
lemma unitTable_eq_mul (left : k → A → ℂ) (right : k → B → ℂ) (out : k → C → ℂ) :
    unitTable left right out = unitProducts left right * (unitSizes left * Matrix.of out) := by
  rw [← Matrix.mul_assoc, unitProducts_mul_unitSizes]
  ext inputs answer
  simp [unitTable, Matrix.mul_apply]

/-- The squared norms of the three matrices sum to at most the weight decay. -/
lemma frobeniusSq_units_le (left : k → A → ℂ) (right : k → B → ℂ) (out : k → C → ℂ) :
    frobeniusSq (unitProducts left right) + frobeniusSq (unitSizes left) +
      frobeniusSq (Matrix.of out) ≤ weightDecay left right out := by
  have hproducts : frobeniusSq (unitProducts left right) ≤ ∑ j, size (right j) ^ 2 := by
    rw [frobeniusSq, Finset.sum_comm]
    refine Finset.sum_le_sum fun j _ => ?_
    have h : ∑ inputs : A × B, ‖unitProducts left right inputs j‖ ^ 2 =
        (size (left j) ^ 2)⁻¹ * size (left j) ^ 2 * size (right j) ^ 2 := by
      simp only [unitProducts, of_apply, norm_mul, mul_pow, norm_inv, Complex.norm_real, inv_pow,
        Real.norm_eq_abs, sq_abs, ← Finset.mul_sum, Fintype.sum_prod_type, ← Finset.sum_mul,
        ← size_sq]
      ring
    rw [h]
    exact mul_le_of_le_one_left (sq_nonneg _) (inv_mul_le_one)
  have hsizes : frobeniusSq (unitSizes left) = ∑ j, size (left j) ^ 2 := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_eq_single i (fun j _ hj => by simp [unitSizes, diagonal_apply_ne _ hj.symm])
      (by simp)]
    simp [unitSizes]
  have hout : frobeniusSq (Matrix.of out) = ∑ j, size (out j) ^ 2 :=
    Finset.sum_congr rfl fun j _ => (size_sq (out j)).symm
  rw [weightDecay, Finset.sum_add_distrib, Finset.sum_add_distrib, hsizes, hout]
  linarith

end Units

end Transformer.TwoBases.SelfFound
