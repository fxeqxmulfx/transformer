module

public import Transformer.TwoBases.SelfFound.SizeUnits

/-!
# The volume of a layer of product units, read in both directions

Source: the question whether weight decay makes product units find their bases by themselves.

* `volume_unitTable_le`: a layer of product units, applied to a frame of functions of its answers,
  multiplies the volume by at most `(decay / (3 |ι|)) ^ (3 |ι|)`. A layer that attains this writes
  only what the frame asks for: the product `left j a · right j b` of every unit is in the span of
  the frame that comes out.
* `volume_transpose_unitTable_le`: the same from the inputs to the answers. A layer that attains the
  bound reads only what the frame offers: `conj (left j a · right j b)` is in the span of the frame
  that goes in.

These hold for every number of units, and the two inputs and the answer range over any finite sets.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open Transformer.Grokking.FlatSpectrum

variable {A B C k ι : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype k] [DecidableEq k]
  [Fintype ι] [DecidableEq ι] [Nonempty ι] {left : k → A → ℂ} {right : k → B → ℂ} {out : k → C → ℂ}

/-- Transposing a table keeps its squared norm. -/
lemma frobeniusSq_transpose {m n : Type*} [Fintype m] [Fintype n] (table : Matrix m n ℂ) :
    frobeniusSq tableᵀ = frobeniusSq table := Finset.sum_comm

omit [Fintype k] in
lemma conjTranspose_unitSizes (left : k → A → ℂ) : (unitSizes left)ᴴ = unitSizes left := by
  simp [unitSizes, diagonal_conjTranspose, Pi.star_def]

/-- **From the answers to the inputs**, a layer of product units multiplies volume by at most
`(decay / (3 |ι|)) ^ (3 |ι|)`. If it attains this, every product `left j a · right j b` is in the
span of the frame that comes out, and the functions `out j` of the units that do not vanish on
`left` are independent: `dual` tells them apart. -/
theorem volume_unitTable_le {frame : Matrix C ι ℂ}
    (independent : Function.Injective (unitTable left right out * frame).mulVec) :
    volume (unitTable left right out * frame) ≤ volume frame *
      ((weightDecay left right out / (3 * Fintype.card ι)) ^ 3) ^ Fintype.card ι ∧
    (volume frame * ((weightDecay left right out / (3 * Fintype.card ι)) ^ 3) ^ Fintype.card ι ≤
        volume (unitTable left right out * frame) →
      (∀ j, ∃ combination : ι → ℂ, ∀ a b, left j a * right j b =
        ((unitTable left right out * frame) *ᵥ combination) (a, b)) ∧
      ∃ dual : Matrix C k ℂ, Matrix.of out * dual = unitSizes left) := by
  have hchain : unitTable left right out * frame =
      unitProducts left right * (unitSizes left * (Matrix.of out * frame)) := by
    rw [unitTable_eq_mul]; simp only [Matrix.mul_assoc]
  have h := volume_three_le (unitProducts left right) (unitSizes left) (Matrix.of out)
    (hchain ▸ independent) (frobeniusSq_units_le left right out)
  rw [← hchain] at h
  refine ⟨h.1, fun attained => ?_⟩
  obtain ⟨⟨combination, hcombination⟩, -⟩ := h.2 attained
  rw [conjTranspose_unitSizes] at hcombination
  refine ⟨fun j => ?_, frame * combination, by rw [← Matrix.mul_assoc, ← hcombination]⟩
  by_cases hj : left j = 0
  · exact ⟨0, fun a b => by simp [hj]⟩
  have hsize : (size (left j) : ℂ) ≠ 0 := by exact_mod_cast size_ne_zero.mpr hj
  refine ⟨((size (left j) : ℂ))⁻¹ • fun i => combination i j, fun a b => ?_⟩
  have hproduct : unitTable left right out * frame * combination =
      (Matrix.of fun inputs j => left j inputs.1 * right j inputs.2) * unitSizes left := by
    rw [hchain, Matrix.mul_assoc, Matrix.mul_assoc, ← hcombination, ← Matrix.mul_assoc,
      unitProducts_mul_unitSizes]
  have hentry := congrFun (congrFun hproduct (a, b)) j
  rw [unitSizes, mul_diagonal, of_apply] at hentry
  rw [mulVec_smul, Pi.smul_apply, smul_eq_mul]
  change _ = _ * (unitTable left right out * frame * combination) (a, b) j
  rw [hentry]
  field_simp

/-- One unit of three ones on inputs and answers with one value each. -/
example := volume_unitTable_le (left := fun (_ : Fin 1) (_ : Unit) => 1)
  (right := fun _ (_ : Unit) => 1) (out := fun _ (_ : Unit) => 1)
  (frame := (1 : Matrix Unit Unit ℂ))
  fun x y h => funext fun _ => by simpa [unitTable, mulVec, dotProduct] using congrFun h ((), ())

/-- **From the inputs to the answers**, a layer of product units multiplies volume by at most
`(decay / (3 |ι|)) ^ (3 |ι|)`. If it attains this, the conjugate of every product
`left j a · right j b` is in the span of the frame that goes in. -/
theorem volume_transpose_unitTable_le {frame : Matrix (A × B) ι ℂ}
    (independent : Function.Injective ((unitTable left right out)ᵀ * frame).mulVec) :
    volume ((unitTable left right out)ᵀ * frame) ≤ volume frame *
      ((weightDecay left right out / (3 * Fintype.card ι)) ^ 3) ^ Fintype.card ι ∧
    (volume frame * ((weightDecay left right out / (3 * Fintype.card ι)) ^ 3) ^ Fintype.card ι ≤
        volume ((unitTable left right out)ᵀ * frame) →
      ∀ j, ∃ combination : ι → ℂ, ∀ a b,
        star (left j a * right j b) = (frame *ᵥ combination) (a, b)) := by
  have hchain : (unitTable left right out)ᵀ * frame =
      (Matrix.of out)ᵀ * (unitSizes left * ((unitProducts left right)ᵀ * frame)) := by
    rw [unitTable_eq_mul, transpose_mul, transpose_mul, unitSizes, diagonal_transpose]
    simp only [Matrix.mul_assoc]
  have hbudget : frobeniusSq (Matrix.of out)ᵀ + frobeniusSq (unitSizes left) +
      frobeniusSq (unitProducts left right)ᵀ ≤ weightDecay left right out := by
    rw [frobeniusSq_transpose, frobeniusSq_transpose]
    linarith [frobeniusSq_units_le left right out]
  have h := volume_three_le (Matrix.of out)ᵀ (unitSizes left) (unitProducts left right)ᵀ
    (hchain ▸ independent) hbudget
  rw [← hchain] at h
  refine ⟨h.1, fun attained j => ?_⟩
  obtain ⟨-, ⟨combination, hcombination⟩, -⟩ := h.2 attained
  by_cases hj : left j = 0
  · exact ⟨0, fun a b => by simp [hj]⟩
  have hsize : (size (left j) : ℂ) ≠ 0 := by exact_mod_cast size_ne_zero.mpr hj
  refine ⟨(size (left j) : ℂ) • fun i => combination i j, fun a b => ?_⟩
  have hentry := congrFun (congrFun hcombination (a, b)) j
  rw [conjTranspose_apply, transpose_apply, unitProducts, of_apply, star_mul', star_inv₀,
    Complex.star_def, Complex.conj_ofReal] at hentry
  rw [mulVec_smul, Pi.smul_apply, smul_eq_mul]
  change _ = _ * (frame * combination) (a, b) j
  rw [← hentry]
  field_simp
  rfl

/-- The same unit, read from its inputs. -/
example := volume_transpose_unitTable_le (left := fun (_ : Fin 1) (_ : Unit) => 1)
  (right := fun _ (_ : Unit) => 1) (out := fun _ (_ : Unit) => 1)
  (frame := (Matrix.of fun _ _ => 1 : Matrix (Unit × Unit) Unit ℂ))
  fun x y h => funext fun _ => by
    simpa [unitTable, mulVec, dotProduct, Matrix.mul_apply] using congrFun h ()

end Transformer.TwoBases.SelfFound
