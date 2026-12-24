module

public import Transformer.TwoBases.SelfFound.SizeAmplitude

/-!
# In a layer that wastes no weight decay all functions are equally large

Source: the question whether weight decay makes product units find their bases by themselves. The
bound of `volume_unitTable_le` is an inequality of means, so a layer attains it only when its weight
decay is spread evenly.

* `exists_factorization`: any of the three functions of a unit can give its size to the middle one
  of the three matrices, within the same weight decay.
* `even_of_attained`, `even_of_attained_transpose`: in a layer that attains the bound, each of the
  functions `left j`, `right j` and `out j` is zero or has the squared size `decay / (3 |ι|)`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open Transformer.Grokking.FlatSpectrum

lemma size_eq_zero {D : Type*} [Fintype D] {function : D → ℂ} : size function = 0 ↔ function = 0 :=
  not_iff_not.mp size_ne_zero

lemma zero_or_inv_mul_size {D : Type*} [Fintype D] (function : D → ℂ) :
    function = 0 ∨ (size function)⁻¹ * size function = 1 := by
  by_cases h : function = 0
  · exact .inl h
  · exact .inr (inv_mul_cancel₀ (size_ne_zero.mpr h))

lemma inv_sq_mul_sq_le_one (scale : ℝ) : (scale⁻¹) ^ 2 * scale ^ 2 ≤ 1 := by
  by_cases h : scale = 0
  · simp [h]
  · rw [← mul_pow, inv_mul_cancel₀ h, one_pow]

variable {A B C k ι : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype k] [DecidableEq k]
  [Fintype ι] [DecidableEq ι] [Nonempty ι]

/-- **Any of the three functions of a unit can give its size to the middle matrix**, and the three
matrices still cost no more than the layer. -/
lemma exists_factorization (left : k → A → ℂ) (right : k → B → ℂ) (out : k → C → ℂ)
    (middle : k → ℝ) (choice : (middle = fun j => size (left j)) ∨
      (middle = fun j => size (right j)) ∨ middle = fun j => size (out j)) :
    ∃ (first : Matrix (A × B) k ℂ) (third : Matrix k C ℂ),
      unitTable left right out = first * (diagonal (fun j => (middle j : ℂ)) * third) ∧
      frobeniusSq first + frobeniusSq (diagonal fun j => (middle j : ℂ)) + frobeniusSq third ≤
        weightDecay left right out := by
  rcases choice with rfl | rfl | rfl
  · refine ⟨_, _, unitTable_eq_scaled left right out (outer := fun j => (size (left j))⁻¹)
      (inner := fun _ => 1) fun j => ?_, ?_⟩
    · rcases zero_or_inv_mul_size (left j) with h | h <;> simp [h]
    · rw [frobeniusSq_scaled, weightDecay]
      refine Finset.sum_le_sum fun j _ => ?_
      nlinarith [mul_le_mul_of_nonneg_right (inv_sq_mul_sq_le_one (size (left j)))
        (sq_nonneg (size (right j)))]
  · refine ⟨_, _, unitTable_eq_scaled left right out (outer := fun j => (size (right j))⁻¹)
      (inner := fun _ => 1) fun j => ?_, ?_⟩
    · rcases zero_or_inv_mul_size (right j) with h | h <;> simp [h]
    · rw [frobeniusSq_scaled, weightDecay]
      refine Finset.sum_le_sum fun j _ => ?_
      nlinarith [mul_le_mul_of_nonneg_right (inv_sq_mul_sq_le_one (size (right j)))
        (sq_nonneg (size (left j)))]
  · refine ⟨_, _, unitTable_eq_scaled left right out (outer := fun j => (size (right j))⁻¹)
      (inner := fun j => size (right j) * (size (out j))⁻¹) fun j => ?_, ?_⟩
    · rcases zero_or_inv_mul_size (right j) with h | h
      · simp [h]
      · rcases zero_or_inv_mul_size (out j) with h' | h'
        · simp [h']
        · refine .inr (.inr (.inr ?_))
          linear_combination (size (out j))⁻¹ * size (out j) * h + h'
    · rw [frobeniusSq_scaled, weightDecay]
      refine Finset.sum_le_sum fun j _ => ?_
      nlinarith [mul_le_mul_of_nonneg_right (inv_sq_mul_sq_le_one (size (right j)))
        (sq_nonneg (size (left j))), mul_le_mul_of_nonneg_right
        (inv_sq_mul_sq_le_one (size (out j))) (sq_nonneg (size (right j)))]

variable {left : k → A → ℂ} {right : k → B → ℂ} {out : k → C → ℂ}

/-- **A layer that attains the volume bound spreads its weight decay evenly**: every function of
every unit is zero or has the squared size `decay / (3 |ι|)`. -/
theorem even_of_attained {frame : Matrix C ι ℂ}
    (independent : Function.Injective (unitTable left right out * frame).mulVec)
    (attained : volume frame *
      ((weightDecay left right out / (3 * Fintype.card ι)) ^ 3) ^ Fintype.card ι ≤
        volume (unitTable left right out * frame)) (j : k) :
    (left j = 0 ∨ size (left j) ^ 2 = weightDecay left right out / (3 * Fintype.card ι)) ∧
    (right j = 0 ∨ size (right j) ^ 2 = weightDecay left right out / (3 * Fintype.card ι)) ∧
    (out j = 0 ∨ size (out j) ^ 2 = weightDecay left right out / (3 * Fintype.card ι)) := by
  have hmiddle : ∀ middle : k → ℝ, ((middle = fun j => size (left j)) ∨
      (middle = fun j => size (right j)) ∨ middle = fun j => size (out j)) →
      (middle j = 0 ∨ middle j ^ 2 = weightDecay left right out / (3 * Fintype.card ι)) := by
    intro middle choice
    obtain ⟨first, third, hfactor, hbudget⟩ := exists_factorization left right out middle choice
    rw [hfactor, Matrix.mul_assoc, Matrix.mul_assoc] at independent attained
    exact sizes_of_attained independent hbudget attained j
  exact ⟨(hmiddle _ (.inl rfl)).imp_left size_eq_zero.mp,
    (hmiddle _ (.inr (.inl rfl))).imp_left size_eq_zero.mp,
    (hmiddle _ (.inr (.inr rfl))).imp_left size_eq_zero.mp⟩

/-- One unit of three ones on inputs and answers with one value each. -/
example := even_of_attained (left := fun (_ : Fin 1) (_ : Unit) => 1)
  (right := fun _ (_ : Unit) => 1) (out := fun _ (_ : Unit) => 1)
  (frame := (1 : Matrix Unit Unit ℂ))
  (fun x y h => funext fun _ => by simpa [unitTable, mulVec, dotProduct] using congrFun h ((), ()))
  (by norm_num [volume, weightDecay, size, unitTable, Matrix.mul_apply]) 0

/-- **The same from the inputs to the answers.** -/
theorem even_of_attained_transpose {frame : Matrix (A × B) ι ℂ}
    (independent : Function.Injective ((unitTable left right out)ᵀ * frame).mulVec)
    (attained : volume frame *
      ((weightDecay left right out / (3 * Fintype.card ι)) ^ 3) ^ Fintype.card ι ≤
        volume ((unitTable left right out)ᵀ * frame)) (j : k) :
    (left j = 0 ∨ size (left j) ^ 2 = weightDecay left right out / (3 * Fintype.card ι)) ∧
    (right j = 0 ∨ size (right j) ^ 2 = weightDecay left right out / (3 * Fintype.card ι)) ∧
    (out j = 0 ∨ size (out j) ^ 2 = weightDecay left right out / (3 * Fintype.card ι)) := by
  have hmiddle : ∀ middle : k → ℝ, ((middle = fun j => size (left j)) ∨
      (middle = fun j => size (right j)) ∨ middle = fun j => size (out j)) →
      (middle j = 0 ∨ middle j ^ 2 = weightDecay left right out / (3 * Fintype.card ι)) := by
    intro middle choice
    obtain ⟨first, third, hfactor, hbudget⟩ := exists_factorization left right out middle choice
    rw [hfactor, transpose_mul, transpose_mul, diagonal_transpose, Matrix.mul_assoc,
      Matrix.mul_assoc] at independent attained
    refine sizes_of_attained independent ?_ attained j
    rw [frobeniusSq_transpose, frobeniusSq_transpose]
    linarith
  exact ⟨(hmiddle _ (.inl rfl)).imp_left size_eq_zero.mp,
    (hmiddle _ (.inr (.inl rfl))).imp_left size_eq_zero.mp,
    (hmiddle _ (.inr (.inr rfl))).imp_left size_eq_zero.mp⟩

/-- The same unit, read from its inputs. -/
example := even_of_attained_transpose (left := fun (_ : Fin 1) (_ : Unit) => 1)
  (right := fun _ (_ : Unit) => 1) (out := fun _ (_ : Unit) => 1)
  (frame := (Matrix.of fun _ _ => 1 : Matrix (Unit × Unit) Unit ℂ))
  (fun x y h => funext fun _ => by
    simpa [unitTable, mulVec, dotProduct, Matrix.mul_apply] using congrFun h ())
  (by norm_num [volume, weightDecay, size, unitTable, Matrix.mul_apply]) 0

end Transformer.TwoBases.SelfFound
