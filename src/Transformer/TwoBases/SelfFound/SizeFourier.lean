module

public import Transformer.TwoBases.SelfFound.SizeSpectrum

/-!
# The least weight decay is attained at every sufficient width

Source: the question whether weight decay makes product units find their bases by themselves, for
one operation.

* `exists_least_decay`: at every width of at least `|G|` some layer reproduces the labels of the sum
  with weight decay `3 |G| ^ (4/3)`: one unit for each character, all of amplitude `|G| ^ (-1/3)`.
  With `least_decay` this is the least weight decay of a fit, so `spectrum_of_least_decay` speaks
  about layers that exist.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]

/-- The labels of the sum through the characters: `1` where `z = x + y`. -/
lemma sum_character_labels (x y z : G) :
    ∑ character : AddChar G ℂ, character x * character y * conj (character z) =
      if z = x + y then (Fintype.card G : ℂ) else 0 := by
  have hterm : ∀ character : AddChar G ℂ, character x * character y * conj (character z) =
      character (x + y - z) := fun character => by
    rw [sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj]
  simp only [hterm, AddChar.sum_apply_eq_ite, sub_eq_zero, eq_comm (a := z)]

/-- **At every width of at least `|G|` some layer reproduces the labels with weight decay
`3 |G| ^ (4/3)`.** Together with `least_decay` this is the least weight decay of a fit. -/
theorem exists_least_decay (width : Fintype.card G ≤ Fintype.card k) :
    ∃ left right out : k → G → ℂ, FitsLabels left right out ∧
      weightDecay left right out = 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ) := by
  classical
  have hcard : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  rw [rpow_four_thirds hcard]
  have hcube := rpow_third_cube hcard.le
  have hroot : 0 < (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) := Real.rpow_pos_of_pos hcard _
  generalize (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) = root at hcube hroot ⊢
  obtain ⟨unit⟩ : Nonempty (AddChar G ℂ ↪ k) :=
    Function.Embedding.nonempty_of_card_le (AddChar.card_eq.trans_le width)
  set wave : k → G → ℂ := Function.extend unit (fun character x => (root⁻¹ : ℝ) * character x) 0
    with hwave
  have hunit : ∀ character, wave (unit character) = fun x => (root⁻¹ : ℝ) * character x :=
    fun character => unit.injective.extend_apply _ _ _
  have hrest : ∀ j ∉ Set.range unit, wave j = 0 := fun j hj => Function.extend_apply' _ _ _ hj
  refine ⟨wave, wave, fun j x => conj (wave j x), fun x y z => ?_, ?_⟩
  · calc unitScores wave wave (fun j x => conj (wave j x)) x y z
        = ∑ character : AddChar G ℂ, ((root⁻¹ : ℝ) : ℂ) ^ 3 *
            (character x * character y * conj (character z)) := by
          refine (Fintype.sum_of_injective unit unit.injective _ _ (fun j hj => ?_)
            fun character => ?_).symm
          · simp [hrest j hj]
          · simp only [hunit, map_mul, Complex.conj_ofReal]
            ring
      _ = if z = x + y then 1 else 0 := by
          rw [← Finset.mul_sum, sum_character_labels, mul_ite, mul_zero]
          congr 1
          rw [← Complex.ofReal_natCast, ← hcube, ← Complex.ofReal_pow, ← Complex.ofReal_mul]
          norm_cast
          field_simp
  · have hsize : ∀ character, size (wave (unit character)) ^ 2 = Fintype.card G * (root⁻¹) ^ 2 :=
      fun character => size_sq_of_norm fun x => by
        rw [hunit, norm_mul, AddChar.norm_apply, mul_one, Complex.norm_real, Real.norm_eq_abs,
          abs_of_pos (by positivity)]
    calc weightDecay wave wave (fun j x => conj (wave j x))
        = ∑ _character : AddChar G ℂ, 3 * (Fintype.card G * (root⁻¹) ^ 2) := by
          refine (Fintype.sum_of_injective unit unit.injective _ _ (fun j hj => ?_)
            fun character => ?_).symm
          · simp [hrest j hj, size]
          · have hconj : size (fun x => conj (wave (unit character) x)) =
                size (wave (unit character)) := by simp only [size, RCLike.norm_conj]
            rw [hconj, hsize]
            ring
      _ = 3 * (Fintype.card G * root) := by
          rw [Finset.sum_const, Finset.card_univ, AddChar.card_eq, nsmul_eq_mul, ← hcube]
          field_simp

/-- The least weight decay for the sum modulo `5` in a layer of `8` units. -/
example := exists_least_decay (G := ZMod 5) (k := Fin 8) (by simp)

/-- In such a layer every character has its unit. -/
example : ∃ (left right out : Fin 8 → ZMod 5 → ℂ) (unit : AddChar (ZMod 5) ℂ ↪ Fin 8),
    ∀ character, IsCharacterUnit left right out (unit character) character :=
  let ⟨left, right, out, fits, attained⟩ := exists_least_decay (G := ZMod 5) (k := Fin 8) (by simp)
  let ⟨unit, _, carries⟩ := spectrum_of_least_decay fits attained
  ⟨left, right, out, unit, fun character => (carries character).1⟩

end Transformer.TwoBases.SelfFound
