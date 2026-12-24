module

public import Transformer.TwoBases.SelfFound.Defs

/-!
# A product that depends on the sum alone is a character

Source: the question whether product units find their bases by themselves. This is where characters
come from in the claims about size and weight decay: no one names them before.

* `exists_character_of_mul_eq`: if `left x · right y` depends on `x + y` alone and is not zero, both
  functions are multiples of one character of the group.
* `exists_character_of_products`: if also `left x · out z` depends on `z - x` alone, `out` is a
  multiple of the conjugate of the same character.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G]

/-- **A product that depends on the sum alone is a character.** If `left x · right y = both (x + y)`
for all `x` and `y`, and neither function is zero, both are multiples of one character. -/
theorem exists_character_of_mul_eq {left right both : G → ℂ}
    (product : ∀ x y, left x * right y = both (x + y)) (left_ne : left ≠ 0) (right_ne : right ≠ 0) :
    left 0 ≠ 0 ∧ right 0 ≠ 0 ∧ ∃ character : AddChar G ℂ,
      (∀ x, left x = left 0 * character x) ∧ ∀ x, right x = right 0 * character x := by
  obtain ⟨x₀, hx₀⟩ := Function.ne_iff.mp left_ne
  obtain ⟨y₀, hy₀⟩ := Function.ne_iff.mp right_ne
  have moves : ∀ x y, left (x + y) * right 0 = left x * right y := fun x y => by
    rw [product, product, add_zero]
  have swaps : ∀ x, left 0 * right x = left x * right 0 := fun x => by
    rw [product, product, zero_add, add_zero]
  have hzero : left 0 * right 0 ≠ 0 := fun h => by
    have hboth : left x₀ * right y₀ ≠ 0 := mul_ne_zero hx₀ hy₀
    rw [← moves] at hboth
    have hright := right_ne_zero_of_mul hboth
    have hleft := (mul_eq_zero.mp h).resolve_right hright
    have := swaps (x₀ + y₀)
    rw [hleft, zero_mul] at this
    exact hboth this.symm
  have hleft := left_ne_zero_of_mul hzero
  have hright := right_ne_zero_of_mul hzero
  refine ⟨hleft, hright, ⟨fun x => left x / left 0, div_self hleft, fun x y => ?_⟩, fun x => ?_,
    fun x => ?_⟩
  · have h := moves x y
    have hs := swaps y
    field_simp
    apply mul_right_cancel₀ hright
    linear_combination left 0 * h + left x * hs
  · exact (mul_div_cancel₀ (left x) hleft).symm
  · apply mul_left_cancel₀ hleft
    change left 0 * right x = left 0 * (right 0 * (left x / left 0))
    rw [swaps x]
    field_simp

example : ∃ character : AddChar (ZMod 5) ℂ, ∀ x, (fun _ => 2 : ZMod 5 → ℂ) x = 2 * character x :=
  let ⟨_, _, character, hleft, _⟩ := exists_character_of_mul_eq (G := ZMod 5) (left := fun _ => 2)
    (right := fun _ => 3) (both := fun _ => 6) (fun _ _ => by norm_num)
    (Function.ne_iff.mpr ⟨0, by norm_num⟩) (Function.ne_iff.mpr ⟨0, by norm_num⟩)
  ⟨character, hleft⟩


variable [Finite G]

/-- **A unit is one character** when `left x · right y` depends on `x + y` alone, `left x · out z`
on `z - x` alone, and none of its functions is zero: `left` and `right` are multiples of the
character and `out` of its conjugate. -/
theorem exists_character_of_products {left right out both apart : G → ℂ}
    (product : ∀ x y, left x * right y = both (x + y))
    (written : ∀ x z, left x * out (-z) = apart (x + z))
    (left_ne : left ≠ 0) (right_ne : right ≠ 0) (out_ne : out ≠ 0) :
    left 0 ≠ 0 ∧ right 0 ≠ 0 ∧ out 0 ≠ 0 ∧ ∃ character : AddChar G ℂ,
      (∀ x, left x = left 0 * character x) ∧ (∀ x, right x = right 0 * character x) ∧
      ∀ x, out x = out 0 * conj (character x) := by
  have neg_ne : (fun x => out (-x)) ≠ 0 := fun hneg =>
    out_ne (funext fun x => by simpa using congrFun hneg (-x))
  obtain ⟨hleft, hright, character, hl, hr⟩ := exists_character_of_mul_eq product left_ne right_ne
  obtain ⟨-, hout, other, hl', ho⟩ := exists_character_of_mul_eq written left_ne neg_ne
  have hsame : ∀ x, other x = character x := fun x =>
    mul_left_cancel₀ hleft ((hl' x).symm.trans (hl x))
  refine ⟨hleft, hright, by simpa using hout, character, hl, hr, fun x => ?_⟩
  have h := ho (-x)
  simp only [neg_neg, neg_zero] at h
  rw [h, hsame, AddChar.map_neg_eq_conj]

example := exists_character_of_products (G := ZMod 5) (left := fun _ => 2) (right := fun _ => 3)
  (out := fun _ => 5) (both := fun _ => 6) (apart := fun _ => 10) (fun _ _ => by norm_num)
  (fun _ _ => by norm_num) (Function.ne_iff.mpr ⟨0, by norm_num⟩)
  (Function.ne_iff.mpr ⟨0, by norm_num⟩) (Function.ne_iff.mpr ⟨0, by norm_num⟩)

end Transformer.TwoBases.SelfFound
