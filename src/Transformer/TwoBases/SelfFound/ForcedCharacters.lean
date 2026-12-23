module

public import Transformer.TwoBases.SelfFound.ForcedUnits

/-!
# The labels of a sum force a character into every unit

Source: the claim T8a of the question whether product units find their bases by themselves.

* `units_values`: in a layer of `|G|` units that reproduces the labels of `x + y` in a finite
  commutative group, the three functions of a unit are a character, the same character and its
  conjugate, times their values at `0`; those three values multiply to `1 / |G|`.
* `units_are_characters` (T8a) is the same without the values.

`unit_moves` gives `left j (x + y) · right j 0 = left j x · right j y`. At `x = 0` the two functions
of a unit agree up to a scale, and divided by its value at `0` the first one turns a sum into a
product, which is the definition of a character. Two units with one character would give two equal
columns, and the columns are independent.

Morwani, Edelman, Oncescu, Zhao and Kakade (arXiv 2311.07568, §4) find one frequency in each neuron
of a network with at least `4 (p - 1)` neurons that maximizes the `L_{2,3}` margin of the sum
modulo `p`. Here nothing is maximized: the exact labels and the width `|G|` take the place of the
margin, and the group is any finite commutative group. What the theorem does not cover, wider
layers and layers that only rank the right answer first, is the subject of `ForcedLimits`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] [Fintype G] {k : Type*} [Fintype k]

/-- Two characters are orthogonal over the group. -/
lemma sum_conj_mul (first second : AddChar G ℂ) [Decidable (first = second)] :
    ∑ x, conj (first x) * second x = if first = second then (Fintype.card G : ℂ) else 0 := by
  have h : ∀ x, conj (first x) * second x = (second - first) x := fun x => by
    rw [AddChar.sub_apply, AddChar.map_neg_eq_conj, mul_comm]
  simp_rw [h]
  split_ifs with heq
  · simp [heq]
  · exact AddChar.sum_eq_zero_iff_ne_zero.mpr (sub_ne_zero.mpr (Ne.symm heq))

/-- The character of a unit: its first function divided by its value at `0`, when the unit moves
with the sum. -/
noncomputable def unitCharacter (left right : G → ℂ)
    (moves : ∀ x y, left (x + y) * right 0 = left x * right y)
    (left_ne : left 0 ≠ 0) (right_ne : right 0 ≠ 0) : AddChar G ℂ where
  toFun x := left x / left 0
  map_zero_eq_one' := div_self left_ne
  map_add_eq_mul' x y := by
    have h := moves 0 y
    rw [zero_add] at h
    field_simp
    apply mul_right_cancel₀ right_ne
    linear_combination left 0 * moves x y - left x * h

variable [DecidableEq G]

/-- What the labels say about one layer of `|G|` units, before any scale is named: each unit has a
character, and its three functions are multiples of it by their values at `0`. -/
theorem units_values (width : Fintype.card k = Fintype.card G) {left right out : k → G → ℂ}
    (fits : FitsLabels left right out) :
    ∃ frequency : k ≃ AddChar G ℂ, ∀ j,
      (∀ x, left j x = left j 0 * frequency j x) ∧ (∀ x, right j x = right j 0 * frequency j x) ∧
      (∀ x, out j x = out j 0 * conj (frequency j x)) ∧
      left j 0 * right j 0 * out j 0 * Fintype.card G = 1 := by
  classical
  have dual := table_dual (target := fun x y => x + y) (base := (0 : G)) width add_zero fits
  have moves := unit_moves (target := fun x y => x + y) (base := (0 : G)) width add_zero fits
  have some_ne : ∀ j, ∃ y, left j y * right j 0 ≠ 0 := fun j => by
    by_contra! h
    simpa [h] using dual j j
  have right_ne : ∀ j, right j 0 ≠ 0 := fun j => by
    obtain ⟨y, hy⟩ := some_ne j
    exact right_ne_zero_of_mul hy
  have left_ne : ∀ j, left j 0 ≠ 0 := fun j h => by
    obtain ⟨y, hy⟩ := some_ne j
    apply hy
    simpa [h] using moves j 0 y
  set character : k → AddChar G ℂ := fun j =>
    unitCharacter (left j) (right j) (moves j) (left_ne j) (right_ne j) with hcharacter
  have hleft : ∀ j x, left j x = left j 0 * character j x := fun j x =>
    (mul_div_cancel₀ (left j x) (left_ne j)).symm
  have hright : ∀ j x, right j x = right j 0 * character j x := fun j x => by
    have h := moves j 0 x
    rw [zero_add, hleft j x] at h
    apply mul_left_cancel₀ (left_ne j)
    linear_combination -h
  have injective : Function.Injective character := fun i j hij => by
    by_contra hne
    have hsum : ∀ m, ∑ y, out i y * (left m y * right m 0) =
        left m 0 * right m 0 * ∑ y, out i y * character m y := fun m => by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun y _ => by rw [hleft m y]; ring
    have hii := dual i i
    have hdistinct := dual i j
    rw [hsum, ite_eq_left rfl] at hii
    rw [hsum, ite_eq_right hne, ← hij] at hdistinct
    rw [(mul_eq_zero.mp hdistinct).resolve_left (mul_ne_zero (left_ne j) (right_ne j)),
      mul_zero] at hii
    exact zero_ne_one hii
  have hout : ∀ j x, left j 0 * right j 0 * Fintype.card G * out j x = conj (character j x) := by
    intro j y
    have h : ∑ x, conj (character j x) * ∑ i, left i x * right i 0 * out i y =
        left j 0 * right j 0 * Fintype.card G * out j y := by
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      have hi : ∀ i, ∑ x, conj (character j x) * (left i x * right i 0 * out i y) =
          (if j = i then (Fintype.card G : ℂ) else 0) * (left i 0 * right i 0 * out i y) := by
        intro i
        have hsum := sum_conj_mul (character j) (character i)
        simp only [injective.eq_iff] at hsum
        rw [← hsum, Finset.sum_mul]
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [hleft i x]
        ring
      simp_rw [hi]
      simp
      ring
    rw [← h]
    have hfit : ∀ x, ∑ i, left i x * right i 0 * out i y = if y = x + 0 then 1 else 0 :=
      fun x => fits x 0 y
    simp [hfit]
  have width' : Fintype.card k = Fintype.card (AddChar G ℂ) := width.trans AddChar.card_eq.symm
  refine ⟨Equiv.ofBijective character
    ((Fintype.bijective_iff_injective_and_card character).mpr ⟨injective, width'⟩),
    fun j => ⟨hleft j, hright j, fun x => ?_, ?_⟩⟩
  · have hzero := hout j 0
    rw [AddChar.map_zero_eq_one, map_one] at hzero
    calc out j x = (left j 0 * right j 0 * Fintype.card G * out j 0) * out j x := by
          rw [hzero, one_mul]
      _ = out j 0 * conj (character j x) := by rw [← hout j x]; ring
  · have hzero := hout j 0
    rw [AddChar.map_zero_eq_one, map_one] at hzero
    linear_combination hzero

example := units_values (G := ZMod 97) AddChar.card_eq characterLayer_fits

/-- **T8a.** A layer with as many units as the group has elements that reproduces the labels has
one character in each unit, and each character once. No character stands in the hypotheses: they
are the labels and the number of units. -/
theorem units_are_characters (width : Fintype.card k = Fintype.card G)
    {left right out : k → G → ℂ} (fits : FitsLabels left right out) :
    ∃ frequency : k ≃ AddChar G ℂ, ∀ j,
      (∃ scale ≠ 0, ∀ x, left j x = scale * frequency j x) ∧
      (∃ scale ≠ 0, ∀ x, right j x = scale * frequency j x) ∧
      ∃ scale ≠ 0, ∀ x, out j x = scale * conj (frequency j x) := by
  obtain ⟨frequency, values⟩ := units_values width fits
  refine ⟨frequency, fun j => ?_⟩
  obtain ⟨hleft, hright, hout, product⟩ := values j
  have nonzero : left j 0 * right j 0 * out j 0 ≠ 0 := fun h => by simp [h] at product
  have pair_nonzero := left_ne_zero_of_mul nonzero
  exact ⟨⟨_, left_ne_zero_of_mul pair_nonzero, hleft⟩,
    ⟨_, right_ne_zero_of_mul pair_nonzero, hright⟩, ⟨_, right_ne_zero_of_mul nonzero, hout⟩⟩

example := units_are_characters (G := ZMod 97) AddChar.card_eq characterLayer_fits

end Transformer.TwoBases.SelfFound
