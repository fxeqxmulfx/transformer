module

public import Transformer.TwoBases.SelfFound.SizePairing

/-!
# The labels cost at least `|G| ^ (3/2)`, and only single characters attain it

Source: the claim T8b of the question whether product units find their bases by themselves. The
layer may have any number of units. Its cost here is the sum over the units of the product of the
three sizes.

* `sum_unitPairing`: the units of a layer that fits, paired with the table of the labels, give
  `|G|²` together, because the table has `|G|²` ones.
* `least_size` (T8b): each unit meets the table with at most `√|G|` times the product of its sizes
  (`norm_unitPairing_le`), so the products sum to at least `|G| ^ (3/2)`. When they sum to exactly
  that, every unit attains its own bound, and then it is a single character.

The proof names no character: it uses Cauchy–Schwarz on the pairs with a given sum, and characters
appear at the end, as the only functions whose product depends on the sum alone. Morwani, Edelman,
Oncescu, Zhao and Kakade (arXiv 2311.07568, §4) bound the correlation of one neuron with the
labels as well, for the activation `x²` and the maximal `L_{2,3}` margin over networks of width at
least `4 (p - 1)`; here the labels are fitted exactly, the units multiply, and the width is free.

What is built in: a unit multiplies one function of each input, and the weights are complex.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- A unit that attains the bound of its pairing is one character: `left` and `right` are multiples
of it and `out` of its conjugate. -/
theorem exists_character_of_unitPairing_eq {left right out : G → ℂ} (left_ne : left ≠ 0)
    (right_ne : right ≠ 0) (out_ne : out ≠ 0)
    (attained : √(Fintype.card G) * (size left * size right * size out) ≤
      ‖unitPairing left right out‖) : ∃ character : AddChar G ℂ,
      (∃ scale ≠ 0, ∀ x, left x = scale * character x) ∧
      (∃ scale ≠ 0, ∀ x, right x = scale * character x) ∧
      ∃ scale ≠ 0, ∀ x, out x = scale * conj (character x) := by
  have neg_ne : ∀ {function : G → ℂ}, function ≠ 0 → (fun x => function (-x)) ≠ 0 := by
    intro function h hneg
    refine h (funext fun x => ?_)
    simpa using congrFun hneg (-x)
  obtain ⟨hleft, hright, character, hl, hr⟩ := exists_character_of_mul_eq
    (both := fun z => meeting left right z / Fintype.card G)
    (mul_eq_of_unitPairing_eq out_ne attained) left_ne right_ne
  obtain ⟨-, hout, other, hl', ho⟩ := exists_character_of_mul_eq
    (both := fun z => meeting left (fun x => out (-x)) z / Fintype.card G)
    (mul_eq_of_unitPairing_eq (out := fun x => right (-x)) (neg_ne right_ne) (by
      rw [unitPairing_swap, size_neg, size_neg]
      calc _ = √(Fintype.card G) * (size left * size right * size out) := by ring
        _ ≤ _ := attained)) left_ne (neg_ne out_ne)
  have hsame : ∀ x, other x = character x := fun x =>
    mul_left_cancel₀ hleft ((hl' x).symm.trans (hl x))
  refine ⟨character, ⟨_, hleft, hl⟩, ⟨_, hright, hr⟩, out 0, by simpa using hout, fun x => ?_⟩
  have h := ho (-x)
  simp only [neg_neg, neg_zero] at h
  rw [h, hsame, AddChar.map_neg_eq_conj]

variable [DecidableEq G] {k : Type*} [Fintype k]

/-- The units of a layer that fits give the number of right cells, `|G|²`. -/
lemma sum_unitPairing {left right out : k → G → ℂ} (fits : FitsLabels left right out) :
    ∑ j, unitPairing (left j) (right j) (out j) = (Fintype.card G : ℂ) ^ 2 := by
  calc ∑ j, unitPairing (left j) (right j) (out j)
      = ∑ x, ∑ y, unitScores left right out x y (x + y) := by
        simp only [unitPairing, unitScores]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun x _ => Finset.sum_comm
    _ = (Fintype.card G : ℂ) ^ 2 := by
        simp only [fits _ _ _, ite_true, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
        ring

/-- **T8b.** At any width the labels cost at least `|G| ^ (3/2)`, and a layer that attains it has a
single character in every unit that is not zero. -/
theorem least_size {left right out : k → G → ℂ} (fits : FitsLabels left right out) :
    (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) ≤ ∑ j, size (left j) * size (right j) * size (out j) ∧
    ((∑ j, size (left j) * size (right j) * size (out j)) = (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) →
      ∀ j, size (left j) * size (right j) * size (out j) ≠ 0 → ∃ character : AddChar G ℂ,
        (∃ scale ≠ 0, ∀ x, left j x = scale * character x) ∧
        (∃ scale ≠ 0, ∀ x, right j x = scale * character x) ∧
        ∃ scale ≠ 0, ∀ x, out j x = scale * conj (character x)) := by
  have hcard : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have hroot : 0 < √(Fintype.card G : ℝ) := Real.sqrt_pos.mpr hcard
  have hpower : √(Fintype.card G : ℝ) * (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) =
      (Fintype.card G : ℝ) ^ 2 := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_add hcard, ← Real.rpow_natCast]
    norm_num
  have hunit := fun j => norm_unitPairing_le (left j) (right j) (out j)
  have htotal : (Fintype.card G : ℝ) ^ 2 ≤ ∑ j, ‖unitPairing (left j) (right j) (out j)‖ := by
    have h := norm_sum_le univ fun j => unitPairing (left j) (right j) (out j)
    rwa [sum_unitPairing fits, norm_pow, Complex.norm_natCast] at h
  have hbound : (Fintype.card G : ℝ) ^ 2 ≤ √(Fintype.card G : ℝ) *
      ∑ j, size (left j) * size (right j) * size (out j) := by
    rw [Finset.mul_sum]
    exact htotal.trans (Finset.sum_le_sum fun j _ => hunit j)
  refine ⟨le_of_mul_le_mul_left (hpower.trans_le hbound) hroot, fun heq j hj => ?_⟩
  have hsum : ∑ j, ‖unitPairing (left j) (right j) (out j)‖ =
      ∑ j, √(Fintype.card G : ℝ) * (size (left j) * size (right j) * size (out j)) := by
    refine le_antisymm (Finset.sum_le_sum fun j _ => hunit j) ?_
    rw [← Finset.mul_sum, heq, hpower]
    exact htotal
  have hattained := (Finset.sum_eq_sum_iff_of_le fun j _ => hunit j).mp hsum j (mem_univ j)
  exact exists_character_of_unitPairing_eq
    (size_ne_zero.mp (left_ne_zero_of_mul (left_ne_zero_of_mul hj)))
    (size_ne_zero.mp (right_ne_zero_of_mul (left_ne_zero_of_mul hj)))
    (size_ne_zero.mp (right_ne_zero_of_mul hj)) hattained.ge

/-- One unit of three ones fits the labels of the group with one element, and it costs `1`. -/
example (j : Fin 1)
    (nonzero : size (1 : ZMod 1 → ℂ) * size (1 : ZMod 1 → ℂ) * size (1 : ZMod 1 → ℂ) ≠ 0) :
    ∃ character : AddChar (ZMod 1) ℂ, ∃ scale ≠ 0, ∀ x, (1 : ZMod 1 → ℂ) x = scale * character x :=
  let ⟨character, hleft, _⟩ := (least_size (G := ZMod 1) (left := fun _ : Fin 1 => 1)
      (right := fun _ => 1) (out := fun _ => 1)
      (fun x y z => by simp [unitScores, Subsingleton.elim z (x + y)])).2 (by simp [size]) j nonzero
  ⟨character, hleft⟩

end Transformer.TwoBases.SelfFound
