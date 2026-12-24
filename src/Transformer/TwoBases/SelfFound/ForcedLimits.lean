module

public import Transformer.TwoBases.SelfFound.ForcedCharacters

/-!
# What the exact labels at the least width do not cover

Source: the claims T8a and T8c of the question whether product units find their bases by themselves.
`units_are_characters` and `two_bases_forced` have two hypotheses that a trained network need not
meet: the layer has exactly as many units as there are answers, and its scores are the labels. Each
is needed, and here is what happens without it. (Complex weights are a third; see `ForcedReal`.)

* `one_more_unit_fits`: with one unit more than `|G|` the labels no longer force a character into
  every unit. No unit of the layer given here is idle.
* `lookup_table_fits`: with `|G| ^ 2` units a lookup table reproduces the labels, and no unit of it
  is a character. So at large width the labels alone force a character into no unit; a reason to
  use characters must come from the size of the weights or from the training.
* `powers_rank_answer_first`: with 25 units, far fewer than 97, polynomials of the remainders
  `0, …, 96` give the right answer of `x + c` modulo 97 the strictly largest score on every
  question, and no unit reads a nonconstant wave. A network that only ranks the right answer
  first, which is all that accuracy measures, needs neither 97 units nor a wave.

On the branch `cr-exists`, `src/Transformer/CapriMilli/V3/Exists.lean` writes down weights of the
trained architecture that rank the answer of every question `a / b + c` first. They read the
quotient off a line of discrete logarithms and the sum off a line of integers, by staircases and
without waves.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

local instance fact97Limits : Fact (Nat.Prime 97) := ⟨by decide⟩

section Wider

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

omit [Fintype G] in
/-- The indicator of an element of a nontrivial group is no multiple of a character. -/
lemma indicator_ne_character [Nontrivial G] (element : G) (character : AddChar G ℂ) (scale : ℂ) :
    (fun x => if x = element then (1 : ℂ) else 0) ≠ fun x => scale * character x := by
  intro h
  obtain ⟨other, hother⟩ := exists_ne element
  have hzero := congrFun h other
  have hone := congrFun h element
  simp only [hother, ite_false, ite_true] at hzero hone
  rcases mul_eq_zero.mp hzero.symm with hscale | hvalue
  · simp [hscale] at hone
  · exact (character.val_isUnit other).ne_zero hvalue

/-- **One unit more than the group has elements, and a unit without a character is possible.** The
unit of the trivial character is split into two, one for `x = 0` and one for the rest, and no
function of any unit is zero. -/
theorem one_more_unit_fits [Nontrivial G] :
    Fintype.card (Option (AddChar G ℂ)) = Fintype.card G + 1 ∧
    ∃ left right out : Option (AddChar G ℂ) → G → ℂ, FitsLabels left right out ∧
      (∀ j, left j ≠ 0 ∧ right j ≠ 0 ∧ out j ≠ 0) ∧
      ∃ j, ∀ (character : AddChar G ℂ) (scale : ℂ), left j ≠ fun x => scale * character x := by
  classical
  have hcard : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  refine ⟨by rw [Fintype.card_option, AddChar.card_eq], fun
      | none, x => if x = 0 then 1 else 0
      | some character, x => character x - if character = 0 ∧ x = 0 then 1 else 0,
    fun
      | none, _ => 1
      | some character, y => character y,
    fun
      | none, _ => 1 / Fintype.card G
      | some character, q => conj (character q) / Fintype.card G, ?_, ?_, none, ?_⟩
  · intro x y q
    rw [← characterLayer_fits, unitScores, unitScores, Fintype.sum_option]
    simp_rw [sub_mul, Finset.sum_sub_distrib]
    have h : ∑ character : AddChar G ℂ, (if character = 0 ∧ x = 0 then (1 : ℂ) else 0) *
        character y * (conj (character q) / Fintype.card G) =
        (if x = 0 then 1 else 0) * 1 * (1 / Fintype.card G) := by
      rw [Finset.sum_eq_single 0 (fun character _ hne => by simp [hne]) (by simp)]
      simp
    rw [h]
    ring
  · obtain ⟨other, hother⟩ := exists_ne (0 : G)
    rintro (_ | character)
    · exact ⟨fun h => by simpa using congrFun h 0, fun h => by simpa using congrFun h 0,
        fun h => by simpa [hcard] using congrFun h 0⟩
    · exact ⟨fun h => (character.val_isUnit other).ne_zero
          (by simpa [hother] using congrFun h other),
        fun h => by simpa using congrFun h 0, fun h => by simpa [hcard] using congrFun h 0⟩
  · exact indicator_ne_character 0

example := one_more_unit_fits (G := ZMod 97)

/-- **A lookup table reproduces the labels as well**, with one unit for each question, and none of
its functions is a multiple of a character. -/
theorem lookup_table_fits [Nontrivial G] :
    ∃ left right out : G × G → G → ℂ, FitsLabels left right out ∧
      ∀ (question : G × G) (character : AddChar G ℂ) (scale : ℂ),
        (left question ≠ fun x => scale * character x) ∧
        (right question ≠ fun y => scale * character y) ∧
        out question ≠ fun q => scale * character q := by
  refine ⟨fun question x => if x = question.1 then 1 else 0,
    fun question y => if y = question.2 then 1 else 0,
    fun question q => if q = question.1 + question.2 then 1 else 0, fun x y q => ?_,
    fun question character scale => ⟨indicator_ne_character _ _ _, indicator_ne_character _ _ _,
      indicator_ne_character _ _ _⟩⟩
  rw [unitScores, Fintype.sum_prod_type, Finset.sum_eq_single x (fun other _ hne => by
    simp [hne.symm]) (by simp), Finset.sum_eq_single y (fun other _ hne => by simp [hne.symm])
    (by simp)]
  simp

example := lookup_table_fits (G := ZMod 97)

end Wider

section RankOnly

/-- The coefficients of `s ^ total` in `-(s - q) ^ 2 (s - q - 97) ^ 2`. -/
def powerCoefficient (total : ℕ) (q : ℂ) : ℂ :=
  match total with
  | 0 => -(q ^ 4 + 194 * q ^ 3 + 9409 * q ^ 2)
  | 1 => 4 * q ^ 3 + 582 * q ^ 2 + 18818 * q
  | 2 => -(6 * q ^ 2 + 582 * q + 9409)
  | 3 => 4 * q + 194
  | 4 => -1
  | _ => 0

/-- With the powers `0, …, 4` of the two inputs, 25 units compute `-(t (t - 97)) ^ 2` at
`t = x + c - q`, where the remainders are read as the integers `0, …, 96`. -/
lemma powerScores_eq (first second answer : ZMod 97) :
    unitScores (fun (unit : Fin 5 × Fin 5) x => (x.val : ℂ) ^ (unit.1 : ℕ))
      (fun unit y => (y.val : ℂ) ^ (unit.2 : ℕ))
      (fun unit q => (unit.1 + unit.2 : ℕ).choose unit.1 *
        powerCoefficient (unit.1 + unit.2) q.val) first second answer =
      ((-(((first.val + second.val - answer.val : ℤ) *
        (first.val + second.val - answer.val - 97) : ℤ) : ℝ) ^ 2 : ℝ) : ℂ) := by
  simp only [unitScores, Fintype.sum_prod_type, Fin.sum_univ_five, powerCoefficient, Nat.choose,
    Fin.val_zero, Fin.val_one, Fin.val_two, Fin.isValue]
  push_cast
  norm_num [Nat.choose]
  ring

/-- **Right answers first, with 25 units and no wave.** Some layer of 25 product units gives the
answer `x + c` modulo 97 a strictly larger score than every other candidate, on every question, and
no unit of it reads a multiple of a nonconstant wave. All scores are real. -/
theorem powers_rank_answer_first :
    ∃ left right out : Fin 5 × Fin 5 → ZMod 97 → ℂ,
      (∀ first second candidate, candidate ≠ first + second →
        (unitScores left right out first second candidate).re <
          (unitScores left right out first second (first + second)).re) ∧
      ∀ unit (wave : AddChar (ZMod 97) ℂ), wave ≠ 0 → ∀ scale ≠ 0,
        (left unit ≠ fun x => scale * wave x) ∧ right unit ≠ fun y => scale * wave y := by
  have no_wave : ∀ (power : ℕ) (wave : AddChar (ZMod 97) ℂ), wave ≠ 0 → ∀ scale ≠ 0,
      (fun x : ZMod 97 => (x.val : ℂ) ^ power) ≠ fun x => scale * wave x := by
    intro power wave hwave scale hscale h
    have hzero := congrFun h 0
    rcases Nat.eq_zero_or_pos power with hpower | hpower
    · subst hpower
      refine hwave (DFunLike.ext _ _ fun x => ?_)
      have hx := congrFun h x
      simp only [pow_zero, AddChar.map_zero_eq_one, mul_one] at hzero hx
      rw [← hzero, one_mul] at hx
      simpa using hx.symm
    · simp [ZMod.val_zero, hpower.ne', hscale.symm] at hzero
  refine ⟨fun unit x => (x.val : ℂ) ^ (unit.1 : ℕ), fun unit y => (y.val : ℂ) ^ (unit.2 : ℕ),
    fun unit q => (unit.1 + unit.2 : ℕ).choose unit.1 * powerCoefficient (unit.1 + unit.2) q.val,
    fun first second candidate hne => ?_,
    fun unit wave hwave scale hscale => ⟨no_wave unit.1 wave hwave scale hscale,
      no_wave unit.2 wave hwave scale hscale⟩⟩
  rw [powerScores_eq, powerScores_eq, Complex.ofReal_re, Complex.ofReal_re]
  have right : ((first.val + second.val - (first + second).val : ℤ) *
      (first.val + second.val - (first + second).val - 97) : ℤ) = 0 := by
    have hvalue := ZMod.val_add first second
    have hfirst := ZMod.val_lt first
    have hsecond := ZMod.val_lt second
    rcases Nat.lt_or_ge (first.val + second.val) 97 with hsmall | hlarge
    · rw [Nat.mod_eq_of_lt hsmall] at hvalue
      rw [mul_eq_zero]
      omega
    · rw [Nat.mod_eq_sub_mod hlarge, Nat.mod_eq_of_lt (by omega)] at hvalue
      rw [mul_eq_zero]
      omega
  have wrong : ((first.val + second.val - candidate.val : ℤ) *
      (first.val + second.val - candidate.val - 97) : ℤ) ≠ 0 := by
    intro h
    apply hne
    have hdivides : ((first.val + second.val - candidate.val : ℤ) : ZMod 97) = 0 := by
      rcases mul_eq_zero.mp h with h | h
      · rw [h, Int.cast_zero]
      · rw [sub_eq_zero.mp h]
        rfl
    push_cast [ZMod.natCast_zmod_val] at hdivides
    exact (sub_eq_zero.mp hdivides).symm
  rw [right, Int.cast_zero, zero_pow two_ne_zero, neg_zero, neg_lt_zero]
  exact sq_pos_of_ne_zero (Int.cast_ne_zero.mpr wrong)

end RankOnly

end Transformer.TwoBases.SelfFound
