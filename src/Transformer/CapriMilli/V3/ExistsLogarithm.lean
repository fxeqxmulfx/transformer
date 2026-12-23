module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs

/-!
# Weights that answer: division modulo 97 on a line

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`. The nonzero residues
are the powers of a generator. With discrete logarithms, a quotient of two residues is read off one
integer between `0` and `295`: `log a + 95 - log b`, where the numerator `0` gets the logarithm
`200`, so that a zero quotient stands past all others (`exists_logarithm`). The first `191`
integers carry the nonzero quotients, twice around the cycle of `96`; from `191` on the quotient is
`0`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (fact97)

attribute [local instance] fact97 in
/-- A logarithm of the residues, and the quotient as a function of one integer. -/
structure QuotientLine where
  /-- The place of a numerator, and of a denominator with the opposite sign. -/
  logarithm : ZMod 97 → ℕ
  /-- The quotient at a place of the line. -/
  quotient : ℕ → ZMod 97
  logarithm_le : ∀ residue, logarithm residue ≤ 200
  unit_le : ∀ residue : (ZMod 97)ˣ, logarithm residue ≤ 95
  quotient_eq_zero : ∀ place, 190 < place → quotient place = 0
  quotient_eq : ∀ (numerator : ZMod 97) (denominator : (ZMod 97)ˣ),
    quotient (logarithm numerator + 95 - logarithm denominator) =
      numerator / (denominator : ZMod 97)

attribute [local instance] fact97 in
/-- **Division modulo `97` is a function of one integer.** -/
theorem exists_quotientLine : Nonempty QuotientLine := by
  classical
  obtain ⟨generator, generates⟩ := IsCyclic.exists_generator (α := (ZMod 97)ˣ)
  have order : orderOf generator = 96 := by
    rw [orderOf_eq_card_of_forall_mem_zpowers generates, Nat.card_eq_fintype_card,
      ZMod.card_units_eq_totient, Nat.totient_prime (by decide)]
  have powers (residue : (ZMod 97)ˣ) : ∃ exponent < 96, generator ^ exponent = residue := by
    have member := (isOfFinOrder_of_finite generator).mem_powers_iff_mem_zpowers.2
      (generates residue)
    rw [(isOfFinOrder_of_finite generator).mem_powers_iff_mem_range_orderOf, order] at member
    simpa using member
  choose exponent exponent_lt exponent_eq using powers
  refine ⟨⟨fun residue => if nonzero : residue ≠ 0 then exponent (Units.mk0 residue nonzero)
      else 200, fun place => if place ≤ 190 then
        ((generator ^ place * (generator ^ 95)⁻¹ : (ZMod 97)ˣ) : ZMod 97) else 0,
    fun residue => ?_, fun residue => ?_, fun place past => ite_eq_right past.not_ge,
    fun numerator denominator => ?_⟩⟩
  · split_ifs with nonzero
    · exact (exponent_lt _).le.trans (by norm_num)
    · exact le_rfl
  · rw [dite_eq_left residue.ne_zero, Units.mk0_val]
    exact Nat.le_of_lt_succ (exponent_lt _)
  · have bottom := exponent_lt denominator
    simp only [dite_eq_left denominator.ne_zero, Units.mk0_val]
    by_cases nonzero : numerator ≠ 0
    · have top := exponent_lt (Units.mk0 numerator nonzero)
      rw [dite_eq_left nonzero, ite_eq_left (by omega)]
      have split : generator ^ (exponent (Units.mk0 numerator nonzero) + 95 -
          exponent denominator) * generator ^ exponent denominator =
          Units.mk0 numerator nonzero * generator ^ 95 := by
        rw [← pow_add, Nat.sub_add_cancel (by omega), pow_add, exponent_eq]
      rw [exponent_eq] at split
      have value : generator ^ (exponent (Units.mk0 numerator nonzero) + 95 -
          exponent denominator) * (generator ^ 95)⁻¹ =
          Units.mk0 numerator nonzero / denominator := by
        rw [eq_div_iff_mul_eq', mul_right_comm, split, mul_inv_cancel_right]
      rw [value, Units.val_div_eq_div_val, Units.val_mk0]
    · rw [dite_eq_right nonzero, ite_eq_right (by omega), not_not.1 nonzero, zero_div]

/-! The witness: at a zero numerator the place is past `190` for every denominator. -/

example (line : QuotientLine) (place : ℕ) (past : 190 < place) := line.quotient_eq_zero place past

end Transformer.CapriMilli.V3
