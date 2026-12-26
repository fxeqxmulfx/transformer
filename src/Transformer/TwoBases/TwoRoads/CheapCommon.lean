module

public import Transformer.TwoBases.TwoRoads.CharacterShares
public import Transformer.TwoBases.TwoRoads.Legendre
public import Transformer.TwoBases.TwoRoads.Phases

/-!
# The common road with real weights, a character at a time

Source: `experiments/capri_milli_convergence/tracks/roads.md`, the common road, which divides by
characters and adds by a table. A tool of `RealPrices`.

`cheapWeights` are real weights of the common road that give exactly what the guess of the
standstill misses (`commonScores_cheapWeights`): nine units for each of the 94 characters that are
not real (`Phases`), and one unit for the Legendre symbol.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open scoped ComplexConjugate
open Transformer.DirichletClocks (chi chi_eq_one_iff chi_mul chi_zero)
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Transformer.TwoBases.Standstill (guess label missed)

attribute [local instance] fact97

/-- The characters that are not real: all but the constant one and the Legendre symbol. -/
abbrev NotReal := {character : ZMod 96 // character + character ≠ 0}

/-- A unit for the Legendre symbol, and nine for each character that is not real. -/
abbrev CheapUnit := Option (NotReal × ZMod 3 × ZMod 3)

/-- The row of `a`. -/
noncomputable def cheapNumerator : CheapUnit → ZMod 97 → ℝ
  | some (character, turn, _) => fun number => (phase turn * chi character number).re
  | none => legendreNumerator

/-- The row of `b`. -/
noncomputable def cheapDenominator : CheapUnit → (ZMod 97)ˣ → ℝ
  | some (character, _, other) => fun number => (phase other * chi (-character) number).re
  | none => legendreDenominator

/-- The table of the sums. -/
noncomputable def cheapSums : CheapUnit → ZMod 97 × ZMod 97 → ℝ
  | some (character, turn, other) => fun pair =>
      (phase (-(turn + other)) * chi (-character) (pair.2 - pair.1)).re / 216
  | none => fun pair => legendre (pair.2 - pair.1)

/-- The weights with these parts. -/
noncomputable def cheapWeights : CommonWeights CheapUnit :=
  WithLp.toLp 2 fun
    | (which, .inl number) => cheapNumerator which number
    | (which, .inr (.inl number)) => cheapDenominator which number
    | (which, .inr (.inr pair)) => cheapSums which pair

/-- What one character holds at a question and a candidate. -/
noncomputable def characterTerm (question : Question) (candidate : ZMod 97)
    (character : ZMod 96) : ℂ :=
  chi character question.1.1 * chi (-character) question.1.2 *
    chi (-character) (candidate - question.2)

/-- The nine units of one character. -/
lemma sum_nine_units (question : Question) (candidate : ZMod 97) (character : NotReal) :
    ∑ turn, ∑ other, cheapNumerator (some (character, turn, other)) question.1.1 *
      cheapDenominator (some (character, turn, other)) question.1.2 *
        cheapSums (some (character, turn, other)) (question.2, candidate) =
          (characterTerm question candidate character).re / 96 := by
  simp only [cheapNumerator, cheapDenominator, cheapSums, mul_div_assoc', ← sum_div]
  rw [sum_phases, characterTerm]
  ring

/-- The unit of the Legendre symbol. -/
lemma legendre_unit (question : Question) (candidate : ZMod 97) :
    cheapNumerator none question.1.1 * cheapDenominator none question.1.2 *
      cheapSums none (question.2, candidate) = (characterTerm question candidate 48).re / 96 := by
  have root := Real.mul_self_sqrt (show (0 : ℝ) ≤ 96 by norm_num)
  have turned : (-48 : ZMod 96) = 48 := by decide
  simp only [cheapNumerator, cheapDenominator, cheapSums, legendreNumerator, legendreDenominator]
  rw [characterTerm, turned, chi_48_eq_legendre, chi_48_eq_legendre, chi_48_eq_legendre,
    ← Complex.ofReal_mul, ← Complex.ofReal_mul, Complex.ofReal_re, div_mul_div_comm, root]
  ring

/-- **All characters together** give the right answer, where the quotient is not `0`. -/
lemma sum_characterTerm (question : Question) (candidate : ZMod 97) :
    ∑ character, characterTerm question candidate character / 96 =
      if question.1.1 = 0 then 0 else (label question candidate : ℂ) := by
  obtain ⟨⟨numerator, denominator⟩, summand⟩ := question
  by_cases zero : numerator = 0
  · simp [characterTerm, zero, chi_zero]
  · rw [ite_eq_right zero]
    by_cases same : candidate - summand = 0
    · have wrong : candidate ≠ answer ((numerator, denominator), summand) := fun right => by
        rw [answer, ← sub_eq_iff_eq_add, same, eq_comm, div_eq_zero_iff] at right
        exact right.elim zero denominator.ne_zero
      simp [characterTerm, same, chi_zero, label, wrong]
    · have term (character : ZMod 96) : characterTerm ((numerator, denominator), summand) candidate
          character / 96 = chi character numerator *
            conj (chi character (denominator * (candidate - summand))) / 96 := by
        rw [characterTerm, conj_chi, chi_mul]
        ring
      rw [sum_congr rfl fun character _ => term character,
        sum_characters_apart _ (mul_ne_zero denominator.ne_zero same)]
      have right : numerator = denominator * (candidate - summand) ↔
          candidate = answer ((numerator, denominator), summand) := by
        rw [answer, ← sub_eq_iff_eq_add, eq_div_iff denominator.ne_zero, mul_comm, eq_comm]
      simp only [label, right]
      split_ifs <;> simp

/-- The constant character is the guess of the standstill, where the quotient is not `0`. -/
lemma constant_term (question : Question) (candidate : ZMod 97) :
    (characterTerm question candidate 0).re / 96 =
      if question.1.1 = 0 then 0 else guess question candidate := by
  have one {number : ZMod 97} (number_ne : number ≠ 0) : chi 0 number = 1 := by
    rw [(chi_eq_one_iff 0).2 rfl, MulChar.one_apply (Ne.isUnit number_ne)]
  rw [characterTerm, neg_zero]
  split_ifs with zero
  · simp [zero, chi_zero]
  · rw [one zero, one question.1.2.ne_zero, guess, ite_eq_right zero]
    by_cases same : candidate = question.2
    · simp [same, chi_zero]
    · simp [same, one (sub_ne_zero.2 same)]

/-- **These weights give what the guess of the standstill misses**, to the last digit. -/
theorem commonScores_cheapWeights : commonScores cheapWeights = missedScores := by
  ext ⟨question, candidate⟩
  rw [commonScores_apply, Fintype.sum_option]
  change cheapNumerator none question.1.1 * cheapDenominator none question.1.2 *
    cheapSums none (question.2, candidate) + ∑ which : NotReal × ZMod 3 × ZMod 3,
      cheapNumerator (some which) question.1.1 * cheapDenominator (some which) question.1.2 *
        cheapSums (some which) (question.2, candidate) = missed question candidate
  rw [legendre_unit, Fintype.sum_prod_type]
  simp only [Fintype.sum_prod_type, sum_nine_units]
  have parted := Fintype.sum_subtype_add_sum_subtype (fun character : ZMod 96 =>
    character + character ≠ 0) fun character => (characterTerm question candidate character).re / 96
  have real : ∑ character : {character : ZMod 96 // ¬ character + character ≠ 0},
      (characterTerm question candidate character).re / 96 =
        (characterTerm question candidate 0).re / 96 +
          (characterTerm question candidate 48).re / 96 := by
    rw [← sum_subtype ({0, 48} : Finset (ZMod 96)) (by decide) fun character =>
      (characterTerm question candidate character).re / 96, sum_pair (by decide)]
  have whole := congrArg Complex.re (sum_characterTerm question candidate)
  have cast : (∑ character, characterTerm question candidate character / 96).re =
      ∑ character, (characterTerm question candidate character).re / 96 := by
    rw [Complex.re_sum]
    exact sum_congr rfl fun character _ => Complex.div_ofNat_re _ _
  rw [cast, ← parted, real, constant_term] at whole
  have value : (if question.1.1 = 0 then 0 else (label question candidate : ℂ)).re -
      (if question.1.1 = 0 then 0 else guess question candidate) = missed question candidate := by
    rw [missed]
    split_ifs with zero
    · have same : label question candidate = guess question candidate := by
        rw [label, guess, ite_eq_left zero, answer, zero, zero_div, zero_add]
      rw [same]
      simp
    · simp
  linarith

end Transformer.TwoBases.TwoRoads
