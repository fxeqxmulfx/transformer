module

public import Transformer.CapriMilli.V3.BlindValues

/-!
# What four signs hold of the quotient

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*. `numberSign` is `-1` for
the numbers `1` and `2` and `1` for the others.

`signal_signProduct`: the product of the signs of `a`, `b`, `c` and the candidate holds `92 / 3` of
what the guess of the standstill misses. Each sign is `1` less twice an indicator, all that lacks
one of the four numbers holds nothing, and what is left is a sum over sixteen places.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Finset
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open TwoBases.Standstill

attribute [local instance] fact97

/-- `1` for the numbers `1` and `2`, and `0` for all others. -/
def oneOrTwo (number : ZMod 97) : ℝ := if number = 1 ∨ number = 2 then 1 else 0

lemma numberSign_eq (number : ZMod 97) : numberSign number = 1 - 2 * oneOrTwo number := by
  unfold numberSign oneOrTwo
  split_ifs <;> norm_num

lemma sum_oneOrTwo (function : ZMod 97 → ℝ) :
    ∑ number, oneOrTwo number * function number = function 1 + function 2 := by
  have single (number : ZMod 97) : oneOrTwo number * function number =
      (if number = 1 then function 1 else 0) + if number = 2 then function 2 else 0 := by
    have apart : (1 : ZMod 97) ≠ 2 := by decide
    unfold oneOrTwo
    by_cases one : number = 1
    · simp [one, apart]
    · by_cases two : number = 2 <;> simp [one, two, apart.symm]
  simp only [single, sum_add_distrib, sum_ite_eq', mem_univ, ite_true]

/-- The number `2`, as a denominator. -/
def twoAsDenominator : (ZMod 97)ˣ := Units.mk0 2 (by decide)

lemma sum_oneOrTwo_units (function : (ZMod 97)ˣ → ℝ) :
    ∑ number : (ZMod 97)ˣ, oneOrTwo (number : ZMod 97) * function number =
      function 1 + function twoAsDenominator := by
  have single (number : (ZMod 97)ˣ) : oneOrTwo (number : ZMod 97) * function number =
      (if number = 1 then function 1 else 0) +
        if number = twoAsDenominator then function twoAsDenominator else 0 := by
    have apart : (1 : (ZMod 97)ˣ) ≠ twoAsDenominator := by decide
    have two_iff : (number : ZMod 97) = 2 ↔ number = twoAsDenominator := by
      rw [Units.ext_iff]
      rfl
    unfold oneOrTwo
    simp only [Units.val_eq_one, two_iff]
    by_cases one : number = 1
    · simp [one, apart]
    · by_cases two : number = twoAsDenominator <;> simp [one, two, apart.symm]
  simp only [single, sum_add_distrib, sum_ite_eq', mem_univ, ite_true]

/-- What the guess misses at the sixteen places where all four numbers are `1` or `2`. -/
lemma signal_oneOrTwo : signal (fun question candidate => oneOrTwo question.1.1 *
    (oneOrTwo (question.1.2 : ZMod 97) * (oneOrTwo question.2 * oneOrTwo candidate))) =
      23 / 12 := by
  have regroup (first : ZMod 97) (second : (ZMod 97)ˣ) (third candidate : ZMod 97) :
      missed ((first, second), third) candidate * (oneOrTwo first *
        (oneOrTwo (second : ZMod 97) * (oneOrTwo third * oneOrTwo candidate))) =
          oneOrTwo first * (oneOrTwo (second : ZMod 97) * (oneOrTwo third *
            (oneOrTwo candidate * missed ((first, second), third) candidate))) := by ring
  rw [signal, sum_question]
  simp only [regroup, ← mul_sum, sum_oneOrTwo, sum_oneOrTwo_units]
  have value (first : ZMod 97) (second : (ZMod 97)ˣ) (third candidate : ZMod 97)
      (nonzero : first ≠ 0) : missed ((first, second), third) candidate =
        (if candidate = first / (second : ZMod 97) + third then 1 else 0) -
          if candidate = third then 0 else 1 / 96 := by
    rw [missed, label, guess, ite_eq_right nonzero]
    rfl
  have half : (1 : ZMod 97) / 2 = 49 := by
    rw [div_eq_iff (by decide)]
    decide
  have two : (twoAsDenominator : ZMod 97) = 2 := rfl
  have one_ne : (1 : ZMod 97) ≠ 0 := by decide
  have two_ne : (2 : ZMod 97) ≠ 0 := by decide
  simp only [value 1 _ _ _ one_ne, value 2 _ _ _ two_ne, Units.val_one, two, div_one, half,
    div_self two_ne]
  have facts : (((1 : ZMod 97) = 1 + 1 ↔ False) ∧ ((2 : ZMod 97) = 1 + 1 ↔ True) ∧
      ((1 : ZMod 97) = 1 + 2 ↔ False) ∧ ((2 : ZMod 97) = 1 + 2 ↔ False)) ∧
      (((1 : ZMod 97) = 49 + 1 ↔ False) ∧ ((2 : ZMod 97) = 49 + 1 ↔ False) ∧
      ((1 : ZMod 97) = 49 + 2 ↔ False) ∧ ((2 : ZMod 97) = 49 + 2 ↔ False)) ∧
      (((1 : ZMod 97) = 2 + 1 ↔ False) ∧ ((2 : ZMod 97) = 2 + 1 ↔ False) ∧
      ((1 : ZMod 97) = 2 + 2 ↔ False) ∧ ((2 : ZMod 97) = 2 + 2 ↔ False)) ∧
      ((1 : ZMod 97) = 2 ↔ False) ∧ ((2 : ZMod 97) = 1 ↔ False) := by decide
  simp only [facts, ite_true, ite_false]
  norm_num

/-- **The product of the four signs holds `92 / 3`.** -/
theorem signal_signProduct : signal (fun question candidate => numberSign question.1.1 *
    numberSign (question.1.2 : ZMod 97) * numberSign question.2 * numberSign candidate) =
      92 / 3 := by
  have lacks : LacksJointUse fun question candidate =>
      -2 * (numberSign question.1.1 * numberSign (question.1.2 : ZMod 97) * oneOrTwo candidate) +
        4 * (numberSign question.1.1 * oneOrTwo question.2 * oneOrTwo candidate) +
          -8 * (oneOrTwo (question.1.2 : ZMod 97) * oneOrTwo question.2 * oneOrTwo candidate) :=
    ⟨fun first second candidate => -2 * (numberSign first * numberSign (second : ZMod 97) *
        oneOrTwo candidate), fun first third candidate => 4 * (numberSign first * oneOrTwo third *
          oneOrTwo candidate), fun _ second third candidate => -8 * (oneOrTwo (second : ZMod 97) *
            oneOrTwo third * oneOrTwo candidate), fun _ _ => rfl⟩
  have split : (fun (question : Question) (candidate : ZMod 97) => numberSign question.1.1 *
      numberSign (question.1.2 : ZMod 97) * numberSign question.2 * numberSign candidate) =
      fun question candidate => (numberSign question.1.1 * numberSign (question.1.2 : ZMod 97) *
        numberSign question.2 +
          (-2 * (numberSign question.1.1 * numberSign (question.1.2 : ZMod 97) *
            oneOrTwo candidate) +
          4 * (numberSign question.1.1 * oneOrTwo question.2 * oneOrTwo candidate) +
          -8 * (oneOrTwo (question.1.2 : ZMod 97) * oneOrTwo question.2 * oneOrTwo candidate))) +
          16 * (oneOrTwo question.1.1 * (oneOrTwo (question.1.2 : ZMod 97) *
            (oneOrTwo question.2 * oneOrTwo candidate))) := by
    funext question candidate
    simp only [numberSign_eq]
    ring
  rw [split, signal_add, signal_add, signal_of_question, signal_eq_zero lacks, signal_const_mul,
    signal_oneOrTwo]
  norm_num

end Transformer.CapriMilli.V3
