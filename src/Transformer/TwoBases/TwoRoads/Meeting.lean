module

public import Transformer.TwoBases.TwoRoads.Defs

/-!
# The two halves of `(a / b) + c` meet in the quotient

Source: `experiments/capri_milli_convergence/tracks/roads.md`; the task has 9,312 divisions and
9,409 sums. Take any function of `a` and `b` times any function of `c` and the candidate. What such
a product holds of the labels hangs on two functions of the quotient alone:

* `quotientSum`: the function of `(a, b)`, summed over the 96 pairs with one quotient;
* `differenceSum`: that of `(c, q)`, summed over the 97 pairs with one difference `q - c`.

`sum_label_mul_eq` is this for the labels, and `sum_missed_mul_eq` for what the guess of the
standstill misses: there the first function counts less its mean over `b`.

`MeetingBound` bounds the two sums by the sizes of the two functions.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question answer fact97)
open Transformer.TwoBases.Standstill (card_units guess label missed sum_missed_denominator)

attribute [local instance] fact97

variable {𝕜 : Type*} [RCLike 𝕜]

/-- A function of `a` and `b`, summed over the 96 pairs with one quotient. -/
def quotientSum (table : Pair → 𝕜) (quotient : ZMod 97) : 𝕜 :=
  ∑ denominator : (ZMod 97)ˣ, table (quotient * denominator, denominator)

/-- A function of `c` and the candidate, summed over the 97 pairs with one difference. -/
def differenceSum (table : ZMod 97 × ZMod 97 → 𝕜) (quotient : ZMod 97) : 𝕜 :=
  ∑ summand, table (summand, quotient + summand)

/-- A sum over the pairs `(a, b)`, sorted by the quotient. -/
lemma sum_pair_eq {M : Type*} [AddCommMonoid M] (function : ZMod 97 → Pair → M) :
    ∑ pair : Pair, function (pair.1 / (pair.2 : ZMod 97)) pair =
      ∑ quotient, ∑ denominator : (ZMod 97)ˣ,
        function quotient (quotient * denominator, denominator) := by
  rw [Fintype.sum_prod_type_right]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun denominator _ => ?_
  rw [← Equiv.sum_comp (Equiv.mulRight₀ (denominator : ZMod 97) denominator.ne_zero)]
  refine sum_congr rfl fun quotient _ => ?_
  change function (quotient * denominator / denominator) (quotient * denominator, denominator) = _
  rw [mul_div_cancel_right₀ _ denominator.ne_zero]

/-- **What a product of a function of `(a, b)` and one of `(c, q)` holds of the labels** hangs on
two functions of the quotient alone. -/
theorem sum_label_mul_eq (first : Pair → 𝕜) (second : ZMod 97 × ZMod 97 → 𝕜) :
    ∑ question, ∑ candidate, (label question candidate : 𝕜) *
      (first question.1 * second (question.2, candidate)) =
        ∑ quotient, quotientSum first quotient * differenceSum second quotient := by
  have row (question : Question) : ∑ candidate, (label question candidate : 𝕜) *
      (first question.1 * second (question.2, candidate)) =
        first question.1 * second (question.2, answer question) := by
    rw [sum_eq_single (answer question) (fun candidate _ other => by simp [label, other])
      fun absent => (absent (mem_univ _)).elim]
    simp [label]
  rw [sum_congr rfl fun question _ => row question, Fintype.sum_prod_type]
  have inner (pair : Pair) : ∑ summand, first pair * second (summand, answer (pair, summand)) =
      first pair * differenceSum second (pair.1 / (pair.2 : ZMod 97)) := by
    rw [differenceSum, mul_sum]
    rfl
  rw [sum_congr rfl fun pair _ => inner pair,
    sum_pair_eq fun quotient pair => first pair * differenceSum second quotient]
  exact sum_congr rfl fun quotient _ => (sum_mul _ _ _).symm

/-- A function of `(a, b)` less its mean over `b`. -/
noncomputable def lessMean (table : Pair → 𝕜) (pair : Pair) : 𝕜 :=
  table pair - (∑ other, table (pair.1, other)) / 96

lemma sum_lessMean (table : Pair → 𝕜) (numerator : ZMod 97) :
    ∑ denominator, lessMean table (numerator, denominator) = 0 := by
  simp only [lessMean, sum_sub_distrib, sum_const, card_univ, card_units, nsmul_eq_mul]
  push_cast
  ring

/-- **The same for what the guess of the standstill misses**: the function of `(a, b)` counts less
its mean over `b`. -/
theorem sum_missed_mul_eq (first : Pair → 𝕜) (second : ZMod 97 × ZMod 97 → 𝕜) :
    ∑ question, ∑ candidate, (missed question candidate : 𝕜) *
      (first question.1 * second (question.2, candidate)) =
        ∑ quotient, quotientSum (lessMean first) quotient * differenceSum second quotient := by
  rw [← sum_label_mul_eq, ← sub_eq_zero, ← sum_sub_distrib]
  have term (question : Question) : ∑ candidate, (missed question candidate : 𝕜) *
      (first question.1 * second (question.2, candidate)) - ∑ candidate,
        (label question candidate : 𝕜) *
          (lessMean first question.1 * second (question.2, candidate)) =
      ∑ candidate, ((missed question candidate : 𝕜) * ((∑ other, first (question.1.1, other)) / 96 *
        second (question.2, candidate)) - (guess question candidate : 𝕜) *
          (lessMean first question.1 * second (question.2, candidate))) := by
    rw [← sum_sub_distrib]
    refine sum_congr rfl fun candidate _ => ?_
    simp only [missed, lessMean]
    push_cast
    ring
  rw [sum_congr rfl fun question _ => term question, Fintype.sum_prod_type, Fintype.sum_prod_type]
  refine sum_eq_zero fun numerator _ => ?_
  rw [sum_comm]
  refine sum_eq_zero fun summand _ => ?_
  rw [sum_comm]
  refine sum_eq_zero fun candidate _ => ?_
  have one : ∑ denominator, (missed ((numerator, denominator), summand) candidate : 𝕜) = 0 := by
    exact_mod_cast sum_missed_denominator numerator summand candidate
  have two : ∑ denominator, (guess ((numerator, denominator), summand) candidate : 𝕜) *
      (lessMean first (numerator, denominator) * second (summand, candidate)) =
        guess ((numerator, 1), summand) candidate * (∑ denominator,
          lessMean first (numerator, denominator)) * second (summand, candidate) := by
    rw [mul_sum, sum_mul]
    exact sum_congr rfl fun denominator _ => (mul_assoc _ _ _).symm
  have three (factor : 𝕜) : ∑ denominator,
      (missed ((numerator, denominator), summand) candidate : 𝕜) * factor = 0 := by
    rw [← sum_mul, one, zero_mul]
  replace two := two.trans (by rw [sum_lessMean]; ring : _ = (0 : 𝕜))
  refine (sum_sub_distrib _ _).trans ?_
  refine (congrArg _ two).trans ((sub_zero _).trans ?_)
  exact three ((∑ other, first (numerator, other)) / 96 * second (summand, candidate))

end Transformer.TwoBases.TwoRoads
