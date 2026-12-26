module

public import Transformer.TwoBases.Gauss
public import Transformer.TwoBases.Standstill.Character
public import Transformer.TwoBases.TwoRoads.MeetingBound

/-!
# The whole task costs the same on both roads

Source: `experiments/capri_milli_convergence/tracks/roads.md`: the tables of the two roads have
9,312 divisions and 9,409 sums to hold.

A network answers every question with the plain labels by sums of products. The *price* of such an
answer is what the products have to grow to: the sum over the units of the product of the sizes of
their parts. Here the weights may be complex, and the guess of the standstill is not given.

* `price_ge`: whatever the units are, a function of `(a, b)` times one of `(c, q)` each, the price
  is at least `97 · √9312`, near 9,360. This covers both roads and every network of units of both.
* `other_price`: 97 units of the other road, one for each wave, have this price.
* `common_price`: 97 units of the common road, one for each character and one for `a = 0`, have it
  too.

So with complex weights the two roads cost exactly the same. The 97 entries that the table of the
sums has more do not count, and no mix of units of both roads saves anything.

The weight decay of a unit goes with the power `2 / 3` of its product, so two networks of one price
can differ in decay. These two do not, and no network has a lower one (`DecayPrice`).

**What this does not say.** With real weights the bound holds but these units are not real;
`RealPrices` compares the two roads there. The price is of the finished answer and does not say
which road descent finds.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question answer fact97)
open Transformer.TwoBases.Standstill (card_units label partSize sum_units)

attribute [local instance] fact97

/-- The labels hold as much of themselves as there are questions. -/
lemma sum_label_sq : ∑ question, ∑ candidate, (label question candidate : ℂ) *
    label question candidate = 903264 := by
  have row (question : Question) : ∑ candidate, (label question candidate : ℂ) *
      label question candidate = 1 := by
    rw [sum_eq_single (answer question) (fun candidate _ other => by simp [label, other])
      fun absent => (absent (mem_univ _)).elim]
    simp [label]
  rw [sum_congr rfl fun question _ => row question, sum_const, card_univ, Fintype.card_prod,
    Fintype.card_prod, card_units, ZMod.card, nsmul_one]
  norm_num

/-- **No network answers the whole task at a lower price than `97 · √9312`.** Each unit is any
function of `(a, b)` times any function of `(c, q)`. -/
theorem price_ge {unit : Type*} [Fintype unit] (first : unit → Pair → ℂ)
    (second : unit → ZMod 97 × ZMod 97 → ℂ) (fits : ∀ question candidate,
      ∑ which, first which question.1 * second which (question.2, candidate) =
        (label question candidate : ℂ)) :
    97 * √9312 ≤ ∑ which, partSize (first which) * partSize (second which) := by
  have held : ∑ which, ∑ question, ∑ candidate, (label question candidate : ℂ) *
      (first which question.1 * second which (question.2, candidate)) = 903264 := by
    rw [← sum_label_sq, sum_comm]
    refine sum_congr rfl fun question _ => ?_
    rw [sum_comm]
    refine sum_congr rfl fun candidate _ => ?_
    rw [← mul_sum, fits]
  have bound : (903264 : ℝ) ≤
      √9312 * ∑ which, partSize (first which) * partSize (second which) := by
    calc (903264 : ℝ) = ‖(903264 : ℂ)‖ := by norm_num
      _ ≤ _ := by
        rw [← held, mul_sum]
        exact (norm_sum_le _ _).trans (sum_le_sum fun which _ => norm_sum_label_mul_le _ _)
  have root := Real.mul_self_sqrt (show (0 : ℝ) ≤ 9312 by norm_num)
  refine le_of_mul_le_mul_left (le_trans (le_of_eq ?_) bound)
    (Real.sqrt_pos.2 (show (0 : ℝ) < 9312 by norm_num))
  linarith

/-- The size of a function whose values all have the size `value`. -/
lemma partSize_const {index : Type*} [Fintype index] {part : index → ℂ} {value : ℝ}
    (value_nonneg : 0 ≤ value) (same : ∀ place, ‖part place‖ = value) :
    partSize part = √(Fintype.card index) * value := by
  rw [partSize]
  simp only [same, sum_const, card_univ, nsmul_eq_mul]
  rw [Real.sqrt_mul (Nat.cast_nonneg _), Real.sqrt_sq value_nonneg]

/-- **The other road answers the whole task with 97 units of the product `√9312` each**, one for
each wave: a table of the divisions, a row of `c` and a row of the candidate. -/
theorem other_units : ∃ (divisions : ZMod 97 → Pair → ℂ) (summand candidate : ZMod 97 →
    ZMod 97 → ℂ), (∀ question number, ∑ wave, divisions wave question.1 * (summand wave question.2 *
      candidate wave number) = (label question number : ℂ)) ∧
        ∀ wave, partSize (divisions wave) * partSize (summand wave) * partSize (candidate wave) =
          √9312 := by
  refine ⟨fun wave pair => addWave wave (pair.1 / (pair.2 : ZMod 97)) / 97,
    fun wave => addWave wave, fun wave number => conj (addWave wave number),
    fun question number => ?_, fun wave => ?_⟩
  · have term (wave : ZMod 97) : addWave wave (question.1.1 / (question.1.2 : ZMod 97)) / 97 *
        (addWave wave question.2 * conj (addWave wave number)) =
          addWave wave (answer question - number) / 97 := by
      rw [answer, ← addWave_mul_conj, AddChar.map_add_eq_mul]
      ring
    rw [sum_congr rfl fun wave _ => term wave]
    refine (sum_div _ _ _).symm.trans ?_
    rw [sum_addWave, label]
    by_cases right : number = answer question
    · simp [right]
    · simp [right, sub_eq_zero, Ne.symm right]
  · have one (wave : ZMod 97) : partSize (fun pair : Pair =>
        addWave wave (pair.1 / (pair.2 : ZMod 97)) / 97) = √9312 / 97 := by
      rw [partSize_const (value := 1 / 97) (by norm_num) fun pair => by
        rw [norm_div, AddChar.norm_apply]
        norm_num, Fintype.card_prod, card_units, ZMod.card]
      norm_num
      ring
    have two (wave : ZMod 97) : partSize (fun number => addWave wave number) = √97 := by
      rw [partSize_const zero_le_one fun number => AddChar.norm_apply _ _, ZMod.card, mul_one]
      norm_num
    have three (wave : ZMod 97) : partSize (fun number => conj (addWave wave number)) = √97 := by
      rw [partSize_const zero_le_one fun number => by
        rw [RCLike.norm_conj, AddChar.norm_apply], ZMod.card, mul_one]
      norm_num
    have root := Real.mul_self_sqrt (show (0 : ℝ) ≤ 97 by norm_num)
    refine (congrArg₂ (· * ·) (congrArg₂ (· * ·) (one wave) (two wave)) (three wave)).trans ?_
    linear_combination √9312 / 97 * root

/-- **The other road answers the whole task at the least price.** -/
theorem other_price : ∃ (divisions : ZMod 97 → Pair → ℂ) (summand candidate : ZMod 97 →
    ZMod 97 → ℂ), (∀ question number, ∑ wave, divisions wave question.1 * (summand wave question.2 *
      candidate wave number) = (label question number : ℂ)) ∧
        ∑ wave, partSize (divisions wave) * partSize (summand wave) * partSize (candidate wave) =
          97 * √9312 := by
  obtain ⟨divisions, summand, candidate, fits, sizes⟩ := other_units
  refine ⟨divisions, summand, candidate, fits, ?_⟩
  rw [sum_congr rfl fun wave _ => sizes wave, sum_const, card_univ, ZMod.card, nsmul_eq_mul]
  norm_num

end Transformer.TwoBases.TwoRoads
