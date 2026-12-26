module

public import Transformer.TwoBases.SelfFound.JointLiving
public import Transformer.TwoBases.SelfFound.JointMiss

/-!
# How low the loss can go with few units

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

The network without weights has the loss `451632 = 4656 * 97`. Each unit of a layer can take away
`4656` of it and no more, whatever the weights are.

* `le_jointLoss_of_few_second`, `le_jointLoss_of_few_first`: with weights in `n` units of the second
  layer, or in `n` units of the first, the loss is at least `4656 * (97 - n)`.

So a network with a single unit in one of the layers keeps `96 / 97` of the loss of the network
without weights, even when it answers every question right.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- A sum over all questions and candidates with the numerator last. -/
lemma sum_numerators_first {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]
    (term : A → B → C → D → ℝ) : ∑ triple : B × C × D, ∑ a, term a triple.1 triple.2.1 triple.2.2 =
      ∑ question : (A × B) × C, ∑ q, term question.1.1 question.1.2 question.2 q := by
  simp only [Fintype.sum_prod_type]
  calc _ = ∑ b, ∑ a, ∑ c, ∑ q, term a b c q :=
        sum_congr rfl fun b _ => (sum_congr rfl fun c _ => sum_comm).trans sum_comm
    _ = _ := sum_comm

/-- **Few units of the second layer leave a high loss.** If only the units in `used` have weights,
the loss is at least `4656` for each of the `97` waves that `used` is too small for. -/
theorem le_jointLoss_of_few_second {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    {weights : AllWeights k l} {used : Finset l}
    (idle : ∀ u ∉ used, ∀ index, weights (.inr (u, index)) = 0) :
    4656 * (97 - used.card) ≤ jointLoss decay weights := by
  have even (c : ZMod 97) :
      #{pair : Pair × ZMod 97 | pair.2 - pair.1.1 / (pair.1.2 : ZMod 97) = c} = 9312 := by
    rw [card_filter, Fintype.sum_prod_type]
    simp only [sub_eq_iff_eq_add, sum_ite_eq', mem_univ, ite_true, sum_const, card_univ,
      smul_eq_mul, mul_one]
    rw [Fintype.card_prod, ZMod.card, card_nonzero]
  have h := few_functions_miss (J := used) even (fun pair u => (∑ i, reads weights u i *
    ∑ j, numerators weights j pair.1.1 * denominators weights j pair.1.2 * writes weights j i) *
      outs weights u pair.2) fun u => summands weights u
  have error : ∑ pair : Pair × ZMod 97, ∑ c, ‖∑ u : used, (∑ i, reads weights u i *
      ∑ j, numerators weights j pair.1.1 * denominators weights j pair.1.2 * writes weights j i) *
        outs weights u pair.2 * summands weights u c -
          if c = pair.2 - pair.1.1 / (pair.1.2 : ZMod 97) then 1 else 0‖ ^ 2 =
      2 * jointError weights := by
    rw [jointError, ← mul_assoc, mul_one_div_cancel two_ne_zero, one_mul]
    refine (Fintype.sum_prod_type _).trans
      (Eq.trans (sum_congr rfl fun pair _ => ?_) (Fintype.sum_prod_type _).symm)
    refine sum_comm.trans ?_
    refine sum_congr rfl fun c _ => sum_congr rfl fun q _ => ?_
    have label : c = q - pair.1 / (pair.2 : ZMod 97) ↔ q = answer (pair, c) := by
      rw [answer, eq_sub_iff_add_eq, add_comm, eq_comm]
    have score : ∑ u : used, (∑ i, reads weights u i *
        ∑ j, numerators weights j pair.1 * denominators weights j pair.2 * writes weights j i) *
          outs weights u q * summands weights u c = jointScores weights (pair, c) q := by
      rw [sum_coe_sort used fun u => (∑ i, reads weights u i *
        ∑ j, numerators weights j pair.1 * denominators weights j pair.2 * writes weights j i) *
          outs weights u q * summands weights u c]
      refine (sum_subset (subset_univ used) fun u _ outside => ?_).trans
        (sum_congr rfl fun u _ => mul_right_comm _ _ _)
      rw [summands, idle u outside, mul_zero]
    rw [score]
    simp only [label]
  rw [error, ZMod.card, Fintype.card_coe] at h
  push_cast at h
  rw [jointLoss]
  nlinarith [mul_nonneg (div_nonneg decay_nonneg zero_le_two) (sq_nonneg ‖weights‖)]

/-- **Few units of the first layer leave a high loss**, by the same amount for each. -/
theorem le_jointLoss_of_few_first {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    {weights : AllWeights k l} {used : Finset k}
    (idle : ∀ j ∉ used, ∀ index, weights (.inl (j, index)) = 0) :
    4656 * (97 - used.card) ≤ jointLoss decay weights := by
  have even (a : ZMod 97) : #{triple : (ZMod 97)ˣ × ZMod 97 × ZMod 97 |
      (triple.2.2 - triple.2.1) * (triple.1 : ZMod 97) = a} = 9312 := by
    have solved (b : (ZMod 97)ˣ) (c q : ZMod 97) :
        (q - c) * (b : ZMod 97) = a ↔ q = a / (b : ZMod 97) + c := by
      rw [← eq_div_iff b.ne_zero, sub_eq_iff_eq_add]
    rw [card_filter, Fintype.sum_prod_type]
    simp only [Fintype.sum_prod_type, solved, sum_ite_eq', mem_univ, ite_true, sum_const, card_univ,
      smul_eq_mul, mul_one]
    rw [ZMod.card, card_nonzero]
  have h := few_functions_miss (J := used) even (fun triple j => denominators weights j triple.1 *
    ∑ u, (∑ i, reads weights u i * writes weights j i) * summands weights u triple.2.1 *
      outs weights u triple.2.2) fun j => numerators weights j
  have error : ∑ triple : (ZMod 97)ˣ × ZMod 97 × ZMod 97, ∑ a, ‖∑ j : used,
      denominators weights j triple.1 * (∑ u, (∑ i, reads weights u i * writes weights j i) *
        summands weights u triple.2.1 * outs weights u triple.2.2) * numerators weights j a -
          if a = (triple.2.2 - triple.2.1) * (triple.1 : ZMod 97) then 1 else 0‖ ^ 2 =
      2 * jointError weights := by
    have cell (a : ZMod 97) (b : (ZMod 97)ˣ) (c q : ZMod 97) : (∑ j : used,
        denominators weights j b * (∑ u, (∑ i, reads weights u i * writes weights j i) *
          summands weights u c * outs weights u q) * numerators weights j a -
            if a = (q - c) * (b : ZMod 97) then 1 else 0) =
        jointScores weights ((a, b), c) q - if q = answer ((a, b), c) then 1 else 0 := by
      congr 1
      · rw [sum_coe_sort used fun j => denominators weights j b *
          (∑ u, (∑ i, reads weights u i * writes weights j i) * summands weights u c *
            outs weights u q) * numerators weights j a]
        refine (sum_subset (subset_univ used) fun j _ outside => ?_).trans ?_
        · rw [numerators, idle j outside, mul_zero]
        · simp only [jointScores, twoLayerScores, mul_sum, sum_mul]
          rw [sum_comm]
          refine sum_congr rfl fun u _ => ?_
          rw [sum_comm]
          refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
          simp only [denominators, reads, writes, summands, outs, numerators]
          ring
      · refine if_congr ?_ rfl rfl
        rw [answer, ← sub_eq_iff_eq_add, eq_div_iff b.ne_zero, eq_comm]
    simp only [cell]
    rw [jointError, ← mul_assoc, mul_one_div_cancel two_ne_zero, one_mul]
    exact sum_numerators_first fun a b c q => ‖jointScores weights ((a, b), c) q -
      if q = answer ((a, b), c) then 1 else 0‖ ^ 2
  rw [error, ZMod.card, Fintype.card_coe] at h
  push_cast at h
  rw [jointLoss]
  nlinarith [mul_nonneg (div_nonneg decay_nonneg zero_le_two) (sq_nonneg ‖weights‖)]

/-- Without any weights both bounds are the loss itself, `4656 * 97`. -/
example : 4656 * (97 - (∅ : Finset (Fin 97)).card) ≤
      jointLoss 1 (0 : AllWeights (Fin 97) (Fin 97)) ∧
    4656 * (97 - (∅ : Finset (Fin 97)).card) ≤ jointLoss 1 (0 : AllWeights (Fin 97) (Fin 97)) :=
  ⟨le_jointLoss_of_few_first zero_le_one fun _ _ _ => rfl,
    le_jointLoss_of_few_second zero_le_one fun _ _ _ => rfl⟩

end Transformer.TwoBases.SelfFound
