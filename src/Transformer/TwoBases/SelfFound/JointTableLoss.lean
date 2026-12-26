module

public import Transformer.TwoBases.SelfFound.JointQuiet
public import Transformer.TwoBases.SelfFound.JointTableScores

/-!
# The loss of one wave with a table of the denominators

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `livingLoss_eq`: the loss of the chosen units, split into the size of what they compute, its
  pairing with the labels, and the weight decay.
* `jointLoss_tableNetwork`: for the network `tableNetwork` it is a function of the six scales alone.
* `jointLoss_zero`: the network without weights has the loss `903264 / 2`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] {living : Finset (ZMod 97)ˣ} (place : living ↪ k)
  (unit : l)

omit [Fintype k] [Fintype l] in
/-- The loss of the chosen units: the size of what they compute, less twice what it shares with the
labels, and the weight decay. -/
lemma livingLoss_eq (decay : ℝ) (weights : AllWeights k l) :
    livingLoss place unit decay weights =
      1 / 2 * ((∑ pair : Pair, ‖livingRead place unit weights pair‖ ^ 2) *
          (size (summands weights unit) ^ 2 * size (outs weights unit) ^ 2)) -
        (labelPairing (livingRead place unit weights) (summands weights unit)
          (outs weights unit)).re + 1 / 2 * 903264 +
        decay / 2 * (∑ b, firstSquares weights (place b) + secondSquares weights unit) := by
  rw [livingLoss, half_error_product]

/-- Without the other units the loss is that of the chosen ones. -/
lemma jointLoss_of_quiet {weights : AllWeights k l} (quiet : restSquares place unit weights = 0)
    (decay : ℝ) : jointLoss decay weights = livingLoss place unit decay weights := by
  have scores (question : Question) (candidate : ZMod 97) :
      jointScores weights question candidate = livingRead place unit weights question.1 *
        summands weights unit question.2 * outs weights unit candidate := by
    have h := norm_jointScores_sub_le place unit
      (fun index => PiLp.norm_apply_le weights index) question candidate
    rw [quiet, Real.sqrt_zero, zero_pow three_ne_zero, mul_zero, mul_zero] at h
    exact sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm h (norm_nonneg _)))
  rw [jointLoss, jointError, livingLoss, norm_sq_eq_living_add_rest place unit weights, quiet,
    add_zero]
  simp only [scores]

/-- The network without weights has half the number of questions as its loss. -/
lemma jointLoss_zero (decay : ℝ) : jointLoss decay (0 : AllWeights k l) = 903264 / 2 := by
  have card : (Fintype.card Question : ℝ) = 903264 := by
    rw [Fintype.card_prod, Fintype.card_prod, ZMod.card, card_nonzero]
    norm_num
  simp only [jointLoss, jointError, jointScores_zero, zero_sub, norm_neg, apply_ite norm, norm_one,
    norm_zero, ite_pow, one_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
    sum_ite_eq', mem_univ, ite_true, sum_const, card_univ, nsmul_eq_mul, card]
  norm_num

variable {wave : AddChar (ZMod 97) ℂ} (first second : Fin 3 → ℂ)

omit [Fintype k] [Fintype l] in
/-- What the table computes has the size of one line for each of its denominators. -/
lemma sum_norm_sq_livingRead_table :
    ∑ pair : Pair, ‖livingRead place unit (tableNetwork wave place unit first second) pair‖ ^ 2 =
      living.card * ‖second 0 * first 2 * first 0 * first 1‖ ^ 2 := by
  simp only [livingRead_table, apply_ite norm, norm_mul _ (((√97 : ℝ) : ℂ)⁻¹ * _),
    norm_mul (((√97 : ℝ) : ℂ)⁻¹), AddChar.norm_apply, mul_one, norm_zero, ite_pow, mul_pow,
    norm_sq_inv_sqrt (by norm_num : (0 : ℝ) ≤ 97), ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
    zero_pow]
  rw [Fintype.sum_prod_type]
  simp only [sum_ite_mem, univ_inter, sum_const, card_univ, ZMod.card, nsmul_eq_mul]
  push_cast
  ring

omit [Fintype k] [Fintype l] in
/-- The table shares one line with the labels for each of its denominators. -/
lemma labelPairing_table :
    labelPairing (livingRead place unit (tableNetwork wave place unit first second))
        (summands (tableNetwork wave place unit first second) unit)
        (outs (tableNetwork wave place unit first second) unit) =
      living.card * (((√97 : ℝ) : ℂ) * strength first second) := by
  have inner (x : ZMod 97) : ∑ c : ZMod 97, wave c * conj (wave (x + c)) = 97 * conj (wave x) := by
    have h (c : ZMod 97) : wave c * conj (wave (x + c)) = conj (wave x) := by
      rw [AddChar.map_add_eq_mul, map_mul, mul_left_comm, Complex.mul_conj', AddChar.norm_apply]
      norm_num
    simp [h]
  have cell (pair : Pair) : ∑ c, livingRead place unit
      (tableNetwork wave place unit first second) pair *
        summands (tableNetwork wave place unit first second) unit c *
          outs (tableNetwork wave place unit first second) unit
            (pair.1 / (pair.2 : ZMod 97) + c) =
      if pair.2 ∈ living then ((√97 : ℝ) : ℂ)⁻¹ * strength first second else 0 := by
    have pull : ∑ c, livingRead place unit (tableNetwork wave place unit first second) pair *
        summands (tableNetwork wave place unit first second) unit c *
          outs (tableNetwork wave place unit first second) unit
            (pair.1 / (pair.2 : ZMod 97) + c) =
        livingRead place unit (tableNetwork wave place unit first second) pair *
          (second 1 * second 2 * (((√97 : ℝ) : ℂ)⁻¹ * ((√97 : ℝ) : ℂ)⁻¹)) *
            ∑ c : ZMod 97, wave c * conj (wave (pair.1 / (pair.2 : ZMod 97) + c)) := by
      rw [mul_sum]
      refine sum_congr rfl fun c _ => ?_
      rw [summands_table, outs_table]
      ring
    have root : ((√97 : ℝ) : ℂ)⁻¹ * ((√97 : ℝ) : ℂ)⁻¹ * 97 = 1 := by
      rw [← sqrt_ninety_seven_sq]
      field_simp [sqrt_ninety_seven_ne]
    have square : wave (pair.1 / (pair.2 : ZMod 97)) * conj (wave (pair.1 / (pair.2 : ZMod 97))) =
        1 := by
      rw [Complex.mul_conj', AddChar.norm_apply]
      norm_num
    rw [pull, inner, livingRead_table]
    split_ifs
    · rw [strength]
      linear_combination (second 0 * first 2 * first 0 * first 1 * second 1 * second 2 *
        ((√97 : ℝ) : ℂ)⁻¹) * (wave (pair.1 / (pair.2 : ZMod 97)) *
          conj (wave (pair.1 / (pair.2 : ZMod 97)))) * root +
        (second 0 * first 2 * first 0 * first 1 * second 1 * second 2 * ((√97 : ℝ) : ℂ)⁻¹) * square
    · simp
  rw [labelPairing]
  simp only [cell]
  rw [Fintype.sum_prod_type]
  simp only [sum_ite_mem, univ_inter, sum_const, card_univ, ZMod.card, nsmul_eq_mul]
  have root : (97 : ℂ) * ((√97 : ℝ) : ℂ)⁻¹ = ((√97 : ℝ) : ℂ) := by
    rw [← sqrt_ninety_seven_sq]
    field_simp [sqrt_ninety_seven_ne]
  push_cast
  linear_combination (living.card * strength first second : ℂ) * root

/-- **The loss of one wave with a table of the denominators**, as a function of the six scales. -/
theorem jointLoss_tableNetwork (decay : ℝ) :
    jointLoss decay (tableNetwork wave place unit first second) = 903264 / 2 +
      living.card * (1 / 2 * ‖strength first second‖ ^ 2 - √97 * (strength first second).re) +
      decay / 2 * (living.card * (‖first 0‖ ^ 2 + ‖first 1‖ ^ 2 + ‖first 2‖ ^ 2) +
        (‖second 0‖ ^ 2 + ‖second 1‖ ^ 2 + ‖second 2‖ ^ 2)) := by
  rw [jointLoss_of_quiet place unit (restSquares_table wave place unit first second),
    livingLoss_eq, sum_norm_sq_livingRead_table, labelPairing_table,
    size_summands_table, size_outs_table, secondSquares_table]
  simp only [firstSquares_table, sum_const, card_univ, Fintype.card_coe, nsmul_eq_mul]
  have real : ((living.card : ℂ) * (((√97 : ℝ) : ℂ) * strength first second)).re =
      living.card * (√97 * (strength first second).re) := by
    rw [← Complex.ofReal_natCast, Complex.re_ofReal_mul, Complex.re_ofReal_mul]
  rw [real]
  simp only [strength, norm_mul]
  ring

end Transformer.TwoBases.SelfFound
