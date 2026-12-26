module

public import Transformer.TwoBases.SelfFound.EndsSharedDecay
public import Transformer.TwoBases.SelfFound.JointAnswers

/-!
# The answers and the loss of the network whose first layer serves several waves

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `jointScores_shared`: the scores depend on the distance to the right answer only. They are the
  labels with the waves that have no unit left out, times `depth ^ 3`.
* `picksFirst_shared`: so every question is answered right.
* `jointError_shared`: the error, `4656` for each wave without a unit and little for the others.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] {waves : Finset (ZMod 97)ˣ}
  (place : (ZMod 97)ˣ ↪ k) (reader : waves ↪ l) {line turn : (ZMod 97)ˣ → (ZMod 97)ˣ → ℂ}
  {first second depth : ℝ}

local notation "network" => sharedNetwork place reader line turn first second

/-- **The scores depend on the distance to the right answer only.** -/
lemma jointScores_shared (lines : SharedLines waves line turn) [Nonempty waves]
    (fits : (first * second) ^ 3 = depth ^ 3 * √(97 * waves.card)) (question : Question)
    (candidate : ZMod 97) : jointScores network question candidate =
      ((depth ^ 3 / 97 : ℝ) : ℂ) * ∑ r : waves, waveAt r (answer question - candidate) := by
  have layers : jointScores network question candidate = ∑ u, layerRead network u question.1 *
      summands network u question.2 * outs network u candidate := rfl
  have used : ∑ u, layerRead network u question.1 * summands network u question.2 *
      outs network u candidate = ∑ r, layerRead network (reader r) question.1 *
        summands network (reader r) question.2 * outs network (reader r) candidate :=
    (Fintype.sum_of_injective reader reader.injective _ _ (fun u outside => by
      rw [outs, second_shared_eq_zero place reader line turn first second outside, mul_zero])
        fun _ => rfl).symm
  have root : ((√97 : ℝ) : ℂ)⁻¹ * ((√97 : ℝ) : ℂ)⁻¹ = 97⁻¹ := by
    rw [← mul_inv, ← sq, sqrt_ninety_seven_sq]
  rw [layers, used, mul_sum]
  refine sum_congr rfl fun r _ => ?_
  have own := taken_shared place reader lines fits r question.1
  rw [taken, heightAt_shared] at own
  rw [summands_shared, outs_shared, answer, sub_eq_add_neg, AddChar.map_add_eq_mul,
    AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj]
  push_cast at own ⊢
  linear_combination (((√97 : ℝ) : ℂ)⁻¹ * ((√97 : ℝ) : ℂ)⁻¹ * waveAt r question.2 *
    conj (waveAt r candidate)) * own + (depth : ℂ) ^ 3 *
      waveAt r (question.1.1 / (question.1.2 : ZMod 97)) * waveAt r question.2 *
        conj (waveAt r candidate) * root

/-- **Every question is answered right.** -/
lemma picksFirst_shared (lines : SharedLines waves line turn) [Nonempty waves]
    (fits : (first * second) ^ 3 = depth ^ 3 * √(97 * waves.card)) (depth_pos : 0 < depth)
    (question : Question) : PicksFirst network question (answer question) := by
  intro candidate differs
  rw [jointScores_shared place reader lines fits, jointScores_shared place reader lines fits,
    Complex.re_ofReal_mul, Complex.re_ofReal_mul]
  refine mul_lt_mul_of_pos_left ?_ (by positivity)
  rw [Complex.re_sum, Complex.re_sum]
  refine sum_lt_sum_of_nonempty univ_nonempty fun r _ => ?_
  rw [sub_self, AddChar.map_zero_eq_one, Complex.one_re]
  exact re_wave_lt_one (waveAt_ne _) (sub_ne_zero.mpr (Ne.symm differs))

/-- The squares of a sum of waves. -/
lemma sum_norm_sq_waves : ∑ x : ZMod 97, ‖∑ r : waves, waveAt r x‖ ^ 2 = 97 * waves.card := by
  refine Complex.ofReal_injective ?_
  push_cast
  simp only [← Complex.conj_mul', map_sum, sum_mul_sum]
  rw [sum_comm]
  have term (r : waves) : ∑ x : ZMod 97, ∑ other : waves, conj (waveAt r x) * waveAt other x =
      97 := by
    rw [sum_comm]
    simp only [sum_conj_mul_character, waveAt_injective.eq_iff, Subtype.coe_inj, ZMod.card]
    simp
  simp only [term, sum_const, card_univ, Fintype.card_coe, nsmul_eq_mul]
  ring

/-- **The error of the network.** -/
lemma jointError_shared (lines : SharedLines waves line turn) [Nonempty waves]
    (fits : (first * second) ^ 3 = depth ^ 3 * √(97 * waves.card)) :
    jointError (network : AllWeights k l) =
      4656 * (97 - waves.card) + 4656 * waves.card * (1 - depth ^ 3) ^ 2 := by
  have each (question : Question) : ∑ candidate, ‖jointScores network question candidate -
      if candidate = answer question then 1 else 0‖ ^ 2 =
        (depth ^ 3 / 97) ^ 2 * (97 * waves.card) - 2 * (depth ^ 3 / 97) * waves.card + 1 := by
    have moved : ∑ candidate, ‖jointScores network question candidate -
        if candidate = answer question then 1 else 0‖ ^ 2 =
          ∑ x : ZMod 97, ‖((depth ^ 3 / 97 : ℝ) : ℂ) * ∑ r : waves, waveAt r x -
            if x = 0 then 1 else 0‖ ^ 2 := by
      refine Fintype.sum_equiv (Equiv.subLeft (answer question)) _ _ fun candidate => ?_
      rw [jointScores_shared place reader lines fits, Equiv.subLeft_apply]
      simp only [sub_eq_zero, eq_comm (a := candidate)]
    have cell (x : ZMod 97) : ‖((depth ^ 3 / 97 : ℝ) : ℂ) * ∑ r : waves, waveAt r x -
        if x = 0 then 1 else 0‖ ^ 2 = (depth ^ 3 / 97) ^ 2 * ‖∑ r : waves, waveAt r x‖ ^ 2 +
          if x = 0 then 1 - 2 * (depth ^ 3 / 97) * waves.card else 0 := by
      split_ifs with zero
      · subst zero
        simp only [AddChar.map_zero_eq_one, sum_const, card_univ, Fintype.card_coe, nsmul_eq_mul,
          mul_one]
        rw [← Complex.ofReal_natCast, ← Complex.ofReal_mul, ← Complex.ofReal_one,
          ← Complex.ofReal_sub, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs,
          Real.norm_eq_abs, sq_abs, sq_abs]
        ring
      · rw [sub_zero, add_zero, norm_mul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs]
    rw [moved]
    simp only [cell, sum_add_distrib, ← mul_sum, sum_norm_sq_waves, sum_ite_eq', mem_univ, ite_true]
    ring
  have card : (Fintype.card Question : ℝ) = 903264 := by
    rw [Fintype.card_prod, Fintype.card_prod, ZMod.card, card_nonzero]
    norm_num
  rw [jointError]
  simp only [each, sum_const, card_univ, nsmul_eq_mul, card]
  ring

end Transformer.TwoBases.SelfFound
