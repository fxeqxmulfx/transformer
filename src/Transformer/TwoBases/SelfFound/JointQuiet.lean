module

public import Transformer.TwoBases.SelfFound.JointRest

/-!
# Near units without weights the loss is that of the others

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `eventually_livingLoss_le`: near a network in which only the chosen units have weights, the loss
  is at least that of the chosen units plus a quarter of the weight decay of all others. What the
  others can win is a product of three of their weights and is less than what they cost.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

@[fun_prop]
lemma continuous_weight (place) : Continuous fun weights : AllWeights k l => weights place :=
  (contDiff_weight place).continuous

omit [Fintype k] [Fintype l] in
lemma continuous_firstSquares (unit : k) :
    Continuous fun weights : AllWeights k l => firstSquares weights unit := by
  unfold firstSquares size numerators denominators writes
  fun_prop

omit [Fintype k] [Fintype l] in
lemma continuous_secondSquares (unit : l) :
    Continuous fun weights : AllWeights k l => secondSquares weights unit := by
  unfold secondSquares size reads summands outs
  fun_prop

variable {living : Finset (ZMod 97)ˣ} (place : living ↪ k) (unit : l)

lemma continuous_restSquares :
    Continuous fun weights : AllWeights k l => restSquares place unit weights := by
  unfold restSquares
  exact (continuous_finsetSum _ fun _ _ => continuous_firstSquares _).add
    (continuous_finsetSum _ fun _ _ => continuous_secondSquares _)

/-- **Units without weights stay without a say.** -/
theorem eventually_livingLoss_le {point : AllWeights k l} (quiet : restSquares place unit point = 0)
    {decay : ℝ} (decay_pos : 0 < decay) : ∀ᶠ weights in 𝓝 point,
      livingLoss place unit decay weights + decay / 4 * restSquares place unit weights ≤
        jointLoss decay weights := by
  set most : ℝ := ‖point‖ + 1 with hmost
  have most_pos : 0 < most := by positivity
  set reach : ℝ := Fintype.card living * (97 * most ^ 4) * most ^ 2 + 1 with hreach
  have reach_pos : 0 < reach := by positivity
  set chances : ℝ := Fintype.card l * (97 * Fintype.card k) * most ^ 3 with hchances
  have chances_nonneg : 0 ≤ chances := by positivity
  set count : ℝ := Fintype.card Question * 97 with hcount
  have small : ∀ᶠ weights in 𝓝 point,
      count * (reach * chances) * √(restSquares place unit weights) < decay / 4 := by
    have h : Continuous fun weights : AllWeights k l =>
        count * (reach * chances) * √(restSquares place unit weights) :=
      continuous_const.mul (continuous_restSquares place unit).sqrt
    refine (h.tendsto point).eventually_lt_const ?_
    rw [quiet, Real.sqrt_zero, mul_zero]
    positivity
  filter_upwards [small, Metric.ball_mem_nhds point one_pos] with weights hsmall near
  have weight_le (index) : ‖weights index‖ ≤ most := by
    refine (PiLp.norm_apply_le weights index).trans ?_
    have h := norm_sub_norm_le weights point
    rw [Metric.mem_ball, dist_eq_norm] at near
    linarith
  set rest := √(restSquares place unit weights) with hrest
  have rest_nonneg : 0 ≤ rest := Real.sqrt_nonneg _
  have rest_sq : rest ^ 2 = restSquares place unit weights :=
    Real.sq_sqrt (restSquares_nonneg place unit weights)
  let main : Question → ZMod 97 → ℂ := fun question candidate =>
    livingRead place unit weights question.1 * summands weights unit question.2 *
      outs weights unit candidate - if candidate = answer question then 1 else 0
  have main_le (question : Question) (candidate : ZMod 97) : ‖main question candidate‖ ≤ reach := by
    have read : ‖livingRead place unit weights question.1‖ ≤
        Fintype.card living * (97 * most ^ 4) := by
      refine (norm_sum_le _ _).trans ((sum_le_card_nsmul univ _ (97 * most ^ 4)
        fun b _ => ?_).trans_eq (by simp))
      have bond_le : ‖bond place unit weights b‖ ≤ 97 * most ^ 2 := by
        refine (norm_sum_le _ _).trans ((sum_le_card_nsmul univ _ (most ^ 2)
          fun channel _ => ?_).trans_eq (by simp))
        rw [norm_mul, sq]
        exact mul_le_mul (weight_le _) (weight_le _) (norm_nonneg _) most_pos.le
      rw [norm_mul, norm_mul]
      calc _ ≤ 97 * most ^ 2 * most * most :=
            mul_le_mul (mul_le_mul bond_le (weight_le _) (norm_nonneg _) (by positivity))
              (weight_le _) (norm_nonneg _) (by positivity)
        _ = _ := by ring
    refine (norm_sub_le _ _).trans (add_le_add ?_ (by split_ifs <;> simp))
    rw [norm_mul, norm_mul, sq, ← mul_assoc]
    exact mul_le_mul (mul_le_mul read (weight_le _) (norm_nonneg _) (by positivity)) (weight_le _)
      (norm_nonneg _) (by positivity)
  have term (question : Question) (candidate : ZMod 97) :
      1 / 2 * ‖main question candidate‖ ^ 2 - reach * (chances * rest ^ 3) ≤
        1 / 2 * ‖jointScores weights question candidate -
          if candidate = answer question then 1 else 0‖ ^ 2 := by
    have change := norm_jointScores_sub_le place unit weight_le question candidate
    set total := jointScores weights question candidate -
      if candidate = answer question then 1 else 0 with htotal
    have apart : ‖main question candidate - total‖ ≤ chances * rest ^ 3 := by
      rw [norm_sub_rev]
      refine le_of_eq_of_le (congrArg norm ?_) (change.trans_eq (by rw [hchances]; ring))
      simp only [htotal, main]
      ring
    have gap := (norm_sub_norm_le (main question candidate) total).trans apart
    have own := main_le question candidate
    have apart_nonneg : 0 ≤ chances * rest ^ 3 := by positivity
    nlinarith [mul_le_mul_of_nonneg_right own apart_nonneg, norm_nonneg (main question candidate),
      norm_nonneg total, sq_nonneg (‖main question candidate‖ - ‖total‖),
      mul_nonneg (norm_nonneg (main question candidate)) apart_nonneg,
      mul_nonneg (norm_nonneg (main question candidate)) (sub_nonneg.mpr gap)]
  have error : 1 / 2 * ∑ question, ∑ candidate, ‖main question candidate‖ ^ 2 -
      count * (reach * (chances * rest ^ 3)) ≤ jointError weights := by
    have h := sum_le_sum fun question (_ : question ∈ univ) =>
      sum_le_sum fun candidate (_ : candidate ∈ univ) => term question candidate
    simp only [sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, ZMod.card, ← mul_sum] at h
    push_cast at h
    unfold jointError
    rw [hcount]
    linarith
  have cost : count * (reach * (chances * rest ^ 3)) ≤ decay / 4 * rest ^ 2 := by
    calc _ = count * (reach * chances) * rest * rest ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right hsmall.le (sq_nonneg rest)
  rw [jointLoss, livingLoss, norm_sq_eq_living_add_rest place unit weights, ← rest_sq]
  linarith

/-- Around the network without weights, with one chosen unit in each layer. -/
example := eventually_livingLoss_le (k := Fin 97) (l := Fin 97) (living := {1})
  ⟨fun _ => 0, fun _ _ _ => Subsingleton.elim _ _⟩ 0 (point := 0)
  (by simp [restSquares, firstSquares, secondSquares, size, numerators, denominators, writes, reads,
    summands, outs]) one_pos

end Transformer.TwoBases.SelfFound
