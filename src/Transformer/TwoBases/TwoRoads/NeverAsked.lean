module

public import Transformer.TwoBases.TwoRoads.Products

/-!
# What the seen questions never ask for dies

Source: `experiments/capri_milli_convergence/tracks/roads.md`, *Which half is by rote*. A tool of
`Rote`, for any network whose scores are smooth in its weights.

* `seenLoss`: half the squared error against the plain labels of the seen questions, and a weight
  decay.
* `eq_zero_of_never_asked`: weights that only move scores at places where no seen question has its
  right answer are `0` at every critical point, with a positive weight decay.
* `exists_nonzero_critical`: critical points other than `0` exist, so that this says something: the
  weights of the least loss are one, for a small weight decay.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Filter Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.TwoBases.Standstill (label)

/-- Half the squared error of some scores against the plain labels of the seen questions, and the
weight decay of the weights that they come from. -/
noncomputable def seenLoss {Weight : Type*} [NormedAddCommGroup Weight] (scores : Weight → Scores)
    (seen : Finset Question) (decay : ℝ) (weights : Weight) : ℝ :=
  1 / 2 * ∑ question ∈ seen, ∑ candidate,
    (scores weights (question, candidate) - label question candidate) ^ 2 +
      decay / 2 * ‖weights‖ ^ 2

/-- At a critical point a direction along which the loss is a parabola in `1 + step` holds
nothing. -/
lemma eq_zero_of_critical {Weight : Type*} [NormedAddCommGroup Weight] [NormedSpace ℝ Weight]
    {loss : Weight → ℝ} {weights way : Weight} {held : ℝ}
    (parabola : ∀ step : ℝ, loss (weights + step • way) = loss weights +
      (step + step ^ 2 / 2) * held)
    (critical : HasFDerivAt loss (0 : Weight →L[ℝ] ℝ) weights) : held = 0 := by
  have line : HasDerivAt (fun step : ℝ => weights + step • way) way 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const way).const_add weights
  have start : weights = weights + (0 : ℝ) • way := by rw [zero_smul, add_zero]
  have one : HasDerivAt (fun step : ℝ => loss (weights + step • way)) 0 0 := by
    rw [start] at critical
    exact critical.comp_hasDerivAt (0 : ℝ) line
  have two : HasDerivAt (fun step : ℝ => loss weights + (step + step ^ 2 / 2) * held) held 0 := by
    have inner : HasDerivAt (fun step : ℝ => step + step ^ 2 / 2) 1 0 := by
      simpa using (hasDerivAt_id (0 : ℝ)).fun_add ((hasDerivAt_pow 2 (0 : ℝ)).div_const 2)
    simpa using (inner.mul_const held).const_add (loss weights)
  simp only [parabola] at one
  exact two.unique one

/-- Weights and some of their entries: the square along the entries. -/
lemma norm_sq_add_smul {index : Type*} [Fintype index] {weights way : EuclideanSpace ℝ index}
    (part : ∀ here, way here = 0 ∨ way here = weights here) (step : ℝ) :
    ‖weights + step • way‖ ^ 2 = ‖weights‖ ^ 2 + 2 * (step + step ^ 2 / 2) * ‖way‖ ^ 2 := by
  have same : ⟪weights, way⟫_ℝ = ‖way‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply, PiLp.inner_apply]
    refine sum_congr rfl fun here _ => ?_
    rcases part here with zero | equal
    · rw [zero, inner_zero_right, inner_zero_right]
    · rw [equal]
  rw [norm_add_sq_real, real_inner_smul_right, same, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
  ring

/-- **What the seen questions never ask for is `0` at a critical point.** Let `way` be some of the
weights. Let them carry the whole score at some places, the touched ones, and nothing elsewhere, and
let no seen question have a right answer at a touched place. Then they are `0`. -/
lemma eq_zero_of_never_asked {index : Type*} [Fintype index]
    {scores : EuclideanSpace ℝ index → Scores} {weights way : EuclideanSpace ℝ index}
    {seen : Finset Question} {decay : ℝ} (decay_pos : 0 < decay)
    (part : ∀ here, way here = 0 ∨ way here = weights here) (touched : Question → ZMod 97 → Prop)
    (carry : ∀ question candidate, touched question candidate → ∀ step : ℝ,
      scores (weights + step • way) (question, candidate) =
        (1 + step) * scores weights (question, candidate))
    (leave : ∀ question candidate, ¬ touched question candidate → ∀ step : ℝ,
      scores (weights + step • way) (question, candidate) = scores weights (question, candidate))
    (never : ∀ question ∈ seen, ∀ candidate, touched question candidate →
      label question candidate = 0)
    (critical : HasFDerivAt (seenLoss scores seen decay) (0 : EuclideanSpace ℝ index →L[ℝ] ℝ)
      weights) : way = 0 := by
  classical
  set asked := ∑ question ∈ seen, ∑ candidate, if touched question candidate then
    scores weights (question, candidate) ^ 2 else 0 with asked_eq
  have asked_nonneg : 0 ≤ asked := sum_nonneg fun question _ => sum_nonneg fun candidate _ => by
    split_ifs
    · exact sq_nonneg _
    · exact le_rfl
  have squares (step : ℝ) : ∑ question ∈ seen, ∑ candidate,
      (scores (weights + step • way) (question, candidate) - label question candidate) ^ 2 =
        ∑ question ∈ seen, ∑ candidate,
          (scores weights (question, candidate) - label question candidate) ^ 2 +
            2 * (step + step ^ 2 / 2) * asked := by
    rw [asked_eq, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun question member => ?_
    rw [mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun candidate _ => ?_
    by_cases here : touched question candidate
    · rw [carry _ _ here, never question member _ here, ite_eq_left here]
      ring
    · rw [leave _ _ here, ite_eq_right here]
      ring
  have zero := eq_zero_of_critical (held := asked + decay * ‖way‖ ^ 2) (way := way) (fun step => by
    rw [seenLoss, seenLoss, squares, norm_sq_add_smul part]
    ring) critical
  have small : ‖way‖ ^ 2 ≤ 0 := by
    by_contra positive
    linarith [mul_pos decay_pos (not_le.1 positive)]
  exact norm_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 (le_antisymm small (sq_nonneg _)))

/-- With a positive weight decay some weights have the least loss of all, and descent stands still
there. -/
lemma exists_least {index : Type*} [Fintype index] {scores : EuclideanSpace ℝ index → Scores}
    (smooth : ContDiff ℝ 1 scores) (seen : Finset Question) {decay : ℝ} (decay_pos : 0 < decay) :
    ∃ weights, (∀ other, seenLoss scores seen decay weights ≤ seenLoss scores seen decay other) ∧
      HasFDerivAt (seenLoss scores seen decay) (0 : EuclideanSpace ℝ index →L[ℝ] ℝ) weights := by
  have smooth_loss : ContDiff ℝ 1 (seenLoss scores seen decay) := by
    have read (place : Question × ZMod 97) : ContDiff ℝ 1 fun weights => scores weights place :=
      contDiff_euclidean.1 smooth place
    exact (contDiff_const.mul (ContDiff.sum fun question _ => ContDiff.sum fun candidate _ =>
      ((read (question, candidate)).sub contDiff_const).pow 2)).add
        (contDiff_const.mul (contDiff_norm_sq ℝ))
  have grows : Tendsto (seenLoss scores seen decay) (cocompact (EuclideanSpace ℝ index)) atTop := by
    refine tendsto_atTop_mono (fun weights => ?_) (((tendsto_pow_atTop two_ne_zero).comp
      (tendsto_norm_cocompact_atTop (E := EuclideanSpace ℝ index))).const_mul_atTop
        (half_pos decay_pos))
    refine le_add_of_nonneg_left (mul_nonneg (by norm_num) ?_)
    exact sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
  obtain ⟨weights, least⟩ := smooth_loss.continuous.exists_forall_le grows
  have slope := (smooth_loss.differentiable one_ne_zero weights).hasFDerivAt
  have flat := IsLocalMin.hasFDerivAt_eq_zero (Eventually.of_forall least) slope
  exact ⟨weights, least, flat ▸ slope⟩

/-- **Critical points other than `0` exist** at a small weight decay, if some weights of the square
`3` answer one seen question and leave all other scores `0`: the weights of the least loss. -/
lemma exists_nonzero_critical {index : Type*} [Fintype index]
    {scores : EuclideanSpace ℝ index → Scores} (smooth : ContDiff ℝ 1 scores)
    (nothing : scores 0 = 0) {seen : Finset Question} {question : Question}
    (member : question ∈ seen) {good : EuclideanSpace ℝ index}
    (fits : ∀ here candidate, scores good (here, candidate) =
      if here = question then label here candidate else 0) (size : ‖good‖ ^ 2 = 3) {decay : ℝ}
    (decay_pos : 0 < decay) (decay_small : decay < 1 / 3) :
    ∃ weights ≠ 0, HasFDerivAt (seenLoss scores seen decay) (0 : EuclideanSpace ℝ index →L[ℝ] ℝ)
      weights := by
  obtain ⟨weights, least, critical⟩ := exists_least smooth seen decay_pos
  refine ⟨weights, fun zero => ?_, critical⟩
  have above := least good
  have one (here : Question) : ∑ candidate, label here candidate ^ 2 = 1 := by
    simp only [label, ite_pow, one_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow]
    rw [sum_ite_eq' univ, ite_eq_left (mem_univ _)]
  have before : ∑ here ∈ seen, ∑ candidate,
      (scores 0 (here, candidate) - label here candidate) ^ 2 = #seen := by
    rw [nothing, card_eq_sum_ones, Nat.cast_sum]
    refine sum_congr rfl fun here _ => ?_
    rw [Nat.cast_one, ← one here]
    exact sum_congr rfl fun candidate _ => by
      change (0 - label here candidate) ^ 2 = _
      ring
  have after : ∑ here ∈ seen, ∑ candidate,
      (scores good (here, candidate) - label here candidate) ^ 2 = #seen - 1 := by
    rw [card_eq_sum_ones, Nat.cast_sum, eq_sub_iff_add_eq,
      ← sum_ite_eq_of_mem' seen question (fun _ => (1 : ℝ)) member, ← sum_add_distrib]
    refine sum_congr rfl fun here _ => ?_
    simp only [fits]
    by_cases same : here = question
    · simp only [ite_eq_left same, sub_self]
      simp
    · simp only [ite_eq_right same, zero_sub, neg_sq, one here]
      simp
  rw [zero, seenLoss, seenLoss, before, after, size, norm_zero] at above
  linarith

end Transformer.TwoBases.TwoRoads
