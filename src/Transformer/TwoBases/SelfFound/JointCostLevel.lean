module

public import Transformer.TwoBases.SelfFound.JointCost

/-!
# What the loss says when the weight decay is taken off

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `lossFloor_le`: for a weight decay of at most `3 / 4` no network has a loss below
  `lossFloor decay`, that is `decay * (291 * cheapestSquare - decay / 8)`, about `1334.7 * decay`.
  This is a bound and not the least loss. From `97` units in each layer on some network is at most
  `decay² / 8` above it.
* `quarter_le_jointLoss`: from the weight decay `1 / 5300` on every loss is at least `1 / 4`. So
  `picksFirst_of_jointLoss_lt`, all answers right below the loss `1 / 4`, says nothing there.
* `picksFirst_of_lt_rightLevel`: for a weight decay of at most `2 / 3` all `903264` answers are
  right below the loss `rightLevel decay`. With a small weight decay this level is about `1 / 4`
  above `lossFloor decay`.
* `exists_lt_rightLevel`: at each of these weight decays some network is below this level, from `97`
  units in each layer on. `rightLevel_le_of_few_units`: with fewer units in one layer none is.

`JointCostExcess` says what else follows for a network whose loss is close to `lossFloor`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- A number that no loss is below, for a weight decay of at most `3 / 4`. -/
noncomputable def lossFloor (decay : ℝ) : ℝ := decay * (291 * cheapestSquare - decay / 8)

/-- Below this loss every answer is right, for a weight decay of at most `2 / 3`. -/
noncomputable def rightLevel (decay : ℝ) : ℝ := 1 / 4 + decay * (291 * cheapestSquare - 9 / 25)

section Weigh

variable [DecidableEq k] [DecidableEq l] (weights : AllWeights k l) {share : ℝ}

/-- `squares_ge` for a small error. -/
lemma squares_ge_of_small (small : jointError weights ≤ 18) (share_pos : 0 < share)
    (share_le : share ≤ 1) :
    582 * cheapestSquare - √(2 * jointError weights) - 6 * cheapestSquare * (1 / share - 1) ≤
      ‖weights‖ ^ 2 - (1 - share) * (6 * meanStretch weights) := by
  have h := squares_ge weights (most := 1 / 16) (by norm_num) (by norm_num) (by linarith) share_pos
    share_le
  rwa [show (15 / 16 / (1 - 1 / 16) : ℝ) = 1 by norm_num, one_mul] at h

/-- `squares_ge` for an error up to `1164`. -/
lemma squares_ge_of_medium (medium : jointError weights ≤ 1164) (share_pos : 0 < share)
    (share_le : share ≤ 1) : 582 * cheapestSquare - 15 / 8 * √(2 * jointError weights) -
      6 * cheapestSquare * (1 / share - 1) ≤
        ‖weights‖ ^ 2 - (1 - share) * (6 * meanStretch weights) := by
  have h := squares_ge weights (most := 1 / 2) (by norm_num) (by norm_num) (by linarith) share_pos
    share_le
  rwa [show (15 / 16 / (1 - 1 / 2) : ℝ) = 15 / 8 by norm_num] at h

end Weigh

/-- The loss with the least weights that a small error allows. -/
lemma le_jointLoss_of_small {decay : ℝ} (decay_nonneg : 0 ≤ decay) {weights : AllWeights k l}
    (small : jointError weights ≤ 18) : √(2 * jointError weights) ^ 2 / 2 +
      decay * (291 * cheapestSquare - √(2 * jointError weights) / 2) ≤ jointLoss decay weights := by
  classical
  have h := squares_ge_of_small weights small one_pos le_rfl
  rw [Real.sq_sqrt (by linarith [jointError_nonneg weights]), jointLoss]
  simp only [sub_self, zero_mul, mul_zero, sub_zero, div_one] at h
  nlinarith

/-- With an error above `18` the loss is above both levels of this file. -/
lemma lt_jointLoss_of_large {decay : ℝ} (decay_nonneg : 0 ≤ decay) (decay_le : decay ≤ 3 / 4)
    {weights : AllWeights k l} (large : 18 < jointError weights) :
    1 / 4 + decay * (291 * cheapestSquare) < jointLoss decay weights := by
  classical
  rcases le_or_gt (jointError weights) 1164 with medium | huge
  · have h := squares_ge_of_medium weights medium one_pos le_rfl
    have size_sq : √(2 * jointError weights) ^ 2 = 2 * jointError weights :=
      Real.sq_sqrt (by linarith)
    have size_ge : 6 ≤ √(2 * jointError weights) := Real.le_sqrt_of_sq_le (by linarith)
    rw [jointLoss]
    simp only [sub_self, zero_mul, mul_zero, sub_zero, div_one] at h
    generalize √(2 * jointError weights) = size at h size_sq size_ge
    have weighed := mul_le_mul_of_nonneg_left h (show 0 ≤ decay / 2 by linarith)
    have part : decay * size ≤ 3 / 4 * size := by gcongr
    nlinarith
  · have : 0 ≤ decay / 2 * ‖weights‖ ^ 2 := by positivity
    rw [jointLoss]
    nlinarith [cheapestSquare_mem.2, cheapestSquare_pos]

/-- **No network has a loss below `lossFloor decay`**, at any widths. The floor need not be
reached. -/
theorem lossFloor_le {decay : ℝ} (decay_nonneg : 0 ≤ decay) (decay_le : decay ≤ 3 / 4)
    (weights : AllWeights k l) : lossFloor decay ≤ jointLoss decay weights := by
  unfold lossFloor
  rcases le_or_gt (jointError weights) 18 with small | large
  · have := le_jointLoss_of_small decay_nonneg small
    nlinarith [sq_nonneg (√(2 * jointError weights) - decay / 2)]
  · nlinarith [lt_jointLoss_of_large decay_nonneg decay_le large, sq_nonneg decay]

/-- **The floor is nearly reached**, from `97` units in each layer on. -/
theorem exists_near_lossFloor (firstWidth : 97 ≤ Fintype.card k) (secondWidth : 97 ≤ Fintype.card l)
    (decay : ℝ) :
    ∃ weights : AllWeights k l, jointLoss decay weights = lossFloor decay + decay ^ 2 / 8 := by
  obtain ⟨weights, value⟩ := exists_cheapest_weights firstWidth secondWidth decay
  refine ⟨weights, value.trans ?_⟩
  rw [lossFloor, cheapestSquare]
  ring

/-- At the weight decay `1 / 100` some network is `1 / 80000` above the floor and none below it. -/
example : ∃ weights : AllWeights (Fin 97) (Fin 97),
    jointLoss (1 / 100) weights = lossFloor (1 / 100) + (1 / 100) ^ 2 / 8 ∧
      ∀ other : AllWeights (Fin 97) (Fin 97), lossFloor (1 / 100) ≤ jointLoss (1 / 100) other :=
  (exists_near_lossFloor (by simp) (by simp) _).imp fun _ value =>
    ⟨value, lossFloor_le (by norm_num) (by norm_num)⟩

/-- **From the weight decay `1 / 5300` on every loss is at least `1 / 4`**, whatever the network
does and however long it is trained. -/
theorem quarter_le_jointLoss {decay : ℝ} (decay_ge : 1 / 5300 ≤ decay) (weights : AllWeights k l) :
    1 / 4 ≤ jointLoss decay weights := by
  have small : lossFloor (1 / 5300) ≤ jointLoss (1 / 5300) weights :=
    lossFloor_le (by norm_num) (by norm_num) weights
  have grows : jointLoss (1 / 5300) weights ≤ jointLoss decay weights := by
    unfold jointLoss
    gcongr
  refine le_trans ?_ (small.trans grows)
  unfold lossFloor
  linarith [cheapestSquare_mem.1]

example := quarter_le_jointLoss (decay := 1 / 100) (by norm_num) (0 : AllWeights (Fin 97) (Fin 97))

/-- **All `903264` answers are right below `rightLevel decay`.** A wrong answer has an error of at
least `1 / 4`, and the weights of a network with so small an error cost nearly as much as those of
the cheapest one with right scores.

**What it does not say**: that a run gets below this level, or that a network above it has a wrong
answer. With fewer than `97` units in a layer no network is below it. -/
theorem picksFirst_of_lt_rightLevel {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (decay_le : decay ≤ 2 / 3) {weights : AllWeights k l}
    (low : jointLoss decay weights < rightLevel decay)
    (question : Question) : PicksFirst weights question (answer question) := by
  by_contra wrong
  have half : 1 / 4 ≤ jointError weights := by
    have h := (half_le_of_wrong wrong).trans (single_le_sum (f := fun question => ∑ candidate,
      ‖jointScores weights question candidate - if candidate = answer question then 1 else 0‖ ^ 2)
      (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ question))
    rw [jointError]
    linarith
  unfold rightLevel at low
  rcases le_or_gt (jointError weights) 18 with small | large
  · have h := le_jointLoss_of_small decay_nonneg small
    have size_sq : √(2 * jointError weights) ^ 2 = 2 * jointError weights :=
      Real.sq_sqrt (by linarith)
    have size_ge : 7071 / 10000 ≤ √(2 * jointError weights) :=
      Real.le_sqrt_of_sq_le (by linarith)
    generalize √(2 * jointError weights) = size at h size_sq size_ge
    nlinarith [mul_nonneg (sub_nonneg.mpr size_ge) (sub_nonneg.mpr decay_le),
      mul_nonneg (sub_nonneg.mpr size_ge) decay_nonneg]
  · nlinarith [lt_jointLoss_of_large decay_nonneg (by linarith) large]

/-- **Some network is below `rightLevel`**, at every weight decay that `picksFirst_of_lt_rightLevel`
speaks about, from `97` units in each layer on. -/
theorem exists_lt_rightLevel (firstWidth : 97 ≤ Fintype.card k) (secondWidth : 97 ≤ Fintype.card l)
    {decay : ℝ} (decay_le : decay ≤ 2 / 3) :
    ∃ weights : AllWeights k l, jointLoss decay weights < rightLevel decay := by
  obtain ⟨weights, value⟩ := exists_near_lossFloor firstWidth secondWidth decay
  refine ⟨weights, value.trans_lt ?_⟩
  unfold lossFloor rightLevel
  linarith

/-- The hypotheses of `picksFirst_of_lt_rightLevel` hold together at its largest weight decay. -/
example : ∃ weights : AllWeights (Fin 97) (Fin 97),
    ∀ question, PicksFirst weights question (answer question) :=
  (exists_lt_rightLevel (by simp) (by simp) le_rfl).imp fun _ low =>
    picksFirst_of_lt_rightLevel (by norm_num) le_rfl low

/-- **With fewer than `97` units in one of the layers no network is below `rightLevel`.** -/
theorem rightLevel_le_of_few_units {decay : ℝ} (decay_nonneg : 0 ≤ decay) (decay_le : decay ≤ 2 / 3)
    (few : Fintype.card k < 97 ∨ Fintype.card l < 97) (weights : AllWeights k l) :
    rightLevel decay ≤ jointLoss decay weights := by
  have high : 4656 ≤ jointLoss decay weights := by
    have count {units : ℕ} (few : units < 97) (bound : 4656 * (97 - (units : ℝ)) ≤
        jointLoss decay weights) : 4656 ≤ jointLoss decay weights := by
      linarith [show (units : ℝ) + 1 ≤ 97 by exact_mod_cast few]
    rcases few with first | second
    · exact count first (le_jointLoss_of_few_first (used := univ) decay_nonneg fun j outside =>
        absurd (mem_univ j) outside)
    · exact count second (le_jointLoss_of_few_second (used := univ) decay_nonneg fun u outside =>
        absurd (mem_univ u) outside)
  refine le_trans ?_ high
  unfold rightLevel
  nlinarith [cheapestSquare_mem.2, cheapestSquare_pos]

example := rightLevel_le_of_few_units (decay := 1 / 100) (by norm_num) (by norm_num)
  (.inl (by simp)) (0 : AllWeights (Fin 96) (Fin 194))

end Transformer.TwoBases.SelfFound
