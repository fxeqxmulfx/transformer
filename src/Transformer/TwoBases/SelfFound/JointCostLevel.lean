module

public import Transformer.TwoBases.SelfFound.JointCost

/-!
# What the loss says when the weight decay is taken off

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. The weight decay is here at most
`3 / 4`.

* `leastLoss_le`: no network has a loss below `leastLoss decay`, that is
  `decay * (291 * cheapestSquare - decay / 2)`, about `1334.7 * decay`. From `97` units in each
  layer on there is one with at most `decay² / 2` more (`exists_cheapest_weights`).
* `quarter_le_jointLoss`: from the weight decay `1 / 5300` on every loss is at least `1 / 4`. So
  `picksFirst_of_jointLoss_lt`, all answers right below the loss `1 / 4`, says nothing there.
* `picksFirst_of_lt_rightLevel`: all `903264` answers are right below the loss `rightLevel decay`,
  which is `1 / 4` and nearly the least loss. This holds at every weight decay up to `3 / 4`.
* `error_le_of_excess`, `meanStretch_le_of_excess`: bounds of `√(2 * error)` and of the mean
  squared stretch of the six tables, from how far the loss is above `leastLoss`. Close to it they go
  to `decay` and to `cheapestSquare`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- A number that no loss is below, for a weight decay of at most `3 / 4`. -/
noncomputable def leastLoss (decay : ℝ) : ℝ := decay * (291 * cheapestSquare - decay / 2)

/-- Below this loss every answer is right, for a weight decay of at most `3 / 4`. -/
noncomputable def rightLevel (decay : ℝ) : ℝ := 1 / 4 + decay * (291 * cheapestSquare - 2 / 3)

/-- The loss with the least weights that its error allows. -/
lemma le_jointLoss_of_error {decay : ℝ} (decay_nonneg : 0 ≤ decay) {weights : AllWeights k l}
    (small : jointError weights ≤ 1164) : √(2 * jointError weights) ^ 2 / 2 +
      decay * (291 * cheapestSquare - 15 / 16 * √(2 * jointError weights)) ≤
        jointLoss decay weights := by
  classical
  have h := squares_ge weights small one_pos le_rfl
  rw [Real.sq_sqrt (by linarith [jointError_nonneg weights]), jointLoss]
  simp only [sub_self, zero_mul, mul_zero, sub_zero, div_one] at h
  nlinarith

/-- A large error alone is above all levels of this file. -/
lemma lt_jointLoss_of_large {decay : ℝ} (decay_nonneg : 0 ≤ decay) (decay_le : decay ≤ 3 / 4)
    {weights : AllWeights k l} (large : 1164 < jointError weights) :
    1 / 4 + decay * (291 * cheapestSquare) < jointLoss decay weights := by
  have : 0 ≤ decay / 2 * ‖weights‖ ^ 2 := by positivity
  rw [jointLoss]
  nlinarith [cheapestSquare_mem.2, cheapestSquare_pos]

/-- **No network has a smaller loss than this**, at any widths. -/
theorem leastLoss_le {decay : ℝ} (decay_nonneg : 0 ≤ decay) (decay_le : decay ≤ 3 / 4)
    (weights : AllWeights k l) : leastLoss decay ≤ jointLoss decay weights := by
  unfold leastLoss
  rcases le_or_gt (jointError weights) 1164 with small | large
  · have := le_jointLoss_of_error decay_nonneg small
    nlinarith [sq_nonneg (√(2 * jointError weights) - 15 / 16 * decay), sq_nonneg decay]
  · nlinarith [lt_jointLoss_of_large decay_nonneg decay_le large, sq_nonneg decay]

/-- The bound is nearly attained at the widths `97` and `97`. -/
example : ∃ weights : AllWeights (Fin 97) (Fin 97),
    jointLoss (1 / 100) weights ≤ leastLoss (1 / 100) + (1 / 100) ^ 2 / 2 := by
  obtain ⟨weights, value⟩ := exists_cheapest_weights (k := Fin 97) (l := Fin 97) (by simp)
    (by simp) (1 / 100)
  refine ⟨weights, value.le.trans (le_of_eq ?_)⟩
  rw [leastLoss, cheapestSquare]
  ring

/-- **From the weight decay `1 / 5300` on every loss is at least `1 / 4`**, whatever the network
does and however long it is trained. -/
theorem quarter_le_jointLoss {decay : ℝ} (decay_ge : 1 / 5300 ≤ decay) (weights : AllWeights k l) :
    1 / 4 ≤ jointLoss decay weights := by
  have small : leastLoss (1 / 5300) ≤ jointLoss (1 / 5300) weights :=
    leastLoss_le (by norm_num) (by norm_num) weights
  have grows : jointLoss (1 / 5300) weights ≤ jointLoss decay weights := by
    unfold jointLoss
    gcongr
  refine le_trans ?_ (small.trans grows)
  unfold leastLoss
  linarith [cheapestSquare_mem.1]

example := quarter_le_jointLoss (decay := 1 / 100) (by norm_num) (0 : AllWeights (Fin 97) (Fin 97))

/-- **All `903264` answers are right below `rightLevel decay`.** A wrong answer has an error of at
least `1 / 4`, and the weights of a network with so small an error cost nearly as much as those of
the cheapest one with right scores. -/
theorem picksFirst_of_lt_rightLevel {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (decay_le : decay ≤ 3 / 4) {weights : AllWeights k l}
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
  rcases le_or_gt (jointError weights) 1164 with small | large
  · have h := le_jointLoss_of_error decay_nonneg small
    have size_sq : √(2 * jointError weights) ^ 2 = 2 * jointError weights :=
      Real.sq_sqrt (by linarith)
    have size_ge : 7071 / 10000 ≤ √(2 * jointError weights) :=
      Real.le_sqrt_of_sq_le (by linarith)
    generalize √(2 * jointError weights) = size at h size_sq size_ge
    nlinarith [mul_nonneg (sub_nonneg.mpr size_ge) (sub_nonneg.mpr decay_le),
      mul_nonneg (sub_nonneg.mpr size_ge) decay_nonneg]
  · nlinarith [lt_jointLoss_of_large decay_nonneg decay_le large]

/-- **A loss close to the least one leaves the error small.** -/
theorem error_le_of_excess {decay excess : ℝ} (decay_nonneg : 0 ≤ decay)
    {weights : AllWeights k l} (small : jointError weights ≤ 1164)
    (low : jointLoss decay weights ≤ leastLoss decay + excess) :
    √(2 * jointError weights) ≤ √(2 * excess) + decay := by
  have h := le_jointLoss_of_error decay_nonneg small
  unfold leastLoss at low
  have near : (√(2 * jointError weights) - 15 / 16 * decay) ^ 2 ≤ 2 * excess := by
    nlinarith [sq_nonneg decay]
  linarith [Real.abs_le_sqrt near |> (le_abs_self _).trans]

/-- **The six tables of a network with a loss close to the least one stretch little.** The squares
of their stretches have at most the mean `(√(2 * excess / decay) + √(6 * cheapestSquare))² / 6`.
This goes to `cheapestSquare` with the excess, which counts by its share of the weight decay. -/
theorem meanStretch_le_of_excess [DecidableEq k] [DecidableEq l] {decay excess : ℝ}
    (decay_pos : 0 < decay) (excess_pos : 0 < excess) {weights : AllWeights k l}
    (small : jointError weights ≤ 1164)
    (low : jointLoss decay weights ≤ leastLoss decay + excess) :
    meanStretch weights ≤ (√(2 * excess / decay) + √(6 * cheapestSquare)) ^ 2 / 6 := by
  have square_pos := cheapestSquare_pos
  set room := √(2 * excess / decay) with room_eq
  set own := √(6 * cheapestSquare) with own_eq
  have room_pos : 0 < room := Real.sqrt_pos.mpr (by positivity)
  have own_pos : 0 < own := Real.sqrt_pos.mpr (by positivity)
  have room_sq : room ^ 2 = 2 * excess / decay := Real.sq_sqrt (by positivity)
  have own_sq : own ^ 2 = 6 * cheapestSquare := Real.sq_sqrt (by positivity)
  have h := squares_ge weights small (share := own / (own + room)) (by positivity)
    (div_le_one_of_le₀ (by linarith) (by positivity))
  have size_sq : √(2 * jointError weights) ^ 2 = 2 * jointError weights :=
    Real.sq_sqrt (by linarith [jointError_nonneg weights])
  set size := √(2 * jointError weights)
  have spare : ‖weights‖ ^ 2 - 582 * cheapestSquare + 15 / 8 * size ≤ room ^ 2 := by
    rw [room_sq, le_div_iff₀ decay_pos]
    unfold leastLoss jointLoss at low
    nlinarith [sq_nonneg (size - 15 / 16 * decay), sq_nonneg decay]
  have first : 1 - own / (own + room) = room / (own + room) := by field_simp; ring
  have second : 6 * cheapestSquare * (1 / (own / (own + room)) - 1) = own * room := by
    rw [← own_sq]
    field_simp
    ring
  rw [first, second] at h
  have total : room / (own + room) * (6 * meanStretch weights) ≤ room * (room + own) := by
    linarith
  rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)] at total
  have := le_of_mul_le_mul_left (a := room) (b := 6 * meanStretch weights)
    (c := (room + own) * (own + room)) (by linarith) room_pos
  rw [le_div_iff₀ (by norm_num)]
  linarith

/-- There are networks of the least widths with a loss of at most `1 / 100` above the least one, at
the weight decay `1 / 100`. -/
lemma exists_low_start : ∃ weights : AllWeights (Fin 97) (Fin 97),
    jointLoss (1 / 100) weights ≤ leastLoss (1 / 100) + 1 / 100 := by
  obtain ⟨weights, value⟩ := exists_cheapest_weights (k := Fin 97) (l := Fin 97) (by simp)
    (by simp) (1 / 100)
  refine ⟨weights, value.le.trans ?_⟩
  unfold leastLoss cheapestSquare
  linarith

/-- At the weight decay `1 / 100` a loss of `1 / 100` above the least one is below the level at
which all answers are right. -/
lemma below_rightLevel : leastLoss (1 / 100) + 1 / 100 < rightLevel (1 / 100) := by
  unfold leastLoss rightLevel
  linarith

/-- The hypotheses of the theorems of this file hold together, at such a network. -/
example : ∃ weights : AllWeights (Fin 97) (Fin 97),
    (∀ question, PicksFirst weights question (answer question)) ∧
    √(2 * jointError weights) ≤ √(2 * (1 / 100)) + 1 / 100 ∧
    meanStretch weights ≤ (√(2 * (1 / 100) / (1 / 100)) + √(6 * cheapestSquare)) ^ 2 / 6 := by
  obtain ⟨weights, low⟩ := exists_low_start
  have small : jointError weights ≤ 1164 := by
    have : jointError weights + 1 / 100 / 2 * ‖weights‖ ^ 2 ≤ _ := low
    unfold leastLoss at this
    linarith [cheapestSquare_mem.2, sq_nonneg ‖weights‖]
  exact ⟨weights, picksFirst_of_lt_rightLevel (by norm_num) (by norm_num)
    (low.trans_lt below_rightLevel), error_le_of_excess (by norm_num) small low,
    meanStretch_le_of_excess (by norm_num) (by norm_num) small low⟩

end Transformer.TwoBases.SelfFound
