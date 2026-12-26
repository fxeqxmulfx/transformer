module

public import Transformer.TwoBases.SelfFound.JointCostLevel

/-!
# How close the loss is to its floor, and what this says about the tables

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. The weight decay is here at most
`3 / 4`, and the error at most `1164`.

A network has a loss of at most `lossFloor decay + excess`. Then

* `error_le_of_excess`: the root of twice its error is at most `√(2 * excess) + decay`;
* `meanStretch_le_of_excess`: the mean squared stretch of its six tables is at most
  `(√(2 * excess / decay) + √(6 * cheapestSquare))² / 6`.

As the excess goes to `0`, the two bounds go to `decay` and to `cheapestSquare`. These are limits of
the bounds: that a network comes this close to the floor is not said.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- What `squares_ge` says at an error up to `1164`: the root of twice the error counts with the
factor `1`, or it is at least `6` and counts with the factor `15 / 8`. -/
lemma exists_price [DecidableEq k] [DecidableEq l] {weights : AllWeights k l}
    (medium : jointError weights ≤ 1164) :
    ∃ price : ℝ, (price = 1 ∨ price = 15 / 8 ∧ 6 ≤ √(2 * jointError weights)) ∧
      ∀ share, 0 < share → share ≤ 1 → 582 * cheapestSquare - price * √(2 * jointError weights) -
        6 * cheapestSquare * (1 / share - 1) ≤
          ‖weights‖ ^ 2 - (1 - share) * (6 * meanStretch weights) := by
  rcases le_or_gt (jointError weights) 18 with small | large
  · refine ⟨1, .inl rfl, fun share share_pos share_le => ?_⟩
    rw [one_mul]
    exact squares_ge_of_small weights small share_pos share_le
  · exact ⟨15 / 8, .inr ⟨rfl, Real.le_sqrt_of_sq_le (by linarith)⟩, fun share share_pos share_le =>
      squares_ge_of_medium weights medium share_pos share_le⟩

/-- **A loss close to the floor leaves the error small.** -/
theorem error_le_of_excess {decay excess : ℝ} (decay_nonneg : 0 ≤ decay) (decay_le : decay ≤ 3 / 4)
    {weights : AllWeights k l} (medium : jointError weights ≤ 1164)
    (low : jointLoss decay weights ≤ lossFloor decay + excess) :
    √(2 * jointError weights) ≤ √(2 * excess) + decay := by
  classical
  obtain ⟨price, which, weigh⟩ := exists_price medium
  have h := weigh 1 one_pos le_rfl
  simp only [sub_self, zero_mul, mul_zero, sub_zero, div_one] at h
  have size_sq : √(2 * jointError weights) ^ 2 = 2 * jointError weights :=
    Real.sq_sqrt (by linarith [jointError_nonneg weights])
  unfold lossFloor jointLoss at low
  generalize √(2 * jointError weights) = size at h size_sq which
  have weighed := mul_le_mul_of_nonneg_left h decay_nonneg
  rcases which with rfl | ⟨rfl, size_ge⟩
  · have near : (size - decay / 2) ^ 2 ≤ 2 * excess := by linarith
    linarith [Real.abs_le_sqrt near |> (le_abs_self _).trans]
  · have near : (size - decay) ^ 2 ≤ 2 * excess := by nlinarith
    linarith [Real.abs_le_sqrt near |> (le_abs_self _).trans]

/-- **The six tables of a network with a loss close to the floor stretch little.** The squares of
their stretches have at most the mean `(√(2 * excess / decay) + √(6 * cheapestSquare))² / 6`. -/
theorem meanStretch_le_of_excess [DecidableEq k] [DecidableEq l] {decay excess : ℝ}
    (decay_pos : 0 < decay) (decay_le : decay ≤ 3 / 4) (excess_pos : 0 < excess)
    {weights : AllWeights k l} (medium : jointError weights ≤ 1164)
    (low : jointLoss decay weights ≤ lossFloor decay + excess) :
    meanStretch weights ≤ (√(2 * excess / decay) + √(6 * cheapestSquare)) ^ 2 / 6 := by
  have square_pos := cheapestSquare_pos
  set room := √(2 * excess / decay) with room_eq
  set own := √(6 * cheapestSquare) with own_eq
  have room_pos : 0 < room := Real.sqrt_pos.mpr (by positivity)
  have own_pos : 0 < own := Real.sqrt_pos.mpr (by positivity)
  have room_sq : room ^ 2 = 2 * excess / decay := Real.sq_sqrt (by positivity)
  have own_sq : own ^ 2 = 6 * cheapestSquare := Real.sq_sqrt (by positivity)
  obtain ⟨price, which, weigh⟩ := exists_price medium
  have h := weigh (own / (own + room)) (by positivity)
    (div_le_one_of_le₀ (by linarith) (by positivity))
  have size_sq : √(2 * jointError weights) ^ 2 = 2 * jointError weights :=
    Real.sq_sqrt (by linarith [jointError_nonneg weights])
  set size := √(2 * jointError weights)
  have cheap : price * decay * size ≤ size ^ 2 + decay ^ 2 / 4 := by
    rcases which with rfl | ⟨rfl, size_ge⟩
    · nlinarith [sq_nonneg (size - decay / 2)]
    · nlinarith [sq_nonneg decay]
  have spare : ‖weights‖ ^ 2 - 582 * cheapestSquare + price * size ≤ room ^ 2 := by
    rw [room_sq, le_div_iff₀ decay_pos]
    unfold lossFloor jointLoss at low
    linarith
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

/-- There are networks of the least widths with a loss of at most `1 / 100` above the floor, at the
weight decay `1 / 100`. -/
lemma exists_low_start : ∃ weights : AllWeights (Fin 97) (Fin 97),
    jointLoss (1 / 100) weights ≤ lossFloor (1 / 100) + 1 / 100 := by
  obtain ⟨weights, value⟩ := exists_near_lossFloor (k := Fin 97) (l := Fin 97) (by simp) (by simp)
    (1 / 100)
  exact ⟨weights, value.le.trans (by linarith)⟩

/-- At the weight decay `1 / 100` a loss of `1 / 100` above the floor is below the level at which
all answers are right. -/
lemma below_rightLevel : lossFloor (1 / 100) + 1 / 100 < rightLevel (1 / 100) := by
  unfold lossFloor rightLevel
  linarith

/-- The hypotheses of the theorems of this file hold together, at such a network. -/
example : ∃ weights : AllWeights (Fin 97) (Fin 97),
    √(2 * jointError weights) ≤ √(2 * (1 / 100)) + 1 / 100 ∧
    meanStretch weights ≤ (√(2 * (1 / 100) / (1 / 100)) + √(6 * cheapestSquare)) ^ 2 / 6 := by
  obtain ⟨weights, low⟩ := exists_low_start
  have medium : jointError weights ≤ 1164 := by
    have : jointError weights + 1 / 100 / 2 * ‖weights‖ ^ 2 ≤ _ := low
    unfold lossFloor at this
    linarith [cheapestSquare_mem.2, sq_nonneg ‖weights‖]
  exact ⟨weights, error_le_of_excess (by norm_num) (by norm_num) medium low,
    meanStretch_le_of_excess (by norm_num) (by norm_num) (by norm_num) medium low⟩

end Transformer.TwoBases.SelfFound
