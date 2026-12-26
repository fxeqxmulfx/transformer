module

public import Transformer.TwoBases.SelfFound.JointCostNear
public import Transformer.TwoBases.SelfFound.JointCostRoot
public import Transformer.TwoBases.SelfFound.JointCostScores
public import Transformer.TwoBases.SelfFound.JointNetwork

/-!
# What a network must weigh for a given error, and more when its tables stretch

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

By `least_decay_two_layers` the squares of all weights of a network that reproduces the labels
exactly add up to at least `582 * cheapestSquare`. A trained network is never exact. `squares_ge`
allows an error and counts besides how much the six tables stretch: for every `share` above `0` and
at most `1`

`582 * cheapestSquare - 15 / 8 * √(2 * error) - 6 * cheapestSquare * (1 / share - 1)`
`  ≤ ‖weights‖² - (1 - share) * (sum of the six squared stretches)`

as long as half the squared error is at most `1164`, against `451632` without any weights.

So a network whose weights are hardly larger than an error of this size needs cannot have a table
that stretches much. `JointCostLevel` says what this means for the loss.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

lemma jointError_nonneg (weights : AllWeights k l) : 0 ≤ jointError weights := by
  unfold jointError
  positivity

/-- How far the scores carry the `97` functions of `shiftFrame` from where the labels carry them. -/
lemma frobeniusSq_scores_sub_labels_le (weights : AllWeights k l) :
    frobeniusSq (mixedScores (fun _ => weights) * shiftFrame - labelTable * shiftFrame) ≤
      97 * (2 * jointError weights) := by
  rw [← Matrix.sub_mul, two_mul_jointError, ← frobeniusSq_conjTranspose, conjTranspose_mul,
    ← frobeniusSq_conjTranspose (scoreGap weights)]
  refine (frobeniusSq_mul_le_stretch _ _).trans
    (mul_le_mul_of_nonneg_right ?_ (frobeniusSq_nonneg _))
  rw [stretch_conjTranspose]
  exact stretch_sq_le_of_gram (by norm_num) gram_shiftFrame

/-- With a small error the scores keep the `97` functions of `shiftFrame` independent, and nearly
the volume that the labels give them. -/
lemma volume_scores_ge {weights : AllWeights k l} {gap : ℝ} (gap_nonneg : 0 ≤ gap)
    (gap_lt : gap < 1) (small : 2 * jointError weights / 9312 ≤ gap ^ 2) :
    Function.Injective (mixedScores (fun _ => weights) * shiftFrame).mulVec ∧
      (97 * 9312) ^ 97 ≤ volume (mixedScores (fun _ => weights) * shiftFrame) *
        ((√97 + gap * (1 - gap)⁻¹) ^ 2 / 97) ^ 97 := by
  have gram := gram_quotients
  rw [← labelTable_mul_shiftFrame] at gram
  have h := le_volume_of_near (gap := gap) (by norm_num) gram gap_nonneg gap_lt
    ((frobeniusSq_scores_sub_labels_le weights).trans (by linarith))
  rwa [ZMod.card, Nat.cast_ofNat] at h

/-- The two bounds of one volume, put together. -/
lemma power_le_of_volume {count : ℕ} {seen share total more off : ℝ} (more_nonneg : 0 ≤ more)
    (mild : more ≤ (1 + off) ^ 2)
    (kept : (97 * 9312 : ℝ) ^ count ≤ seen * more ^ count)
    (made : share ^ 6 * seen ≤ 97 ^ count * (total ^ 6) ^ count) :
    share ^ 6 * 9312 ^ count ≤ (total ^ 6) ^ count * ((1 + off) ^ 2) ^ count := by
  refine le_of_mul_le_mul_left ?_ (show (0 : ℝ) < 97 ^ count by positivity)
  calc (97 : ℝ) ^ count * (share ^ 6 * 9312 ^ count) = share ^ 6 * (97 * 9312) ^ count := by
        rw [mul_pow]; ring
    _ ≤ share ^ 6 * (seen * more ^ count) := by gcongr
    _ = share ^ 6 * seen * more ^ count := by ring
    _ ≤ 97 ^ count * (total ^ 6) ^ count * ((1 + off) ^ 2) ^ count := by gcongr
    _ = _ := mul_assoc _ _ _

/-- **What a network must weigh for a given error**, when a part of the squares of the stretches of
its six tables does not count. -/
theorem squares_ge [DecidableEq k] [DecidableEq l] (weights : AllWeights k l)
    (small : jointError weights ≤ 1164) {share : ℝ} (share_pos : 0 < share) (share_le : share ≤ 1) :
    582 * cheapestSquare - 15 / 8 * √(2 * jointError weights) -
        6 * cheapestSquare * (1 / share - 1) ≤
      ‖weights‖ ^ 2 - (1 - share) * (6 * meanStretch weights) := by
  have error_nonneg := jointError_nonneg weights
  set size := √(2 * jointError weights) with size_eq
  have size_nonneg : 0 ≤ size := Real.sqrt_nonneg _
  have size_sq : size ^ 2 = 2 * jointError weights := Real.sq_sqrt (by positivity)
  set gap := size / √9312 with gap_eq
  have gap_nonneg : 0 ≤ gap := by positivity
  have gap_sq : gap ^ 2 = 2 * jointError weights / 9312 := by
    rw [gap_eq, div_pow, size_sq, Real.sq_sqrt (by norm_num)]
  have gap_le : gap ≤ 1 / 2 := by
    refine le_of_sq_le_sq ?_ (by norm_num)
    rw [gap_sq]
    linarith
  set total := ‖weights‖ ^ 2 - (1 - share) * (6 * meanStretch weights) with total_eq
  have total_nonneg : 0 ≤ total := by
    have := sum_stretches_sq_le weights
    have stretches_nonneg : 0 ≤ 6 * meanStretch weights :=
      mul_nonneg (by norm_num) (meanStretch_nonneg _)
    have whole : 6 * meanStretch weights = ∑ slot, stretches weights slot ^ 2 := by
      rw [meanStretch]
      ring
    rw [total_eq]
    nlinarith [mul_nonneg share_pos.le stretches_nonneg]
  have root_pos : 0 < √(97 : ℝ) := by positivity
  set off := 2 * gap / √97 with off_eq
  have off_nonneg : 0 ≤ off := by positivity
  have inverse_nonneg : 0 ≤ (1 - gap)⁻¹ := inv_nonneg.mpr (by linarith)
  have mild : (√97 + gap * (1 - gap)⁻¹) ^ 2 / 97 ≤ (1 + off) ^ 2 := by
    have twice : gap * (1 - gap)⁻¹ ≤ 2 * gap := by
      have : (1 - gap)⁻¹ ≤ 2 := by
        rw [inv_le_comm₀ (by linarith) two_pos]
        linarith
      nlinarith
    calc _ ≤ (√97 + 2 * gap) ^ 2 / 97 := by gcongr
      _ = (√97 + 2 * gap) ^ 2 / √97 ^ 2 := by rw [Real.sq_sqrt (by norm_num)]
      _ = (1 + off) ^ 2 := by rw [← div_pow, off_eq, add_div, div_self root_pos.ne']
  have price : 582 * cheapestSquare * (off / 3) ≤ 15 / 8 * size := by
    have one : (984 / 100 : ℝ) ≤ √97 := Real.le_sqrt_of_sq_le (by norm_num)
    have two : (9649 / 100 : ℝ) ≤ √9312 := Real.le_sqrt_of_sq_le (by norm_num)
    have both : (9494 / 10 : ℝ) ≤ √97 * √9312 := by nlinarith
    have : off / 3 = 2 / 3 * size / (√97 * √9312) := by
      rw [off_eq, gap_eq]
      field_simp
    rw [this, mul_div_assoc', div_le_iff₀ (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_left both size_nonneg, cheapestSquare_mem.2]
  have more_nonneg : 0 ≤ (√97 + gap * (1 - gap)⁻¹) ^ 2 / 97 := by positivity
  have count : (6 : ℝ) * (97 : ℕ) = 582 := by norm_num
  have keep_sq : √share ^ 2 = share := Real.sq_sqrt share_pos.le
  have power : √share ^ 12 = share ^ 6 := by
    rw [← keep_sq, ← pow_mul, Real.sqrt_sq (Real.sqrt_nonneg _)]
  obtain ⟨independent, kept⟩ := volume_scores_ge gap_nonneg (gap_le.trans_lt one_half_lt_one)
    gap_sq.ge
  have made := mul_volume_scores_le (Real.sqrt_nonneg share) (Real.sqrt_le_one.mpr share_le) weights
    independent
  rw [keep_sq, power] at made
  have bound := power_le_of_volume more_nonneg mild kept made
  rw [← cheapestSquare_pow, ← count] at bound
  have h := root_le_of_pow (by norm_num) cheapestSquare_pos.le total_nonneg share_pos share_le
    off_nonneg bound
  clear bound made kept independent
  rw [count] at h
  linarith

/-- A network with right scores and small weights meets the hypotheses of this file and of
`mul_volume_scores_le`. -/
example : ∃ weights : AllWeights (Fin 97) (Fin 97),
    582 * cheapestSquare - 15 / 8 * √(2 * jointError weights) -
        6 * cheapestSquare * (1 / (1 / 2) - 1) ≤
      ‖weights‖ ^ 2 - (1 - 1 / 2) * (6 * meanStretch weights) ∧
    1 ^ 12 * volume (mixedScores (fun _ => weights) * shiftFrame) ≤ 97 ^ 97 *
      (((‖weights‖ ^ 2 - (1 - 1 ^ 2) * (6 * meanStretch weights)) / 582) ^ 6) ^ 97 := by
  obtain ⟨weights, value⟩ := exists_cheapest_weights (k := Fin 97) (l := Fin 97) (by simp)
    (by simp) (1 / 100)
  have small : jointError weights ≤ 1164 := by
    have : 0 ≤ 1 / 100 / 2 * ‖weights‖ ^ 2 := by positivity
    rw [jointLoss] at value
    change _ = _ * (6 * 97 * cheapestSquare) at value
    linarith [cheapestSquare_mem.2]
  exact ⟨weights, squares_ge weights small (by norm_num) (by norm_num),
    mul_volume_scores_le zero_le_one le_rfl weights (volume_scores_ge (gap := 1 / 2) (by norm_num)
      (by norm_num) (by linarith)).1⟩

end Transformer.TwoBases.SelfFound
