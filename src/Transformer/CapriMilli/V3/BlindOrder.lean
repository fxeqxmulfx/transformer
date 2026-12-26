module

public import Transformer.CapriMilli.V3.BlindSigns

/-!
# Where Capri-Milli v3 can first feel the quotient: a third derivative

Source: `experiments/capri_milli_convergence/task.md`, *The standstill* and hypothesis A, for the
network of `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, at the recorded
shape.

At a checkpoint whose attentions read only whether a number is `0`, the first derivative of the loss
is that of the loss with labels drawn from the guess of the standstill (`BlindLoss`). `BlindValues`
moves the values of one block from `0`, and here the difference of the two losses is computed.

* `signal_valueWeights`: the scores hold `-lift size · size ^ 3`, with `lift size > 0`.
* `exists_quotient_third_order`: so there is such a checkpoint and a direction in which the two
  losses part with the third power of the move, and the loss on the true labels is the smaller one.

The third order comes from the RMSNorm of what the attention writes: it multiplies the sum of the
three values by a function of its square, and that joins `a`, `b` and `c`. Neither the queries nor
the keys take part.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Finset Topology
open Capri (Channel rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open TwoBases.Standstill

attribute [local instance] fact97

/-- What the scores hold of the quotient, but for the sign and the third power of the move. -/
noncomputable def lift (size : ℝ) : ℝ :=
  Fintype.card (Channel trainedShape.toShape) * constantNorm 1 ^ 4 * writeScale trainedShape *
    (184 / 27) /
    (√(rowEps + (size * constantNorm 1) ^ 2) * √(rowEps + (size * constantNorm 1 / 3) ^ 2) *
      (√(rowEps + (size * constantNorm 1) ^ 2) + √(rowEps + (size * constantNorm 1 / 3) ^ 2)))

lemma rowEps_add_sq_pos (value : ℝ) : 0 < rowEps + value ^ 2 := by
  have positive : (0 : ℝ) < rowEps := rowEps_pos
  positivity

lemma constantNorm_neg (value : ℝ) : constantNorm (-value) = -constantNorm value := by
  rw [constantNorm, constantNorm, neg_sq, neg_div]

/-- An odd function of the sum of three signs is a multiple of the sum plus one of the product. -/
lemma constantNorm_signs (width : ℝ) (first second third : ZMod 97) :
    constantNorm (width * (numberSign first + numberSign second + numberSign third) / 3) =
      (constantNorm width + constantNorm (width / 3)) / 4 *
          (numberSign first + numberSign second + numberSign third) +
        (constantNorm width - 3 * constantNorm (width / 3)) / 4 *
          (numberSign first * numberSign second * numberSign third) := by
  have three : width * (1 + 1 + 1) / 3 = width := by ring
  have least : width * (1 + 1 + -1) / 3 = width / 3 := by ring
  have other : width * (1 + -1 + 1) / 3 = width / 3 := by ring
  have last : width * (-1 + 1 + 1) / 3 = width / 3 := by ring
  have below : width * (1 + -1 + -1) / 3 = -(width / 3) := by ring
  have under : width * (-1 + 1 + -1) / 3 = -(width / 3) := by ring
  have lower : width * (-1 + -1 + 1) / 3 = -(width / 3) := by ring
  have all : width * (-1 + -1 + -1) / 3 = -width := by ring
  unfold numberSign
  split_ifs <;>
    simp only [three, least, other, last, below, under, lower, all, constantNorm_neg] <;> ring

/-- RMSNorm falls short of a linear function by a third power. -/
lemma constantNorm_sub_three (width : ℝ) : constantNorm width - 3 * constantNorm (width / 3) =
    -(8 / 9 * width ^ 3 / (√(rowEps + width ^ 2) * √(rowEps + (width / 3) ^ 2) *
      (√(rowEps + width ^ 2) + √(rowEps + (width / 3) ^ 2)))) := by
  have large := Real.sqrt_pos.2 (rowEps_add_sq_pos width)
  have small := Real.sqrt_pos.2 (rowEps_add_sq_pos (width / 3))
  have large_sq := Real.sq_sqrt (rowEps_add_sq_pos width).le
  have small_sq := Real.sq_sqrt (rowEps_add_sq_pos (width / 3)).le
  rw [constantNorm, constantNorm]
  set root := √(rowEps + width ^ 2)
  set other := √(rowEps + (width / 3) ^ 2)
  have squares : root ^ 2 - other ^ 2 = 8 / 9 * width ^ 2 := by
    rw [large_sq, small_sq]
    ring
  field_simp
  linear_combination -9 * width * squares

/-- **What the scores hold of the quotient when the values have moved by `size`.** -/
theorem signal_valueWeights (activationBound size : ℝ) :
    signal (residueScores (shape := trainedShape) activationBound (valueWeights size)) =
      -(lift size * size ^ 3) := by
  set count := (Fintype.card (Channel trainedShape.toShape) : ℝ) with count_eq
  set scale := writeScale trainedShape with scale_eq
  set height := constantNorm 1 with height_eq
  set width := size * height with width_eq
  set even := (constantNorm width + constantNorm (width / 3)) / 4 with even_eq
  set odd := (constantNorm width - 3 * constantNorm (width / 3)) / 4 with odd_eq
  set apart : Question → ZMod 97 → ℝ := fun question candidate =>
    0 + count * height * (numberSign question.2 * height +
        scale * even * (numberSign question.1.1 + numberSign question.2)) * numberSign candidate +
      count * height * scale * even * numberSign (question.1.2 : ZMod 97) * numberSign candidate
  have lacks : LacksQuotient apart :=
    ⟨fun _ _ _ => 0, fun first third candidate => count * height * (numberSign third * height +
        scale * even * (numberSign first + numberSign third)) * numberSign candidate,
      fun _ second _ candidate => count * height * scale * even * numberSign (second : ZMod 97) *
        numberSign candidate, fun _ _ => rfl⟩
  have split : residueScores (shape := trainedShape) activationBound (valueWeights size) =
      fun question candidate => apart question candidate + count * height * scale * odd *
        (numberSign question.1.1 * numberSign (question.1.2 : ZMod 97) * numberSign question.2 *
          numberSign candidate) := by
    funext question candidate
    rw [residueScores_valueWeights, ← height_eq, ← width_eq, constantNorm_signs, ← even_eq,
      ← odd_eq]
    ring
  rw [split, signal_add, signal_eq_zero lacks, signal_const_mul, signal_signProduct, odd_eq,
    constantNorm_sub_three, lift, ← count_eq, ← scale_eq, ← height_eq, ← width_eq]
  rw [width_eq]
  ring

lemma lift_pos (size : ℝ) : 0 < lift size := by
  have height : 0 < constantNorm 1 := div_pos one_pos (Real.sqrt_pos.2 (rowEps_add_sq_pos 1))
  have scale : 0 < writeScale trainedShape := by
    unfold writeScale
    positivity
  have count : (0 : ℝ) < Fintype.card (Channel trainedShape.toShape) :=
    Nat.cast_pos.2 Fintype.card_pos
  have large := Real.sqrt_pos.2 (rowEps_add_sq_pos (size * constantNorm 1))
  have small := Real.sqrt_pos.2 (rowEps_add_sq_pos (size * constantNorm 1 / 3))
  unfold lift
  positivity

lemma continuous_lift : Continuous lift := by
  unfold lift
  refine Continuous.div (by fun_prop) (by fun_prop) fun size => ?_
  have large := Real.sqrt_pos.2 (rowEps_add_sq_pos (size * constantNorm 1))
  have small := Real.sqrt_pos.2 (rowEps_add_sq_pos (size * constantNorm 1 / 3))
  positivity

/-- **The quotient first shows in a third derivative, at a checkpoint of the recorded shape.** There
is a checkpoint whose attentions read nothing, and a direction, in which only the values of one
block move, with this: after a move of any `size > 0` the training loss is below the loss with
labels drawn from the guess of the standstill, and the difference is `gain · size ^ 3` up to smaller
terms, with `gain > 0`. So in this direction the first and the second derivative of the difference
are `0`, and the third is not.

It is one checkpoint and one direction, found by hand. Whether the second derivative can do at
another such checkpoint is open, and that training goes this way is not said. The training loss at
this checkpoint is not the least one of the standstill. -/
theorem exists_quotient_third_order (activationBound : ℝ) :
    ∃ point direction : EuclideanSpace ℝ (Coordinate trainedShape),
      OnlyZeroRead (shape := trainedShape) (WithLp.ofLp point) ∧
      (∀ size : ℝ, 0 < size → meanLoss (shape := trainedShape) activationBound univ
        (point + size • direction) <
          guessedMeanLoss (shape := trainedShape) activationBound (point + size • direction)) ∧
      ∃ gain > 0, Tendsto (fun size : ℝ =>
        (guessedMeanLoss (shape := trainedShape) activationBound (point + size • direction) -
          meanLoss (shape := trainedShape) activationBound univ (point + size • direction)) /
            size ^ 3) (𝓝[≠] 0) (𝓝 gain) := by
  have difference (size : ℝ) : guessedMeanLoss (shape := trainedShape) activationBound
      (silentPoint + size • -valueDirection) - meanLoss (shape := trainedShape) activationBound univ
        (silentPoint + size • -valueDirection) = lift (-size) / 903264 * size ^ 3 := by
    have turned : silentPoint + size • -valueDirection =
        silentPoint + (-size) • valueDirection := by
      rw [smul_neg, neg_smul]
    have held := signal_valueWeights activationBound (-size)
    rw [valueWeights] at held
    rw [turned, meanLoss_univ_eq, taskLoss_eq, guessedMeanLoss, held]
    ring
  refine ⟨silentPoint, -valueDirection, silentPoint_reads, fun size size_pos => ?_,
    lift 0 / 903264, div_pos (lift_pos 0) (by norm_num), ?_⟩
  · have gained : 0 < lift (-size) / 903264 * size ^ 3 :=
      mul_pos (div_pos (lift_pos _) (by norm_num)) (pow_pos size_pos 3)
    linarith [difference size]
  · have smooth : Continuous fun size : ℝ => lift (-size) / 903264 :=
      (continuous_lift.comp continuous_neg).div_const _
    have limit := smooth.tendsto 0
    rw [neg_zero] at limit
    refine (limit.mono_left nhdsWithin_le_nhds).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with size other
    rw [difference, mul_div_cancel_right₀ _ (pow_ne_zero 3 other)]

example := exists_quotient_third_order 6

end Transformer.CapriMilli.V3
