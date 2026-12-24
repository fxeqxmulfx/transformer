module

public import Transformer.CapriMilli.Wide.JointDescent
public import Transformer.CapriMilli.Wide.JointWriters

/-!
# A much wider Capri-Milli, all weights trained together: is the best last write enough?

`joint_excess_le` gives every question nearly the best last write at a point of rest where the
features have a gap. Whether the answers are right is then a matter of the stream before that write.

* **Enough** (`joint_right_of_margin`): a question is answered right if some write of mean square at
  most `1` would put the right class ahead of every other one by a margin with
  `96 exp (-margin) + tolerance ≤ log 2`.
* **Not enough** (`last_block_not_enough`): at one pass, if the blocks before the last one write
  nothing and two rows of the table are at the mean square distance `8 / L` or more, some question
  is answered wrong, whatever the last block does. That includes last blocks whose features are
  independent over the questions and whose writes are the best ones.

The second statement is about weights, not about points of rest. `JointSilent.lean` has a point of
rest with the best last writes and no right answer; its features are all `0`. Whether a point of
rest of the loss of all weights with independent features and wrong answers exists is not decided
here.
`joint_excess_le` does not exclude one, because it says nothing about the stream before the last
write. The answers of `JointRateOne.lean` do not come from points of rest: there the stream stays as
it was at the start until the loss is small.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`.
-/

@[expose] public section

open Transformer.Capri (Channel Row)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Landscape.Neural (crossEntropy meanSquare)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape} {activationBound : ℝ} {weights : Weights (divisionShape shape)}

/-- **What more is needed**, as a margin that some write of mean square at most `1` would give. -/
theorem joint_right_of_margin {tolerance margin : ℝ}
    (nearly : LastNearlyBest activationBound tolerance weights) {question : Question}
    {write : Row (divisionShape shape).toShape ℝ} (write_le : meanSquare write ≤ 1)
    (ahead : ∀ token, token ≠ residueToken (answer question) →
      scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
          (lastStream activationBound weights question) write token + margin ≤
        scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
          (lastStream activationBound weights question) write (residueToken (answer question)))
    (small : 96 * Real.exp (-margin) + tolerance ≤ Real.log 2) :
    LargestLogit activationBound weights question := by
  refine joint_right_of_reach nearly write_le (le_trans (add_le_add_left ?_ tolerance) small)
  have bound := crossEntropy_le_of_margin ahead
  have classes : (Fintype.card (Capri.Token (divisionShape shape).toShape) : ℝ) = 97 := by
    exact_mod_cast Fintype.card_fin 97
  rw [classes] at bound
  linarith

/-- **The last block alone is not enough.** At one pass, if the blocks before the last one write
nothing and two rows of the table are at the mean square distance `8 / L` or more, some question is
answered wrong, whatever the last block does. -/
theorem last_block_not_enough (one_pass : shape.passes = 1)
    (before : ∀ block ≠ lastBlock (divisionShape shape), ¬ Writes weights block)
    {left other : ZMod 97} (different : left ≠ other)
    (apart : 8 ≤ (shape.layers : ℕ) * meanSquare (rowGap weights left other)) :
    ∃ question, ¬ LargestLogit activationBound weights question := by
  classical
  by_contra every
  push Not at every
  have few : writers weights ≤ 1 := by
    refine Finset.card_le_one.2 fun first first_in second second_in => ?_
    have last {block} (active : Writes weights block) :
        block = lastBlock (divisionShape shape) :=
      not_not.1 fun earlier => before block earlier active
    exact (last (Finset.mem_filter.1 first_in).2).trans
      (last (Finset.mem_filter.1 second_in).2).symm
  have bound := writers_of_right every different
  have square : (writers weights : ℝ) ^ 2 ≤ 1 := by
    refine pow_le_one₀ (Nat.cast_nonneg _) ?_
    exact_mod_cast few
  rw [one_pass, PNat.one_coe, Nat.cast_one, mul_one] at bound
  linarith

/-! The witnesses, at the trained shape: weights that answer everything with the margin `31`, from
`ExistsTrained.lean`, with the write that they make themselves; and weights without any write, whose
table has the row `(1, …, 1)` for the class `0` and the row `(-1, …, -1)` for the others. -/

example (question : Question) : ∃ weights : Weights trainedShape,
    LargestLogit (shape := trainedShape) 6 weights question := by
  have low : 96 * Real.exp (-31) < 1 / 100 := by
    have shift : Real.exp (-31) = Real.exp (-32) * Real.exp 1 := by
      rw [← Real.exp_add]
      norm_num
    have := trained_loss_lt
    have := Real.log_two_lt_d9
    rw [shift]
    norm_num at *
    nlinarith [Real.exp_one_lt_d9, Real.exp_pos (-32), Real.exp_pos 1]
  obtain ⟨weights, -, -, right⟩ := exists_trained_weights_margin (activationBound := 6)
    (by norm_num) (margin := 31) (by norm_num)
  have scores := questionLogits_eq_scoresAfter (shape := trainedShape) rfl 6 weights
  have small (other : Question) : questionLoss (shape := trainedShape) 6 weights other < 1 / 2 := by
    have bound := crossEntropy_le_of_margin fun token wrong => (right other token wrong).le
    have classes : (Fintype.card (Capri.Token trainedShape.toShape) : ℝ) = 97 := by
      exact_mod_cast Fintype.card_fin 97
    rw [classes] at bound
    change Landscape.Neural.crossEntropy _ _ < _
    linarith
  refine ⟨weights, joint_right_of_margin (shape := trainedShape) (tolerance := 1 / 2) (margin := 31)
    (fun other write _ => (small other).trans_le (le_add_of_nonneg_left
      (Landscape.Neural.crossEntropy_nonneg _ _))) (write := written Capri.rowEps
        (lastFeatures (shape := trainedShape) 6 weights) (lastDown weights) question)
      (meanSquare_rmsNorm_lt rowEps_pos _).le (fun token wrong => ?_) ?_⟩
  · have ahead := (right question token wrong).le
    rw [scores question] at ahead
    exact ahead
  · have := Real.log_two_gt_d9
    norm_num at *
    linarith

/-- Two opposite rows of the table and nothing else. -/
private def oppositeRows : Weights trainedShape
  | .table token _ => if token = 0 then 1 else -1
  | _ => 0

private theorem meanSquare_rowGap_oppositeRows :
    meanSquare (rowGap (shape := trainedShape) oppositeRows 0 1) = 4 / (Capri.rowEps + 1) := by
  have root : 0 < Capri.rowEps + 1 := by linarith [rowEps_pos]
  have card : (Fintype.card (Channel trainedShape.toShape) : ℝ) ≠ 0 := by
    rw [card_channel, width_trainedShape]
    norm_num
  have flat (sign : ℝ) (square : sign ^ 2 = 1) :
      meanSquare (fun _ : Channel trainedShape.toShape => sign) = 1 := by
    simp only [meanSquare, square, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
    exact div_self card
  have first : tableRow oppositeRows (residueToken (shape := trainedShape) 0) =
      fun _ => 1 / √(Capri.rowEps + 1) := by
    funext channel
    change (1 : ℝ) / √(Capri.rowEps + meanSquare fun _ => (1 : ℝ)) = _
    rw [flat 1 (by norm_num)]
  have second : tableRow oppositeRows (residueToken (shape := trainedShape) 1) =
      fun _ => -1 / √(Capri.rowEps + 1) := by
    funext channel
    change (-1 : ℝ) / √(Capri.rowEps + meanSquare fun _ => (-1 : ℝ)) = _
    rw [flat (-1) (by norm_num)]
  have entry : 1 / √(Capri.rowEps + 1) - -1 / √(Capri.rowEps + 1) = 2 / √(Capri.rowEps + 1) := by
    ring
  have gap : rowGap (shape := trainedShape) oppositeRows 0 1 =
      fun _ => 2 / √(Capri.rowEps + 1) := by
    rw [rowGap, first, second]
    funext channel
    exact entry
  rw [gap, meanSquare]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, div_pow, Real.sq_sqrt root.le]
  rw [mul_div_cancel_left₀ _ card]
  norm_num

example : ∃ question, ¬ LargestLogit (shape := trainedShape) 6 oppositeRows question := by
  refine last_block_not_enough (shape := trainedShape) (left := 0) (other := 1) rfl
    (fun block _ active => ?_) (by decide) ?_
  · rcases active with ⟨input, output, nonzero⟩ | ⟨input, output, nonzero⟩ <;> exact nonzero rfl
  · rw [meanSquare_rowGap_oppositeRows, Capri.rowEps]
    change (8 : ℝ) ≤ (4 : ℕ) * _
    norm_num

end Transformer.CapriMilli.Wide
