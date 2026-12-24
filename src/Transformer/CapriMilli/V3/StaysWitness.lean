module

public import Transformer.CapriMilli.V3.Cap
public import Transformer.Grokking.FlatSpectrum.Training.AdamPenalty

/-!
# Training keeps the right answers: a checkpoint of Capri-Milli v3 with a small energy

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`. The theorem of
`StaysRight` starts from an energy below `log 2 / N`. This file has a checkpoint of the recorded
shape that satisfies it for `N = 1`, so the hypothesis can hold. It is a witness and not a solution
of the task.

If the `Out` and `Down` matrices are zero, every write is zero and the stream is the normalized row
of the token (`hidden_of_writes_eq_zero`). Let in addition the row of one token be all ones and
every other row zero (`oneRow`). At a question whose third token is this one, its logit is
`128 / (1 + 10⁻⁵)` and the other logits are `0` (`questionLogits_oneRow`). For a question
`(0, b, c)` the answer is `c`, so the loss is `log (1 + 96 / exp (128 / (1 + 10⁻⁵)))`, which is at
most `97 / 5000` (`meanLoss_summandRow_le`). Each of the 405664 penalties is at most `1` here and
`ε` is `10⁻⁸`, so the energy before the first update is below `log 2` (`energy_summandRow_lt`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Row Token rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.FlatSpectrum.Training (adamPenalty adamPenalty_le)
open Landscape.Neural (crossEntropy dense meanSquare rmsNorm tiedReadout)

variable {shape : Shape}

/-- **Without writes the stream is the row of the table**: with the matrices `Out` and `Down` zero,
the blocks change nothing, whatever the other numbers are. -/
theorem hidden_of_writes_eq_zero (activationBound : ℝ) {weights : Weights shape}
    (out_zero : ∀ block input output, weights (.out block input output) = 0)
    (down_zero : ∀ block input output, weights (.down block input output) = 0) {length : ℕ}
    (tokens : Fin length → Token shape.toShape) :
    hidden activationBound weights tokens = fun position => tableRow weights (tokens position) := by
  have attention (block : Capri.Layer shape.toShape) (rows : Fin length → Row shape.toShape ℝ) :
      afterAttention weights block rows = rows := by
    funext position channel
    simp [afterAttention, addScaled, attentionWrite, dense, rmsNorm, out_zero]
  have block_id (rows : Fin length → Row shape.toShape ℝ) (block : Capri.Layer shape.toShape) :
      visit activationBound weights block rows = rows := by
    funext position channel
    simp [visit, addScaled, attention, feedForwardWrite, dense, rmsNorm, down_zero]
  have pass_id (rows : Fin length → Row shape.toShape ℝ) :
      pass activationBound weights rows = rows := List.foldl_fixed' (block_id rows) _
  exact Function.iterate_fixed (pass_id _) _

/-- One row of ones in the table, the gains `1`, and every other number `0`. -/
def oneRow (shape : Shape) (token : Token shape.toShape) : Weights shape
  | .table other _ => if other = token then 1 else 0
  | .gain _ _ => 1
  | _ => 0

theorem tableRow_oneRow (token other : Token shape.toShape) (channel : Channel shape.toShape) :
    tableRow (oneRow shape token) other channel =
      if other = token then 1 / √(rowEps + 1) else 0 := by
  split_ifs with same
  · simp [tableRow, rmsNorm, oneRow, meanSquare, same]
  · simp [tableRow, rmsNorm, oneRow, same]

/-- **The logits of the checkpoint** at a question whose summand is the token of the row. -/
theorem questionLogits_oneRow (activationBound : ℝ) (question : Question)
    (token : Token (divisionShape shape).toShape) :
    questionLogits activationBound (oneRow (divisionShape shape) (residueToken question.2)) question
      token = if token = residueToken question.2 then shape.width / (rowEps + 1) else 0 := by
  have eps_pos : 0 < rowEps + 1 := by norm_num [rowEps]
  have count := card_channel (divisionShape shape)
  have last : questionTokens (shape := shape) question 2 = residueToken question.2 := rfl
  simp only [questionLogits, logits, tiedReadout, hidden_of_writes_eq_zero activationBound
    (weights := oneRow (divisionShape shape) (residueToken question.2)) (fun _ _ _ => rfl)
    (fun _ _ _ => rfl), tableRow_oneRow, last, ite_true]
  split_ifs with same
  · rw [Finset.sum_const, Finset.card_univ, count, nsmul_eq_mul, div_mul_div_comm,
      Real.mul_self_sqrt eps_pos.le, one_mul, mul_one_div]
    rfl
  · simp

/-- The checkpoint of the recorded shape for one question: the row of its summand is all ones. -/
def summandRow (question : Question) : Weights trainedShape :=
  oneRow trainedShape (residueToken (shape := trainedShape) question.2)

/-- Every number of the checkpoint is at most `1`. -/
theorem abs_summandRow_le (question : Question) (coordinate : Coordinate trainedShape) :
    |summandRow question coordinate| ≤ 1 := by
  cases coordinate <;> simp only [summandRow, oneRow] <;> (try split_ifs) <;> norm_num

attribute [local instance] Grokking.FlatSpectrum.DivisionSum.fact97 in
/-- **The loss of the checkpoint** on its question `(0, b, c)` is at most `97 / 5000`. -/
theorem meanLoss_summandRow_le (activationBound : ℝ) {question : Question}
    (numerator : question.1.1 = 0) :
    meanLoss (shape := trainedShape) activationBound {question}
      (WithLp.toLp 2 (summandRow question)) ≤ 97 / 5000 := by
  set size : ℝ := (trainedShape.width : ℝ) / (rowEps + 1) with size_def
  have size_ge : 100 ≤ size := by
    rw [size_def, width_trainedShape, rowEps]
    norm_num
  have right : answer question = question.2 := by simp [answer, numerator]
  have value (token : Token trainedShape.toShape) := questionLogits_oneRow (shape := trainedShape)
    activationBound question token
  have grows : 5000 ≤ Real.exp size := by
    nlinarith [Real.quadratic_le_exp_of_nonneg (by linarith : 0 ≤ size)]
  have total : ∑ token : Token trainedShape.toShape, Real.exp (questionLogits
      (shape := trainedShape) activationBound (summandRow question) question token) ≤
        Real.exp (size + 97 / 5000) := by
    calc _ ≤ ∑ token : Token trainedShape.toShape, ((if token =
          residueToken (shape := trainedShape) question.2 then Real.exp size else 0) + 1) := by
          refine Finset.sum_le_sum fun token _ => ?_
          rw [summandRow, value]
          split_ifs
          · exact le_add_of_nonneg_right zero_le_one
          · simp
      _ = Real.exp size + 97 := by
          rw [Finset.sum_add_distrib, Finset.sum_ite_eq', ite_eq_left (Finset.mem_univ _),
            Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_one]
          rfl
      _ ≤ Real.exp size * (97 / 5000 + 1) := by linarith
      _ ≤ Real.exp (size + 97 / 5000) := by
          rw [Real.exp_add]
          exact mul_le_mul_of_nonneg_left (Real.add_one_le_exp _) (Real.exp_pos _).le
  have positive := Landscape.Neural.sum_exp_pos (questionLogits (shape := trainedShape)
    activationBound (summandRow question) question) (residueToken (answer question))
  have log_le := (Real.log_le_iff_le_exp positive).2 total
  rw [meanLoss_eq, Finset.sum_singleton, Finset.card_singleton, Nat.cast_one, div_one,
    questionLoss, crossEntropy]
  have top : questionLogits (shape := trainedShape) activationBound (summandRow question) question
      (residueToken (answer question)) = size := by
    rw [right, summandRow, value, ite_eq_left rfl]
  change Real.log (∑ token, Real.exp (questionLogits (shape := trainedShape) activationBound
    (summandRow question) question token)) - questionLogits (shape := trainedShape) activationBound
      (summandRow question) question (residueToken (answer question)) ≤ _
  rw [top]
  linarith

/-- **The energy of the checkpoint before the first update** is below `log 2`, at the recorded
shape and constants `ε = 10⁻⁸` and decay `0.01`, for the one seen question `(0, b, c)`. -/
theorem energy_summandRow_lt (activationBound : ℝ) {question : Question}
    (numerator : question.1.1 = 0) :
    meanLoss (shape := trainedShape) activationBound {question}
        (WithLp.toLp 2 (summandRow question)) +
      1 / 10 ^ 8 * (∑ coordinate, if decays coordinate then
        adamPenalty (1 / 100) (summandRow question coordinate) else 0) < Real.log 2 := by
  have penalty (coordinate : Coordinate trainedShape) : (if decays coordinate then
      adamPenalty (1 / 100) (summandRow question coordinate) else 0) ≤ (1 : ℝ) := by
    split_ifs
    · have small := abs_summandRow_le question coordinate
      have inside : 1 / 100 * |summandRow question coordinate| < 1 := by linarith
      refine (adamPenalty_le (by norm_num) inside).trans ?_
      have square : summandRow question coordinate ^ 2 ≤ 1 := (sq_le_one_iff_abs_le_one _).2 small
      have cube : |summandRow question coordinate| ^ 3 ≤ 1 := pow_le_one₀ (abs_nonneg _) small
      have quotient : (1 / 100) ^ 2 * |summandRow question coordinate| ^ 3 /
          (1 - 1 / 100 * |summandRow question coordinate|) ≤ 1 / 2 := by
        rw [div_le_iff₀ (by linarith)]
        linarith
      linarith
    · exact zero_le_one
  have penalties := Finset.sum_le_card_nsmul Finset.univ _ 1 fun coordinate _ => penalty coordinate
  rw [Finset.card_univ, card_coordinate_trained, nsmul_one] at penalties
  have loss_le := meanLoss_summandRow_le activationBound numerator
  have := Real.one_sub_inv_le_log_of_pos (two_pos (α := ℝ))
  norm_num at penalties ⊢
  linarith

/-! The witnesses: the question `(0, 1, 5)`, at the trained shape with the bound `6` of the
activation. -/

example (tokens : Fin 3 → Token trainedShape.toShape) := hidden_of_writes_eq_zero 6
  (weights := summandRow ((0, 1), 5)) (fun _ _ _ => rfl) (fun _ _ _ => rfl) tokens

example := meanLoss_summandRow_le 6 (question := ((0, 1), 5)) rfl

example := energy_summandRow_lt 6 (question := ((0, 1), 5)) rfl

end Transformer.CapriMilli.V3
