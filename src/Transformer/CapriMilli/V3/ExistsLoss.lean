module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.CapriMilli.V3.ExistsTrained

/-!
# A small loss on every question at the shape of the recorded runs

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, at `trainedShape`:
4 blocks, 128 channels, 4 heads, 128 units, one pass. Some weights with offsets `0` and gains `1`
have a cross-entropy below `1 / 16` on each of the `903264` questions
(`exists_trained_weights_loss`), so also as the training loss of every set of seen questions
(`exists_trained_weights_meanLoss`). At zero weights the loss is `log 97`, more than `4`.

The weights are written by hand and their size is not bounded; that training reaches such weights
is not claimed. The bound `1 / 16` is what this construction gives: the row of `c` stays in the
stream and leaves the class `c` a gap of at most `4`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (crossEntropy)

/-- The cross-entropy is at most the sum of the odds of the wrong classes. -/
theorem crossEntropy_le_sum_odds {category : Type*} [Fintype category] [DecidableEq category]
    (scores : category → ℝ) (target : category) : crossEntropy scores target ≤
      ∑ other ∈ Finset.univ.erase target, Real.exp (scores other - scores target) := by
  have total : ∑ other, Real.exp (scores other) = Real.exp (scores target) *
      (1 + ∑ other ∈ Finset.univ.erase target, Real.exp (scores other - scores target)) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ target), mul_add, mul_one, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun other _ => ?_
    rw [← Real.exp_add, add_sub_cancel]
  have odds_nonneg : 0 ≤ ∑ other ∈ Finset.univ.erase target,
      Real.exp (scores other - scores target) := Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le
  rw [crossEntropy, total, Real.log_mul (Real.exp_pos _).ne' (by positivity), Real.log_exp,
    add_sub_cancel_left]
  linarith [Real.log_le_sub_one_of_pos (by positivity : 0 <
    1 + ∑ other ∈ Finset.univ.erase target, Real.exp (scores other - scores target))]

private theorem exp_neg_le {whole : ℕ} {value : ℝ} (value_eq : value = whole - 4 / 100) {size : ℝ}
    (size_pos : 0 < size) (size_le : size ≤ (2.718 : ℝ) ^ whole * (96 / 100)) :
    Real.exp (-value) ≤ 1 / size := by
  rw [Real.exp_neg, ← one_div]
  refine one_div_le_one_div_of_le size_pos (size_le.trans ?_)
  rw [value_eq, sub_eq_add_neg, Real.exp_add, ← Real.exp_one_pow]
  have base := Real.exp_one_gt_d9
  gcongr
  · linarith
  · linarith [Real.add_one_le_exp (-(4 / 100 : ℝ))]

private theorem exp_neg_small : Real.exp (-(396 / 100 : ℝ)) ≤ 1 / 52 :=
  exp_neg_le (whole := 4) (by norm_num) (by norm_num) (by norm_num)

private theorem exp_neg_large : Real.exp (-(796 / 100 : ℝ)) ≤ 1 / 2800 :=
  exp_neg_le (whole := 8) (by norm_num) (by norm_num) (by norm_num)

/-- **At the trained shape a loss below `1 / 16` on every question is possible**, with offsets `0`
and gains `1`. -/
theorem exists_trained_weights_loss {activationBound : ℝ} (bound_pos : 0 < activationBound) :
    ∃ weights : Weights trainedShape, (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧
      ∀ question, questionLoss (shape := trainedShape) activationBound weights question < 1 / 16 := by
  obtain ⟨weights, offsets, gains, near⟩ := exists_weights_logits_near (shape := trainedShape) rfl
    (by decide) (by decide) (by decide) (by decide) bound_pos (letter := 2) (push := 399 / 100)
    (by rw [width_trainedShape]; norm_num)
    (by
      rw [width_trainedShape, show ((trainedShape.layers : ℕ+) : ℕ) = 4 from rfl]
      norm_num) (tolerance := 1 / 100) (by norm_num)
  refine ⟨weights, offsets, gains, fun question => ?_⟩
  have odds (token : Token trainedShape.toShape) (wrong : token ≠ residueToken (shape := trainedShape) (answer question)) :
      Real.exp (questionLogits (shape := trainedShape) activationBound weights question token -
          questionLogits (shape := trainedShape) activationBound weights question
            (residueToken (answer question))) ≤
        1 / 2800 + if token = residueToken (shape := trainedShape) question.2 then 1 / 52 else 0 := by
    have distinct : (token.val : ZMod 97) ≠ answer question := fun same =>
      wrong (by rw [← same]; exact (residueToken_natCast token).symm)
    have right_near := (abs_lt.1 (near question (answer question))).1
    have wrong_near := (abs_lt.1 (near question (token.val : ZMod 97))).2
    rw [show residueToken (shape := trainedShape) (token.val : ZMod 97) = token from
      residueToken_natCast token,
      ite_eq_right distinct] at wrong_near
    rw [ite_eq_left rfl] at right_near
    by_cases own : (token.val : ZMod 97) = question.2
    · rw [ite_eq_left (by rw [← own]; exact (residueToken_natCast token).symm)]
      rw [ite_eq_left own] at wrong_near
      refine (Real.exp_le_exp.2 (show _ ≤ -(396 / 100 : ℝ) by
        split_ifs at right_near <;> linarith)).trans ?_
      linarith [exp_neg_small]
    · rw [ite_eq_right own] at wrong_near
      refine (Real.exp_le_exp.2 (show _ ≤ -(796 / 100 : ℝ) by
        split_ifs at right_near <;> linarith)).trans (exp_neg_large.trans ?_)
      split_ifs <;> norm_num
  refine (crossEntropy_le_sum_odds _ _).trans_lt
    ((Finset.sum_le_sum fun token inside => odds token (Finset.ne_of_mem_erase inside)).trans_lt ?_)
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ _),
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have single : ∑ token ∈ Finset.univ.erase (residueToken (shape := trainedShape) (answer question)),
      (if token = residueToken (shape := trainedShape) question.2 then 1 / 52 else 0 : ℝ) ≤ 1 / 52 := by
    rw [Finset.sum_ite_eq']
    split_ifs <;> norm_num
  refine (add_le_add_right single _).trans_lt ?_
  rw [show ((trainedShape.toShape.vocab : ℕ+) : ℕ) = 97 from rfl]
  norm_num

/-- **The training loss of every set of seen questions can be below `1 / 16`** at the trained
shape, by one checkpoint for all sets. -/
theorem exists_trained_weights_meanLoss {activationBound : ℝ} (bound_pos : 0 < activationBound) :
    ∃ weights : Weights trainedShape, (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧ ∀ seen : Finset Question, seen.Nonempty →
        meanLoss (shape := trainedShape) activationBound seen (WithLp.toLp 2 weights) < 1 / 16 := by
  obtain ⟨weights, offsets, gains, small⟩ := exists_trained_weights_loss bound_pos
  refine ⟨weights, offsets, gains, fun seen nonempty => ?_⟩
  rw [meanLoss_eq, div_lt_iff₀ (by exact_mod_cast nonempty.card_pos)]
  calc _ < ∑ _question ∈ seen, (1 / 16 : ℝ) := Finset.sum_lt_sum_of_nonempty nonempty
        fun question _ => small question
    _ = 1 / 16 * seen.card := by rw [Finset.sum_const, nsmul_eq_mul, mul_comm]

/-! The witnesses. -/

example := crossEntropy_le_sum_odds (fun token : Fin 2 => (token.val : ℝ)) 1

example := exists_trained_weights_loss (activationBound := 6) (by norm_num)

example := exists_trained_weights_meanLoss (activationBound := 6) (by norm_num)

end Transformer.CapriMilli.V3
