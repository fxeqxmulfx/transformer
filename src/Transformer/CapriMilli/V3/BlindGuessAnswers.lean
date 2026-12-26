module

public import Transformer.CapriMilli.V3.BlindGuessBase
public import Transformer.CapriMilli.V3.SpreadDefs
public import Transformer.TwoBases.Standstill.Near

/-!
# The score and the loss of the checkpoint with the standstill's answers

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*, for the checkpoint
`guessPoint` of `BlindGuess`, at the recorded shape.

* `card_largestLogit_guessPoint`: it answers 18,624 of the 903,264 questions right, 2/97 of them,
  which is the most that a checkpoint with `OnlyZeroRead` can (`BlindLoss`).
* `meanLoss_guessPoint_lt`: its loss is below `96 / 97 · log 96 + 1 / 200 ≈ 4.5223`. It is above
  `96 / 97 · log 96 ≈ 4.5173`, as at all of them. The recorded runs on the full table stand at 4.53.

So the condition `OnlyZeroRead`, under which the gradient of the loss is that of random answers,
holds at a checkpoint that answers as the recorded networks do and has a smaller loss. That it holds
at the recorded networks, or nearly, was not measured here.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Finset
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open TwoBases.Standstill

attribute [local instance] fact97

variable {activationBound : ℝ}

lemma guessWeights_zero (activationBound : ℝ) :
    guessWeights activationBound 0 = WithLp.ofLp (guessPoint activationBound) := by
  rw [guessWeights, zero_smul, add_zero]

lemma carriedWrite_zero (activationBound gate : ℝ) : carriedWrite activationBound gate 0 = 0 := by
  rw [carriedWrite, squash_zero, mul_zero, bend_zero, squash_zero]

/-- The scores of the checkpoint. -/
lemma residueScores_guessPoint (question : Question) (candidate : ZMod 97) :
    residueScores (shape := trainedShape) activationBound (WithLp.ofLp (guessPoint activationBound))
        question candidate = baseScore activationBound question.1.1 question.2 candidate := by
  rw [← guessWeights_zero, residueScores_guess, zero_mul, carriedWrite_zero]
  ring

/-- What the checkpoint answers: `c` when `a = 0`, and otherwise the largest number but `c`. -/
def guessReply (numerator summand : ZMod 97) : ZMod 97 :=
  if numerator = 0 then summand else if summand = -1 then -2 else -1

lemma guessReply_eq_iff (numerator summand : ZMod 97) :
    guessReply numerator summand = summand ↔ numerator = 0 := by
  have apart : (-2 : ZMod 97) ≠ -1 := by decide
  unfold guessReply
  by_cases zero : numerator = 0
  · simp [zero]
  · by_cases last : summand = -1
    · simp [zero, last, apart]
    · simp [zero, last, eq_comm (a := (-1 : ZMod 97))]

/-- **The reply leads every other candidate.** -/
lemma baseScore_lt_reply (bound_pos : 0 < activationBound) {numerator summand candidate : ZMod 97}
    (other : candidate ≠ guessReply numerator summand) :
    baseScore activationBound numerator summand candidate <
      baseScore activationBound numerator summand (guessReply numerator summand) := by
  by_cases zero : numerator = 0
  · subst zero
    simp only [guessReply, ite_true] at other ⊢
    linarith [baseScore_zero bound_pos other]
  have moved : guessReply numerator summand ≠ summand := fun same =>
    zero ((guessReply_eq_iff numerator summand).1 same)
  rw [baseScore_nonzero bound_pos zero, baseScore_nonzero bound_pos zero, ite_eq_right moved]
  by_cases own : candidate = summand
  · rw [ite_eq_left own]
    linarith [(marks_le summand candidate).2.1,
      (marks_le summand (guessReply numerator summand)).1]
  · have reply_ne : guessReply numerator summand ≠ 0 := by
      have facts : (-2 : ZMod 97) ≠ 0 ∧ (-1 : ZMod 97) ≠ 0 := by decide
      unfold guessReply
      split_ifs <;> simp [facts]
    have later : candidate.val < (guessReply numerator summand).val := by
      have facts : (-2 : ZMod 97).val = 95 ∧ (-1 : ZMod 97).val = 96 := by decide
      have small := ZMod.val_lt candidate
      have not_reply : candidate.val ≠ (guessReply numerator summand).val := fun same =>
        other (ZMod.val_injective 97 same)
      have not_own : candidate.val ≠ summand.val := fun same => own (ZMod.val_injective 97 same)
      unfold guessReply at not_reply ⊢
      split_ifs at not_reply ⊢ with last
      · rw [last, facts.2] at not_own
        rw [facts.1] at not_reply ⊢
        omega
      · rw [facts.2] at not_reply ⊢
        omega
    have flags : guessRow summand (.inr .flag) * guessRow candidate (.inr .flag) ≤
        guessRow summand (.inr .flag) * guessRow (guessReply numerator summand) (.inr .flag) := by
      simp only [guessRow, reply_ne, ite_false]
      by_cases first : summand = 0
      · rw [ite_eq_right (c := candidate = 0) fun same => own (same.trans first.symm)]
      · rw [ite_eq_right first]
        split_ifs <;> norm_num
    have tilts : guessRow summand (.inr .tilt) * guessRow candidate (.inr .tilt) <
        guessRow summand (.inr .tilt) * guessRow (guessReply numerator summand) (.inr .tilt) := by
      refine mul_lt_mul_of_pos_left ?_ (tilt_mem summand).1
      have cast : (candidate.val : ℝ) < (guessReply numerator summand).val := by
        exact_mod_cast later
      simp only [guessRow]
      linarith
    have ones : guessRow summand (.inr .one) * guessRow candidate (.inr .one) ≤
        guessRow summand (.inr .one) * guessRow (guessReply numerator summand) (.inr .one) := by
      simp only [guessRow]
      by_cases first : summand = 1
      · rw [ite_eq_right (c := candidate = 1) fun same => own (same.trans first.symm)]
        split_ifs <;> norm_num
      · simp [first]
    rw [ite_eq_right own]
    linarith

/-- The checkpoint answers a question right exactly when its reply is right. -/
lemma largestLogit_guessPoint (bound_pos : 0 < activationBound) (question : Question) :
    LargestLogit (shape := trainedShape) activationBound (WithLp.ofLp (guessPoint activationBound))
      question ↔ guessReply question.1.1 question.2 = answer question := by
  have leads (candidate : ZMod 97) (other : candidate ≠ guessReply question.1.1 question.2) :
      residueScores (shape := trainedShape) activationBound
        (WithLp.ofLp (guessPoint activationBound)) question candidate <
          residueScores (shape := trainedShape) activationBound
            (WithLp.ofLp (guessPoint activationBound)) question
              (guessReply question.1.1 question.2) := by
    rw [residueScores_guessPoint, residueScores_guessPoint]
    exact baseScore_lt_reply bound_pos other
  refine ⟨fun largest => ?_, fun right token other => ?_⟩
  · by_contra wrong
    exact (leads _ (Ne.symm wrong)).not_gt
      (largest _ fun same => wrong (residueToken_injective same))
  · obtain ⟨candidate, rfl⟩ := residueToken_surjective (shape := trainedShape) token
    have less := leads candidate fun same => other (congrArg _ (same.trans right))
    rwa [right] at less

open scoped Classical in
/-- **The checkpoint answers 18,624 of the 903,264 questions right**, 2/97 of them, as the network
of the standstill does. -/
theorem card_largestLogit_guessPoint (bound_pos : 0 < activationBound) :
    #{question | LargestLogit (shape := trainedShape) activationBound
      (WithLp.ofLp (guessPoint activationBound)) question} = 18624 := by
  rw [filter_congr fun question _ => largestLogit_guessPoint bound_pos question]
  convert (card_right_without_denominator_eq_iff guessReply).2 guessReply_eq_iff

/-- **Its loss is within `1 / 200` of the least one without `a`, `b` and `c` together.** -/
theorem meanLoss_guessPoint_lt (bound_pos : 0 < activationBound) :
    meanLoss (shape := trainedShape) activationBound univ (guessPoint activationBound) <
      96 / 97 * Real.log 96 + 1 / 200 := by
  have near := guessLoss_le (scores := residueScores (shape := trainedShape) activationBound
      (WithLp.ofLp (guessPoint activationBound))) (gap := 89 / 10) (low := -(7 / 5))
    (least := -(1 / 5000)) (most := 1 / 5000) (fun question zero candidate other => by
      rw [residueScores_guessPoint, residueScores_guessPoint, zero]
      exact baseScore_zero bound_pos other) fun question nonzero => by
      simp only [residueScores_guessPoint, baseScore_nonzero bound_pos nonzero, ite_true]
      refine ⟨by linarith [(marks_le question.2 question.2).2.1], fun candidate other => ?_⟩
      have marks := marks_le question.2 candidate
      rw [ite_eq_right other]
      exact ⟨by linarith [marks.1], by linarith [marks.2.2 other]⟩
  have first : Real.exp (-(7 / 5) - 1 / 5000) < 368 / 1000 :=
    (Real.exp_le_exp.2 (by norm_num)).trans_lt
      (Real.exp_neg_one_lt_d9.trans (by norm_num))
  have second : Real.exp (-(89 / 10)) < (368 / 1000) ^ 8 := by
    refine (Real.exp_le_exp.2 (by norm_num : -(89 / 10) ≤ ((8 : ℕ) : ℝ) * -1)).trans_lt ?_
    rw [Real.exp_natCast_mul]
    exact pow_lt_pow_left₀ (Real.exp_neg_one_lt_d9.trans (by norm_num)) (Real.exp_pos _).le
      (by norm_num)
  rw [meanLoss_univ_eq, taskLoss_eq, signal_eq_zero (lacksJointUse_residueScores
    (guessPoint_reads activationBound) activationBound), zero_div, sub_zero]
  norm_num at near second ⊢
  linarith

example := card_largestLogit_guessPoint (activationBound := 6) (by norm_num)

example := meanLoss_guessPoint_lt (activationBound := 6) (by norm_num)

example := gradient_meanLoss_of_onlyZeroRead (shape := trainedShape) (guessPoint_reads 6) 6

end Transformer.CapriMilli.V3
