module

public import Transformer.CapriMilli.V3.BlindLogits
public import Transformer.CapriMilli.V3.StaysRight
public import Transformer.TwoBases.Standstill.Count
public import Transformer.TwoBases.Standstill.Slope

/-!
# Where the attentions read only whether a number is `0`, the gradient is that of random answers

Source: `experiments/capri_milli_convergence/task.md`, hypothesis A: "The standstill is a saddle.
The answer hangs on `a`, `b` and `c` together, so near the start no single one of the network's
parts has a slope to follow." The network is that of `experiments/capri_milli_v3/capri_milli_v3.cu`,
`struct Reference`, in real arithmetic, of any shape, and the loss is over all 903,264 questions.

`OnlyZeroRead` holds at a checkpoint where the attentions can find out of a number only whether it
is `0` (`BlindLogits`). One such checkpoint of the recorded shape answers 18,624 questions right, as
the standstill does, and has a loss within `1 / 200` of the bound below (`BlindGuessAnswers`).

* `gradient_meanLoss_of_onlyZeroRead`: there the gradient of the loss, in all weights together, is
  the gradient of the loss with labels drawn from the guess of the standstill: `c` for `a = 0`, and
  any other number at random for `a ≠ 0` (`guessedMeanLoss`). It need not be `0`. But where training
  on that guess rests, training on the task rests.
* `floor_lt_meanLoss_of_onlyZeroRead`: the loss there is above `96 / 97 · log 96`.
* `card_largestLogit_le_of_onlyZeroRead`: at most 18,624 answers are right, 2/97 of all.

**What this does not say.** It is about the first derivative, at a checkpoint that meets the
condition exactly. The second derivative can feel the right answers (`BlindLossCurve`). No theorem
and no measurement here says that the recorded networks of the standstill come near to the
condition. They see a random half of the questions, on which the sums are only nearly `0`, in
batches of 2,048, and AdamW divides the slope by its own size.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Finset
open Capri (Channel Row Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Landscape.Neural (crossEntropy dense meanCrossEntropy)
open TwoBases.Standstill

attribute [local instance] fact97

variable {shape : Shape} {point : EuclideanSpace ℝ (Coordinate (divisionShape shape))}

/-- The logits as scores of the residues. -/
noncomputable def residueScores (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) (candidate : ZMod 97) : ℝ :=
  questionLogits activationBound weights question (residueToken candidate)

/-- **The loss of the network with labels drawn from the guess of the standstill**: `c` when
`a = 0`, and any other number at random otherwise. -/
noncomputable def guessedMeanLoss (activationBound : ℝ)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) : ℝ :=
  guessLoss (residueScores activationBound (WithLp.ofLp parameters))

/-- The training loss on all questions is the loss of the residues' scores. -/
theorem meanLoss_univ_eq (activationBound : ℝ)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    meanLoss activationBound univ parameters =
      taskLoss (residueScores activationBound (WithLp.ofLp parameters)) := by
  rw [meanLoss, taskLoss, meanCrossEntropy, meanCrossEntropy]
  congr 1

/-- **At such a checkpoint the scores are a function of whether `a = 0`, of `c` and of the
candidate.** -/
theorem residueScores_eq (read : OnlyZeroRead (WithLp.ofLp point)) (activationBound : ℝ)
    (question : Question) (candidate : ZMod 97) :
    residueScores activationBound (WithLp.ofLp point) question candidate =
      residueScores activationBound (WithLp.ofLp point)
        ((if question.1.1 = 0 then 0 else 1, 1), question.2) candidate := by
  refine (splits_logits read activationBound question.2 (residueToken candidate)).same _ _ _ _ ?_
  by_cases zero : question.1.1 = 0 <;> simp [Alike, zero]

/-- **When the weights begin to move, the change of the logits never uses `a`, `b` and `c`
together.** -/
theorem lacksJointUse_fderiv (read : OnlyZeroRead (WithLp.ofLp point)) (activationBound : ℝ)
    (direction : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    LacksJointUse fun question candidate => fderiv ℝ (fun other =>
      residueScores activationBound (WithLp.ofLp other) question candidate) point direction := by
  set change := fun (numerator : ZMod 97) (denominator : (ZMod 97)ˣ)
      (summand candidate : ZMod 97) =>
    fderiv ℝ (fun other => residueScores activationBound (WithLp.ofLp other)
      ((numerator, denominator), summand) candidate) point direction
  refine ⟨0, fun numerator summand candidate => change numerator 1 summand candidate,
    fun zero denominator summand candidate =>
      change (if zero then 0 else 1) denominator summand candidate -
        change (if zero then 0 else 1) 1 summand candidate, fun question candidate => ?_⟩
  have alike : Alike question.1.1 (if question.1.1 = 0 then 0 else 1) := by
    by_cases zero : question.1.1 = 0 <;> simp [Alike, zero]
  have mixed : change question.1.1 question.1.2 question.2 candidate +
      change (if question.1.1 = 0 then 0 else 1) 1 question.2 candidate =
        change (if question.1.1 = 0 then 0 else 1) question.1.2 question.2 candidate +
          change question.1.1 1 question.2 candidate :=
    (splits_logits read activationBound question.2 (residueToken candidate)).mixed _ _ _ _ alike
      direction
  change change question.1.1 question.1.2 question.2 candidate = _
  simp only [Pi.zero_apply, decide_eq_true_eq]
  linarith

lemma differentiableAt_residueScores (activationBound : ℝ) (question : Question)
    (candidate : ZMod 97) : DifferentiableAt ℝ (fun other :
      EuclideanSpace ℝ (Coordinate (divisionShape shape)) =>
        residueScores activationBound (WithLp.ofLp other) question candidate) point :=
  (analyticAt_logits (weights := WithLp.ofLp) activationBound
    (Landscape.Neural.analyticAt_parameter · point) (questionTokens question) 2
      (residueToken candidate)).differentiableAt

/-- **The gradient of the training loss is that of random answers.** At a checkpoint of
Capri-Milli v3, of any shape, whose attentions read of a number only whether it is `0`, the gradient
of the loss over all questions, in all weights together, is the gradient of the loss with labels
drawn at random from the guess of the standstill. So to first order the network cannot tell
`a / b + c` from random answers other than `c`. The theorem speaks of the first derivative at that
checkpoint only. -/
theorem gradient_meanLoss_of_onlyZeroRead (read : OnlyZeroRead (WithLp.ofLp point))
    (activationBound : ℝ) :
    gradient (meanLoss (shape := shape) activationBound univ) point =
      gradient (guessedMeanLoss (shape := shape) activationBound) point := by
  have still : HasFDerivAt (fun other : EuclideanSpace ℝ (Coordinate (divisionShape shape)) =>
      signal (residueScores activationBound (WithLp.ofLp other)))
      (0 : EuclideanSpace ℝ (Coordinate (divisionShape shape)) →L[ℝ] ℝ) point :=
    hasFDerivAt_signal_of_lacksJointUse (differentiableAt_residueScores activationBound)
      (lacksJointUse_fderiv read activationBound)
  have split : guessedMeanLoss (shape := shape) activationBound = fun other =>
      meanLoss activationBound univ other +
        signal (residueScores activationBound (WithLp.ofLp other)) * (903264 : ℝ)⁻¹ := by
    funext other
    rw [meanLoss_univ_eq, taskLoss_eq, guessedMeanLoss]
    ring
  have smooth := (analyticAt_meanLoss (shape := shape) activationBound univ point).differentiableAt
  rw [gradient, gradient, split,
    (smooth.hasFDerivAt.fun_add (still.mul_const (903264 : ℝ)⁻¹)).fderiv, smul_zero, add_zero]

/-- Such a checkpoint scores without `a`, `b` and `c` together. -/
lemma lacksJointUse_residueScores (read : OnlyZeroRead (WithLp.ofLp point))
    (activationBound : ℝ) :
    LacksJointUse (residueScores (shape := shape) activationBound (WithLp.ofLp point)) :=
  ⟨0, fun numerator summand => residueScores activationBound
    (WithLp.ofLp point) ((if numerator = 0 then 0 else 1, 1), summand), 0,
      fun question candidate => by
        simpa using residueScores_eq read activationBound question candidate⟩

/-- **The loss of such a checkpoint is above `96 / 97 · log 96`**, the least one without `a`, `b`
and `c` together. -/
theorem floor_lt_meanLoss_of_onlyZeroRead (read : OnlyZeroRead (WithLp.ofLp point))
    (activationBound : ℝ) :
    96 / 97 * Real.log 96 < meanLoss (shape := shape) activationBound univ point := by
  rw [meanLoss_univ_eq]
  exact floor_lt_taskLoss (lacksJointUse_residueScores read activationBound)

open scoped Classical in
/-- **Such a checkpoint answers at most 2/97 of the questions right**, 18,624 of 903,264. -/
theorem card_largestLogit_le_of_onlyZeroRead (read : OnlyZeroRead (WithLp.ofLp point))
    (activationBound : ℝ) :
    #{question | LargestLogit activationBound (WithLp.ofLp point) question} ≤ 18624 := by
  choose reply best using fun numerator summand : ZMod 97 => Finite.exists_max fun candidate =>
    residueScores activationBound (WithLp.ofLp point)
      ((if numerator = 0 then 0 else 1, 1), summand) candidate
  have reply_right (question : Question)
      (largest : LargestLogit activationBound (WithLp.ofLp point) question) :
      reply question.1.1 question.2 = answer question := by
    by_contra other
    have less := largest (residueToken (reply question.1.1 question.2)) fun same =>
      other (residueToken_injective same)
    have least := best question.1.1 question.2 (answer question)
    rw [← residueScores_eq read, ← residueScores_eq read] at least
    exact less.not_ge least
  refine le_trans ?_ (card_right_without_denominator_le reply)
  rw [card_filter, card_filter]
  refine sum_le_sum fun question _ => ?_
  split_ifs with largest right
  · exact le_rfl
  · exact absurd (reply_right question largest) right
  · exact zero_le_one
  · exact le_rfl

end Transformer.CapriMilli.V3
