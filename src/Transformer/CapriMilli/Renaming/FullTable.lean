module

public import Mathlib.Analysis.Calculus.Deriv.Pi
public import Transformer.CapriMilli.Renaming.Multiplied

/-!
# Capri-Milli v3: the full tables of the tasks `m (a / b) + c`

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, for the network and the
loss. The theorems are not in the source.

What `Field` and `EvenDraws` need of the losses over all `903264` triples. The gradient for
`m (a / b) + c` is the renamed gradient for `a / b + c` (`batchField_fullTable_scaled`). A network
gives a triple the same logits whatever the task asks, so the losses of two tasks differ by the mean
difference of the logits of the two answers (`batchLoss_sub_batchLoss`).
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (analyticAt_meanCrossEntropy analyticAt_parameter crossEntropy
  meanCrossEntropy silu)

variable {shape : Shape} {activation : ℝ → ℝ}

/-- The batch with every triple of a task once. -/
def fullTable (target : Question → ZMod 97) : Question → Lesson (divisionShape shape) 2 :=
  questionLesson target

/-- The part of the gradient at one number is the derivative when that number alone moves. -/
theorem hasDerivAt_one_number {index : Type*} [Fintype index] [DecidableEq index]
    {loss : EuclideanSpace ℝ index → ℝ} {point : index → ℝ}
    (smooth : DifferentiableAt ℝ loss (WithLp.toLp 2 point)) (place : index) :
    HasDerivAt (fun value => loss (WithLp.toLp 2 (Function.update point place value)))
      (gradient loss (WithLp.toLp 2 point) place) (point place) := by
  have line : HasDerivAt (fun value => WithLp.toLp 2 (Function.update point place value))
      (EuclideanSpace.single place (1 : ℝ)) (point place) := by
    have moves := (hasDerivAt_update point place (point place))
    exact (PiLp.continuousLinearEquiv 2 ℝ fun _ : index => ℝ).symm.hasFDerivAt.comp_hasDerivAt
      (point place) moves
  have there : HasFDerivAt loss (fderiv ℝ loss (WithLp.toLp 2 point))
      (WithLp.toLp 2 (Function.update point place (point place))) := by
    rw [Function.update_eq_self]
    exact smooth.hasFDerivAt
  refine (there.comp_hasDerivAt (point place) line).congr_deriv ?_
  rw [← toDual_gradient, InnerProductSpace.toDual_apply_apply, EuclideanSpace.inner_single_right]
  simp

/-- The order of the lessons in a batch does not matter. -/
theorem batchLoss_reordered {length : ℕ} {position : Type*} [Fintype position]
    (order : Equiv.Perm position) (batch : position → Lesson shape length) :
    batchLoss activation (fun place => batch (order place)) = batchLoss activation batch := by
  funext point
  exact congrArg (· / _) (Equiv.sum_comp order fun place => crossEntropy
    (lessonLogits activation (WithLp.ofLp point) (batch place)) (batch place).right)

theorem analyticAt_batchLoss {length : ℕ} {position : Type*} [Fintype position]
    (smooth : ∀ value, AnalyticAt ℝ activation value) (batch : position → Lesson shape length)
    (point : EuclideanSpace ℝ (Coordinate shape)) :
    AnalyticAt ℝ (batchLoss activation batch) point :=
  analyticAt_meanCrossEntropy Finset.univ (fun place _ => analyticAt_logitsWith smooth
    (analyticAt_parameter · point) (batch place).tokens (Fin.last length)) _

/-- **Two tasks on the full table differ in their losses by the logits of their answers.** -/
theorem batchLoss_sub_batchLoss (first second : Question → ZMod 97)
    (weights : Weights (divisionShape shape)) :
    batchLoss activation (fullTable first) (WithLp.toLp 2 weights) -
        batchLoss activation (fullTable second) (WithLp.toLp 2 weights) =
      (∑ question, (lessonLogits activation weights (questionLesson answer question)
        (residueToken (second question)) - lessonLogits activation weights
          (questionLesson answer question) (residueToken (first question)))) /
            Fintype.card Question := by
  unfold batchLoss meanCrossEntropy
  rw [← sub_div, ← Finset.sum_sub_distrib, Finset.card_univ]
  refine congrArg (· / (Fintype.card Question : ℝ)) (Finset.sum_congr rfl fun question _ => ?_)
  exact sub_sub_sub_cancel_left _ _ _

/-- The full table of `m (a / b) + c` is that of `a / b + c` under new names, in another order. -/
theorem batchField_fullTable_scaled (multiplier : (ZMod 97)ˣ)
    (weights : Weights (divisionShape shape)) :
    batchField activation (fullTable (multipliedAnswer multiplier))
        (renamed (scaledNames multiplier) weights) =
      renamed (scaledNames multiplier) (batchField activation (fullTable answer) weights) := by
  rw [← batchField_renamed]
  have order : batchLoss activation (fullTable (shape := shape) (multipliedAnswer multiplier)) =
      batchLoss activation fun question =>
        (fullTable answer question).renamed (scaledNames multiplier) := by
    rw [← batchLoss_reordered (scaledQuestion multiplier)]
    refine congrArg (batchLoss activation) (funext fun question => ?_)
    have lesson := questionLesson_scaled (shape := shape) multiplier 1 question
    rwa [mul_one, multipliedAnswer_one] at lesson
  unfold batchField
  rw [order]

/-! The witnesses: a linear function of two numbers, SiLU at the recorded shape, and the tasks
`a / b + c` and `5 (a / b) + c`. -/

example := hasDerivAt_one_number (loss := fun point : EuclideanSpace ℝ (Fin 2) => point 0)
  (point := ![5, 1]) (EuclideanSpace.proj (0 : Fin 2) :
    EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ).differentiableAt 0

example (point : EuclideanSpace ℝ (Coordinate trainedShape)) :=
  analyticAt_batchLoss (shape := trainedShape) Landscape.Neural.analyticAt_silu
    (fullTable (shape := trainedShape) answer) point

example (weights : Weights trainedShape) := batchLoss_sub_batchLoss (shape := trainedShape)
  (activation := silu) answer (multipliedAnswer (Units.mkOfMulEqOne 5 39 (by decide))) weights

end Transformer.CapriMilli.Renaming
