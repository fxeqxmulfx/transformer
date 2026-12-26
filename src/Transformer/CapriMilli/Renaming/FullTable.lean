module

public import Transformer.CapriMilli.Renaming.Uneven
public import Transformer.CapriMilli.V3.ExistsTrained

/-!
# Capri-Milli v3: the full tables of the tasks `m (a / b) + c`

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, at `trainedShape` with the
bounded SiLU of the recorded runs of v3. The theorems are not in the source.

What `Field` needs of the losses over all `903264` triples: weights that answer a task right have a
smaller loss on it than on any other task (`batchLoss_lt_of_allRight`), and some weights answer
`a / b + c` right (`exists_allRight`, by hand from `V3.ExistsTrained`); with a zero table all tasks
have one loss (`batchLoss_of_table_eq_zero`); and the gradient for `m (a / b) + c` is the renamed
gradient for `a / b + c` (`batchField_fullTable_scaled`).
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (analyticAt_meanCrossEntropy analyticAt_parameter crossEntropy
  meanCrossEntropy rmsNorm tiedReadout)

variable {shape : Shape} {activation : ℝ → ℝ}

/-- The batch with every triple of a task once. -/
def fullTable (target : Question → ZMod 97) : Question → Lesson (divisionShape shape) 2 :=
  questionLesson target

/-- **Some weights at the recorded shape answer every triple of `a / b + c` right.** -/
theorem exists_allRight {activationBound : ℝ} (bound_pos : 0 < activationBound) :
    ∃ weights : Weights trainedShape,
      AllRight (shape := trainedShape) (boundedSilu activationBound) answer weights := by
  obtain ⟨weights, _, _, right⟩ :=
    exists_trained_weights_margin bound_pos (margin := 0) (by norm_num)
  exact ⟨weights, fun question token wrong =>
    (add_zero _).symm.trans_lt (right question token wrong)⟩

/-- The mean loss is smaller for the targets with the larger logits. -/
theorem mean_lt_mean {index category : Type*} [Fintype index] [Fintype category]
    {logits : index → category → ℝ} {first second : index → category}
    (less : ∀ one, logits one (second one) ≤ logits one (first one))
    (strict : ∃ one, logits one (second one) < logits one (first one)) :
    meanCrossEntropy Finset.univ logits first < meanCrossEntropy Finset.univ logits second := by
  obtain ⟨one, smaller⟩ := strict
  exact div_lt_div_of_pos_right (Finset.sum_lt_sum (fun one _ => sub_le_sub_left (less one) _)
    ⟨one, Finset.mem_univ _, sub_lt_sub_left smaller _⟩)
      (Nat.cast_pos.2 (Finset.card_pos.2 ⟨one, Finset.mem_univ _⟩))

/-- The order of the lessons in a batch does not matter. -/
theorem batchLoss_reordered {length : ℕ} {position : Type*} [Fintype position]
    (order : Equiv.Perm position) (batch : position → Lesson shape length) :
    batchLoss activation (fun place => batch (order place)) = batchLoss activation batch := by
  funext point
  exact congrArg (· / _) (Equiv.sum_comp order fun place => crossEntropy
    (lessonLogits activation (WithLp.ofLp point) (batch place)) (batch place).right)

/-- **Weights that answer a task right have a smaller loss on it** than on any other task. -/
theorem batchLoss_lt_of_allRight {target other : Question → ZMod 97} (different : target ≠ other)
    {weights : Weights (divisionShape shape)} (right : AllRight activation target weights) :
    batchLoss activation (fullTable target) (WithLp.toLp 2 weights) <
      batchLoss activation (fullTable other) (WithLp.toLp 2 weights) := by
  have less (question : Question) : lessonLogits activation weights (questionLesson target question)
      (residueToken (other question)) ≤ lessonLogits activation weights
        (questionLesson target question) (residueToken (target question)) := by
    by_cases same : other question = target question
    · rw [same]
    · exact (right question _ (residueToken_injective.ne same)).le
  obtain ⟨question, unequal⟩ := Function.ne_iff.1 different
  exact mean_lt_mean less ⟨question, right question _ (residueToken_injective.ne unequal.symm)⟩

/-- With a zero table every task has the loss `log 97`. -/
theorem batchLoss_of_table_eq_zero {weights : Weights (divisionShape shape)}
    (zero : ∀ token channel, weights (.table token channel) = 0)
    (first second : Question → ZMod 97) :
    batchLoss activation (fullTable first) (WithLp.toLp 2 weights) =
      batchLoss activation (fullTable second) (WithLp.toLp 2 weights) := by
  have none (lesson : Lesson (divisionShape shape) 2) :
      lessonLogits activation weights lesson = 0 := by
    funext token
    simp [lessonLogits, logitsWith, tiedReadout, tableRow, rmsNorm, zero]
  simp only [batchLoss, none, meanCrossEntropy, crossEntropy, Pi.zero_apply]

theorem analyticAt_batchLoss (smooth : ∀ value, AnalyticAt ℝ activation value)
    (target : Question → ZMod 97) (point : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    AnalyticAt ℝ (batchLoss activation (fullTable target)) point :=
  analyticAt_meanCrossEntropy Finset.univ (fun question _ => analyticAt_logitsWith smooth
    (analyticAt_parameter · point) (questionTokens question) (Fin.last 2)) _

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

/-! The witnesses: the right weights of `exists_allRight`, which no other task has, and the zero
checkpoint. -/

example : ∃ weights : Weights trainedShape,
    batchLoss (boundedSilu 6) (fullTable (shape := trainedShape) answer) (WithLp.toLp 2 weights) <
      batchLoss (boundedSilu 6)
        (fullTable (shape := trainedShape) fun question => answer question + 1)
          (WithLp.toLp 2 weights) :=
  let ⟨weights, right⟩ := exists_allRight (activationBound := 6) (by norm_num)
  ⟨weights, batchLoss_lt_of_allRight (shape := trainedShape)
    (fun same => absurd (left_eq_add.1 (congrFun same ((1, 1), 0))) (by decide)) right⟩

example : ∃ weights : Weights trainedShape, ∀ factor : (ZMod 97)ˣ,
    AllRight (shape := trainedShape) (boundedSilu 6) (multipliedAnswer factor) weights →
      factor = 1 :=
  let ⟨weights, right⟩ := exists_allRight (activationBound := 6) (by norm_num)
  ⟨weights, fun _ other => eq_of_allRight other (multipliedAnswer_one ▸ right)⟩

example (first second : Question → ZMod 97) := batchLoss_of_table_eq_zero (shape := trainedShape)
  (activation := boundedSilu 6) (weights := 0) (fun _ _ => rfl) first second

end Transformer.CapriMilli.Renaming
