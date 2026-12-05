module

public import Transformer.CapriCenti.ImageEdit.Reply.Loss

/-!
# Mixed-reply gradients on the shared checkpoint

Teacher forcing fixes the content of each earlier segment. Its embeddings
still depend on the checkpoint. The gradient includes those dependencies,
the next-format scores, the character scores and all RGB predictions.
-/

@[expose] public section

namespace Transformer.CapriCenti.ImageEdit.Reply

open Capri
open Landscape.Neural (crossEntropy sum_exp_pos)

variable {a : Alphabet} {g : Geometry}

private theorem plan_diff (past : List (Located a g)) (point : AxialPoint 4) (j : Channel (shape a)) :
    Differentiable ℝ (fun w => planBlock passes w (ids a) past (readEntry g w w) point j) := by
  apply planBlock_differentiable
  intro e k
  cases e with
  | symbol t => exact CapriMilli.V1.embeddingRow_differentiable t k
  | tile b => exact encodeBlock_differentiable passes (ids a) g.layout.block b k

private theorem ce_diff {V : Type} [Fintype V] (z : Weights (shape a) → V → ℝ) (q : V)
    (hz : ∀ i, Differentiable ℝ (fun w => z w i)) :
    Differentiable ℝ (fun w => crossEntropy (z w) q) := by
  have hs : Differentiable ℝ (fun w => ∑ i, Real.exp (z w i)) :=
    Differentiable.fun_sum (fun i _ => (hz i).exp)
  exact (hs.log (fun w => (sum_exp_pos (z w) q).ne')).sub (hz _)

private theorem control_diff (p : Prefix a g) (c : Control) (q : Candidates a c) :
    Differentiable ℝ (fun w => controlLoss w p c q) := by
  apply ce_diff
  intro i
  unfold scores dot realOps
  apply Differentiable.fun_sum
  intro j _
  exact (plan_diff _ _ j).mul (CapriMilli.V1.embeddingRow_differentiable _ j)

private theorem picture_diff (p : Prefix a g) (im : Image g) :
    Differentiable ℝ (fun w => pictureLoss w p im) := by
  apply Differentiable.fun_sum
  intro y _
  apply Differentiable.fun_sum
  intro x _
  apply Differentiable.fun_sum
  intro c _
  apply ce_diff
  intro b
  unfold imageScores imageLogits
  apply cellLogits_differentiable
  exact plan_diff _ _

/-- Every decision in a legal reply has a gradient, including boundary and EOS choices. -/
theorem lossFrom_differentiable {s : Phase} (target : Answer a g s) (p : Prefix a g) :
    Differentiable ℝ (fun w => lossFrom w target p) := by
  induction target generalizing p with
  | first k body ih => exact (control_diff p .initial k).add (ih _)
  | next k body ih => exact (control_diff p .between (some k)).add (ih _)
  | stop => exact control_diff p .between none
  | write c tail ih => exact (control_diff p .text (some c)).add (ih _)
  | endText tail ih => exact (control_diff p .text none).add (ih _)
  | picture im tail ih => exact (picture_diff p im).add (ih _)

/-- Average complete-answer negative log-likelihood across the examples in a batch. -/
noncomputable def objective (w : Weights (shape a)) (batch : List (Example a g)) : ℝ :=
  (batch.map (exampleLoss w)).sum / batch.length

theorem objective_differentiable (batch : List (Example a g)) :
    Differentiable ℝ (fun w => objective w batch) := by
  unfold objective
  simp only [div_eq_mul_inv]
  apply Differentiable.mul _ (differentiable_const _)
  induction batch with
  | nil => exact differentiable_const _
  | cons ex xs ih => exact (lossFrom_differentiable ex.target _).add ih

noncomputable def train (w : Weights (shape a)) (budget : ℕ+) (batches : List (List (Example a g)))
    (peak : ℝ := 1 / 1000) :
    Option (TrainState (shape a)) :=
  trainWith w budget batches (fun v batch i => fderiv ℝ (fun u => objective u batch) v (Pi.single i 1)) peak

example (w : Weights (shape a)) (ex : Example a g) : (train w 1 [[ex]]).isSome := by
  simp [train, trainWith, seedState, List.foldlM]

end Transformer.CapriCenti.ImageEdit.Reply
