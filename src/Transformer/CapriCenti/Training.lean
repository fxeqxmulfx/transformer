module

public import Transformer.CapriCenti.Objective
public import Transformer.CapriMilli.V1.StackDerivative
public import Transformer.Capri.Training

/-!
# Differentiating the complete Capri-Centi teacher-forced loop

All three neural calls use one checkpoint. At the training extents the two
axial YaRN views are the identity. The training objective is differentiable
through the local encoder, regional planner, local decoder and tied readout.
The optimizer uses Capri's AdamW/WSD transition and one pair of moments
per active shared coordinate.
-/

@[expose] public section

namespace Transformer.CapriCenti

open Capri
open CapriMilli.V1 (embeddingRow embeddingRow_differentiable rmsNorm_differentiable stackAt_differentiable)
open Landscape.Neural (crossEntropy sum_exp_pos)

variable {s : Shape} {axes : ℕ+}

private theorem hidden_diff (passes : MiddlePasses) (n : ℕ) (point : ℕ → AxialPoint axes)
    (input : Weights s → ℕ → Row s ℝ)
    (hx : ∀ i j, Differentiable ℝ (fun w => input w i j)) (j : Channel s) :
    Differentiable ℝ (fun w => lastHidden passes w n point (input w) j) :=
  stackAt_differentiable (document := ⟨n + 1, Nat.succ_pos n⟩)
    (fun i k => ((point i.val).get (axialBandAxis axes k) : ℝ))
    (fun w i => input w i.val) (fun i => hx i.val) passes (Fin.last n) j

theorem encodeBlock_differentiable (passes : MiddlePasses) (ids : Grid.Tokens s)
    (block : AxialExtent axes) (data : ND.Tensor block (Token s)) (j : Channel s) :
    Differentiable ℝ (fun w => encodeBlock passes w ids block data j) := by
  apply (embeddingRow_differentiable ids.pastPatch j).add
  apply rmsNorm_differentiable (by norm_num [rowEps])
  intro k
  apply hidden_diff
  intro i a
  exact embeddingRow_differentiable _ a

theorem planBlock_differentiable {B : Type} (passes : MiddlePasses) (ids : Grid.Tokens s)
    (past : List (AxialPoint axes × B)) (read : Weights s → B → Row s ℝ)
    (hr : ∀ b k, Differentiable ℝ (fun w => read w b k)) (point : AxialPoint axes) (j : Channel s) :
    Differentiable ℝ (fun w => planBlock passes w ids past (read w) point j) := by
  unfold planBlock
  apply rmsNorm_differentiable (by norm_num [rowEps])
  intro k
  apply hidden_diff
  intro i a
  cases h : past[i]? with
  | none => exact embeddingRow_differentiable _ _
  | some entry => exact hr entry.2 a

theorem cellLogits_differentiable (passes : MiddlePasses) (ids : Grid.Tokens s)
    (block : AxialExtent axes) (latent : Weights s → Row s ℝ)
    (hl : ∀ k, Differentiable ℝ (fun w => latent w k)) (prior : List (Token s)) (q : Token s) :
    Differentiable ℝ (fun w => cellLogits passes w ids block (latent w) prior q) := by
  unfold cellLogits dot realOps
  apply Differentiable.fun_sum
  intro k _
  apply Differentiable.mul _ (embeddingRow_differentiable q k)
  apply hidden_diff
  intro i a
  match i with
  | 0 => exact (embeddingRow_differentiable ids.drawLatent a).add (hl a)
  | 1 => exact embeddingRow_differentiable _ _
  | _ + 2 => exact embeddingRow_differentiable _ _

/-- The ND generalization of Grid.training uses a differentiable logit in
all checkpoint coordinates, including the weights that encode earlier blocks. -/
theorem teacherLogits_differentiable (passes : MiddlePasses) (ids : Grid.Tokens s)
    (layout : ND.Layout axes) (ex : Example s layout) (cell : ND.Index layout.future) (q : Token s) :
    Differentiable ℝ (fun w => teacherLogits passes w ids layout ex cell q) := by
  unfold teacherLogits
  apply cellLogits_differentiable
  intro k
  exact planBlock_differentiable _ _ _ _ (encodeBlock_differentiable passes ids layout.block) _ k

private theorem exampleLoss_diff (passes : MiddlePasses) (ids : Grid.Tokens s)
    (layout : ND.Layout axes) (ex : Example s layout) :
    Differentiable ℝ (fun w => exampleLoss passes w ids layout ex) := by
  apply Differentiable.fun_sum
  intro cell _
  let z := fun w q => teacherLogits passes w ids layout ex cell q
  have dz (q) := teacherLogits_differentiable passes ids layout ex cell q
  have hs : Differentiable ℝ (fun w => ∑ q, Real.exp (z w q)) :=
    Differentiable.fun_sum (fun q _ => (dz q).exp)
  exact (hs.log (fun w => (sum_exp_pos (z w) (ex.future cell)).ne')).sub (dz _)

/-- The shared-checkpoint minibatch loss has a Fréchet derivative at every
checkpoint. Cross-entropy is defined on all cells' full vocabularies. -/
theorem objective_differentiable (passes : MiddlePasses) (ids : Grid.Tokens s)
    (layout : ND.Layout axes) (batch : List (Example s layout)) :
    Differentiable ℝ (fun w => objective passes w ids layout batch) := by
  unfold objective
  simp only [div_eq_mul_inv]
  apply Differentiable.mul _ (differentiable_const _)
  induction batch with
  | nil => exact differentiable_const _
  | cons ex tail ih =>
    exact (exampleLoss_diff passes ids layout ex).add ih

/-- Coordinate partials of the full loss, including all shared calls. -/
noncomputable def gradient (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (layout : ND.Layout axes) (batch : List (Example s layout)) : Weights s :=
  fun i => fderiv ℝ (fun v => objective passes v ids layout batch) w (Pi.single i 1)

/-- Apply Capri's shared AdamW/WSD transition to batches of an ND task. -/
noncomputable def trainWith {E : Type} (w : Weights s) (budget : ℕ+) (batches : List (List E))
    (batchGradient : Weights s → List E → Weights s) :
    Option (TrainState s) :=
  batches.foldlM (fun st batch =>
    if st.completed < (budget : ℕ) ∧ 0 < batch.length then
      some (applyGradient .leRoPE budget st (batchGradient st.weights batch))
    else none) (seedState w)

/-- Run one shared AdamW/WSD update per nonempty minibatch within budget. -/
noncomputable def train (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (layout : ND.Layout axes) (budget : ℕ+) (batches : List (List (Example s layout))) :
    Option (TrainState s) :=
  trainWith w budget batches (fun v => gradient passes v ids layout)

example (w : Weights s) (passes : MiddlePasses) (ids : Grid.Tokens s)
    (layout : ND.Layout axes) (ex : Example s layout) :
    (train passes w ids layout 1 [[ex]]).isSome := by
  simp [train, trainWith, seedState, List.foldlM]

end Transformer.CapriCenti
