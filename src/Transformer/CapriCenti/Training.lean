module

public import Transformer.CapriCenti.Objective
public import Transformer.CapriMilli.V1.StackDerivative
public import Transformer.Capri.Training

/-!
# Differentiating the complete Capri-Centi teacher-forced loop

All three neural calls use one checkpoint. At the training extents the two
axial YaRN views are the identity. The training objective is differentiable
through the local encoder, regional planner, local decoder and tied readout.
The optimizer uses one pair of moments per active shared coordinate.
The Centi profile uses β₂ = 0.98, 1% warmup and 10% cosine cooldown.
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

/-- Capri-Centi WIP, regional query. The raw final row is differentiable
through every earlier symbol or block embedding. -/
theorem regionalHidden_differentiable {B : Type} (passes : MiddlePasses) (ids : Grid.Tokens s)
    (past : List (AxialPoint axes × B)) (read : Weights s → B → Row s ℝ)
    (hr : ∀ b k, Differentiable ℝ (fun w => read w b k)) (point : AxialPoint axes) (j : Channel s) :
    Differentiable ℝ (fun w => regionalHidden passes w ids past (read w) point j) := by
  unfold regionalHidden
  apply hidden_diff
  intro i a
  cases h : past[i]? with
  | none => exact embeddingRow_differentiable _ _
  | some entry => exact hr entry.2 a

example (passes : MiddlePasses) (ids : Grid.Tokens s) (past : List (AxialPoint axes × Token s))
    (point : AxialPoint axes) (j : Channel s) :
    Differentiable ℝ (fun w => regionalHidden passes w ids past (embeddingRow w) point j) :=
  regionalHidden_differentiable _ _ _ _ embeddingRow_differentiable _ _

theorem planBlock_differentiable {B : Type} (passes : MiddlePasses) (ids : Grid.Tokens s)
    (past : List (AxialPoint axes × B)) (read : Weights s → B → Row s ℝ)
    (hr : ∀ b k, Differentiable ℝ (fun w => read w b k)) (point : AxialPoint axes) (j : Channel s) :
    Differentiable ℝ (fun w => planBlock passes w ids past (read w) point j) :=
  rmsNorm_differentiable (by norm_num [rowEps]) (regionalHidden_differentiable _ _ _ _ hr point) j

theorem cellLogits_differentiable (passes : MiddlePasses) (ids : Grid.Tokens s)
    (block : AxialExtent axes) (latent : Weights s → Row s ℝ)
    (hl : ∀ k, Differentiable ℝ (fun w => latent w k)) (prior : List (Token s)) (q : Token s) :
    Differentiable ℝ (fun w => cellLogits passes w ids block (latent w) prior q) := by
  unfold cellLogits tiedLogit dot realOps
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

/-- Field Notes “Capri-Centi WIP”, optimizer table. The one-based rate
warms up over 1% of updates (at least one), holds at the supplied peak and decays to
zero over the final 10%, rounding both phase lengths down. -/
noncomputable def optimizerRate (peak : ℝ) (budget step : ℕ) : ℝ :=
  let warm := max 1 (budget / 100)
  let cooldown := budget / 10
  let start := budget - cooldown
  if 0 < cooldown ∧ start < step then
    peak / 2 * (1 + Real.cos (Real.pi * (min step budget - start : ℕ) / cooldown))
  else peak * min 1 ((step : ℝ) / warm)

example (peak : ℝ) : optimizerRate peak 1000 1 = peak * (1 / 10) ∧ optimizerRate peak 1000 10 = peak ∧
    optimizerRate peak 1000 900 = peak ∧ optimizerRate peak 1000 1000 = 0 ∧
    optimizerRate peak 9 9 = peak := by
  norm_num [optimizerRate, Real.cos_pi]

/-- Field Notes “Capri-Centi WIP”, optimizer step. Centi uses the shared AdamW
transition with β₂ = 0.98, weight decay 0.1 outside the frequency group
and its own one-based WSD rate. The default peak reproduces the pilot CLI convention. -/
noncomputable def trainWith {E : Type} (w : Weights s) (budget : ℕ+) (batches : List (List E))
    (batchGradient : Weights s → List E → Weights s) (peak : ℝ := 1 / 1000) :
    Option (TrainState s) :=
  batches.foldlM (fun st batch =>
    if st.completed < (budget : ℕ) ∧ 0 < batch.length then
      some (applyGradientAt .leRoPE (49 / 50) (1 / 10) (optimizerRate peak budget (st.completed + 1))
        st (batchGradient st.weights batch))
    else none) (seedState w)

/-- Run one shared AdamW/WSD update per nonempty minibatch within budget. -/
noncomputable def train (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (layout : ND.Layout axes) (budget : ℕ+) (batches : List (List (Example s layout))) (peak : ℝ := 1 / 1000) :
    Option (TrainState s) :=
  trainWith w budget batches (fun v => gradient passes v ids layout) peak

example (w : Weights s) (passes : MiddlePasses) (ids : Grid.Tokens s)
    (layout : ND.Layout axes) (ex : Example s layout) :
    (train passes w ids layout 1 [[ex]]).isSome := by
  simp [train, trainWith, seedState, List.foldlM]

end Transformer.CapriCenti
