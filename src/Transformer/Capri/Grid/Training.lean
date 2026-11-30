module

public import Transformer.Capri.Grid.Basic
public import Transformer.Capri.Primal
public import Transformer.Capri.Training

/-!
# Shared-weight training on rectangular grids

Follow the teacher-forced loss of `Transformer.Capri.Image.Training`, using
the rectangular patch layout at the outer scale. Each target patch sees
the observed patches and only the earlier target patches. Its local causal
readout sees only earlier cells. The loss excludes artificial edge padding.
-/

@[expose] public section

namespace Transformer.Capri.Grid

open Jet

variable {s : Shape} {A : Type} [AddCommGroup A]

structure Example (s : Shape) (layout : Layout) where
  history : Cells layout.history (Token s)
  future : Cells layout.future (Token s)

noncomputable def patchLoss (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : Tokens s) (d : Size) (side : ℕ+) (tile : ℕ) (prior : List (Row s A))
    (target : Patch side (Token s)) : A :=
  let latent := planPatch op passes w ids (d.patched side).columns prior
  ∑ i : Fin (Image.pixels side), if cellInBounds d side tile i then
    let scores := drawLogits op passes w ids side latent (List.ofFn target) i
    op.log (∑ q, op.exp (scores q)) - scores (target i)
  else 0

noncomputable def teacherLoss (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : Tokens s) (d : Size) (side : ℕ+) :
    ℕ → List (Row s A) → List (Patch side (Token s)) → A
  | _, _, [] => 0
  | tile, prior, target :: rest =>
    patchLoss op passes w ids d side tile prior target +
      teacherLoss op passes w ids d side (tile + 1)
        (prior ++ [patchRow op passes w w ids side target]) rest

noncomputable def exampleLoss (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : Tokens s) (layout : Layout) (side : ℕ+) (ex : Example s layout) : A :=
  let prior := (split ex.history ids.padding side).map (patchRow op passes w w ids side)
  teacherLoss op passes w ids layout.future side 0 prior (split ex.future ids.padding side)

/-- Average tied-vocabulary cross-entropy over actual forecast cells. -/
noncomputable def objective (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : Tokens s) (layout : Layout) (side : ℕ+) (batch : List (Example s layout)) : A :=
  op.div (batch.foldr (fun ex sum => exampleLoss op passes w ids layout side ex + sum) 0)
    (op.constant (batch.length * layout.future.area : ℕ))

private theorem patchRow_value (passes : MiddlePasses) (w : Weights s Jet)
    (ids : Tokens s) (side : ℕ+) (patch : Patch side (Token s)) :
    values (patchRow jetOps passes w w ids side patch) =
      patchRow realOps passes (values w) (values w) ids side patch := by
  simp only [patchRow, encodePatch]
  rw [show values (embedRow w ids.pastPatch + _) =
      embedRow (values w) ids.pastPatch + values (summaryRow jetOps (Image.encodePosition side)
        passes w _ (Image.pixels side)) from rfl, summaryRow_value]
  rfl

private theorem planPatch_value (passes : MiddlePasses) (w : Weights s Jet)
    (ids : Tokens s) (columns : ℕ+) (prior : List (Row s Jet)) :
    values (planPatch jetOps passes w ids columns prior) =
      planPatch realOps passes (values w) ids columns (prior.map values) := by
  simp only [planPatch, summaryRow_value, List.length_map]
  apply congrArg (fun rows =>
    summaryRow realOps (patchPosition columns (prior.length + 1)) passes (values w) rows prior.length)
  funext i
  rw [List.getElem?_map]
  cases prior[i]? <;> rfl

private theorem drawLogits_value (passes : MiddlePasses) (w : Weights s Jet)
    (ids : Tokens s) (side : ℕ+) (latent : Row s Jet) (prior : List (Token s)) (i : ℕ) (q : Token s) :
    (drawLogits jetOps passes w ids side latent prior i q).1 =
      drawLogits realOps passes (values w) ids side (values latent) prior i q := by
  simp only [drawLogits, logitsRows_value]
  have input : (fun t => values (drawInput w ids latent prior t)) =
      drawInput (values w) ids (values latent) prior := by
    funext t
    match t with
    | 0 | 1 | _ + 2 => rfl
  rw [input]

attribute [local simp] Prod.fst_sum

private theorem patchLoss_value (passes : MiddlePasses) (w : Weights s Jet) (ids : Tokens s)
    (d : Size) (side : ℕ+) (tile : ℕ) (prior : List (Row s Jet)) (target : Patch side (Token s)) :
    (patchLoss jetOps passes w ids d side tile prior target).1 =
      patchLoss realOps passes (values w) ids d side tile (prior.map values) target := by
  simp only [patchLoss, Prod.fst_sum]
  apply Finset.sum_congr rfl
  intro i _
  split <;> simp [drawLogits_value, planPatch_value]

private theorem teacherLoss_value (passes : MiddlePasses) (w : Weights s Jet) (ids : Tokens s)
    (d : Size) (side : ℕ+) (tile : ℕ) (prior : List (Row s Jet)) (targets : List (Patch side (Token s))) :
    (teacherLoss jetOps passes w ids d side tile prior targets).1 =
      teacherLoss realOps passes (values w) ids d side tile (prior.map values) targets := by
  induction targets generalizing tile prior with
  | nil => rfl
  | cons target rest ih =>
    simp [teacherLoss, patchLoss_value, ih, patchRow_value]

/-- Differentiating through the shared calls preserves the real objective value. -/
theorem objective_value (passes : MiddlePasses) (w : Weights s Jet) (ids : Tokens s)
    (layout : Layout) (side : ℕ+) (batch : List (Example s layout)) :
    (objective jetOps passes w ids layout side batch).1 =
      objective realOps passes (values w) ids layout side batch := by
  simp only [objective, div_value, constant_value]
  congr 1
  induction batch with
  | nil => rfl
  | cons ex tail ih =>
    simp only [List.foldr_cons, Prod.fst_add, ih]
    simp [exampleLoss, teacherLoss_value, Function.comp_def, patchRow_value]

noncomputable def gradient (passes : MiddlePasses) (w : Weights s) (ids : Tokens s)
    (layout : Layout) (side : ℕ+) (batch : List (Example s layout)) : Weights s :=
  fun i => (objective jetOps passes (fun j => (w j, if i = j then 1 else 0)) ids layout side batch).2

/-- AdamW WSD uses the same weights and one set of moments at both scales. -/
noncomputable def train (w : Weights s) (ids : Tokens s) (layout : Layout) (budget : ℕ+)
    (batches : List (List (Example s layout))) (side : ℕ+ := 16)
    (passes : MiddlePasses := trainedPasses) : Option (TrainState s) :=
  batches.foldlM (fun state batch =>
    if state.completed < (budget : ℕ) ∧ 0 < batch.length then
      some (applyGradient .leRoPE budget state (gradient passes state.weights ids layout side batch))
    else none) (seedState w)

end Transformer.Capri.Grid
