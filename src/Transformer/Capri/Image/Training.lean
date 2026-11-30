module

public import Transformer.Capri.Image.Defs
public import Transformer.Capri.Primal
public import Transformer.Capri.Training

/-!
# Shared pixel loss and training for Capri tiles

Sources: `loss_and_gradient` in `experiments/capri/src/engine/image_tiles/calls.rs`
and the minibatch loop in `image_tiles.rs` at 93a815ef. The minibatch supplies
true past tiles paired with the following command. A single directional
weight perturbation enters every encoding, planning, and drawing call.
YaRN is evaluated at the training extents during training, where its
factors are one.
-/

@[expose] public section

namespace Transformer.Capri.Image

open Jet

variable {s : Shape} {A : Type} [AddCommGroup A]

structure TileExample (s : Shape) (side : ℕ+) where
  past : List (Tile side × Token s)
  target : Tile side

/-- Produce the alternating compressed tile and command rows seen by the planner. -/
noncomputable def teacherHistory (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : TileTokens s) (side : ℕ+) (past : List (Tile side × Token s)) : List (Row s A) :=
  past.flatMap fun (tile, command) =>
    [pastTileRow w ids (encodeTile op passes w ids side tile), embedRow w command]

/-- All pixel targets are supervised with the tied-vocabulary cross-entropy.
The row at pixel `i` reads only the earlier pixels, by `drawLogits_append`. -/
noncomputable def tileLoss (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : TileTokens s) (side : ℕ+) (ex : TileExample s side) : A :=
  let h := planTile op passes w ids (teacherHistory op passes w ids side ex.past)
  let teacher := List.ofFn ex.target
  ∑ i : Fin (pixels side),
    let z := drawLogits op passes w ids side h teacher i.val
    op.log (∑ q, op.exp (z q)) - z (ids.pixel (ex.target i))

/-- Mean pixel loss for a minibatch of equally sized target tiles. -/
noncomputable def tileObjective (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : TileTokens s) (side : ℕ+) (batch : List (TileExample s side)) : A :=
  op.div (batch.foldr (fun ex acc => tileLoss op passes w ids side ex + acc) 0)
    (op.constant (batch.length * pixels side : ℕ))

private theorem encodeTile_value (passes : MiddlePasses) (w : Weights s Jet)
    (ids : TileTokens s) (side : ℕ+) (tile : Tile side) :
    values (encodeTile jetOps passes w ids side tile) =
      encodeTile realOps passes (values w) ids side tile :=
  summaryRow_value _ _ _ _ _

private theorem teacherHistory_value (passes : MiddlePasses) (w : Weights s Jet)
    (ids : TileTokens s) (side : ℕ+) (past : List (Tile side × Token s)) :
    (teacherHistory jetOps passes w ids side past).map values =
      teacherHistory realOps passes (values w) ids side past := by
  induction past with
  | nil => rfl
  | cons pair past ih =>
    obtain ⟨tile, command⟩ := pair
    unfold teacherHistory at ih
    simp only [teacherHistory, List.flatMap_cons, List.cons_append, List.nil_append, List.map_cons]
    rw [show values (pastTileRow w ids (encodeTile jetOps passes w ids side tile)) =
        pastTileRow (values w) ids (values (encodeTile jetOps passes w ids side tile)) from rfl,
      encodeTile_value, ih]
    rfl

private theorem planTile_value (passes : MiddlePasses) (w : Weights s Jet)
    (ids : TileTokens s) (prior : List (Row s Jet)) :
    values (planTile jetOps passes w ids prior) =
      planTile realOps passes (values w) ids (prior.map values) := by
  simp only [planTile, summaryRow_value, List.length_map]
  apply congrArg (fun rows => summaryRow realOps .leRoPE passes (values w) rows prior.length)
  funext t
  rw [List.getElem?_map]
  cases prior[t]? <;> rfl

private theorem drawLogits_value (passes : MiddlePasses) (w : Weights s Jet)
    (ids : TileTokens s) (side : ℕ+) (latent : Row s Jet) (prior : List Bool)
    (i : ℕ) (q : Token s) :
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

private theorem tileLoss_value (passes : MiddlePasses) (w : Weights s Jet)
    (ids : TileTokens s) (side : ℕ+) (ex : TileExample s side) :
    (tileLoss jetOps passes w ids side ex).1 = tileLoss realOps passes (values w) ids side ex := by
  simp only [tileLoss, Prod.fst_sum]
  apply Finset.sum_congr rfl
  intro i _
  simp [drawLogits_value, planTile_value, teacherHistory_value]

/-- The directional program for the complete shared-weight tile objective
has the same primal loss as real evaluation of the three calls. -/
theorem tileObjective_value (passes : MiddlePasses) (w : Weights s Jet)
    (ids : TileTokens s) (side : ℕ+) (batch : List (TileExample s side)) :
    (tileObjective jetOps passes w ids side batch).1 =
      tileObjective realOps passes (values w) ids side batch := by
  simp only [tileObjective, div_value, constant_value]
  congr 1
  induction batch with
  | nil => rfl
  | cons ex tail ih =>
    simp only [List.foldr_cons, Prod.fst_add, tileLoss_value, ih]

/-- Perturb all occurrences of a shared coordinate in the three nested calls. -/
noncomputable def tileGradient (passes : MiddlePasses) (w : Weights s)
    (ids : TileTokens s) (side : ℕ+) (batch : List (TileExample s side)) : Weights s :=
  fun i => (tileObjective jetOps passes (fun j => (w j, if i = j then 1 else 0))
    ids side batch).2

/-- Perform one AdamW WSD update with the common LeRoPE optimizer group. -/
noncomputable def tileStep (ids : TileTokens s) (side budget : ℕ+)
    (state : TrainState s) (batch : List (TileExample s side))
    (passes : MiddlePasses := 1) : Option (TrainState s) :=
  if state.completed < (budget : ℕ) ∧ 0 < batch.length then
    some (applyGradient .leRoPE budget state (tileGradient passes state.weights ids side batch))
  else none

/-- Train on the supplied teacher-forced minibatches with one shared checkpoint. -/
noncomputable def trainTiles (ids : TileTokens s) (side budget : ℕ+) (w : Weights s)
    (batches : List (List (TileExample s side))) (passes : MiddlePasses := 1) :
    Option (TrainState s) :=
  batches.foldlM (fun state batch => tileStep ids side budget state batch passes) (seedState w)

end Transformer.Capri.Image
