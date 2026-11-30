module

public import Transformer.Capri.VolumeChoice
public import Transformer.Capri.Primal
public import Transformer.Capri.Training

/-!
# Shared training for volume and audio choice

The task in `experiments/capri/src/engine/volume_choice/calls.rs` trains
an ordinary tied next-token readout and backpropagates through every PCM
summary into the same parameters. Evaluate the complete unextended
program with real value/tangent pairs, then apply one shared AdamW WSD
update. The restricted distribution is a separate inference readout.
-/

@[expose] public section

namespace Transformer.Capri.VolumeChoice

open Jet

variable {s : Shape} {A : Type} [AddCommGroup A]

structure Example (s : Shape) where
  observations : List (Observation s)
  query : AxialPoint 4
  label : Token s

noncomputable def trainingRow (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : Markers s) : Observation s → Row s A
  | .voxel _ token => embedRow w token
  | .sound _ _ input => embedRow w ids.audio + input.summaryWith op w ids.summary passes

noncomputable def trainingScores (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : Markers s) (ex : Example s) : Token s → A :=
  let rows := ex.observations.map (trainingRow op passes w ids)
  let points := ex.observations.map Observation.point ++ [ex.query]
  logitsRows op (.leRoPEND 4 points) passes w
    (fun i => rows[i]?.getD (embedRow w ids.query)) rows.length

/-- For the training geometry, inference uses the same 4D logits as the
supervised objective before applying the caller's closed-choice readout. -/
theorem trainingScores_eq_scores (passes : MiddlePasses) (w : Weights s) (ids : Markers s)
    (extent : Extents) (ex : Example s)
    (hvolume : ∀ a, (extent.volumeDocument a : ℕ) ≤ (extent.volumeTraining a : ℕ))
    (haudio : ∀ site track input, Observation.sound site track input ∈ ex.observations →
      ∀ a, (input.extent a : ℕ) ≤ (extent.audioTraining a : ℕ)) :
    trainingScores realOps passes w ids ex = scores w ids extent ex.observations ex.query passes := by
  have rows : ex.observations.map (trainingRow realOps passes w ids) =
      ex.observations.map (Observation.row w ids extent.audioTraining passes) := by
    apply List.map_congr_left
    intro obs hm
    cases obs with
    | voxel => rfl
    | sound site track input =>
      simp only [trainingRow, Observation.row, ND.Input.summarize,
        axialYarnWeights_of_le _ _ _ _ (haudio site track input hm)]
  unfold trainingScores scores
  rw [rows, axialYarnWeights_of_le _ _ _ _ hvolume]

noncomputable def exampleLoss (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : Markers s) (ex : Example s) : A :=
  let z := trainingScores op passes w ids ex
  op.log (∑ t, op.exp (z t)) - z ex.label

noncomputable def objective (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : Markers s) (batch : List (Example s)) : A :=
  op.div (batch.foldr (fun ex sum => exampleLoss op passes w ids ex + sum) 0)
    (op.constant batch.length)

private theorem summaryWith_value {axes : ℕ+} (input : ND.Input s axes) (passes : MiddlePasses)
    (w : Weights s Jet) (summary : Token s) :
    values (input.summaryWith jetOps w summary passes) =
      input.summaryWith realOps (values w) summary passes := by
  rw [ND.Input.summaryWith, ND.Input.summaryWith, summaryRow_value]
  rfl

private theorem trainingRow_value (passes : MiddlePasses) (w : Weights s Jet)
    (ids : Markers s) (obs : Observation s) :
    values (trainingRow jetOps passes w ids obs) =
      trainingRow realOps passes (values w) ids obs := by
  cases obs with
  | voxel => rfl
  | sound site lane input =>
    change (fun i => (w (.embedding ids.audio i)).1 +
      values (input.summaryWith jetOps w ids.summary passes) i) =
        trainingRow realOps passes (values w) ids (.sound site lane input)
    rw [summaryWith_value]
    rfl

private theorem trainingScores_value (passes : MiddlePasses) (w : Weights s Jet)
    (ids : Markers s) (ex : Example s) (q : Token s) :
    (trainingScores jetOps passes w ids ex q).1 =
      trainingScores realOps passes (values w) ids ex q := by
  simp only [trainingScores, logitsRows_value, List.length_map]
  congr 1
  funext i
  rw [List.getElem?_map, List.getElem?_map]
  cases ex.observations[i]? with
  | none => rfl
  | some obs => exact trainingRow_value passes w ids obs

attribute [local simp] Prod.fst_sum

private theorem exampleLoss_value (passes : MiddlePasses) (w : Weights s Jet)
    (ids : Markers s) (ex : Example s) :
    (exampleLoss jetOps passes w ids ex).1 = labelLoss
      (trainingScores realOps passes (values w) ids ex) ex.label := by
  simp [exampleLoss, labelLoss, trainingScores_value, realOps]

/-- Perturbing both calls with one shared weight vector gives the same
primal loss as real execution of the full volume/audio model. -/
theorem objective_value (passes : MiddlePasses) (w : Weights s Jet)
    (ids : Markers s) (batch : List (Example s)) :
    (objective jetOps passes w ids batch).1 = objective realOps passes (values w) ids batch := by
  simp only [objective, div_value, constant_value]
  congr 1
  induction batch with
  | nil => rfl
  | cons ex rest ih =>
    simp only [List.foldr_cons, Prod.fst_add, ih, exampleLoss_value]
    rfl

noncomputable def gradient (passes : MiddlePasses) (w : Weights s) (ids : Markers s)
    (batch : List (Example s)) : Weights s :=
  fun i => (objective jetOps passes (fun j => (w j, if i = j then 1 else 0)) ids batch).2

noncomputable def train (w : Weights s) (ids : Markers s) (budget : ℕ+)
    (batches : List (List (Example s))) (passes : MiddlePasses := trainedPasses) :
    Option (TrainState s) :=
  batches.foldlM (fun state batch =>
    if state.completed < (budget : ℕ) ∧ 0 < batch.length then
      some (applyGradient .leRoPE budget state (gradient passes state.weights ids batch))
    else none) (seedState w)

private def toy : Shape := ⟨269, 2, 16, 3, 9, none⟩
private def ids : Markers toy := ⟨258, 259, 260⟩
private def exampleScene : Example toy :=
  let site : Site := ⟨0, 0, 0⟩
  let word := Audio.encode (s := toy) ⟨0, by decide⟩ ⟨1, 1, 16000⟩ (fun _ _ => 32768)
  ⟨[.voxel site 257, .sound site 2 word], site.point 2, 266⟩

private def trainingExtents : Extents :=
  ⟨(⟨1, 1, 16000⟩ : Audio.Format).extent, fun _ => 4, fun _ => 4⟩

example (w : Weights toy) : trainingScores realOps 1 w ids exampleScene =
    scores w ids trainingExtents exampleScene.observations exampleScene.query 1 := by
  apply trainingScores_eq_scores _ _ _ _ _ (fun _ => Nat.le_refl _)
  intro site track input hm a
  simp only [exampleScene, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with bad | same
  · cases bad
  · cases same
    exact Nat.le_refl _

example (w : Weights toy) : (train w ids 1 [[exampleScene]] 1).isSome := by
  simp [train, List.foldlM, seedState]

end Transformer.Capri.VolumeChoice
