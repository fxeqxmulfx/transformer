module

public import Transformer.CapriCenti.ImageEdit.Inference
public import Transformer.CapriCenti.Training

/-!
# Teacher forcing for text-guided image translation

Every target query uses the same source-and-instruction prefix as rollout,
followed by the encodings of earlier target tiles. Within a tile the decoder
reads earlier target bytes. All real RGB channels contribute one classification
loss each. The shared table supplies text, image and delimiter embeddings.
-/

@[expose] public section

namespace Transformer.CapriCenti.ImageEdit

open Capri

variable {a : Alphabet}

def earlierTiles (a : Alphabet) (g : Geometry) (target : Image g) (i : BlockNumber g.layout) : List (Located a g) :=
  List.ofFn fun k : Fin i.val => locateFuture a g target (k.castLT (k.isLt.trans i.isLt))

def teacherContext (g : Geometry) (ex : Pair a g) (i : BlockNumber g.layout) : List (Located a g) :=
  sourcePrefix g ex.source ex.instruction ++ earlierTiles a g ex.target i

/-- Each successive target block adds exactly its predecessor to the mixed prefix. -/
theorem teacherContext_succ (g : Geometry) (ex : Pair a g) (i : BlockNumber g.layout)
    (hi : i.val + 1 < (gridVolume (ND.blocksOf g.layout.future g.layout.block) : ℕ)) :
    teacherContext g ex ⟨i.val + 1, hi⟩ = teacherContext g ex i ++ [locateFuture a g ex.target i] := by
  unfold teacherContext earlierTiles
  rw [List.ofFn_succ', List.concat_eq_append, List.append_assoc]
  rfl

noncomputable def teacherPlan (w : Weights (shape a)) (g : Geometry) (ex : Pair a g)
    (i : BlockNumber g.layout) : Row (shape a) ℝ :=
  planBlock passes w (ids a) (teacherContext g ex i) (readEntry g w w) (g.layout.futurePoint i)

/-- The first teacher-forced query and the first generation query at training
extents receive exactly the same conditioning for any image and encoded instruction. -/
theorem firstPlan_eq (w : Weights (shape a)) (g : Geometry) (ex : Pair a g) :
    teacherPlan w g ex 0 =
      planBlock passes w (ids a) (encodedPrefix w w g ex.source ex.instruction) id (g.layout.futurePoint 0) := by
  unfold teacherPlan teacherContext earlierTiles encodedPrefix
  simp only [Fin.val_zero, List.ofFn_zero, List.append_nil, planBlock_encoded]

noncomputable def imageLogits (w : Weights (shape a)) (g : Geometry) (target : Image g)
    (plan : BlockNumber g.layout → Row (shape a) ℝ)
    (y : Fin (g.height : ℕ)) (x : Fin (g.width : ℕ)) (c : Fin 3) : Byte → ℝ :=
  let cell := targetIndex g y x c
  let i := ND.ordinal _ (ND.blockIndex g.layout.future g.layout.block cell)
  let tile := forecastBlock g.layout (targetTokens a g target) (ids a).padding i
  let j := ND.ordinal _ (ND.localIndex g.layout.future g.layout.block cell)
  fun b => cellLogits passes w (ids a) g.layout.block (plan i) (cellPrefix g.layout.block tile.2 j) (rgb a b)

noncomputable def logits (w : Weights (shape a)) (g : Geometry) (ex : Pair a g) :=
  imageLogits w g ex.target (teacherPlan w g ex)

/-- Cross-entropy over the 256 tied RGB rows, summed over physical target channels. -/
noncomputable def exampleLoss (w : Weights (shape a)) (g : Geometry) (ex : Pair a g) : ℝ :=
  ∑ y, ∑ x, ∑ c, Landscape.Neural.crossEntropy (logits w g ex y x c) (ex.target y x c)

noncomputable def objective (w : Weights (shape a)) (g : Geometry) (batch : List (Pair a g)) : ℝ :=
  (batch.map (exampleLoss w g)).sum / (batch.length * (g.height : ℕ) * (g.width : ℕ) * 3 : ℕ)

/-- The gradient includes the instruction embeddings, regional planner,
local encoder and local readout in the same checkpoint. -/
theorem logits_differentiable (g : Geometry) (ex : Pair a g) (y : Fin (g.height : ℕ))
    (x : Fin (g.width : ℕ)) (c : Fin 3) (q : Byte) :
    Differentiable ℝ (fun w => logits w g ex y x c q) := by
  unfold logits imageLogits
  apply cellLogits_differentiable
  intro k
  unfold teacherPlan
  apply planBlock_differentiable
  intro e j
  cases e with
  | symbol t => exact CapriMilli.V1.embeddingRow_differentiable t j
  | tile b => exact encodeBlock_differentiable passes (ids a) g.layout.block b j

/-- Differentiability holds for the complete minibatch including all calls
that encode the preceding teacher-forced target blocks. -/
theorem objective_differentiable (g : Geometry) (batch : List (Pair a g)) :
    Differentiable ℝ (fun w => objective w g batch) := by
  have each (ex : Pair a g) : Differentiable ℝ (fun w => exampleLoss w g ex) := by
    apply Differentiable.fun_sum
    intro y _
    apply Differentiable.fun_sum
    intro x _
    apply Differentiable.fun_sum
    intro c _
    let z := fun w q => logits w g ex y x c q
    have dz := logits_differentiable g ex y x c
    have hs : Differentiable ℝ (fun w => ∑ q, Real.exp (z w q)) :=
      Differentiable.fun_sum (fun q _ => (dz q).exp)
    exact (hs.log (fun w => (Landscape.Neural.sum_exp_pos (z w) (ex.target y x c)).ne')).sub (dz _)
  unfold objective
  simp only [div_eq_mul_inv]
  apply Differentiable.mul _ (differentiable_const _)
  induction batch with
  | nil => exact differentiable_const _
  | cons ex rest ih => exact (each ex).add ih

noncomputable def train (w : Weights (shape a)) (g : Geometry) (budget : ℕ+) (batches : List (List (Pair a g)))
    (peak : ℝ := 1 / 1000) :
    Option (TrainState (shape a)) :=
  trainWith w budget batches (fun v batch i => fderiv ℝ (fun u => objective u g batch) v (Pi.single i 1)) peak

/-- The zero-checkpoint loss counts exactly three targets per physical pixel. -/
theorem exampleLoss_zero (g : Geometry) (ex : Pair a g) :
    exampleLoss 0 g ex = (g.height : ℕ) * ((g.width : ℕ) * (3 * Real.log 256)) := by
  have hz (y x c q) : logits 0 g ex y x c q = 0 := by
    simp [logits, imageLogits, cellLogits, tiedLogit, dot, realOps, CapriMilli.V1.embeddingRow, embedRow,
      Landscape.Neural.rmsNorm]
  have ce (y x c) : Landscape.Neural.crossEntropy (logits 0 g ex y x c) (ex.target y x c) =
      Real.log 256 := by
    rw [show logits 0 g ex y x c = fun _ => 0 from funext (hz y x c)]
    simp only [Landscape.Neural.crossEntropy, Real.exp_zero, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, mul_one, sub_zero]
    rfl
  simp [exampleLoss, ce, nsmul_eq_mul]

private def small : Geometry := ⟨2, 3, 2, 2⟩

example (ex : Pair a small) : teacherContext small ex 1 =
    teacherContext small ex 0 ++ [locateFuture a small ex.target 0] :=
  teacherContext_succ small ex 0 (by decide)

example (w : Weights (shape a)) (g : Geometry) (ex : Pair a g) :
    (train w g 1 [[ex]]).isSome := by simp [train, trainWith, seedState, List.foldlM]

end Transformer.CapriCenti.ImageEdit
