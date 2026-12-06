module

public import Transformer.CapriCenti.Division97.Generation
public import Transformer.Landscape.Neural.Loss

/-!
# Summed type and payload cross-entropy for division modulo 97

In the historical isolated profile the native trainer sums one
five-way control loss for each emitted token and one value loss for each IMAGE
byte or TEXT number. The four delimiters carry only type loss. Padding
contributes nothing. The optimizer averages these per-equation sums over the batch.
-/

@[expose] public section

namespace Transformer.CapriCenti.Division97

open Capri ImageEdit
open Landscape.Neural (crossEntropy)

structure Example (g : Geometry) where
  slot : Fin 9312
  source : Image g
  target : Image g


def targetTile (g : Geometry) (target : Image g) (i : BlockNumber g.layout) : Tile g :=
  let pixels : ND.Tensor g.layout.future (Token profile) := fun p => byteId (target (p 1) (p 2) (p 3))
  (forecastBlock g.layout pixels symbols.padding i).2

/-- Every teacher-forced drawing starts after the gold IMAGE_BEGIN token. -/
noncomputable def afterTiles (w : Weights profile) (g : Geometry) (src : Image g) (tiles : List (Tile g)) : Region :=
  let sites := List.finRange (gridVolume (ND.blocksOf g.layout.future g.layout.block) : ℕ)
  (prompt w g src ++ [marker w (promptPoint 3) 266]) ++
    (sites.map g.layout.futurePoint).zip (tiles.map (encodeBlock 1 w symbols g.layout.block))

/-- Replaying a generated tile prefix after IMAGE_BEGIN gives the same regional
continuation scores at every position following the raster. -/
theorem tailScores_replay (w : Weights profile) (g : Geometry) (src : Image g) (noise : Draws)
    (prior : List (Token profile)) :
    let r := draw w g (prompt w g src ++ [marker w (promptPoint 3) 266]) .image noise
    tailScores w (afterTiles w g src r.generated) prior = tailScores w r.context prior := by
  dsimp only
  rw [(draw_feedback ..).2]
  rfl

/-- Before any real RGB byte, the common local state scores both its type and its value. -/
noncomputable def pixelScores (w : Weights profile) (g : Geometry) (ex : Example g)
    (y : Fin (g.height : ℕ)) (x : Fin (g.width : ℕ)) (c : Fin 3) : Token profile → ℝ :=
  let cell := targetIndex g y x c
  let i := ND.ordinal _ (ND.blockIndex g.layout.future g.layout.block cell)
  let j := ND.ordinal _ (ND.localIndex g.layout.future g.layout.block cell)
  let past := List.ofFn fun k : Fin i.val => targetTile g ex.target (k.castLT (k.isLt.trans i.isLt))
  let plan := planBlock 1 w symbols (afterTiles w g ex.source past) id (g.layout.futurePoint i)
  cellLogits 1 w symbols g.layout.block plan (cellPrefix g.layout.block (targetTile g ex.target i) j)

noncomputable def imageLoss (w : Weights profile) (g : Geometry) (ex : Example g) : ℝ :=
  ∑ y, ∑ x, ∑ c,
    let scores := pixelScores w g ex y x c
    crossEntropy (scores ∘ kindId) 1 + crossEntropy (scores ∘ byteId) (ex.target y x c)

/-- The last four type targets are IMAGE_END, TEXT_BEGIN, CONTENT and TEXT_END.
The numeric CONTENT target additionally pays a 97-way CE for the quotient. -/
noncomputable def tailLoss (w : Weights profile) (ctx : Region) (q : Residue) : ℝ :=
  let scores := tailScores w ctx
  crossEntropy (scores [] ∘ kindId) 2 +
    crossEntropy (scores [267] ∘ kindId) 3 +
    crossEntropy (scores [267, 264] ∘ kindId) 1 +
    crossEntropy (scores [267, 264] ∘ numberId) q +
    crossEntropy (scores [267, 264, numberId q] ∘ kindId) 4

noncomputable def loss (raw : Weights profile) (g : Geometry) (ex : Example g) : ℝ :=
  let w := effective raw
  let tiles := (List.finRange _).map (targetTile g ex.target)
  crossEntropy (readScores w (prompt w g ex.source) ∘ kindId) 0 +
    imageLoss w g ex + tailLoss w (afterTiles w g ex.source tiles) (answer ex.slot)

noncomputable def objective (w : Weights profile) (g : Geometry) (batch : List (Example g)) : ℝ :=
  (batch.map (loss w g)).sum / batch.length

/-- Native uniform-checkpoint check for any raster: N bytes, one number and
N + 5 type choices, independent of the number of padded tile slots. -/
theorem loss_zero (g : Geometry) (ex : Example g) :
    let n : ℝ := (g.height : ℕ) * (g.width : ℕ) * 3
    loss 0 g ex = (n + 5) * Real.log 5 + n * Real.log 256 + Real.log 97 := by
  have hz (h : Row profile ℝ) (t : Token profile) : tiedLogit 0 h t = 0 := by
    simp [tiedLogit, dot, realOps, CapriMilli.V1.embeddingRow, embedRow, Landscape.Neural.rmsNorm]
  simp [loss, effective_zero, imageLoss, tailLoss, tailScores, readScores, pixelScores, cellLogits,
    hz, crossEntropy, nsmul_eq_mul]
  ring

end Transformer.CapriCenti.Division97
