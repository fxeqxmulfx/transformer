module

public import Transformer.CapriCenti.Division97.Protocol
public import Transformer.Landscape.Neural.Loss

/-!
# Joint RGB and caption training for division modulo 97

In `capri_centi_image_recognize/arithmetic.hpp`, each example pays one mean
over physical RGB bytes plus one mean over caption characters and /TXT.
A batch averages these per-example sums. The sampler supplies both rasters;
the equation slot determines the label, independently of the handwriting.
-/

@[expose] public section

namespace Transformer.CapriCenti.Division97

open Capri ImageEdit
open Landscape.Neural (crossEntropy)

structure Example (g : Geometry) where
  slot : Fin 9312
  source : Image g
  target : Image g

abbrev Tile (g : Geometry) := ND.Tensor g.layout.block (Token profile)

def targetTile (g : Geometry) (target : Image g) (i : BlockNumber g.layout) : Tile g :=
  (forecastBlock g.layout (targetTokens alphabet g target) symbols.padding i).2

/-- The regional continuation used by the caption, with one summary per supplied tile. -/
noncomputable def afterTiles (w : Weights profile) (g : Geometry) (src : Image g) (tiles : List (Tile g)) : Region :=
  let sites := List.finRange (gridVolume (ND.blocksOf g.layout.future g.layout.block) : ℕ)
  imagePrefix w g src ++ (sites.map g.layout.futurePoint).zip (tiles.map (encodeBlock 1 w symbols g.layout.block))

/-- Replaying the drawing as teacher feedback gives exactly the generation-time
caption logits after any history of emitted characters, including the empty history. -/
theorem captionScores_replay (w : Weights profile) (g : Geometry) (src : Image g) (noise : Draws) (prior : List CharId) :
    let r := draw w g src noise
    captionScores w (afterTiles w g src r.generated) prior = captionScores w r.context prior := by
  dsimp only
  rw [(draw_feedback w g src noise).2]
  rfl

/-- Each byte sees only earlier tile summaries and the preceding bytes of its own tile. -/
noncomputable def pixelScores (w : Weights profile) (g : Geometry) (ex : Example g)
    (y : Fin (g.height : ℕ)) (x : Fin (g.width : ℕ)) (c : Fin 3) : Byte → ℝ :=
  let cell := targetIndex g y x c
  let i := ND.ordinal _ (ND.blockIndex g.layout.future g.layout.block cell)
  let j := ND.ordinal _ (ND.localIndex g.layout.future g.layout.block cell)
  let past := List.ofFn fun k : Fin i.val => targetTile g ex.target (k.castLT (k.isLt.trans i.isLt))
  let plan := planBlock 1 w symbols (afterTiles w g ex.source past) id (g.layout.futurePoint i)
  let prior := cellPrefix g.layout.block (targetTile g ex.target i) j
  fun b => cellLogits 1 w symbols g.layout.block plan prior (rgb alphabet b)

noncomputable def imageMean (w : Weights profile) (g : Geometry) (ex : Example g) : ℝ :=
  (∑ y, ∑ x, ∑ c, crossEntropy (pixelScores w g ex y x c) (ex.target y x c)) /
    ((g.height : ℕ) * (g.width : ℕ) * 3 : ℕ)

/-- One target per character and one terminator. Each score reads the strict text prefix. -/
noncomputable def textMean (w : Weights profile) (ctx : Region) (gold : List CharId) : ℝ :=
  let targets := gold.map Fin.castSucc ++ [Fin.last 17]
  ((targets.zipIdx.map fun (t, i) => crossEntropy (captionScores w ctx (gold.take i)) t).sum) /
    (gold.length + 1 : ℕ)

noncomputable def loss (w : Weights profile) (g : Geometry) (ex : Example g) : ℝ :=
  let tiles := (List.finRange _).map (targetTile g ex.target)
  imageMean w g ex + textMean w (afterTiles w g ex.source tiles) (caption (answer ex.slot))

noncomputable def objective (w : Weights profile) (g : Geometry) (batch : List (Example g)) : ℝ :=
  (batch.map (loss w g)).sum / batch.length

/-- A zero checkpoint predicts uniform distributions on 256 byte values
and 18 text choices. Both lengths cancel separately, even on padded edge tiles. -/
theorem loss_zero (g : Geometry) (ex : Example g) : loss 0 g ex = Real.log 256 + Real.log 18 := by
  have pixels (y x c t) : pixelScores 0 g ex y x c t = 0 := by
    simp [pixelScores, cellLogits, tiedLogit, dot, realOps, CapriMilli.V1.embeddingRow,
      embedRow, Landscape.Neural.rmsNorm]
  have chars (ctx : Region) (prior : List CharId) (t : Choice) : captionScores 0 ctx prior t = 0 := by
    simp [captionScores, tiedLogit, dot, realOps, CapriMilli.V1.embeddingRow, embedRow, Landscape.Neural.rmsNorm]
  have pixCE (y x c) : crossEntropy (pixelScores 0 g ex y x c) (ex.target y x c) = Real.log 256 := by
    simp [crossEntropy, pixels]
  have charCE (ctx : Region) (prior : List CharId) (t : Choice) :
      crossEntropy (captionScores 0 ctx prior) t = Real.log 18 := by
    simp [crossEntropy, chars]
  have im : imageMean 0 g ex = Real.log 256 := by
    simp [imageMean, pixCE, nsmul_eq_mul]
    field_simp
  have txt (ctx : Region) (gold : List CharId) : textMean 0 ctx gold = Real.log 18 := by
    simp [textMean, charCE, List.length_zipIdx, nsmul_eq_mul]
    field_simp
  exact congrArg₂ (· + ·) im (txt _ _)

end Transformer.CapriCenti.Division97
