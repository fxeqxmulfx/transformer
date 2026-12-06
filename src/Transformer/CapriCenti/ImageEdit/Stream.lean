module

public import Transformer.CapriCenti.ImageEdit.Format
public import Transformer.CapriCenti.Raster

/-!
# The fixed RGB task in the typed Capri-Centi stream

Source: the native experiment, “One typed stream”. Source and output use the
same fixed height and width throughout a model run. The same tile schedule,
coarse and fine readouts and image delimiters apply every time an image opens. The supplied instruction conditions the output.
-/

@[expose] public section

namespace Transformer.CapriCenti.ImageEdit

open Capri
open CapriMilli.V1 (embeddingRow)

def streamTables (a : Alphabet) (w : Weights (shape a)) : CapriCenti.Stream.Tables (shape a) a.size 5 where
  bytes b := embedRow w (rgb a b)
  text i := embedRow w (textToken a i)
  control k := embedRow w (reserved a ⟨264 + k.val, by have := k.isLt; omega⟩)

/-- Fixed RGB window schedule for both source and output. -/
def rasterPlan (g : Geometry) (cfg : Raster.Settings := {}) :=
  Raster.plan g.height g.width 3 g.tileHeight g.tileWidth cfg

def streamTiles (g : Geometry) (im : Image g) (cfg : Raster.Settings := {}) : List CapriCenti.Stream.Tile :=
  (rasterPlan g cfg).map (Raster.teacherTile fun p => im p.1 p.2.1 p.2.2)

/-- Fixed-size stream, "One typed stream" in the native README. The number of
fresh channel bytes in every tile is determined by the configured raster. -/
theorem streamTiles_byteCounts (g : Geometry) (im : Image g) (cfg : Raster.Settings) :
    (streamTiles g im cfg).map (fun t => (t.first :: t.rest).length) =
      (rasterPlan g cfg).map (fun t => 1 + t.rest.length) := by
  simp [streamTiles, Raster.teacherTile, List.map_map, Function.comp_def, Nat.add_comm]

/-- A three-pixel RGB row in two-pixel tiles has six then three fresh channel bytes. -/
example : ((streamTiles ⟨1, 3, 2, 2⟩ (fun _ _ _ => 0)).map
    (fun t => (t.first :: t.rest).length)) = [6, 3] := by decide

/-- Two adjacent RGB pixels have six channel addresses at two spatial positions per phase. -/
example : ((rasterPlan ⟨1, 2, 1, 2⟩).flatMap fun tile =>
    (tile.first :: tile.rest).map Prod.fst) =
    [#v[0, 0], #v[0, 0], #v[0, 0], #v[0, 1], #v[0, 1], #v[0, 1]] := rfl

/-- The native fixed-output objective uses the mean of the summed high and low losses per byte and one global
closure CE per image. The instruction and output opener are supplied. -/
noncomputable def streamLoss {a : Alphabet} {g : Geometry} (w : Weights (shape a)) (pair : Pair a g) (stack : StackConfig := 1) (cfg : Raster.Settings := {}) : ℝ :=
  let tables := streamTables a w
  let marker := fun k => embeddingRow w (reserved a k)
  let initial : CapriCenti.Stream.Context (shape a) := CapriCenti.Stream.seedImage (marker 266)
  let (source, observed) := CapriCenti.Stream.run stack w tables initial ((streamTiles g pair.source cfg).map .tile)
  let (closed, sourceEnd) := CapriCenti.Stream.globalTokenStep stack w tables.control source 3
  let text := pair.instruction.foldl (fun ctx id => CapriCenti.Stream.pushGlobal ctx (embeddingRow w (textToken a id)))
    (CapriCenti.Stream.pushGlobal closed (marker 264))
  let opened := CapriCenti.Stream.pushGlobal (CapriCenti.Stream.pushGlobal text (marker 265)) (marker 266)
  let (drawn, predicted) := CapriCenti.Stream.run stack w tables opened.openImage ((streamTiles g pair.target cfg).map .tile)
  let targetEnd := (CapriCenti.Stream.globalTokenStep stack w tables.control drawn 3).2
  (observed.sum + predicted.sum) / ((g.height : ℝ) * (g.width : ℝ) * 3) + sourceEnd + targetEnd

end Transformer.CapriCenti.ImageEdit
