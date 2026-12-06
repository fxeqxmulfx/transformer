module

public import Transformer.CapriCenti.ImageEdit.Format
public import Transformer.CapriCenti.Stream

/-!
# The fixed RGB task in the typed Capri-Centi stream

Source: the native experiment, “One typed stream”. Source and output use the
same fixed height and width throughout a model run. The same tile schedule,
byte head and image delimiters apply every time an image opens. The supplied instruction conditions the output.
-/

@[expose] public section

namespace Transformer.CapriCenti.ImageEdit

open Capri
open CapriMilli.V1 (embeddingRow)

def streamTables (a : Alphabet) (w : Weights (shape a)) : CapriCenti.Stream.Tables (shape a) a.size 5 where
  bytes b := embedRow w (rgb a b)
  text i := embedRow w (textToken a i)
  control k := embedRow w (reserved a ⟨264 + k.val, by have := k.isLt; omega⟩)

/-- A real RGB channel has local rotary coordinates and a pixel address in
the configured raster. The same address space is shared by all images. -/
abbrev RasterSite (g : Geometry) :=
  AxialPoint 4 × (Fin (g.height : ℕ) × Fin (g.width : ℕ) × Fin 3)

structure TileSites (g : Geometry) where
  tileY : ℕ
  tileX : ℕ
  first : RasterSite g
  rest : List (RasterSite g)

/-- Native Geometry::realSlots, computed from the fixed run dimensions before
reading any pixels. Edge tiles keep only their real channels. -/
def rasterPlan (g : Geometry) : List (TileSites g) :=
  let height : ℕ := g.height
  let width : ℕ := g.width
  let th : ℕ := g.tileHeight
  let tw : ℕ := g.tileWidth
  (List.range ((height - 1) / th + 1)).flatMap fun ty =>
    (List.range ((width - 1) / tw + 1)).filterMap fun tx =>
      let cells : List (RasterSite g) := (List.range th).flatMap fun dy =>
        (List.range tw).flatMap fun dx =>
          if hy : ty * th + dy < height then
            if hx : tx * tw + dx < width then
              (List.finRange 3).map fun c =>
                (#v[0, (dy : ℤ), (dx : ℤ), (c.val : ℤ)], ⟨_, hy⟩, ⟨_, hx⟩, c)
            else []
          else []
      match cells with
      | [] => none
      | first :: rest => some ⟨ty, tx, first, rest⟩

def streamTiles (g : Geometry) (frame : ℤ) (im : Image g) : List CapriCenti.Stream.Tile :=
  let read := fun (p : RasterSite g) => (p.1, im p.2.1 p.2.2.1 p.2.2.2)
  (rasterPlan g).map fun tile =>
    ⟨#v[frame, (tile.tileY : ℤ), (tile.tileX : ℤ), 0], read tile.first, tile.rest.map read⟩

/-- Fixed-size stream, "One typed stream" in the native README. The number of
real byte targets in every tile is determined by the configured raster. -/
theorem streamTiles_byteCounts (g : Geometry) (frame : ℤ) (im : Image g) :
    (streamTiles g frame im).map (fun t => (t.first :: t.rest).length) =
      (rasterPlan g).map (fun t => 1 + t.rest.length) := by
  simp [streamTiles, List.map_map, Function.comp_def, Nat.add_comm]

/-- A three-pixel RGB row in two-pixel tiles has six then three training targets. -/
example : ((streamTiles ⟨1, 3, 2, 2⟩ 0 (fun _ _ _ => 0)).map
    (fun t => (t.first :: t.rest).length)) = [6, 3] := by decide

/-- The native fixed-output objective uses one mean byte CE and one global
closure CE per image. The instruction and output opener are supplied. -/
noncomputable def streamLoss {a : Alphabet} {g : Geometry} (w : Weights (shape a)) (pair : Pair a g) (loops : ℕ+ := 1) : ℝ :=
  let tables := streamTables a w
  let marker := fun offset k => (promptPoint offset, embeddingRow w (reserved a k))
  let initial : CapriCenti.Stream.Context (shape a) := ⟨[], marker 0 266⟩
  let (source, observed) := CapriCenti.Stream.run loops w tables initial ((streamTiles g 0 pair.source).map .tile)
  let (closed, sourceEnd) := CapriCenti.Stream.tokenStep loops w tables.control source (promptPoint 1) 3
  let text := pair.instruction.zipIdx.foldl (fun ctx (id, i) =>
    CapriCenti.Stream.push ctx (promptPoint (3 + i), embeddingRow w (textToken a id)))
    (CapriCenti.Stream.push closed (marker 2 264))
  let n := pair.instruction.length
  let opened := CapriCenti.Stream.push (CapriCenti.Stream.push text (marker (n + 3) 265)) (marker (n + 4) 266)
  let (drawn, predicted) := CapriCenti.Stream.run loops w tables opened ((streamTiles g 1 pair.target).map .tile)
  let targetEnd := (CapriCenti.Stream.tokenStep loops w tables.control drawn (promptPoint (n + 5)) 3).2
  (observed.sum + predicted.sum) / ((g.height : ℝ) * (g.width : ℝ) * 3) + sourceEnd + targetEnd

end Transformer.CapriCenti.ImageEdit
