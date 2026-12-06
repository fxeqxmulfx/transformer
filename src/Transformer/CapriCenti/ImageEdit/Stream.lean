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
  AxialPoint 2 × (Fin (g.height : ℕ) × Fin (g.width : ℕ) × Fin 3)

structure TileSites (g : Geometry) where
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
                (#v[(dy : ℤ), (dx : ℤ)], ⟨_, hy⟩, ⟨_, hx⟩, c)
            else []
          else []
      match cells with
      | [] => none
      | first :: rest => some ⟨first, rest⟩

def streamTiles (g : Geometry) (im : Image g) : List CapriCenti.Stream.Tile :=
  let read := fun (p : RasterSite g) => (p.1, im p.2.1 p.2.2.1 p.2.2.2)
  (rasterPlan g).map fun tile =>
    ⟨read tile.first, tile.rest.map read⟩

/-- Fixed-size stream, "One typed stream" in the native README. The number of
real byte targets in every tile is determined by the configured raster. -/
theorem streamTiles_byteCounts (g : Geometry) (im : Image g) :
    (streamTiles g im).map (fun t => (t.first :: t.rest).length) =
      (rasterPlan g).map (fun t => 1 + t.rest.length) := by
  simp [streamTiles, List.map_map, Function.comp_def, Nat.add_comm]

/-- A three-pixel RGB row in two-pixel tiles has six then three training targets. -/
example : ((streamTiles ⟨1, 3, 2, 2⟩ (fun _ _ _ => 0)).map
    (fun t => (t.first :: t.rest).length)) = [6, 3] := by decide

/-- Two adjacent RGB pixels have six causal rows and two rotary positions. -/
example : ((rasterPlan ⟨1, 2, 1, 2⟩).flatMap fun tile =>
    (tile.first :: tile.rest).map Prod.fst) =
    [#v[0, 0], #v[0, 0], #v[0, 0], #v[0, 1], #v[0, 1], #v[0, 1]] := rfl

/-- The native fixed-output objective uses one mean byte CE and one global
closure CE per image. The instruction and output opener are supplied. -/
noncomputable def streamLoss {a : Alphabet} {g : Geometry} (w : Weights (shape a)) (pair : Pair a g) (loops : ℕ+ := 1) : ℝ :=
  let tables := streamTables a w
  let marker := fun k => embeddingRow w (reserved a k)
  let initial : CapriCenti.Stream.Context (shape a) := ⟨[], (CapriCenti.Stream.globalPoint 0, marker 266)⟩
  let (source, observed) := CapriCenti.Stream.run loops w tables initial ((streamTiles g pair.source).map .tile)
  let (closed, sourceEnd) := CapriCenti.Stream.globalTokenStep loops w tables.control source 3
  let text := pair.instruction.foldl (fun ctx id => CapriCenti.Stream.pushGlobal ctx (embeddingRow w (textToken a id)))
    (CapriCenti.Stream.pushGlobal closed (marker 264))
  let opened := CapriCenti.Stream.pushGlobal (CapriCenti.Stream.pushGlobal text (marker 265)) (marker 266)
  let (drawn, predicted) := CapriCenti.Stream.run loops w tables opened ((streamTiles g pair.target).map .tile)
  let targetEnd := (CapriCenti.Stream.globalTokenStep loops w tables.control drawn 3).2
  (observed.sum + predicted.sum) / ((g.height : ℝ) * (g.width : ℝ) * 3) + sourceEnd + targetEnd

end Transformer.CapriCenti.ImageEdit
