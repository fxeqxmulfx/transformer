module

public import Transformer.CapriCenti.Stream
public import Transformer.CapriCenti.Checkerboard

/-!
# Overlapping windows in the typed Capri-Centi stream

Source: the native experiment README, “Checkerboard scheduling and overlapping tiles”. Both image axes use
the same integer window rule. Only newly owned sites enter the loss or sampler.
-/

@[expose] public section

namespace Transformer.CapriCenti.Raster

open Capri

structure Settings where
  overlap : Option ℕ := none
  rows : Option ℕ+ := none
  cols : Option ℕ+ := none
  deriving Inhabited

/-- With automatic counts, use the least number of windows fitting the configured
maximum side. Native explicit counts require distinct starts on each axis. -/
def axisCount (length side border : ℕ) (requested : Option ℕ+) : ℕ :=
  match requested with
  | some n => n
  | none => if length ≤ side then 1 else 1 + (length - side + (side - border - 1)) / (side - border)

/-- Start and exclusive stop. Automatic disjoint mode uses the archived padded last window. -/
def window (length side border : ℕ) (requested : Option ℕ+) (i : ℕ) : ℕ × ℕ :=
  let n := axisCount length side border requested
  let start j := if requested.isNone && border == 0 then j * side else j * (length - border) / n
  (start i, if i + 1 == n then length else start (i + 1) + border)

/-- Native window rule. Consecutive windows meet across precisely the configured border. -/
theorem window_seam (length side border i : ℕ) (requested : Option ℕ+)
    (next : i + 1 < axisCount length side border requested) :
    (window length side border requested i).2 =
      (window length side border requested (i + 1)).1 + border := by
  simp [window, Nat.ne_of_lt next]

example : (window 16 8 1 (some 2) 0).2 = (window 16 8 1 (some 2) 1).1 + 1 :=
  window_seam _ _ _ _ _ (by decide)

abbrev Address (h w channels : ℕ) := Fin h × Fin w × Fin channels
abbrev Site (h w channels : ℕ) := AxialPoint 2 × Address h w channels

structure Sites (h w channels : ℕ) where
  grid : AxialPoint 2
  known : List (Site h w channels)
  fresh : List (Site h w channels)

/-- Side of the common local coordinate frame, including any clipped edge slots. -/
def span (length side border : ℕ) (requested : Option ℕ+) : ℕ :=
  let n := axisCount length side border requested
  if requested.isNone && border == 0 then side
  else if n == 1 then length else border + (length - border + n - 1) / n

/-- Checkerboard order on the tile grid and on its common local pixel grid. The first window
visiting a physical address owns it. Later windows read it from the canvas. -/
def plan (h w channels th tw : ℕ) (cfg : Settings) : List (Sites h w channels) := Id.run do
  let border := cfg.overlap.getD (if min th tw > 1 then 1 else 0)
  let pixels := Checkerboard.order (span h th border cfg.rows) (span w tw border cfg.cols)
  let mut seen := Array.replicate (h * w) false
  let mut tiles := #[]
  for (ty, tx) in Checkerboard.order (axisCount h th border cfg.rows) (axisCount w tw border cfg.cols) do
    let (y₀, y₁) := window h th border cfg.rows ty
    let (x₀, x₁) := window w tw border cfg.cols tx
    let mut known := #[]
    let mut fresh := #[]
    for (dy, dx) in pixels do
      let y := y₀ + dy
      let x := x₀ + dx
      if y < y₁ && x < x₁ then
        if hy : y < h then
          if hx : x < w then
            let shared := seen[y * w + x]!
            for c in List.finRange channels do
              let site : Site h w channels := (#v[(dy : ℤ), (dx : ℤ)], ⟨y, hy⟩, ⟨x, hx⟩, c)
              if shared then known := known.push site else fresh := fresh.push site
            seen := seen.set! (y * w + x) true
    tiles := tiles.push ⟨#v[(ty : ℤ), (tx : ℤ)], known.toList, fresh.toList⟩
  return tiles.toList

/-- The last 2-by-2 window of a 3-by-3 grayscale raster sees three fixed neighbours.
Its only new pixel is the bottom left one. -/
example : (plan 3 3 1 2 2 {}).map (fun t => (t.known.length, t.fresh.length)) =
    [(0, 4), (1, 3), (3, 1), (3, 1)] := by decide

/-- At the lower left, both border arms and their shared corner already exist.
Only the lower-left pixel is sampled. Coordinates below are physical image addresses. -/
example :
    ((plan 3 3 1 2 2 {}).getLast?).map (fun t =>
      let addresses := fun (sites : List (Site 3 3 1)) =>
        sites.map fun p => (p.2.1.val, p.2.2.1.val)
      (addresses t.known, addresses t.fresh)) =
      some ([(1, 0), (2, 1), (1, 1)], [(2, 0)]) := by decide

variable {h w c : ℕ} {s : Shape}

def teacherTile (pixels : Address h w c → Fin 256) (sites : Sites h w c) : Stream.Tile :=
  let read (p : Site h w c) : Stream.Cell := (p.1, pixels p.2)
  ⟨sites.grid, sites.fresh.map read, sites.known.map read⟩

/-- One typed stream, global tile grid. On a 5×8 raster, these windows start at
pixel columns 0, 2 and 4. Their grid column offsets are 0, 1 and 2. -/
example (pixels : Address 5 8 1 → Fin 256) :
    ((plan 5 8 1 4 4 {rows := some 2, cols := some 3}).map (teacherTile pixels)).map Stream.Tile.grid =
      [#v[0, 0], #v[0, 2], #v[1, 1], #v[0, 1], #v[1, 0], #v[1, 2]] := by
  rfl

/-- One typed stream, image opening. If IMAGE occupies ordinal n, every planned
window's summary adds its row and column to the same new origin n+1. -/
theorem image_grid_positions {chars controls : ℕ} (stack : StackConfig) (weights : Weights s)
    (v : Stream.Tables s chars controls) (g : Stream.Context s) (opener : Fin controls)
    (pixels : Address h w c → Fin 256) (windows : List (Sites h w c)) :
    let n := g.past.length + 1
    let tiles := (windows.map (teacherTile pixels)).map Stream.Event.tile
    (Stream.run stack weights v g (.imageBegin opener :: tiles)).1.positions =
      g.positions ++ [Stream.globalPoint n] ++ windows.map (fun t => Stream.tilePoint (n + 1) t.grid) := by
  change (Stream.run stack weights v (Stream.advance stack weights v g (.imageBegin opener)).1
    ((windows.map (teacherTile pixels)).map Stream.Event.tile)).1.positions = _
  rw [Stream.run_tile_grid]
  simp [Stream.advance, Stream.globalTokenStep, Stream.tokenStep, Stream.push,
    Stream.Context.openImage, Stream.Context.positions, List.map_map, Function.comp_def, teacherTile]

/-- Scatter only newly emitted bytes into the persistent image. -/
def writeFresh (canvas : Address h w c → Fin 256) :
    List (Site h w c) → List Stream.Cell → Address h w c → Fin 256
  | p :: ps, b :: bs => writeFresh (Function.update canvas p.2 b.2) ps bs
  | _, _ => canvas

/-- Overlapping tiles, fixed border. Sampling any list of bytes preserves the
canvas at every address outside the new part of the window. -/
theorem writeFresh_preserves (sites : List (Site h w c)) (pixels : List Stream.Cell)
    (canvas : Address h w c → Fin 256) (address : Address h w c)
    (outside : address ∉ sites.map Prod.snd) :
    writeFresh canvas sites pixels address = canvas address := by
  induction sites generalizing pixels canvas with
  | nil => cases pixels <;> rfl
  | cons p ps ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at outside
    cases pixels with
    | nil => rfl
    | cons b bs =>
      change writeFresh (Function.update canvas p.2 b.2) ps bs address = canvas address
      rw [ih _ _ outside.2, Function.update_of_ne outside.1]

example (canvas : Address 1 2 1 → Fin 256) (b : Stream.Cell) :
    writeFresh canvas [(#v[0, 1], (0, 1, 0))] [b] (0, 0, 0) = canvas (0, 0, 0) :=
  writeFresh_preserves _ _ _ _ (by decide)

/-- Native sample_tile. Read the border from the current canvas, then call the selector
once per RGB channel byte or once per digit on each grayscale plane. -/
noncomputable def drawTile (enc : Stream.Encoding) (stack : StackConfig) (weights : Weights s)
    (bytes : Fin 256 → Row s ℝ) (choose : Stream.Encoding.Chooser s enc)
    (state : Stream.Context s × (Address h w c → Fin 256)) (t : Sites h w c) :=
  let (g, canvas) := state
  let start := Stream.conditionBorder enc bytes g (t.known.map fun (p : Site h w c) => (p.1, canvas p.2))
  let fresh := t.fresh
  let (emitted, lastCtx, _) := Stream.drawFresh enc stack weights bytes
    (g.past.length + 1) choose start (fresh.map Prod.fst)
  let filled := writeFresh canvas fresh emitted
  (Stream.commitTile stack weights g t.grid lastCtx, filled)

/-- Interpret the configured schedule in the same order for each new image. -/
noncomputable def drawImage (th tw : ℕ) (cfg : Settings) (stack : StackConfig) (weights : Weights s)
    (bytes : Fin 256 → Row s ℝ) (choose : Stream.Encoding.Chooser s (if c = 3 then .rgbBytes else .grayPlanes))
    (g : Stream.Context s) : Stream.Context s × (Address h w c → Fin 256) :=
  (plan h w c th tw cfg).foldl (drawTile _ stack weights bytes choose) (g.openImage, fun _ => 0)

end Transformer.CapriCenti.Raster
