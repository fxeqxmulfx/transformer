module

public import Transformer.CapriCenti.Planes
public import Transformer.Landscape.Neural.Loss

/-!
# Capri-Centi's typed stream and contextual tiles

Source: `experiments/capri_centi_image_recognize/README.md`, “One typed stream”.
A tile forks the prefix and contributes one normalized row. RGB visits each channel byte
once. Grayscale reads the high plane followed by the low plane.
Summary positions add the grid offsets to the prefix length captured after IMAGE.
Local pixel offsets use the length at tile entry. Text and controls use their ordinal
on both axes. List order determines causal visibility.
-/

@[expose] public section

namespace Transformer.CapriCenti.Stream

open Capri
open Landscape.Neural (rmsNorm crossEntropy)

variable {s : Shape}

abbrev Entry (s : Shape) := AxialPoint 2 × Row s ℝ

/-- A nonempty prefix split at its last row, which supplies the next prediction. -/
structure Context (s : Shape) where
  past : List (Entry s)
  last : Entry s
  imageOrigin : ℕ

/-- Snapshot the prefix length immediately after the image opener. -/
def Context.openImage (g : Context s) : Context s := { g with imageOrigin := g.past.length + 1 }

def push (g : Context s) (e : Entry s) : Context s := ⟨g.past ++ [g.last], e, g.imageOrigin⟩

/-- Text and control rows use their causal ordinal on both rotary axes. -/
def globalPoint (i : ℕ) : AxialPoint 2 := #v[(i : ℤ), (i : ℤ)]

/-- An IMAGE opener alone occupies row zero, so its image has origin one. -/
def seedImage (row : Row s ℝ) : Context s := ⟨[], (globalPoint 0, row), 1⟩

/-- Translate a 2D offset on both axes. The caller fixes the origin at image or tile entry. -/
def tilePoint (n : ℕ) (p : AxialPoint 2) : AxialPoint 2 :=
  #v[(n : ℤ) + p.get 0, (n : ℤ) + p.get 1]

/-- At local pixel (0,0) all bands use the prefix length at tile entry. -/
theorem tilePoint_origin (n : ℕ) : tilePoint n #v[0, 0] = globalPoint n := by
  change #v[(n : ℤ) + 0, (n : ℤ) + 0] = globalPoint n
  simp [globalPoint]

/-- Translating the tile preserves the relative rotary displacement on either axis. -/
theorem tilePoint_sub (n : ℕ) (a b : AxialPoint 2) (axis : Fin 2) :
    (tilePoint n a).get axis - (tilePoint n b).get axis = a.get axis - b.get axis := by
  fin_cases axis
  · change ((n : ℤ) + a.get 0) - (n + b.get 0) = a.get 0 - b.get 0
    omega
  · change ((n : ℤ) + a.get 1) - (n + b.get 1) = a.get 1 - b.get 1
    omega

def pushGlobal (g : Context s) (row : Row s ℝ) : Context s :=
  push g (globalPoint (g.past.length + 1), row)

noncomputable def hidden (stack : StackConfig) (w : Weights s) (g : Context s) : Row s ℝ :=
  let atRow := fun i : ℕ => g.past[i]?.getD g.last
  lastHiddenWith (pairedBaseFrequency s) rowEps rowEps stack w g.past.length (fun i => (atRow i).1) (fun i => (atRow i).2)

inductive Encoding where
  | rgbBytes | grayPlanes

/-- The supplied raw rows may be separate parameter tables or slices of a shared table. -/
structure Tables (s : Shape) (chars controls : ℕ) where
  encoding : Encoding
  bytes : Fin 256 → Row s ℝ
  text : Fin chars → Row s ℝ
  control : Fin controls → Row s ℝ

noncomputable def logits {n : ℕ} (h : Row s ℝ) (table : Fin n → Row s ℝ) (i : Fin n) : ℝ :=
  dot realOps h (rmsNorm rowEps (table i))

abbrev Cell := Planes.Cell

/-- Process a supplied payload or control at the predecessor and append its normalized row. -/
noncomputable def tokenStep {n : ℕ} (stack : StackConfig) (w : Weights s)
    (table : Fin n → Row s ℝ) (g : Context s) (p : AxialPoint 2) (v : Fin n) : Context s × ℝ :=
  (push g (p, rmsNorm rowEps (table v)), crossEntropy (logits (hidden stack w g) table) v)

noncomputable def globalTokenStep {n : ℕ} (stack : StackConfig) (w : Weights s) (table : Fin n → Row s ℝ)
    (g : Context s) (id : Fin n) : Context s × ℝ :=
  tokenStep stack w table g (globalPoint (g.past.length + 1)) id

/-- Two passes through a tile. Both phases use the same spatial origin and separate tied rows. -/
noncomputable def tileStep (stack : StackConfig) (w : Weights s) (bytes : Fin 256 → Row s ℝ)
    (origin : ℕ) (phase : Planes.Phase) (localCtx : Context s) (c : Planes.Digit) : Context s × ℝ :=
  tokenStep stack w (fun d => bytes (Planes.rowId phase d)) localCtx (tilePoint origin c.1) c.2

/-- RGB input and output share the same 256 rows across channels. -/
noncomputable def byteStep (stack : StackConfig) (w : Weights s) (bytes : Fin 256 → Row s ℝ)
    (origin : ℕ) (g : Context s) (c : Cell) : Context s × ℝ :=
  tokenStep stack w bytes g (tilePoint origin c.1) c.2

/-- Read supplied border values before scoring the first fresh site. -/
noncomputable def conditionBorder (enc : Encoding) (bytes : Fin 256 → Row s ℝ) (g : Context s)
    (known : List Cell) : Context s :=
  let append := fun (ctx : Context s) (c : Cell) =>
    push ctx (tilePoint (g.past.length + 1) c.1, rmsNorm rowEps (bytes c.2))
  match enc with
  | .rgbBytes => known.foldl append g
  | .grayPlanes =>
    let plane := fun (ctx : Context s) (p : Planes.Phase) =>
      (Planes.plane p known).foldl (fun acc c => append acc (c.1, Planes.rowId p c.2)) ctx
    plane (plane g .coarse) .fine

abbrev Encoding.Chooser (s : Shape) : Encoding → Type
  | .rgbBytes => Context s → AxialPoint 2 → Fin 256
  | .grayPlanes => Planes.Phase → Context s → AxialPoint 2 → Fin 16

noncomputable def readFresh (enc : Encoding) (stack : StackConfig) (w : Weights s)
    (bytes : Fin 256 → Row s ℝ) (origin : ℕ) : Context s → List Cell → Context s × List ℝ :=
  match enc with
  | .rgbBytes => Planes.readPass (byteStep stack w bytes origin)
  | .grayPlanes => Planes.read (tileStep stack w bytes origin)

noncomputable def drawFresh (enc : Encoding) (stack : StackConfig) (w : Weights s)
    (bytes : Fin 256 → Row s ℝ) (origin : ℕ) : Encoding.Chooser s enc →
      Context s → List (AxialPoint 2) → List Cell × Context s × List ℝ :=
  match enc with
  | .rgbBytes => Planes.drawPass (byteStep stack w bytes origin)
  | .grayPlanes => Planes.draw (tileStep stack w bytes origin)

/-- Native tile replay with a supplied border reproduces every training loss and the summary state
for both the single-pass RGB and two-pass grayscale schedules. -/
theorem anchored_replay (enc : Encoding) (stack : StackConfig) (w : Weights s) (bytes : Fin 256 → Row s ℝ)
    (choose : Encoding.Chooser s enc) (g : Context s) (known : List Cell) (offsets : List (AxialPoint 2)) :
    let origin := g.past.length + 1
    let start := conditionBorder enc bytes g known
    let emitted := drawFresh enc stack w bytes origin choose start offsets
    readFresh enc stack w bytes origin start emitted.1 = emitted.2 := by
  cases enc with
  | rgbBytes => exact (Planes.pass_replay _ choose _ offsets).1
  | grayPlanes => exact Planes.generated_replay _ choose _ offsets

/-- Commit the final local state at the image origin plus grid coordinates, consuming one global row. -/
noncomputable def commitTile (stack : StackConfig) (w : Weights s) (g : Context s)
    (grid : AxialPoint 2) (last : Context s) : Context s :=
  push g (tilePoint g.imageOrigin grid, rmsNorm rowEps (hidden stack w last))

/-- A nonempty tile with a zero-based position in the current image's window grid. -/
structure Tile where
  grid : AxialPoint 2
  first : Cell
  rest : List Cell
  known : List Cell

inductive Event (chars controls : ℕ) where
  | text (id : Fin chars)
  | payload (kind : Fin controls) (id : Fin chars)
  | control (id : Fin controls)
  | imageBegin (id : Fin controls)
  | tile (t : Tile)

variable {chars controls : ℕ}

noncomputable def advance (stack : StackConfig) (w : Weights s) (v : Tables s chars controls)
    (g : Context s) : Event chars controls → Context s × List ℝ
  | .text id =>
    let (next, loss) := globalTokenStep stack w v.text g id
    (next, [loss])
  | .payload kind id =>
    let (next, loss) := globalTokenStep stack w v.text g id
    (next, [crossEntropy (logits (hidden stack w g) v.control) kind, loss])
  | .control id =>
    let (next, loss) := globalTokenStep stack w v.control g id
    (next, [loss])
  | .imageBegin id =>
    let (next, loss) := globalTokenStep stack w v.control g id
    (next.openImage, [loss])
  | .tile t =>
    let start := conditionBorder v.encoding v.bytes g t.known
    let (last, losses) := readFresh v.encoding stack w v.bytes (g.past.length + 1) start (t.first :: t.rest)
    (commitTile stack w g t.grid last, losses)

/-- One typed stream, global tile grid. Every event preserves the causal prefix.
Tile positions translate the grid by the saved image origin. Text and controls use the next ordinal. -/
theorem advance_global (stack : StackConfig) (w : Weights s) (v : Tables s chars controls)
    (g : Context s) (event : Event chars controls) :
    (advance stack w v g event).1.past = g.past ++ [g.last] ∧
      (advance stack w v g event).1.last.1 =
        (match event with
         | .tile t => tilePoint g.imageOrigin t.grid
         | _ => globalPoint (g.past.length + 1)) := by
  cases event <;> exact ⟨rfl, rfl⟩

/-- Interpret any interleaving of text, controls and tiles from an existing global prefix. -/
noncomputable def run (stack : StackConfig) (w : Weights s) (v : Tables s chars controls) :
    Context s → List (Event chars controls) → Context s × List ℝ
  | g, [] => (g, [])
  | g, e :: es =>
    let (next, here) := advance stack w v g e
    let (last, later) := run stack w v next es
    (last, here ++ later)

/-- The rotary position of each visible global row, in causal order. -/
def Context.positions (g : Context s) : List (AxialPoint 2) := g.past.map Prod.fst ++ [g.last.1]

/-- One typed stream, global tile grid. All window positions share the offset captured at IMAGE. -/
theorem run_tile_grid (stack : StackConfig) (w : Weights s) (v : Tables s chars controls)
    (g : Context s) (tiles : List Tile) :
    (run stack w v g (tiles.map Event.tile)).1.positions = g.positions ++ tiles.map (fun t => tilePoint g.imageOrigin t.grid) := by
  induction tiles generalizing g with
  | nil => simp [run]
  | cons t ts ih =>
    change (run stack w v (advance stack w v g (.tile t)).1 (ts.map Event.tile)).1.positions = _
    rw [ih]
    obtain ⟨past, point⟩ := advance_global stack w v g (.tile t)
    have origin : (advance stack w v g (.tile t)).1.imageOrigin = g.imageOrigin := rfl
    simp [Context.positions, past, point, origin]

/-- One typed stream, global context. Each tile or delimiter contributes one persistent row. -/
theorem run_length (stack : StackConfig) (w : Weights s) (v : Tables s chars controls)
    (g : Context s) (es : List (Event chars controls)) :
    (run stack w v g es).1.past.length = g.past.length + es.length := by
  induction es generalizing g with
  | nil => simp [run]
  | cons e es ih =>
    change (run stack w v (advance stack w v g e).1 es).1.past.length = _
    rw [ih, (advance_global stack w v g e).1]
    simp
    omega

end Transformer.CapriCenti.Stream
