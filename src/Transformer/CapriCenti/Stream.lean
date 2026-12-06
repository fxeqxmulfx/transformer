module

public import Transformer.CapriCenti.Blocks
public import Transformer.Landscape.Neural.Loss

/-!
# Capri-Centi's typed stream and contextual tiles

Source: `experiments/capri_centi_image_recognize/README.md`, “One typed stream”.
A global prefix is nonempty. A tile forks the whole prefix, scores each real
byte from its predecessor, then contributes exactly one normalized hidden row.
The closing delimiter is a separate global event. Each global row uses its stream index on both rotary axes. Local bytes add their pixel offsets (y,x) to (N,N),
where N is the global prefix length at tile entry. List order determines causal visibility.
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

def push (g : Context s) (e : Entry s) : Context s := ⟨g.past ++ [g.last], e⟩

/-- All bands of global row i use the same one-dimensional position. -/
def globalPoint (i : ℕ) : AxialPoint 2 := #v[(i : ℤ), (i : ℤ)]

/-- Every local byte in a tile uses the same global origin, including repeated RGB positions. -/
def tilePoint (n : ℕ) (p : AxialPoint 2) : AxialPoint 2 :=
  #v[(n : ℤ) + p.get 0, (n : ℤ) + p.get 1]

/-- At local pixel (0,0) all bands have the phase of the next global row. -/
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

noncomputable def hidden (loops : ℕ+) (w : Weights s) (g : Context s) : Row s ℝ :=
  let atRow := fun i : ℕ => g.past[i]?.getD g.last
  lastHiddenWith (pairedBaseFrequency s) rowEps rowEps loops w g.past.length (fun i => (atRow i).1) (fun i => (atRow i).2)

/-- The supplied raw rows may be separate parameter tables or slices of a shared table. -/
structure Tables (s : Shape) (chars controls : ℕ) where
  bytes : Fin 256 → Row s ℝ
  text : Fin chars → Row s ℝ
  control : Fin controls → Row s ℝ

noncomputable def logits {n : ℕ} (h : Row s ℝ) (table : Fin n → Row s ℝ) (i : Fin n) : ℝ :=
  dot realOps h (rmsNorm rowEps (table i))

abbrev Cell := AxialPoint 2 × Fin 256

/-- Process a supplied payload or control at the predecessor and append its normalized row. -/
noncomputable def tokenStep {n : ℕ} (loops : ℕ+) (w : Weights s)
    (table : Fin n → Row s ℝ) (g : Context s) (p : AxialPoint 2) (v : Fin n) : Context s × ℝ :=
  (push g (p, rmsNorm rowEps (table v)), crossEntropy (logits (hidden loops w g) table) v)

noncomputable def globalTokenStep {n : ℕ} (loops : ℕ+) (w : Weights s) (table : Fin n → Row s ℝ)
    (g : Context s) (id : Fin n) : Context s × ℝ :=
  tokenStep loops w table g (globalPoint (g.past.length + 1)) id

section Tile

variable (step : Context s → Cell → Context s × ℝ)

/-- Teacher-forced scores in physical order. Padding is absent from the stream. -/
def readCells : Context s → List Cell → Context s × List ℝ
  | g, [] => (g, [])
  | g, c :: cs =>
    let (next, loss) := step g c
    let (last, losses) := readCells next cs
    (last, loss :: losses)

/-- Sample from the same causal state, retaining the actual tokens and their losses. -/
def generateCells (choose : Context s → AxialPoint 2 → Fin 256) :
    Context s → List (AxialPoint 2) → List Cell × Context s × List ℝ
  | g, [] => ([], g, [])
  | g, p :: ps =>
    let cell := (p, choose g p)
    let (next, loss) := step g cell
    let (cells, last, losses) := generateCells choose next ps
    (cell :: cells, last, loss :: losses)

/-- One typed stream, tile replay. Teacher forcing on the emitted bytes reproduces every
byte loss and the local state used to form the persistent tile embedding. -/
theorem generated_replay (choose : Context s → AxialPoint 2 → Fin 256) (g : Context s)
    (points : List (AxialPoint 2)) :
    readCells step g (generateCells step choose g points).1 =
      (generateCells step choose g points).2 := by
  induction points generalizing g with
  | nil => rfl
  | cons p ps ih =>
    simp only [generateCells, readCells]
    rw [ih]

end Tile

/-- Fix the rotary origin once when the tile opens. The local context grows at every byte. -/
noncomputable def tileByteStep (loops : ℕ+) (w : Weights s) (bytes : Fin 256 → Row s ℝ)
    (origin : ℕ) (localCtx : Context s) (cell : Cell) : Context s × ℝ :=
  tokenStep loops w bytes localCtx (tilePoint origin cell.1) cell.2

/-- One typed stream, overlapping tiles. Append all known border bytes at the original
tile origin before predicting the interior. These rows carry no local loss. -/
noncomputable def conditionBorder (bytes : Fin 256 → Row s ℝ) (g : Context s) (known : List Cell) :=
  known.foldl (fun ctx c => push ctx (tilePoint (g.past.length + 1) c.1, rmsNorm rowEps (bytes c.2))) g

/-- At the same anchored positions, replaying the emitted bytes reproduces the full
local context (including its final byte) and every byte's cross-entropy. -/
theorem anchored_replay (loops : ℕ+) (w : Weights s) (bytes : Fin 256 → Row s ℝ)
    (choose : Context s → AxialPoint 2 → Fin 256) (g : Context s) (known : List Cell) (offsets : List (AxialPoint 2)) :
    let step := tileByteStep loops w bytes (g.past.length + 1)
    let localCtx := conditionBorder bytes g known
    let emitted := generateCells step choose localCtx offsets
    readCells step localCtx emitted.1 = emitted.2 :=
  generated_replay _ choose _ offsets

/-- A tile is nonempty. The final byte has already been scored when its row is read back. -/
structure Tile where
  first : Cell
  rest : List Cell
  known : List Cell

inductive Event (chars controls : ℕ) where
  | text (id : Fin chars)
  | payload (kind : Fin controls) (id : Fin chars)
  | control (id : Fin controls)
  | tile (t : Tile)

variable {chars controls : ℕ}

noncomputable def advance (loops : ℕ+) (w : Weights s) (v : Tables s chars controls)
    (g : Context s) : Event chars controls → Context s × List ℝ
  | .text id =>
    let (next, loss) := globalTokenStep loops w v.text g id
    (next, [loss])
  | .payload kind id =>
    let (next, loss) := globalTokenStep loops w v.text g id
    (next, [crossEntropy (logits (hidden loops w g) v.control) kind, loss])
  | .control id =>
    let (next, loss) := globalTokenStep loops w v.control g id
    (next, [loss])
  | .tile t =>
    let step := tileByteStep loops w v.bytes (g.past.length + 1)
    let (last, losses) := readCells step (conditionBorder v.bytes g t.known) (t.first :: t.rest)
    (pushGlobal g (rmsNorm rowEps (hidden loops w last)), losses)

/-- Typed stream, global indexing. Text, controls, payloads and completed tiles
all preserve the entire earlier prefix and take the next ordinary 1D position. -/
theorem advance_global (loops : ℕ+) (w : Weights s) (v : Tables s chars controls)
    (g : Context s) (event : Event chars controls) :
    (advance loops w v g event).1.past = g.past ++ [g.last] ∧
      (advance loops w v g event).1.last.1 = globalPoint (g.past.length + 1) := by
  cases event <;> exact ⟨rfl, rfl⟩

/-- Interpret any interleaving of text, controls and tiles from an existing global prefix. -/
noncomputable def run (loops : ℕ+) (w : Weights s) (v : Tables s chars controls) :
    Context s → List (Event chars controls) → Context s × List ℝ
  | g, [] => (g, [])
  | g, e :: es =>
    let (next, here) := advance loops w v g e
    let (last, later) := run loops w v next es
    (last, here ++ later)

/-- One typed stream, global context. Every event persists one row, including a tile
of any physical size. Image closure occupies its own event. -/
theorem run_length (loops : ℕ+) (w : Weights s) (v : Tables s chars controls)
    (g : Context s) (es : List (Event chars controls)) :
    (run loops w v g es).1.past.length = g.past.length + es.length := by
  induction es generalizing g with
  | nil => simp [run]
  | cons e es ih =>
    change (run loops w v (advance loops w v g e).1 es).1.past.length = _
    rw [ih]
    cases e <;> simp [advance, globalTokenStep, tokenStep, pushGlobal, push] <;> omega

end Transformer.CapriCenti.Stream
