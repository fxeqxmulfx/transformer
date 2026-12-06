module

public import Transformer.CapriCenti.Blocks
public import Transformer.Landscape.Neural.Loss

/-!
# Capri-Centi's typed stream and contextual tiles

Source: `experiments/capri_centi_image_recognize/README.md`, “One typed stream”.
A global prefix is nonempty. A tile forks the whole prefix, scores each real
byte from its predecessor, then contributes exactly one normalized hidden row.
The closing delimiter is a separate global event. Four-axis positions travel
with the rows; the causal order is the order of the list.
-/

@[expose] public section

namespace Transformer.CapriCenti.Stream

open Capri
open Landscape.Neural (rmsNorm crossEntropy)

variable {s : Shape}

abbrev Entry (s : Shape) := AxialPoint 4 × Row s ℝ

/-- A nonempty prefix split at its last row, which supplies the next prediction. -/
structure Context (s : Shape) where
  past : List (Entry s)
  last : Entry s

def push (g : Context s) (e : Entry s) : Context s := ⟨g.past ++ [g.last], e⟩

noncomputable def hidden (passes : MiddlePasses) (w : Weights s) (g : Context s) : Row s ℝ :=
  let atRow := fun i : ℕ => g.past[i]?.getD g.last
  lastHidden passes w g.past.length (fun i => (atRow i).1) (fun i => (atRow i).2)

/-- The supplied raw rows may be separate parameter tables or slices of a shared table. -/
structure Tables (s : Shape) (chars controls : ℕ) where
  bytes : Fin 256 → Row s ℝ
  text : Fin chars → Row s ℝ
  control : Fin controls → Row s ℝ

noncomputable def logits {n : ℕ} (h : Row s ℝ) (table : Fin n → Row s ℝ) (i : Fin n) : ℝ :=
  dot realOps h (rmsNorm rowEps (table i))

abbrev Cell := AxialPoint 4 × Fin 256

/-- Process a supplied payload or control at the predecessor and append its normalized row. -/
noncomputable def tokenStep {n : ℕ} (passes : MiddlePasses) (w : Weights s)
    (table : Fin n → Row s ℝ) (g : Context s) (p : AxialPoint 4) (v : Fin n) : Context s × ℝ :=
  (push g (p, rmsNorm rowEps (table v)), crossEntropy (logits (hidden passes w g) table) v)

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
def generateCells (choose : Context s → AxialPoint 4 → Fin 256) :
    Context s → List (AxialPoint 4) → List Cell × Context s × List ℝ
  | g, [] => ([], g, [])
  | g, p :: ps =>
    let cell := (p, choose g p)
    let (next, loss) := step g cell
    let (cells, last, losses) := generateCells choose next ps
    (cell :: cells, last, loss :: losses)

/-- One typed stream, tile replay. Teacher forcing on the emitted bytes reproduces every
byte loss and the local state used to form the persistent tile embedding. -/
theorem generated_replay (choose : Context s → AxialPoint 4 → Fin 256) (g : Context s)
    (points : List (AxialPoint 4)) :
    readCells step g (generateCells step choose g points).1 =
      (generateCells step choose g points).2 := by
  induction points generalizing g with
  | nil => rfl
  | cons p ps ih =>
    simp only [generateCells, readCells]
    rw [ih]

end Tile

/-- A tile is nonempty. The final byte has already been scored when its row is read back. -/
structure Tile where
  point : AxialPoint 4
  first : Cell
  rest : List Cell

inductive Event (chars controls : ℕ) where
  | text (p : AxialPoint 4) (id : Fin chars)
  | payload (p : AxialPoint 4) (kind : Fin controls) (id : Fin chars)
  | control (p : AxialPoint 4) (id : Fin controls)
  | tile (t : Tile)

variable {chars controls : ℕ}

noncomputable def advance (passes : MiddlePasses) (w : Weights s) (v : Tables s chars controls)
    (g : Context s) : Event chars controls → Context s × List ℝ
  | .text p id =>
    let (next, loss) := tokenStep passes w v.text g p id
    (next, [loss])
  | .payload p kind id =>
    let (next, loss) := tokenStep passes w v.text g p id
    (next, [crossEntropy (logits (hidden passes w g) v.control) kind, loss])
  | .control p id =>
    let (next, loss) := tokenStep passes w v.control g p id
    (next, [loss])
  | .tile t =>
    let step := fun state (cell : Cell) => tokenStep passes w v.bytes state cell.1 cell.2
    let (last, losses) := readCells step g (t.first :: t.rest)
    (push g (t.point, rmsNorm rowEps (hidden passes w last)), losses)

/-- Interpret any interleaving of text, controls and tiles from an existing global prefix. -/
noncomputable def run (passes : MiddlePasses) (w : Weights s) (v : Tables s chars controls) :
    Context s → List (Event chars controls) → Context s × List ℝ
  | g, [] => (g, [])
  | g, e :: es =>
    let (next, here) := advance passes w v g e
    let (last, later) := run passes w v next es
    (last, here ++ later)

/-- One typed stream, global context. Every event persists one row, including a tile
of any physical size. Image closure occupies its own event. -/
theorem run_length (passes : MiddlePasses) (w : Weights s) (v : Tables s chars controls)
    (g : Context s) (es : List (Event chars controls)) :
    (run passes w v g es).1.past.length = g.past.length + es.length := by
  induction es generalizing g with
  | nil => simp [run]
  | cons e es ih =>
    change (run passes w v (advance passes w v g e).1 es).1.past.length = _
    rw [ih]
    cases e <;> simp [advance, tokenStep, push] <;> omega

end Transformer.CapriCenti.Stream
