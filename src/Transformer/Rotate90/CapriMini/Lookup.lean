module

public import Mathlib.Data.List.MinMax
public import Transformer.Rotate90.CapriMini.LookupData
public import Transformer.Rotate90.CapriMini.Projected

/-!
# One lookup per middle pass in capri-mini

Sources are “N-Hop Lookup” in `stress_tests_for_gpt.md` and the capri-mini
“Middle-layer loop”. A pass reads one symbol from the table for that hop.
The first key is supplied by the question. Later keys come from the tied
classifier applied to the preceding pass's hidden row. The retrieved
embedding is a new input to the middle stack. The prelude, previous-pass
message and coda follow the capri-mini replay scheme.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Lookup

open Landscape.Neural

/-- Include the first and last layer around a nonempty middle stack. -/
def storedDepth (middleDepth : ℕ+) : ℕ+ := ⟨(middleDepth : ℕ) + 2, by omega⟩

/-- Use the original vocabulary order to resolve exact ties. -/
noncomputable def decode (scores : Token → ℝ) : Token := by
  classical
  exact ((List.finRange 97).argmax scores).getD 0

noncomputable def tiedLogits {pairs : ℕ+} (embedding : Token → Replay.Row pairs)
    (x : Replay.Row pairs) : Token → ℝ :=
  tiedReadout embedding (rmsNorm epsilon x)

variable {pairs depth : ℕ+}

/-- Insert the retrieved symbol once, then add the fixed previous-pass
message before each application of a middle block. -/
noncomputable def middle (embedding : Token → Replay.Row pairs)
    (block : Fin (depth : ℕ) → Replay.Row pairs → Replay.Row pairs)
    (prelude : Replay.Row pairs) (previous : Option (Replay.Row pairs))
    (value : Token) : Replay.Row pairs :=
  let gain := residualGain depth
  let input i := prelude i + gain * rotate90 (embedding value) i
  let message := previous.map (rmsNorm epsilon)
  (Replay.middleLayers depth).foldl (fun x layer =>
    block layer (match message with
      | none => x
      | some m => fun i => x i + gain * m i)) input

/-- The state after the pass with this zero-based index. Buffer the
previous result once and use its predicted key for the next table read. -/
noncomputable def passState (embedding : Token → Replay.Row pairs)
    (block : Fin (depth : ℕ) → Replay.Row pairs → Replay.Row pairs)
    (prelude : Replay.Row pairs) (start : Token) (read : Read) : ℕ → Replay.Row pairs
  | 0 => middle embedding block prelude none (read 0 start)
  | n + 1 =>
      let previous := passState embedding block prelude start read n
      let key := decode (tiedLogits embedding previous)
      middle embedding block prelude (some previous) (read (n + 1) key)

/-- The model sees only its initial key and the values returned by its
queries. The first and last block each run once. -/
noncomputable def logits (middleDepth : ℕ+) (embedding : Token → Replay.Row pairs)
    (block : Fin (storedDepth middleDepth : ℕ) → Replay.Row pairs → Replay.Row pairs)
    (start : Token) (read : Read) (passes : ℕ+) : Token → ℝ :=
  let depth := storedDepth middleDepth
  let first : Fin (depth : ℕ) := ⟨0, depth.pos⟩
  let last : Fin (depth : ℕ) := ⟨(depth : ℕ) - 1, by have := depth.pos; omega⟩
  let prelude := block first (embedding start)
  let core := passState embedding block prelude start read ((passes : ℕ) - 1)
  tiedLogits embedding (block last core)

/-- At one pass, the capri-mini N-Hop evaluator has identical logits for
tables that return the same value to its first query. -/
theorem logits_onePass_eq (middleDepth : ℕ+) (embedding : Token → Replay.Row pairs)
    (block : Fin (storedDepth middleDepth : ℕ) → Replay.Row pairs → Replay.Row pairs)
    (start : Token) (r1 r2 : Read) (h : r1 0 start = r2 0 start) :
    logits middleDepth embedding block start r1 1 =
      logits middleDepth embedding block start r2 1 := by
  simp [logits, passState, h]

/-- The original square mask-92 blocks with explicit table reads. -/
noncomputable def squareLogits (middleDepth : ℕ+)
    (w : Paired.Weights pairs (storedDepth middleDepth))
    (start : Token) (read : Read) (passes : ℕ+) : Token → ℝ :=
  logits middleDepth (Paired.embedding w)
    (fun j => Scale.block epsilon (residualGain (storedDepth middleDepth)) (Paired.blockMatrix w j))
    start read passes

/-- The same task with a separate inner FFN width. -/
noncomputable def projectedLogits {ffnWidth : ℕ+} (middleDepth : ℕ+)
    (w : Projected.Weights pairs ffnWidth (storedDepth middleDepth))
    (start : Token) (read : Read) (passes : ℕ+) : Token → ℝ :=
  logits middleDepth (Projected.embedding w)
    (fun j => Projected.block (residualGain (storedDepth middleDepth))
      (Projected.upMatrix w j) (Projected.downMatrix w j))
    start read passes

example (w : Paired.Weights 16 (storedDepth 1)) :
    squareLogits 1 w 0 (fun _ key => key + 1) 1 =
      squareLogits 1 w 0 (fun hop key => if hop = 0 then key + 1 else key + 2) 1 := by
  apply logits_onePass_eq
  decide

end Transformer.Rotate90.CapriMini.Lookup
