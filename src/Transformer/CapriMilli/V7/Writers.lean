module

public import Transformer.InklingMini.Read

/-!
# Capri-Milli v7 — normalized writes, scaled reads and feedback

Field Notes, *Normalize on write, scale on read*, “What if the two arrows
live in a matrix?” and “Should the gate get to see that length?”.
Reference: `experiments/capri_milli_v7/src/model.rs`, `prepare_projections`,
`read` and `merge`, with `kernels/directions.kernite` and `gate.kernite`.
Rows and columns here are mathematical vectors. A projection is indexed
by input channel first, transposing the kernel's output-major storage.
-/

@[expose] public noncomputable section

namespace Transformer.CapriMilli.V7

open AttentionResiduals (attend)
open Landscape.Neural (rmsNorm)

abbrev Vector (width : ℕ) := Fin width → ℝ
abbrev State := Vector 128
abbrev Columns (inputs outputs : ℕ) := Fin inputs → Vector outputs

variable {width inputs outputs : ℕ}

/-- Euclidean normalization, including the zero-column convention of
`directions.kernite` since division by zero returns zero in Lean. -/
def direction (column : Vector outputs) : Vector outputs :=
  fun channel => column channel / Real.sqrt (∑ index, column index ^ 2)

/-- One contribution per input coordinate. A controller's output gain
multiplies this entire projection separately. -/
def project (columns : Columns inputs outputs) (input : Vector inputs) : Vector outputs :=
  fun channel => Real.sqrt ((outputs : ℝ) / inputs) *
    ∑ index, input index * direction (columns index) channel

/-- Tables, attention outputs and feed-forward outputs share this write
rule. The stabilizer in `rows.kernite` differs from the head stabilizer. -/
def write (row : State) : State := rmsNorm (1 / 100000) row

def similarity (query row : Vector width) : ℝ :=
  (∑ channel, query channel * row channel) / Real.sqrt width

/-- A positive prior acts both inside softmax and outside the average.
Rows are already normalized, including the embedding. -/
def read {Source : Type} [Fintype Source] (weights : Source → ℝ)
    (query : Vector width) (rows : Source → Vector width) : Vector width :=
  (∑ source, weights source) •
    attend (fun source => Real.log (weights source) + similarity query (rows source)) rows

/-- The embedding has a distinguished slot. The other slots store
individual writes, without an accumulated residual sum. -/
structure History (count : ℕ) where
  embedding : State
  writes : Fin count → State

variable {count : ℕ}

def History.append (history : History count) (row : State) : History (count + 1) :=
  ⟨history.embedding, Fin.snoc history.writes row⟩

def prior : Option (Fin count) → ℝ
  | none => 1
  | some _ => 1 / Real.sqrt 8

def History.sources (history : History count) : Option (Fin count) → State
  | none => history.embedding
  | some index => history.writes index

def History.readDepth (history : History count) (query : State) : State :=
  read prior query history.sources

/-- Only these four rows cross the pass boundary, in execution order. -/
abbrev Memory := Fin 4 → State

/-- Each of the four priors is one half. The implementation uses equal
scores up to a common offset, then doubles the mean in the gate kernel. -/
def message (query : State) (memory : Memory) : State :=
  (2 : ℝ) • attend (fun index => similarity query (memory index)) memory

inductive Role where
  | query
  | key
  | value
  | feedForward

/-- One of four controllers at each of the two shared layers. -/
structure Controller where
  memoryQuery : State
  narrow : Columns 256 64
  expand : Columns 64 256
  gain : ℝ

/-- The two direct inputs occupy consecutive halves of the bottleneck input. -/
def join (current previous : State) : Vector 256 :=
  fun index => if small : index.val < 128 then current ⟨index.val, small⟩
    else previous ⟨index.val - 128, by omega⟩

/-- Both halves of the expansion share one gain. In particular the second
term uses exactly the message supplied to the controller. -/
def Controller.mix (controller : Controller) (memory : Memory) (current : State) : State :=
  let previous := message controller.memoryQuery memory
  let hidden := project controller.narrow (join current previous)
  let expanded := project controller.expand hidden
  fun channel =>
    let forget := Real.tanh (controller.gain * expanded ⟨channel.val, by omega⟩)
    let admit := Real.tanh (controller.gain * expanded ⟨128 + channel.val, by omega⟩)
    (1 - forget) * current channel + admit * previous channel

/-- Each site can mix the current depth read differently for each role. -/
abbrev Mixing := ℕ → Role → State → State

abbrev Controllers := Role → Controller

/-- Absence of a preceding pass bypasses the controller altogether. -/
def mixing (controllers : Controllers) (previous : Option (ℕ → Memory)) : Mixing :=
  match previous with
  | none => fun _ _ current => current
  | some rows => fun position role => (controllers role).mix (rows position)

/-- Initialize each expansion gain to zero while retaining both matrices. -/
def close (controllers : Controllers) : Controllers :=
  fun role => { controllers role with gain := 0 }

end Transformer.CapriMilli.V7
