module

public import Transformer.CapriMilli.V7.Writers

/-!
# The four-head block of Capri-Milli v7

Real-arithmetic reading of `model.rs` (`heads`, `attention`, `layer`) and
`kernels/attention.kernite`, `rows.kernite` in `experiments/capri_milli_v7/src`.
The token read uses exactly the visible prefix. Real elementary functions
replace the approximate floating-point instructions and rounded constants.
-/

@[expose] public noncomputable section

namespace Transformer.CapriMilli.V7

open AttentionResiduals (attend)
open Landscape.Neural (rmsNorm)

abbrev Head := Vector 32
abbrev Projection := Columns 128 128

/-- The same sixteen frequency offsets are shared by all heads and layers. -/
abbrev Offsets := Vector 16

/-- The two halves of a head form sixteen rotary planes. The kernel's
frequency coefficient is the rounded value of −log(10000)/16. -/
def rotate (offsets : Offsets) (position : ℕ) (row : Head) : Head :=
  fun channel =>
    let band : Fin 16 := ⟨channel.val % 16, by omega⟩
    let frequency := Real.exp (offsets band - band.val * Real.log 10000 / 16)
    let angle := position * frequency
    let first := row ⟨band.val, by omega⟩
    let second := row ⟨band.val + 16, by omega⟩
    if channel.val < 16 then
      first * Real.cos angle - second * Real.sin angle
    else
      first * Real.sin angle + second * Real.cos angle

/-- Queries, keys and values all use the stabilizer 10⁻⁵ of `write`,
as `normalize_head` in `attention.kernite` does since 2026-12-29.
The position rotation below is applied only to queries and keys. -/
def headWrite (row : State) (head : Fin 4) : Head :=
  rmsNorm (1 / 100000) (fun channel : Fin 32 =>
    row ⟨32 * head.val + channel.val, by omega⟩)

/-- The head selector and lane are the quotient and remainder by 32. -/
def concatenate (heads : Fin 4 → Head) : State :=
  fun channel => heads ⟨channel.val / 32, by omega⟩ ⟨channel.val % 32, by omega⟩

/-- Read the normalized values with causal rotary attention. The natural
logarithm and learned gain set the comparison scale before softmax. -/
def tokenRead (offsets : Offsets) (gain : ℝ) (position : ℕ)
    (query : Head) (keys values : Fin (position + 1) → Head) : Head :=
  let rotated := rotate offsets position query
  let score := fun earlier : Fin (position + 1) =>
    gain * Real.log (position + Real.exp 1) *
      similarity rotated (rotate offsets earlier.val (keys earlier))
  attend score values

/-- Bounded SiLU from the forward branch of `activation` in `rows.kernite`. -/
def boundedSilu (value : ℝ) : ℝ :=
  6 * Real.tanh (value / 6) / (1 + Real.exp (-value))

/-- Six projections and the feed-forward depth query. The attention input
is supplied separately since layer one takes the embedding directly. -/
structure Layer where
  query : Projection
  key : Projection
  value : Projection
  output : Projection
  up : Projection
  down : Projection
  gains : Vector 4
  feedForwardQuery : State

/-- A single attention read after the three distinct feedback ports. -/
def Layer.head (layer : Layer) (offsets : Offsets) (mix : Mixing)
    (input : ℕ → State) (position : ℕ) (head : Fin 4) : Head :=
  let port := fun (role : Role) (matrix : Projection) (token : ℕ) =>
    headWrite (project matrix (mix token role (input token))) head
  tokenRead offsets (layer.gains head) position (port .query layer.query position)
    (fun earlier => port .key layer.key earlier.val)
    (fun earlier => port .value layer.value earlier.val)

/-- Out produces a new normalized source without normalizing the mixture. -/
def Layer.attentionWrite (layer : Layer) (offsets : Offsets) (mix : Mixing)
    (input : ℕ → State) (position : ℕ) : State :=
  write (project layer.output (concatenate (layer.head offsets mix input position)))

/-- The fourth port sits before Up. Only the output of Down is a depth write. -/
def Layer.feedForwardWrite (layer : Layer) (mix : Mixing)
    (position : ℕ) (input : State) : State :=
  let raised := project layer.up (mix position .feedForward input)
  write (project layer.down (fun channel => boundedSilu (raised channel)))

/-- The second branch sees the first write of its own layer.
Both normalized rows remain available individually. -/
def Layer.run {count : ℕ} (layer : Layer) (offsets : Offsets) (mix : Mixing)
    (past : ℕ → History count) (input : ℕ → State) (position : ℕ) : History (count + 2) :=
  let updated := (past position).append (layer.attentionWrite offsets mix input position)
  updated.append (layer.feedForwardWrite mix position (updated.readDepth layer.feedForwardQuery))

/-- Layers two through four each have a learned attention depth query. -/
structure ReaderLayer extends Layer where
  attentionQuery : State

def ReaderLayer.run {count : ℕ} (layer : ReaderLayer) (offsets : Offsets) (mix : Mixing)
    (past : ℕ → History count) : ℕ → History (count + 2) :=
  layer.toLayer.run offsets mix past (fun position => (past position).readDepth layer.attentionQuery)

end Transformer.CapriMilli.V7
