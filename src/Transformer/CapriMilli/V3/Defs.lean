module

public import Transformer.Capri.Defs
public import Transformer.Landscape.Neural.Residual
public import Mathlib.Analysis.SpecialFunctions.Sigmoid

/-!
# Capri-Milli v3: the network

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, the float64 model
against which the program is checked, with `Config` and `Layout` of
`experiments/capri_milli_v2/capri_milli_v2.cu`. The arithmetic here is real.

The `L` blocks of Capri-Milli v2 run `R` times over with the same weights. A token is looked up in
a table of RMS-normalized rows, and the same rows read the answer off (`logits`). A block adds
two writes to every position, of causal attention and of the feed-forward network. Each write is
RMS-normalized after its last matrix and scaled by `γ = 1 / √(2 L R)` (`writeScale`). The queries
and keys of a head are RMS-normalized and turned by LeRoPE, whose offsets all blocks share; the
scores carry SSMax's factor `ln (t + e)`, a learned gain and `1 / √(head width)`. The activation
is `f(x) = c tanh(x / c) σ(x)` for a bound `c`, `6` in the program as it stands and
`6.07676355567` in the recorded runs, so `c` is an argument here.

A row of the stream has the channels `(head, side, band)` of `Capri.Channel`: the program's channel
`head · headWidth + side · bands + band`. A matrix entry is indexed by its input, then its
output, as in `dense`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Band Channel Head HeadChannel Inner Layer Row Token qkEps rowEps ssmaxRowLog)
open Landscape.Neural (dense rmsNorm tiedReadout)

/-- The dimensions of the program's `LoopedConfig`: those of Capri (vocabulary, heads, bands of a
head, blocks, window, units of the feed-forward network) and the number `R` of passes. -/
structure Shape extends Capri.Shape where
  passes : ℕ+

-- The derived Fintype synthesizes a sum over all parameter groups.
set_option synthInstance.maxSize 512 in
/-- The trained numbers, one constructor for each part of the program's `Layout`. The program keeps
the queries (role `0`), keys (`1`) and values (`2`) of a block in one matrix of three times the
width. -/
inductive Coordinate (shape : Shape)
  | table (token : Token shape.toShape) (channel : Channel shape.toShape)
  | projection (block : Layer shape.toShape) (role : Fin 3) (input output : Channel shape.toShape)
  | out (block : Layer shape.toShape) (input output : Channel shape.toShape)
  | up (block : Layer shape.toShape) (input : Channel shape.toShape) (output : Inner shape.toShape)
  | down (block : Layer shape.toShape) (input : Inner shape.toShape)
      (output : Channel shape.toShape)
  | offset (band : Band shape.toShape)
  | gain (block : Layer shape.toShape) (head : Head shape.toShape)
  deriving DecidableEq, Fintype

/-- A checkpoint as a function of the coordinates. -/
abbrev Weights (shape : Shape) := Coordinate shape → ℝ

/-- `--activation bounded-silu`: `f(x) = c tanh(x / c) sigmoid(x)`. -/
noncomputable def boundedSilu (activationBound value : ℝ) : ℝ :=
  activationBound * Real.tanh (value / activationBound) * Real.sigmoid value

/-- `write_scale`: `γ = 1 / √(2 L R)`, for `L` blocks and `R` passes. -/
noncomputable def writeScale (shape : Shape) : ℝ :=
  1 / √(2 * (shape.layers : ℕ) * (shape.passes : ℕ))

variable {shape : Shape}

/-- The RMS-normalized row of the table, for the lookup and for the readout. -/
noncomputable def tableRow (weights : Weights shape) (token : Token shape.toShape) :
    Row shape.toShape ℝ :=
  rmsNorm rowEps fun channel => weights (.table token channel)

/-- The queries, keys or values of a block, by the role `0`, `1` or `2`. -/
noncomputable def projected (weights : Weights shape) (block : Layer shape.toShape) (role : Fin 3)
    (row : Row shape.toShape ℝ) : Row shape.toShape ℝ :=
  dense (fun input output => weights (.projection block role input output)) row

/-- The angle of a band at a position: `t · 10000 ^ (-2 band / headWidth) · exp(offset band)`. -/
noncomputable def turnAngle (weights : Weights shape) (position : ℕ) (band : Band shape.toShape) :
    ℝ :=
  position * (10000 : ℝ) ^ (-2 * (band.val : ℝ) / shape.headWidth) *
    Real.exp (weights (.offset band))

/-- The query (role `0`) or key (role `1`) of a head at a position: RMS-normalized over the head
with `ε = 2⁻²³`, then turned, band `b` with band `b + bands`. -/
noncomputable def turnedHead (weights : Weights shape) (block : Layer shape.toShape) (role : Fin 3)
    (head : Head shape.toShape) (position : ℕ) (row : Row shape.toShape ℝ) :
    HeadChannel shape.toShape → ℝ :=
  let part := rmsNorm qkEps fun channel => projected weights block role row (head, channel)
  fun (side, band) =>
    let angle := turnAngle weights position band
    if side = 0 then part (0, band) * Real.cos angle - part (1, band) * Real.sin angle
    else part (1, band) * Real.cos angle + part (0, band) * Real.sin angle

/-- The score of a key `key ≤ position` for the query of `position`:
`gain · ln(position + e) / √headWidth · ⟨query, key⟩`. -/
noncomputable def score (weights : Weights shape) (block : Layer shape.toShape)
    (head : Head shape.toShape) (position : ℕ)
    (visible : Fin (position + 1) → Row shape.toShape ℝ) (key : Fin (position + 1)) : ℝ :=
  weights (.gain block head) * ssmaxRowLog position / √shape.headWidth *
    ∑ channel, turnedHead weights block 0 head position (visible (Fin.last position)) channel *
      turnedHead weights block 1 head key (visible key) channel

/-- The softmax of the scores over the positions up to the query's. -/
noncomputable def attentionWeight (weights : Weights shape) (block : Layer shape.toShape)
    (head : Head shape.toShape) (position : ℕ)
    (visible : Fin (position + 1) → Row shape.toShape ℝ) (key : Fin (position + 1)) : ℝ :=
  Real.exp (score weights block head position visible key) /
    ∑ other, Real.exp (score weights block head position visible other)

/-- The values of the visible positions, mixed by the weights of each head. -/
noncomputable def mixedValues (weights : Weights shape) (block : Layer shape.toShape)
    (position : ℕ) (visible : Fin (position + 1) → Row shape.toShape ℝ) : Row shape.toShape ℝ :=
  fun (head, channel) => ∑ key, attentionWeight weights block head position visible key *
    projected weights block 2 (visible key) (head, channel)

/-- The normalized write of attention, `rms(Out · mixed)`. -/
noncomputable def attentionWrite (weights : Weights shape) (block : Layer shape.toShape)
    (position : ℕ) (visible : Fin (position + 1) → Row shape.toShape ℝ) : Row shape.toShape ℝ :=
  rmsNorm rowEps (dense (fun input output => weights (.out block input output))
    (mixedValues weights block position visible))

/-- The normalized write of the feed-forward network, `rms(Down · f(Up · row))`. -/
noncomputable def feedForwardWrite (activationBound : ℝ) (weights : Weights shape)
    (block : Layer shape.toShape) (row : Row shape.toShape ℝ) : Row shape.toShape ℝ :=
  rmsNorm rowEps (dense (fun input output => weights (.down block input output)) fun unit =>
    boundedSilu activationBound (dense (fun input output => weights (.up block input output)) row
      unit))

variable {length : ℕ}

/-- `add_write`: the row plus `γ` times the write. -/
noncomputable def addScaled (shape : Shape) (row write : Row shape.toShape ℝ) :
    Row shape.toShape ℝ :=
  fun channel => row channel + writeScale shape * write channel

/-- The stream after the attention of a block, which reads the rows that the block received. -/
noncomputable def afterAttention (weights : Weights shape) (block : Layer shape.toShape)
    (rows : Fin length → Row shape.toShape ℝ) (position : Fin length) : Row shape.toShape ℝ :=
  addScaled shape (rows position)
    (attentionWrite weights block position fun key => rows (key.castLE position.isLt))

/-- The stream after a block. -/
noncomputable def visit (activationBound : ℝ) (weights : Weights shape)
    (block : Layer shape.toShape) (rows : Fin length → Row shape.toShape ℝ)
    (position : Fin length) : Row shape.toShape ℝ :=
  addScaled shape (afterAttention weights block rows position)
    (feedForwardWrite activationBound weights block (afterAttention weights block rows position))

/-- One pass: the blocks `0, …, L - 1` in order. -/
noncomputable def pass (activationBound : ℝ) (weights : Weights shape)
    (rows : Fin length → Row shape.toShape ℝ) : Fin length → Row shape.toShape ℝ :=
  (List.finRange (shape.layers : ℕ)).foldl
    (fun current block => visit activationBound weights block current) rows

/-- The stream of a window of tokens after `R` passes. -/
noncomputable def hidden (activationBound : ℝ) (weights : Weights shape)
    (tokens : Fin length → Token shape.toShape) : Fin length → Row shape.toShape ℝ :=
  (pass activationBound weights)^[(shape.passes : ℕ)] fun position =>
    tableRow weights (tokens position)

/-- The logit of `answer` at `position`: the stream's row times the normalized row of the table. -/
noncomputable def logits (activationBound : ℝ) (weights : Weights shape)
    (tokens : Fin length → Token shape.toShape) (position : Fin length)
    (answer : Token shape.toShape) : ℝ :=
  tiedReadout (tableRow weights) (hidden activationBound weights tokens position) answer

end Transformer.CapriMilli.V3
