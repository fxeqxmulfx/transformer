module

public import Mathlib.Data.PNat.Basic
public import Mathlib.Probability.Distributions.Gaussian.Real
public import Transformer.Rotate90.Scale.Trace
public import Transformer.Rotate90.SiLU.FirstHit

/-!
# capri-mini

Source: `experiments/rotate90_analytic/README.md`, “capri-mini” and
“capri-mini initialization sweep”, with the ReLU stack kernel
`src/stacks/program.rs` and initializer `src/data.rs` of the experiment.
The forward pass is specified in real arithmetic. The finite product
measure gives the independent Gaussian design law. The seeded map uses
the real-arithmetic SplitMix64 and Box–Muller specification shared with
`Rotate90.SiLU`, with the width, variance and offsets of the ReLU stack.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Landscape.Neural MeasureTheory ProbabilityTheory
open scoped NNReal

/-- The tied vocabulary for division modulo 97. -/
abbrev Token := Fin 97

/-- Sixteen adjacent real pairs give the W32 residual width. -/
abbrev Channel := Channels (Fin 16)

/-- Coordinates of the tied table and of each independent, square FFN matrix. -/
abbrev Coordinate (depth : ℕ+) :=
  (Token × Channel) ⊕ (Fin depth × Channel × Channel)

/-- The parameters at a positive depth, expressed in scalar coordinates. -/
abbrev Weights (depth : ℕ+) := Coordinate depth → ℝ

/-- All input rows and class rows use the same table. -/
def embedding {depth : ℕ+} (w : Weights depth) (q : Token) (i : Channel) : ℝ :=
  w (.inl (q, i))

/-- A matrix in input-major, output-minor order, as in row-vector multiplication. -/
def blockMatrix {depth : ℕ+} (w : Weights depth) (layer : Fin depth)
    (i j : Channel) : ℝ :=
  w (.inr (layer, i, j))

/-- The fixed RMSNorm epsilon in the capri-mini forward pass. -/
noncomputable def epsilon : ℝ := 1 / 100000

/-- The common residual-write multiplier at positive depth. -/
noncomputable def residualGain (depth : ℕ+) : ℝ :=
  1 / Real.sqrt (2 * ((depth : ℕ) : ℝ))

/-- The three within-block RMSNorm sites of mask 28 and the final
hidden-state RMSNorm that makes mask 92. -/
noncomputable def hidden {depth : ℕ+} (w : Weights depth) (a b : Token) : Channel → ℝ :=
  rmsNorm epsilon
    (Scale.stack epsilon (residualGain depth) (List.ofFn (blockMatrix w))
      (tiedInput (embedding w) a b))

/-- The real dot product with the raw class row of the tied embedding table. -/
noncomputable def logit {depth : ℕ+} (w : Weights depth) (a b q : Token) : ℝ :=
  tiedReadout (embedding w) (hidden w a b) q

/-- Variance `1/32` for embedding coordinates and He normal variance
`2/32` for every FFN coefficient, with standard deviation `1/4`
since each layer has fan-in 32. -/
noncomputable def initialVariance {depth : ℕ+} : Coordinate depth → ℝ≥0
  | .inl _ => 1 / 32
  | .inr _ => 2 / 32

/-- The Gaussian design law chooses each scalar independently with mean zero. -/
noncomputable def initializationLaw (depth : ℕ+) : Measure (Weights depth) :=
  Measure.pi fun i => gaussianReal 0 (initialVariance i)

/-- Each coordinate of the Gaussian initialization has its specified marginal. -/
theorem initializationLaw_map_eval (depth : ℕ+) (i : Coordinate depth) :
    (initializationLaw depth).map (Function.eval i) = gaussianReal 0 (initialVariance i) := by
  rw [initializationLaw, Measure.pi_map_eval]
  simp

/-- The zero-based position of a real coordinate in its adjacent-pair layout. -/
def channelOffset (i : Channel) : ℕ := 2 * i.1.val + i.2.val

/-- The seeded initializer consumes the embedding table first, then the
FFN matrices in layer order, with each matrix in row-major order. -/
def coordinateOffset {depth : ℕ+} : Coordinate depth → ℕ
  | .inl (q, i) => q.val * 32 + channelOffset i
  | .inr (layer, i, j) =>
    97 * 32 + layer.val * (32 * 32) + channelOffset i * 32 + channelOffset j

/-- Real-arithmetic seeded weights using the lab's Box–Muller stream. -/
noncomputable def initialWeights (depth : ℕ+) (seed : UInt32) : Weights depth :=
  fun i => SiLU.normalEntry (SiLU.weightSeed seed) (coordinateOffset i) (initialVariance i)

example : coordinateOffset (.inl (96, (15, 1)) : Coordinate 256) = 3103 := by decide

example : coordinateOffset (.inr (0, (0, 0), (0, 0)) : Coordinate 256) = 3104 := by decide

example : coordinateOffset (.inr (255, (15, 1), (15, 1)) : Coordinate 256) = 265247 :=
  by decide

end Transformer.Rotate90.CapriMini
