module

public import Mathlib.Data.PNat.Basic
public import Mathlib.Probability.Distributions.Gaussian.Real
public import Transformer.Rotate90.Scale.Trace
public import Transformer.Rotate90.Reference.FirstHit

/-!
# capri-mini

Source: `experiments/rotate90_analytic/README.md`, “capri-mini” and
“capri-mini initialization sweep”, with the ReLU stack kernel
`src/stacks/program.rs` and initializer `src/data.rs` of the experiment.
The forward pass is specified in real arithmetic. The finite product
measure gives the independent Gaussian design law. The seeded map uses
the real-arithmetic SplitMix64 and Box–Muller specification shared with
`Rotate90.Reference`, with the width, variance and offsets of the ReLU stack.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Landscape.Neural MeasureTheory ProbabilityTheory
open scoped NNReal

/-- The tied vocabulary for division modulo 97. -/
abbrev Token := Fin 97

/-- The fixed RMSNorm epsilon in the capri-mini forward pass. -/
noncomputable def epsilon : ℝ := 1 / 100000

/-- The common residual-write multiplier at positive depth. -/
noncomputable def residualGain (depth : ℕ+) : ℝ :=
  1 / Real.sqrt (2 * ((depth : ℕ) : ℝ))

namespace Paired

/-- Each pair contributes two adjacent real coordinates at every layer. -/
abbrev Channel (pairs : ℕ+) := Channels (Fin pairs)

def width (pairs : ℕ+) : ℕ := 2 * (pairs : ℕ)

/-- The only trainable scalars are in the tied table and the square FFN matrices. -/
abbrev Coordinate (pairs depth : ℕ+) :=
  (Token × Channel pairs) ⊕ (Fin depth × Channel pairs × Channel pairs)

abbrev Weights (pairs depth : ℕ+) := Coordinate pairs depth → ℝ

variable {pairs depth : ℕ+}

/-- All input rows and class rows use the same table. -/
def embedding (w : Weights pairs depth) (q : Token) (i : Channel pairs) : ℝ :=
  w (.inl (q, i))

/-- A matrix in input-major, output-minor order, as in row-vector multiplication. -/
def blockMatrix (w : Weights pairs depth) (layer : Fin depth)
    (i j : Channel pairs) : ℝ :=
  w (.inr (layer, i, j))

/-- The three within-block RMSNorm sites of mask 28 and the final
hidden-state RMSNorm that makes mask 92. -/
noncomputable def hidden (w : Weights pairs depth) (a b : Token) : Channel pairs → ℝ :=
  rmsNorm epsilon
    (Scale.stack epsilon (residualGain depth) (List.ofFn (blockMatrix w))
      (tiedInput (embedding w) a b))

/-- The real dot product with the raw class row of the tied embedding table. -/
noncomputable def logit (w : Weights pairs depth) (a b q : Token) : ℝ :=
  tiedReadout (embedding w) (hidden w a b) q

/-- He normal at fan-in `d` in the FFN, and the same variance for the tied table. -/
noncomputable def initialVariance (pairs : ℕ+) : ℝ≥0 := 2 / (width pairs : ℝ≥0)

/-- The Gaussian design law chooses each scalar independently with mean zero. -/
noncomputable def initializationLaw (pairs depth : ℕ+) : Measure (Weights pairs depth) :=
  Measure.pi fun _ : Coordinate pairs depth => gaussianReal 0 (initialVariance pairs)

/-- Each coordinate of the Gaussian initialization has its specified marginal. -/
theorem initializationLaw_map_eval (pairs depth : ℕ+) (i : Coordinate pairs depth) :
    (initializationLaw pairs depth).map (Function.eval i) =
      gaussianReal 0 (initialVariance pairs) := by
  rw [initializationLaw, Measure.pi_map_eval]
  simp

/-- The zero-based position of a real coordinate in its adjacent-pair layout. -/
def channelOffset (i : Channel pairs) : ℕ := 2 * i.1.val + i.2.val

/-- The seeded initializer consumes the embedding table first, then the
FFN matrices in layer order, with each matrix in row-major order. -/
def coordinateOffset : Coordinate pairs depth → ℕ
  | .inl (q, i) => q.val * width pairs + channelOffset i
  | .inr (layer, i, j) =>
    97 * width pairs + layer.val * (width pairs)^2 + channelOffset i * width pairs +
      channelOffset j

/-- Real-arithmetic seeded weights using the lab's Box–Muller stream. -/
noncomputable def initialWeights (pairs depth : ℕ+) (seed : UInt32) : Weights pairs depth :=
  fun i => Reference.normalEntry (Reference.weightSeed seed) (coordinateOffset i) (initialVariance pairs)

example : Fintype.card (Coordinate 6 8) = 2316 := by
  norm_num [Coordinate, Channel, Channels]

example : Fintype.card (Coordinate 8 8) = 3600 := by
  norm_num [Coordinate, Channel, Channels]

end Paired

/-- The original capri-mini uses sixteen channel pairs, giving width 32. -/
abbrev Channel := Paired.Channel 16
abbrev Coordinate (depth : ℕ+) := Paired.Coordinate 16 depth
abbrev Weights (depth : ℕ+) := Paired.Weights 16 depth

abbrev embedding {depth : ℕ+} := @Paired.embedding 16 depth
abbrev blockMatrix {depth : ℕ+} := @Paired.blockMatrix 16 depth

noncomputable abbrev hidden {depth : ℕ+} := @Paired.hidden 16 depth
noncomputable abbrev logit {depth : ℕ+} := @Paired.logit 16 depth

noncomputable abbrev initialVariance := Paired.initialVariance 16
noncomputable abbrev initializationLaw := Paired.initializationLaw 16

/-- The W32 marginal uses He fan-in 32 on both parameter groups. -/
theorem initializationLaw_map_eval (depth : ℕ+) (i : Coordinate depth) :
    (initializationLaw depth).map (Function.eval i) = gaussianReal 0 initialVariance :=
  Paired.initializationLaw_map_eval 16 depth i

abbrev channelOffset := @Paired.channelOffset 16
abbrev coordinateOffset {depth : ℕ+} := @Paired.coordinateOffset 16 depth
noncomputable abbrev initialWeights := Paired.initialWeights 16

example : coordinateOffset (.inl (96, (15, 1)) : Coordinate 256) = 3103 := by decide

example : coordinateOffset (.inr (0, (0, 0), (0, 0)) : Coordinate 256) = 3104 := by decide

example : coordinateOffset (.inr (255, (15, 1), (15, 1)) : Coordinate 256) = 265247 :=
  by decide

end Transformer.Rotate90.CapriMini
