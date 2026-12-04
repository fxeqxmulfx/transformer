module

public import Transformer.Capri.Training

/-!
# Capri-Initialization v1

The fixed initialization law in Field Notes “Capri-Milli v1”, “How do the
parameters start?”, and the division initializer in
`experiments/capri/src/engine.rs`. The embedding table, Up and the four
attention projections draw independent centered Gaussian entries with
variance `1/d`. Down draws with variance `1/H`.
-/

@[expose] public section

namespace Transformer.CapriInitialization.V1

open Capri (Shape Coordinate Weights)
open MeasureTheory ProbabilityTheory
open scoped NNReal

variable {s : Shape}

/-- The v1 draw for one parameter. SSMax starts at one and LeRoPE
log-frequency offsets start at zero. The shared weight type also carries
relative-bias slots, whose v1 entries are fixed at zero. -/
noncomputable def coordinateLaw (i : Coordinate s) : Measure ℝ :=
  match i with
  | .embedding .. | .matrix .. | .ffnUp .. => gaussianReal 0 (1 / (s.width : ℝ≥0))
  | .ffnDown .. => gaussianReal 0 (1 / (s.projectedWidth : ℝ≥0))
  | .scoreScale .. => Measure.dirac 1
  | .frequency .. | .relativeProjection .. | .relativeScale .. | .distance .. =>
    Measure.dirac 0

instance (i : Coordinate s) : IsProbabilityMeasure (coordinateLaw i) := by
  cases i <;> unfold coordinateLaw <;> infer_instance

/-- The independent product draw of the Capri-Milli v1 parameters. -/
noncomputable def initializationLaw (shape : Shape) : Measure (Weights shape) :=
  Measure.pi (coordinateLaw (s := shape))

instance (shape : Shape) : IsProbabilityMeasure (initializationLaw shape) := by
  unfold initializationLaw
  infer_instance

end Transformer.CapriInitialization.V1
