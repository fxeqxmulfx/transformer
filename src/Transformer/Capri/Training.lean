module

public import Transformer.Capri.Gradient
public import Transformer.Rotate90.CapriMini.Training

/-!
# Capri initialization and AdamW WSD

Sources: `experiments/capri/src/engine.rs` and `src/training.rs` at
632bb70b and 3da5cb24. The initialization law assigns independent
real coordinates. Training consumes the supplied minibatch sequence,
with the native AdamW transition and Capri's WSD schedule.
-/

@[expose] public section

namespace Transformer.Capri

open MeasureTheory ProbabilityTheory
open scoped NNReal

variable {s : Shape}

/-- The tied table and FFN inputs use He variance 2/D. The down projection
uses 2/H. Q/K/V/output and the optional bias matrices use standard
deviation 0.02. Scales start at one and frequency offsets at zero. -/
noncomputable def coordinateLaw (i : Coordinate s) : Measure ℝ :=
  let he : ℝ≥0 := 2 / (s.width : ℝ≥0)
  let other : ℝ≥0 := 1 / 2500
  match i with
  | .embedding .. => gaussianReal 0 he
  | .matrix .. => gaussianReal 0 other
  | .ffnUp .. => gaussianReal 0 he
  | .ffnDown .. => gaussianReal 0 (2 / (s.projectedWidth : ℝ≥0))
  | .scoreScale .. | .relativeScale .. => Measure.dirac 1
  | .frequency .. => Measure.dirac 0
  | .relativeProjection .. | .distance .. => gaussianReal 0 other

instance (i : Coordinate s) : IsProbabilityMeasure (coordinateLaw i) := by
  cases i <;> unfold coordinateLaw <;> infer_instance

noncomputable def initializationLaw (s : Shape) : Measure (Weights s) :=
  Measure.pi (coordinateLaw (s := s))

/-- Every coordinate of the joint law has the Rust parameter group's
prescribed marginal. -/
theorem initialization_marginal (i : Coordinate s) :
    ((initializationLaw s).map (Function.eval i)) = coordinateLaw i := by
  rw [initializationLaw, Measure.pi_map_eval]
  simp

private def tinyTrain : Shape := ⟨2, 1, 1, 3, 2, some 5⟩

example :
    (initializationLaw tinyTrain).map (Function.eval (.frequency 0)) = Measure.dirac 0 := by
  rw [initialization_marginal, coordinateLaw]

/-- Relative and frequency coordinates participate in an optimizer step
when enabled by the position mode. -/
def Coordinate.active (mode : Position) (i : Coordinate s) : Bool :=
  match i with
  | .frequency .. => mode.learnsFrequency
  | .relativeProjection .. | .relativeScale .. | .distance .. => decide (mode = .inklingBias)
  | .embedding .. | .matrix .. | .ffnUp .. | .ffnDown .. | .scoreScale .. => true

example : Coordinate.active .capri (.ffnDown (s := tinyTrain) 0 ⟨0, by decide⟩ (0, 0, 0)) =
    true := by decide

/-- One-based update rate. The decoder uses peak 0.001 with the same
warmup and cosine endpoint as the capri-mini WSD profile. -/
noncomputable def rate (budget step : ℕ) : ℝ :=
  Rotate90.CapriMini.Schedule.wsd.rate (1 / 1000) budget step

structure TrainState (s : Shape) where
  completed : ℕ
  coordinates : Coordinate s → Grokking.AdamW.ScalarState

def TrainState.weights (state : TrainState s) : Weights s :=
  fun j => (state.coordinates j).parameter

def seedState (w : Weights s) : TrainState s :=
  ⟨0, fun j => Grokking.AdamW.seededScalarState (w j)⟩

/-- The LeRoPE comparison clips the shared frequency gradient separately.
The default Capri mode uses the ordinary AdamW group for these offsets. -/
noncomputable def clipGradient (mode : Position) (g : Weights s) : Weights s :=
  let norm := Real.sqrt (∑ j : Band s, g (.frequency j) ^ 2)
  fun i => match i with
    | .frequency .. => if mode.clipsFrequency ∧ 1 < norm then g i / norm else g i
    | _ => g i

noncomputable def weightDecay (mode : Position) (i : Coordinate s) (decay : ℝ := 1 / 10000) : ℝ :=
  match i with
  | .frequency .. => if mode.clipsFrequency then 0 else decay
  | _ => decay

/-- Apply a summed minibatch adjoint at the supplied rate, with β₁ = 0.9
and the selected second-moment decay. -/
noncomputable def applyGradientAt (mode : Position) (beta2 decay lr : ℝ) (state : TrainState s)
    (gradient : Weights s) : TrainState s :=
  let g := clipGradient mode gradient
  ⟨state.completed + 1, fun i =>
    if i.active mode then
      Grokking.AdamW.scalarNativeStep (9 / 10) beta2 (1 / 100000000)
        (weightDecay mode i decay) lr (state.coordinates i) (g i)
    else state.coordinates i⟩

/-- Capri's native WSD profile uses β₂ = 0.95. -/
noncomputable def applyGradient (mode : Position) (budget : ℕ+) (state : TrainState s)
    (gradient : Weights s) : TrainState s :=
  applyGradientAt mode (19 / 20) (1 / 10000) (rate budget (state.completed + 1)) state gradient

/-- Advance one minibatch using the selected total middle-pass budget. -/
noncomputable def step (mode : Position) (budget : ℕ+) (state : TrainState s)
    (batch : List (Example s)) (passes : MiddlePasses := trainedPasses) :
    Option (TrainState s) :=
  if state.completed < (budget : ℕ) ∧ 0 < targets batch then
    some (applyGradient mode budget state (batchGradient mode passes state.weights batch))
  else none

/-- A successful update keeps inactive coordinates and their moments
fixed. For instance, the frequency offset is frozen in ordinary RoPE. -/
theorem step_inactive (mode : Position) (budget : ℕ+) (state next : TrainState s)
    (batch : List (Example s)) (i : Coordinate s) (inactive : i.active mode = false)
    (passes : MiddlePasses) (h : step mode budget state batch passes = some next) :
    next.coordinates i = state.coordinates i := by
  unfold step at h
  split at h
  · cases h
    simp only [applyGradient, applyGradientAt, inactive, Bool.false_eq_true, ↓reduceIte]
  · cases h

private def oneTarget : Example tinyTrain :=
  ⟨1, by decide, fun _ => 0, fun _ => some 1⟩

example (w : Weights tinyTrain) :
    ∃ next, step .rope 1 (seedState w) [oneTarget] = some next ∧
      next.coordinates (.frequency 0) = (seedState w).coordinates (.frequency 0) := by
  have valid : 0 < targets [oneTarget] := by decide
  have h : (step .rope 1 (seedState w) [oneTarget]).isSome := by
    simp [step, seedState, valid]
  cases result : step .rope 1 (seedState w) [oneTarget] with
  | none => simp [result] at h
  | some next =>
    exact ⟨next, rfl, step_inactive _ _ _ _ _ _ rfl trainedPasses result⟩

/-- Evaluate an explicit sequence of minibatches, retaining both moments
and the update counter across the warmup, plateau and cosine phases. -/
noncomputable def train (mode : Position) (budget : ℕ+) (w : Weights s)
    (batches : List (List (Example s))) (passes : MiddlePasses := trainedPasses) :
    Option (TrainState s) :=
  batches.foldlM (fun state batch => step mode budget state batch passes) (seedState w)

example : rate 3000 3000 = 0 := by
  norm_num [rate, Rotate90.CapriMini.Schedule.rate, Rotate90.CapriMini.Schedule.cooldownStart,
    Real.cos_pi]

end Transformer.Capri
