module

public import Transformer.Rotate90.CapriMini.Projected
public import Transformer.Rotate90.CapriMini.Training

/-!
# Training with an independent inner FFN width

Sources are `experiments/rotate90_analytic/src/engine/projected.rs`,
`src/engine.rs` and `src/sweep/depth.rs` in that experiment at `1e08ebad`.
The model takes the gradient of mean full-vocabulary cross-entropy,
with the native zero derivative at the ReLU kink. It reuses capri-mini's
seeded split, batch order and scalar AdamW recurrence. The equations
are in real arithmetic with an optimizer trajectory indexed by updates.
Middle-layer replay uses the single-row adaptation of Capri's topology
in `CapriMini.Replay`. Both modular-division sweeps use one pass.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Projected

open Landscape.Neural

variable {pairs ffnWidth depth : ℕ+}

/-- Cross-entropy averaged over the supplied modular-division table slots. -/
noncomputable def batchLoss (batch : List (Fin 9312)) (w : Weights pairs ffnWidth depth)
    (middlePasses : ℕ+ := 1) : ℝ :=
  (batch.map fun slot =>
    let row := Reference.operands slot
    crossEntropy (fun q => logit w row.1 row.2 q middlePasses) (Reference.quotient row)).sum /
      batch.length

/-- The block tangent includes separate direct contributions from both projections. -/
noncomputable def blockTangent (gain : ℝ)
    (up dUp : Paired.Channel pairs → Inner ffnWidth → ℝ)
    (down dDown : Inner ffnWidth → Paired.Channel pairs → ℝ)
    (x dx : Paired.Channel pairs → ℝ) : Paired.Channel pairs → ℝ :=
  let n := rmsNorm epsilon x
  let dn := Paired.rmsTangent x dx
  let pre := dense up n
  let dPre := fun j => dense up dn j + dense dUp n j
  let z := rmsNorm epsilon pre
  let dz := Paired.rmsTangent pre dPre
  let a := activate up n
  let da := fun j => Paired.reluTangent (z j) (dz j)
  fun i => dn i + gain * (dense down da i + dense dDown a i)

/-- The tied embeddings contribute through the rotated input and the readout. -/
noncomputable def logitTangent (w dw : Weights pairs ffnWidth depth) (a b : Token)
    (middlePasses : ℕ+ := 1) : Token → ℝ :=
  let gain := residualGain depth
  let input := tiedInput (embedding w) a b
  let dInput := tiedInput (embedding dw) a b
  let (x, dx) := Replay.withTangent depth middlePasses (fun j (x, dx) =>
    let up := upMatrix w j
    let down := downMatrix w j
    (block gain up down x,
      blockTangent gain up (upMatrix dw j) down (downMatrix dw j) x dx)) input dInput
  let h := rmsNorm epsilon x
  let dh := Paired.rmsTangent x dx
  fun q => tiedReadout (embedding w) dh q + tiedReadout (embedding dw) h q

/-- Pair each coordinate's logit tangent with the full softmax residual. -/
noncomputable def batchGradient (batch : List (Fin 9312)) (w : Weights pairs ffnWidth depth)
    (middlePasses : ℕ+ := 1) : Weights pairs ffnWidth depth :=
  Replay.gradientFromLogits (fun a b q => logit w a b q middlePasses)
    (fun dw a b => logitTangent w dw a b middlePasses) batch

/-- The inner width and the total number of middle passes are independent. -/
structure RunConfig extends CapriMini.RunConfig where
  ffnWidth : ℕ+
  middlePasses : ℕ+ := 1

/-- W32 Fast AdamW for the projected FFN. The rate ramps up for ten updates
and then stays at the peak, as in `Engine::update` of the native benchmark. -/
noncomputable def fast (ffnWidth : ℕ+) (depth : ℕ+ := 16) (seed : UInt32 := 11)
    (budget : ℕ+ := 20000) (middlePasses : ℕ+ := 1) : RunConfig :=
  { toRunConfig := CapriMini.fast depth seed budget, ffnWidth, middlePasses }

example : (fast 95 256 11 3000).ffnWidth = 95 := rfl

example : (fast 95 256 11 3000 3).middlePasses = 3 := rfl

/-- The clock and the two AdamW buffers belong to every trainable coordinate. -/
structure RunState (cfg : RunConfig) where
  table : Vector (Fin 9312) 9312
  sampler : Reference.Shuffle cfg.trainingSize.rows
  optimizer : Coordinate cfg.pairs cfg.ffnWidth cfg.depth → Grokking.AdamW.ScalarState

def RunState.weights {cfg : RunConfig} (s : RunState cfg) :
    Weights cfg.pairs cfg.ffnWidth cfg.depth :=
  fun i => (s.optimizer i).parameter

/-- Reuse the same split and first epoch, then initialize the rectangular weights. -/
noncomputable def initial (cfg : RunConfig) : Option (RunState cfg) := do
  let source ← CapriMini.initial cfg.toRunConfig
  return ⟨source.table, source.sampler, fun i =>
    Grokking.AdamW.seededScalarState
      (initialWeights cfg.pairs cfg.ffnWidth cfg.depth cfg.trainingSeed i)⟩

/-- Apply one shared-time AdamW update, with FFN decay on both projections. -/
noncomputable def stepFromBatch {cfg : RunConfig} (completed : ℕ) (s : RunState cfg)
    (out : Reference.Shuffle cfg.trainingSize.rows × List (Fin 9312)) : RunState cfg :=
  let (sampler, batch) := out
  let gradient := batchGradient batch s.weights cfg.middlePasses
  let p := cfg.adamw
  let rate := cfg.schedule.rate p.peakRate cfg.budget (completed + 1)
  let optimizer i :=
    let decay := match i with
      | .inl _ => p.embeddingDecay
      | .inr _ => p.ffnDecay
    Grokking.AdamW.scalarNativeStep p.beta1 p.beta2 p.epsilon decay rate
      (s.optimizer i) (gradient i)
  { s with sampler, optimizer }

noncomputable def step {cfg : RunConfig} (completed : ℕ) (s : RunState cfg) :
    Option (RunState cfg) :=
  (scheduledBatch cfg.trainingSize completed s.table s.sampler).map (stepFromBatch completed s)

/-- The exact-real trajectory before applying the native evaluation and stopping rule. -/
noncomputable def run (cfg : RunConfig) : ℕ → Option (RunState cfg)
  | 0 => initial cfg
  | completed + 1 => (run cfg completed).bind (step completed)

/-- Change the evaluation cap without changing the model, sampler or AdamW profile. -/
def RunConfig.withBudget (cfg : RunConfig) (budget : ℕ+) : RunConfig :=
  { cfg with toRunConfig := { cfg.toRunConfig with budget } }

/-- The optimizer buffers and the sampler depend on the model shape and split. -/
def RunState.withBudget {cfg : RunConfig} (s : RunState cfg) (budget : ℕ+) :
    RunState (cfg.withBudget budget) :=
  ⟨s.table, s.sampler, s.optimizer⟩

/-- In the projected division sweeps, Fast AdamW has a fixed ten-update ramp.
Changing the cap leaves both the learning rate and the entire real trajectory
unchanged, including the sampler and bias-correction clock. This is before
applying the scheduled evaluation and stopping rule. -/
theorem run_withBudget_fast (cfg : RunConfig) (h : cfg.schedule = .fast)
    (budget : ℕ+) (stepIndex : ℕ) :
    run (cfg.withBudget budget) stepIndex =
      (run cfg stepIndex).map (fun s => s.withBudget budget) := by
  induction stepIndex with
  | zero =>
    simp only [run, initial, CapriMini.initial, RunConfig.withBudget, RunState.withBudget]
    cases Reference.splitOrder cfg.splitSeed <;>
      cases Reference.firstShuffle cfg.trainingSize.rows
        (cfg.trainingSeed.toNat ^^^ 0x6261746368657303) <;> rfl
  | succ completed ih =>
    rw [run, run, ih]
    cases run cfg completed with
    | none => rfl
    | some s =>
      change step completed (s.withBudget budget) =
        (step completed s).map (fun next => next.withBudget budget)
      unfold step
      change (scheduledBatch cfg.trainingSize completed s.table s.sampler).map
          (stepFromBatch completed (s.withBudget budget)) =
        ((scheduledBatch cfg.trainingSize completed s.table s.sampler).map
          (stepFromBatch completed s)).map (fun next => next.withBudget budget)
      cases scheduledBatch cfg.trainingSize completed s.table s.sampler with
      | none => rfl
      | some out =>
        simp [stepFromBatch, RunConfig.withBudget, RunState.withBudget,
          h, Schedule.rate, Schedule.cooldownStart, Schedule.warmup]
        funext i
        cases i <;> rfl

example (ffnWidth : ℕ+) :
    run (fast ffnWidth 3 11 32000) 8000 =
      (run (fast ffnWidth 3 11 8000) 8000).map (fun s => s.withBudget 32000) :=
  run_withBudget_fast (fast ffnWidth 3 11 8000) rfl 32000 8000

end Transformer.Rotate90.CapriMini.Projected
