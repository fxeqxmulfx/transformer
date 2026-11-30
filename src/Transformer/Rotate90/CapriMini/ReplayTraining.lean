module

public import Transformer.Rotate90.CapriMini.Replay
public import Transformer.Rotate90.CapriMini.Training

/-!
# Middle-layer replay with the original square FFN

The block and its real tangent come from the mask-92 capri-mini model.
“Middle-layer loop” in `experiments/capri/README.md` supplies the additive
replay, with a capri-mini threshold strictly above three stored layers.
The replayed square model shares the original weight and sampler types.
Its tangent follows all uses of the same middle-layer weights.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Replay

open Landscape.Neural

variable {pairs depth : ℕ+}

/-- Replay the square ReLU blocks with the same normalized tied readout. -/
noncomputable def hidden (middlePasses : ℕ+) (w : Paired.Weights pairs depth)
    (a b : Token) : Row pairs :=
  let input := tiedInput (Paired.embedding w) a b
  rmsNorm epsilon
    (primal depth middlePasses
      (fun j => Scale.block epsilon (residualGain depth) (Paired.blockMatrix w j)) input)

noncomputable def logit (middlePasses : ℕ+) (w : Paired.Weights pairs depth)
    (a b q : Token) : ℝ :=
  tiedReadout (Paired.embedding w) (hidden middlePasses w a b) q

/-- The one-pass square FFN of the capri-mini “Middle-layer loop” section
has the same tied logits as the original sequential square model. -/
theorem logit_once (w : Paired.Weights pairs depth) (a b q : Token) :
    logit 1 w a b q = Paired.logit w a b q := by
  have matrices : List.ofFn (Paired.blockMatrix w) =
      (List.finRange (depth : ℕ)).map (Paired.blockMatrix w) := by
    simp [List.finRange, Function.comp_def]
  simp only [logit, hidden, Paired.logit, Paired.hidden, primal, Scale.stack,
    applyStack_once, matrices, List.foldl_map]

/-- Track a single weight direction through the blocks, prelude and messages. -/
noncomputable def logitTangent (middlePasses : ℕ+) (w dw : Paired.Weights pairs depth)
    (a b : Token) : Token → ℝ :=
  let gain := residualGain depth
  let input := tiedInput (Paired.embedding w) a b
  let dInput := tiedInput (Paired.embedding dw) a b
  let (x, dx) := withTangent depth middlePasses (fun j (x, dx) =>
    let matrix := Paired.blockMatrix w j
    (Scale.block epsilon gain matrix x,
      Paired.blockTangent gain matrix (Paired.blockMatrix dw j) x dx)) input dInput
  let h := rmsNorm epsilon x
  let dh := Paired.rmsTangent x dx
  fun q => tiedReadout (Paired.embedding w) dh q + tiedReadout (Paired.embedding dw) h q

noncomputable def batchLoss (middlePasses : ℕ+) (batch : List (Fin 9312))
    (w : Paired.Weights pairs depth) : ℝ :=
  (batch.map fun slot =>
    let row := SiLU.operands slot
    crossEntropy (logit middlePasses w row.1 row.2) (SiLU.quotient row)).sum / batch.length

noncomputable def batchGradient (middlePasses : ℕ+) (batch : List (Fin 9312))
    (w : Paired.Weights pairs depth) : Paired.Weights pairs depth :=
  gradientFromLogits (logit middlePasses w) (logitTangent middlePasses w) batch

/-- Total passes through the middle stack, including its first pass. -/
structure RunConfig extends CapriMini.RunConfig where
  middlePasses : ℕ+ := 3

/-- Fast AdamW for replaying the square FFN. Three passes match Capri's budget. -/
noncomputable def fast (middlePasses : ℕ+ := 3) (depth : ℕ+ := 16) (seed : UInt32 := 11)
    (budget : ℕ+ := 20000) : RunConfig :=
  { toRunConfig := CapriMini.fast depth seed budget, middlePasses }

abbrev RunState (cfg : RunConfig) := CapriMini.RunState cfg.toRunConfig

/-- Use the original initialized weights and optimizer clock for each stored layer. -/
noncomputable def initial (cfg : RunConfig) : Option (RunState cfg) :=
  CapriMini.initial cfg.toRunConfig

/-- Update each stored weight once using its gradient through the whole replay. -/
noncomputable def stepFromBatch {cfg : RunConfig} (completed : ℕ) (s : RunState cfg)
    (out : SiLU.Shuffle cfg.trainingSize.rows × List (Fin 9312)) : RunState cfg :=
  let (sampler, batch) := out
  let gradient := batchGradient cfg.middlePasses batch s.weights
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
  (scheduledBatch cfg.trainingSize completed s.table s.sampler).map
    (stepFromBatch (cfg := cfg) completed s)

/-- The optimizer trajectory with the configured replay policy. -/
noncomputable def run (cfg : RunConfig) : ℕ → Option (RunState cfg)
  | 0 => initial cfg
  | completed + 1 => (run cfg completed).bind (step (cfg := cfg) completed)

end Transformer.Rotate90.CapriMini.Replay
