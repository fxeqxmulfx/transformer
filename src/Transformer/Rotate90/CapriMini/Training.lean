module

public import Transformer.Rotate90.CapriMini.Gradient
public import Transformer.Grokking.AdamW.ScalarRecurrence

/-!
# Real-arithmetic AdamW training for capri-mini

Sources: `experiments/rotate90_analytic/src/{adamw_plan.rs,data.rs,stacks/run.rs}`
and the capri-mini, AdamW WSD and W12 × 8 terminal-stability sections of its
README. The trajectory uses the source's SplitMix64 row order and preserves
the AdamW moments and clock across the WSD-to-polish transition.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

inductive Schedule where
  | fast | wsd | constant | warmupConstant | flatCosine | cosine
  | wsdPolish (wsdUpdates : ℕ+) (ratio : ℝ)

namespace Schedule

/-- Warmup length for the selected profile, in updates. -/
def warmup (schedule : Schedule) (budget : ℕ) : ℕ :=
  match schedule with
  | .fast => 10
  | .constant | .flatCosine => 0
  | .wsdPolish wsdUpdates _ => max 1 ((wsdUpdates : ℕ) / 50)
  | _ => max 1 (budget / 50)

/-- The update at the last full rate, before cosine decay. -/
def cooldownStart (schedule : Schedule) (budget : ℕ) : ℕ :=
  match schedule with
  | .wsd | .flatCosine => budget - budget / 5
  | .wsdPolish wsdUpdates _ => (wsdUpdates : ℕ) - (wsdUpdates : ℕ) / 5
  | .cosine => schedule.warmup budget
  | _ => budget

/-- One-based learning rate. For the infinite continuation of a cosine
schedule the cooldown progress stays at one after its endpoint. -/
noncomputable def rate (schedule : Schedule) (peak : ℝ) (budget step : ℕ) : ℝ :=
  let prefixRate (horizon : ℕ) :=
    let start := schedule.cooldownStart horizon
    if start < horizon ∧ start < step then
      peak / 2 * (1 + Real.cos
        (Real.pi * (min step horizon - start : ℕ) / (horizon - start : ℕ)))
    else peak * min 1 ((step : ℝ) / (max 1 (schedule.warmup horizon) : ℕ))
  match schedule with
  | .wsdPolish wsdUpdates ratio =>
    if (wsdUpdates : ℕ) < step then peak * ratio else prefixRate wsdUpdates
  | _ => prefixRate budget

def stopAtPerfect : Schedule → Bool
  | .fast => true
  | _ => false

end Schedule

/-- The training size is a nonempty, four-aligned prefix of the shuffled half. -/
structure TrainingSize where
  rows : ℕ+
  fits : (rows : ℕ) ≤ 4656
  aligned : 4 ∣ (rows : ℕ)

def fullTraining : TrainingSize := ⟨4656, by decide, by decide⟩

def batchSize : ℕ := 512

def batchesPerEpoch (size : TrainingSize) : ℕ :=
  ((size.rows : ℕ) + (batchSize - 1)) / batchSize

/-- AdamW hyperparameters, with separate decay for the tied table and FFN. -/
structure AdamWParams where
  beta1 : ℝ
  beta2 : ℝ
  epsilon : ℝ
  peakRate : ℝ
  embeddingDecay : ℝ
  ffnDecay : ℝ

structure RunConfig where
  pairs : ℕ+
  depth : ℕ+
  splitSeed : UInt32
  trainingSeed : UInt32
  trainingSize : TrainingSize
  budget : ℕ+
  schedule : Schedule
  adamw : AdamWParams

/-- The bare `sweep.sh capri-mini` command, with configurable depth and seed. -/
noncomputable def fast (depth : ℕ+ := 16) (seed : UInt32 := 11)
    (budget : ℕ+ := 20000) : RunConfig :=
  ⟨16, depth, seed, seed, fullTraining, budget, .fast,
    ⟨9/10, 98/100, 1/100000000, 1/10, 1/10000, 1/10000⟩⟩

/-- The `capri-wsd` default optimizer, adjustable as on the command line. -/
noncomputable def wsd (depth : ℕ+ := 16) (seed : UInt32 := 11)
    (budget : ℕ+ := 3000) (peak : ℝ := 1/10) (decay : ℝ := 1/10000)
    (pairs : ℕ+ := 16) : RunConfig :=
  ⟨pairs, depth, seed, seed, fullTraining, budget, .wsd,
    ⟨9/10, 95/100, 1/100000000, peak, decay, decay⟩⟩

/-- W12 × 8 stability profile. Use seed pairs (11,11), (17,17), (61,103)
for the three full-table runs, or a shorter prefix for the data-size sweep. -/
noncomputable def w12x8 (splitSeed : UInt32 := 11) (trainingSeed : UInt32 := splitSeed)
    (trainingSize : TrainingSize := fullTraining) : RunConfig :=
  ⟨6, 8, splitSeed, trainingSeed, trainingSize, 9000, .wsdPolish 6000 (1/200),
    ⟨9/10, 95/100, 1/100000000, 12/100, 1/10000, 1/10000⟩⟩

example : batchesPerEpoch fullTraining = 10 := by decide

example : (Schedule.wsd.rate (1/10) 3000 3000) = 0 := by
  norm_num [Schedule.rate, Schedule.cooldownStart, Real.cos_pi]

example : (w12x8 11).schedule.rate (12/100) 9000 6001 = 6/10000 := by
  norm_num [w12x8, Schedule.rate]

/-- The current order and the SplitMix64 stream state persist between batches. -/
structure RunState (cfg : RunConfig) where
  table : Vector (Fin 9312) 9312
  sampler : Reference.Shuffle cfg.trainingSize.rows
  optimizer : Paired.Coordinate cfg.pairs cfg.depth → Grokking.AdamW.ScalarState

def RunState.weights {cfg : RunConfig} (s : RunState cfg) :
    Paired.Weights cfg.pairs cfg.depth :=
  fun i => (s.optimizer i).parameter

noncomputable def initial (cfg : RunConfig) : Option (RunState cfg) := do
  let table ← Reference.splitOrder cfg.splitSeed
  let sampler ← Reference.firstShuffle cfg.trainingSize.rows
    (cfg.trainingSeed.toNat ^^^ 0x6261746368657303)
  return ⟨table, sampler, fun i =>
    Grokking.AdamW.seededScalarState (Paired.initialWeights cfg.pairs cfg.depth cfg.trainingSeed i)⟩

/-- Translate a contiguous batch of positions from the current epoch into table slots. -/
def batchSlots (size : TrainingSize) (table : Vector (Fin 9312) 9312)
    (sampler : Reference.Shuffle size.rows) (batchIndex : ℕ) : List (Fin 9312) :=
  let start := batchIndex * batchSize
  let batch := sampler.order.toArray.extract start (start + batchSize)
  batch.toList.map fun i => table.get (i.castLE (by have := size.fits; omega))

/-- Reorder only at epoch boundaries, then take the next batch. The final
batch of an epoch contains any remaining rows of the training prefix. -/
def scheduledBatch (size : TrainingSize) (completed : ℕ) (table : Vector (Fin 9312) 9312)
    (sampler : Reference.Shuffle size.rows) : Option (Reference.Shuffle size.rows × List (Fin 9312)) := do
  let batchIndex := completed % batchesPerEpoch size
  let next ← if 0 < completed ∧ batchIndex = 0 then Reference.shuffle sampler else some sampler
  return (next, batchSlots size table next batchIndex)

def nextBatch {cfg : RunConfig} (completed : ℕ) (s : RunState cfg) :
    Option (Reference.Shuffle cfg.trainingSize.rows × List (Fin 9312)) :=
  scheduledBatch cfg.trainingSize completed s.table s.sampler

/-- Update both groups from the gradient at the old weights and keep
the sampler returned with this batch. -/
noncomputable def stepFromBatch {cfg : RunConfig} (completed : ℕ) (s : RunState cfg)
    (out : Reference.Shuffle cfg.trainingSize.rows × List (Fin 9312)) : RunState cfg :=
  let (sampler, batch) := out
  let g := Paired.batchGradient batch s.weights
  let p := cfg.adamw
  let rate := cfg.schedule.rate p.peakRate cfg.budget (completed + 1)
  let optimizer i :=
    let decay := match i with
      | .inl _ => p.embeddingDecay
      | .inr _ => p.ffnDecay
    Grokking.AdamW.scalarNativeStep p.beta1 p.beta2 p.epsilon decay rate (s.optimizer i) (g i)
  { s with sampler, optimizer }

/-- One exact-real optimizer step using the scheduled batch. -/
noncomputable def step {cfg : RunConfig} (completed : ℕ) (s : RunState cfg) :
    Option (RunState cfg) :=
  (nextBatch completed s).map (stepFromBatch completed s)

/-- The full optimizer trajectory, indexed by completed updates.
The experiment's finite evaluation and stopping rules are defined separately. -/
noncomputable def run (cfg : RunConfig) : ℕ → Option (RunState cfg)
  | 0 => initial cfg
  | completed + 1 => (run cfg completed).bind (step completed)

end Transformer.Rotate90.CapriMini
