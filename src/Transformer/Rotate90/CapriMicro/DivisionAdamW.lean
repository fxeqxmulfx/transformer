module

public import Transformer.Rotate90.CapriMicro.DivisionFeature
public import Transformer.Rotate90.CapriMini.Training
public import Transformer.Grokking.FlatSpectrum.Defs

/-!
# Minibatch AdamW on the seeded Capri Micro division split

Sources are `review/flat_spectrum.md`, *Minibatch AdamW on the same split*, “The smallest
capri-micro that divides modulo 97” in `experiments/rotate90_analytic/README.md` and the
binary64 search in `experiments/capri_micro_endpoints/README.md`. The trajectories specialize
the sampler and scalar AdamW recurrence to the exact-real W16/D4/FFN16 mask-675 model.

`divisionAdamWRun` follows the `anneal:20,200` trial with peak rate 0.2 and decay 0.01 from
any seed; the default is 17. With seed 17 the GPU run of the size search was first perfect at
epoch 152. That run rounds the factors of its products to bfloat16. Replayed in binary64, it
answers at most 1,381 of the 4,656 held-out equations through epoch 200. The same search,
rerun in binary64 for this shape, first passes for seed 11 under the `anneal:40,400` trial
with peak rate 0.02 and decay 0.03, at epoch 255: `divisionAdamWSeed11Run`. At the user's
decision of 2026-12-02 the two endpoint statements name that run. The limit statement
continues the seed-17 run of `divisionAdamWRun`.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology
open Grokking.AdamW (ScalarState scalarNativeStep seededScalarState)
open Grokking.FlatSpectrum (nuclearNorm)

/-- The division split, the current training order and the AdamW buffers. -/
structure DivisionAdamWState where
  table : Vector (Fin 9312) 9312
  sampler : Reference.Shuffle CapriMini.fullTraining.rows
  optimizer : Coordinate 8 16 4 → ScalarState

def DivisionAdamWState.weights (s : DivisionAdamWState) : Weights 8 16 4 :=
  fun i => (s.optimizer i).parameter

/-- Linear warmup to `0.2`, then cosine decay over the original 2,000-update
budget in `adamw_plan.rs`. The argument is the one-based update number. -/
noncomputable def divisionAdamWRate (step : ℕ) : ℝ :=
  if step ≤ 20 then (step : ℝ) / 100
  else (1 + Real.cos (Real.pi * ((step - 20 : ℕ) : ℝ) / 1980)) / 10

/-- The seed determines the split, the first training order and the weights.
Both AdamW moments and the clock start at zero. -/
noncomputable def divisionAdamWInitial (seed : UInt32 := 17) : Option DivisionAdamWState := do
  let table ← Reference.splitOrder seed
  let sampler ← Reference.firstEpoch seed
  return ⟨table, sampler, fun i => seededScalarState (initialWeights 8 16 4 seed i)⟩

/-- Average the mask-675 cross-entropy gradient over the current minibatch.
Apply the same decoupled decay to the tied table and both FFN matrices. -/
noncomputable def divisionAdamWStepWithRate (rate : ℝ) (completed : ℕ) (s : DivisionAdamWState) :
    Option DivisionAdamWState := do
  let (sampler, batch) ← CapriMini.scheduledBatch CapriMini.fullTraining
    completed s.table s.sampler
  let gradient (i : Coordinate 8 16 4) : ℝ := (batch.map fun slot =>
    let (a, b) := Reference.operands slot
    CapriNorm.rowGradient s.weights a b (division97Label a b) i).sum / (batch.length : ℝ)
  let optimizer i := scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000)
    (1 / 100) rate (s.optimizer i) (gradient i)
  return { s with sampler, optimizer }

/-- One update with the learning rate of the original schedule. -/
noncomputable def divisionAdamWStep (completed : ℕ) (s : DivisionAdamWState) :
    Option DivisionAdamWState :=
  divisionAdamWStepWithRate (divisionAdamWRate (completed + 1)) completed s

/-- The seeded trajectory indexed by the number of completed updates. -/
noncomputable def divisionAdamWRun (completed : ℕ) (seed : UInt32 := 17) :
    Option DivisionAdamWState :=
  match completed with
  | 0 => divisionAdamWInitial seed
  | n + 1 => (divisionAdamWRun n seed).bind (divisionAdamWStep n)

/-- Continue from the end of the original run with its sampler, moments and clock.
`rate t` is the learning rate for update `2001 + t`. -/
noncomputable def divisionAdamWContinuation (rate : ℕ → ℝ) (completed : ℕ)
    (seed : UInt32 := 17) : Option DivisionAdamWState :=
  match completed with
  | 0 => divisionAdamWRun 2000 seed
  | t + 1 =>
      (divisionAdamWContinuation rate t seed).bind (divisionAdamWStepWithRate (rate t) (2000 + t))

/-- A lower bound on every correct-versus-incorrect held-out logit gap. -/
def HasDivisionHeldoutMarginOn (observed : Finset (Token × Fin 96))
    (w : Weights 8 16 4) (margin : ℝ) : Prop :=
  ∀ cell : Token × Fin 96, cell ∉ observed →
    let b := divisionDenominator cell.2
    let correct := division97Label cell.1 b
    ∀ q : Token, q ≠ correct →
      margin ≤ CapriNorm.logits w cell.1 b correct - CapriNorm.logits w cell.1 b q

/-- The margin of a trajectory checkpoint on its held-out split. -/
def HasDivisionHeldoutMargin (s : DivisionAdamWState) (margin : ℝ) : Prop :=
  HasDivisionHeldoutMarginOn (divisionObserved s.table) s.weights margin

/-- Linear warmup over 40 updates to `0.02`, then cosine decay to zero over the
4,000-update budget of `anneal:40,400` in `adamw_plan.rs`. The argument is the
one-based update number. -/
noncomputable def divisionAdamWSeed11Rate (step : ℕ) : ℝ :=
  if step ≤ 40 then (step : ℝ) / 2000
  else (1 + Real.cos (Real.pi * ((step - 40 : ℕ) : ℝ) / 3960)) / 100

/-- One update of the `anneal:40,400` trial: the mean of the mask-675 cross-entropy
gradient over the current minibatch, with decoupled decay `0.03` on the tied table and
both FFN matrices. -/
noncomputable def divisionAdamWSeed11Step (completed : ℕ) (s : DivisionAdamWState) :
    Option DivisionAdamWState := do
  let (sampler, batch) ← CapriMini.scheduledBatch CapriMini.fullTraining
    completed s.table s.sampler
  let gradient (i : Coordinate 8 16 4) : ℝ := (batch.map fun slot =>
    let (a, b) := Reference.operands slot
    CapriNorm.rowGradient s.weights a b (division97Label a b) i).sum / (batch.length : ℝ)
  let optimizer i := scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000)
    (3 / 100) (divisionAdamWSeed11Rate (completed + 1)) (s.optimizer i) (gradient i)
  return { s with sampler, optimizer }

/-- The seed-11 trajectory of the `anneal:40,400` trial, indexed by the number of
completed updates. -/
noncomputable def divisionAdamWSeed11Run : ℕ → Option DivisionAdamWState
  | 0 => divisionAdamWInitial 11
  | completed + 1 => (divisionAdamWSeed11Run completed).bind (divisionAdamWSeed11Step completed)

/-- **A minibatch AdamW endpoint with both spectral bounds and a held-out margin**
(`review/flat_spectrum.md`, *Minibatch AdamW on the same split*). Search the
schedule from the first perfect binary64 epoch, 255, through its budget. The
three bounds apply to the weights at a single reached epoch. The source asked
for epochs 152 through 200 of the seed-17 run. In binary64 the code error of
this run stays above 331 at every epoch from 255 through 400, and its nuclear
excess above 15.8. -/
theorem division_adamW_nuclearGap :
    ∃ (epoch : ℕ) (s : DivisionAdamWState) (χ : MulChar (ZMod 97) ℂ),
      255 ≤ epoch ∧ epoch ≤ 400 ∧ divisionAdamWSeed11Run (10 * epoch) = some s ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      let observed := divisionObserved s.table
      let X := divisionFeature χ s.weights
      (∑ cell ∈ observed, ‖X cell.1 cell.2 -
        χ ((division97Label cell.1 (divisionDenominator cell.2)).val : ZMod 97)‖ ^ 2) ≤ 1 ∧
      (∀ Y : Matrix Token (Fin 96) ℂ,
        (∀ cell ∈ observed, Y cell.1 cell.2 = X cell.1 cell.2) →
          nuclearNorm X ≤ nuclearNorm Y + 1) ∧
      ∃ margin > 0, HasDivisionHeldoutMargin s margin := by
  sorry

/-- **The first perfect binary64 epoch has an exact-real held-out margin**
(`review/flat_spectrum.md`, *Minibatch AdamW on the same split*). This tests
epoch 255, update 2,550, independently of spectral bounds. In binary64 the
least held-out margin there is 0.042. The source asked this of update 1,520
of the seed-17 run. -/
theorem division_adamW_epoch255_positiveMargin :
    ∃ s : DivisionAdamWState, divisionAdamWSeed11Run 2550 = some s ∧
      ∃ margin > 0, HasDivisionHeldoutMargin s margin := by
  sorry

/-- **A limit of the seed-17 AdamW run with both spectral bounds and a held-out margin.**
This conjecture extends *Minibatch AdamW on the same split* (`review/flat_spectrum.md`).
After the original 2,000 updates, the run continues with positive learning rates tending
to zero. The schedule extension, weight convergence and all three bounds at the limit
are conclusions of the conjecture. -/
theorem division_adamW_limit_nuclearGap :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4)
      (χ : MulChar (ZMod 97) ℂ),
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      let observed := divisionObserved (state 0).table
      let X := divisionFeature χ w
      (∑ cell ∈ observed, ‖X cell.1 cell.2 -
        χ ((division97Label cell.1 (divisionDenominator cell.2)).val : ZMod 97)‖ ^ 2) ≤ 1 ∧
      (∀ Y : Matrix Token (Fin 96) ℂ,
        (∀ cell ∈ observed, Y cell.1 cell.2 = X cell.1 cell.2) →
          nuclearNorm X ≤ nuclearNorm Y + 1) ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  sorry

end Transformer.Rotate90.CapriMicro
