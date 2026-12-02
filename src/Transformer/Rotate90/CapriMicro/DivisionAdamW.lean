module

public import Transformer.Rotate90.CapriMicro.DivisionNuclearGap
public import Transformer.Rotate90.CapriMini.Training

/-!
# Minibatch AdamW on the seeded Capri Micro division split

Sources are `review/flat_spectrum.md`, *Minibatch AdamW on the same split*,
and “The smallest capri-micro that divides modulo 97” in
`experiments/rotate90_analytic/README.md`. The trajectory specializes the
sampler and scalar AdamW recurrence to the exact-real W16/D4/FFN16 mask-675
model and the `anneal:20,200` trial. The default seed is 17.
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

/-- **A minibatch AdamW endpoint with both spectral bounds and a held-out margin**
(`review/flat_spectrum.md`, *Minibatch AdamW on the same split*). Search
the original schedule from the first perfect reported epoch through its
budget. The three bounds apply to the weights at a single reached epoch. -/
theorem division_adamW_nuclearGap :
    ∃ (epoch : ℕ) (s : DivisionAdamWState) (χ : MulChar (ZMod 97) ℂ),
      152 ≤ epoch ∧ epoch ≤ 200 ∧ divisionAdamWRun (10 * epoch) = some s ∧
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

/-- **The reported epoch-152 checkpoint has an exact-real held-out margin**
(`review/flat_spectrum.md`, *Minibatch AdamW on the same split*). This
tests the first reported perfect epoch, independently of spectral bounds. -/
theorem division_adamW_epoch152_positiveMargin :
    ∃ s : DivisionAdamWState, divisionAdamWRun 1520 = some s ∧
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
