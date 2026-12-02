module

public import Transformer.Rotate90.CapriMicro.DivisionFeature
public import Transformer.Rotate90.CapriMini.Training
public import Transformer.Grokking.FlatSpectrum.Defs

/-!
# Minibatch AdamW on the seed-11 Capri Micro division split

Sources are `review/flat_spectrum.md`, *Minibatch AdamW on the division table*, and the binary64
search in `experiments/capri_micro_endpoints/README.md`. The trajectory specializes the
sampler and scalar AdamW recurrence to the exact-real W16/D4/FFN16 mask-675 model and the
`anneal:40,400` trial with peak rate 0.02 and decay 0.03. Epochs index observations of this run.

The source first named seed 17 and the `anneal:20,200` trial with peak rate 0.2 and decay
0.01. With them, the GPU run of “The smallest capri-micro that divides modulo 97” in
`experiments/rotate90_analytic/README.md` was first perfect at epoch 152. That run rounds the
factors of its products to bfloat16. Replayed in binary64, it answers at most 1,381 of the
4,656 held-out equations through epoch 200. The same search, rerun in binary64 for this
shape, first passes for seed 11 under the present trial, at epoch 255. At the user's decision
of 2026-12-02 the statements below name that run.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.AdamW (ScalarState scalarNativeStep seededScalarState)
open Grokking.FlatSpectrum (nuclearNorm)

/-- The division split, the current training order and the AdamW buffers. -/
structure DivisionAdamWState where
  table : Vector (Fin 9312) 9312
  sampler : Reference.Shuffle CapriMini.fullTraining.rows
  optimizer : Coordinate 8 16 4 → ScalarState

def DivisionAdamWState.weights (s : DivisionAdamWState) : Weights 8 16 4 :=
  fun i => (s.optimizer i).parameter


/-- Linear warmup over 40 updates to `0.02`, then cosine decay to zero over the
4,000-update budget of `anneal:40,400` in `adamw_plan.rs`. The argument is the
one-based update number. -/
noncomputable def divisionAdamWRate (step : ℕ) : ℝ :=
  if step ≤ 40 then (step : ℝ) / 2000
  else (1 + Real.cos (Real.pi * ((step - 40 : ℕ) : ℝ) / 3960)) / 100

/-- Seed 11 determines the split, the first training order and the weights.
Both AdamW moments and the clock start at zero. -/
noncomputable def divisionAdamWInitial : Option DivisionAdamWState := do
  let table ← Reference.splitOrder 11
  let sampler ← Reference.firstEpoch 11
  return ⟨table, sampler, fun i => seededScalarState (initialWeights 8 16 4 11 i)⟩

/-- Average the mask-675 cross-entropy gradient over the current minibatch.
Apply the same decoupled decay `0.03` to the tied table and both FFN matrices. -/
noncomputable def divisionAdamWStep (completed : ℕ) (s : DivisionAdamWState) :
    Option DivisionAdamWState := do
  let (sampler, batch) ← CapriMini.scheduledBatch CapriMini.fullTraining
    completed s.table s.sampler
  let gradient (i : Coordinate 8 16 4) : ℝ := (batch.map fun slot =>
    let (a, b) := Reference.operands slot
    CapriNorm.rowGradient s.weights a b (division97Label a b) i).sum / (batch.length : ℝ)
  let optimizer i := scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000)
    (3 / 100) (divisionAdamWRate (completed + 1)) (s.optimizer i) (gradient i)
  return { s with sampler, optimizer }

/-- The trajectory indexed by the number of completed updates. -/
noncomputable def divisionAdamWRun : ℕ → Option DivisionAdamWState
  | 0 => divisionAdamWInitial
  | completed + 1 => (divisionAdamWRun completed).bind (divisionAdamWStep completed)

/-- A lower bound on every correct-versus-incorrect held-out logit gap. -/
def HasDivisionHeldoutMargin (s : DivisionAdamWState) (margin : ℝ) : Prop :=
  ∀ cell : Token × Fin 96, cell ∉ divisionObserved s.table →
    let b := divisionDenominator cell.2
    let correct := division97Label cell.1 b
    ∀ q : Token, q ≠ correct →
      margin ≤ CapriNorm.logits s.weights cell.1 b correct - CapriNorm.logits s.weights cell.1 b q

/-- **A minibatch AdamW endpoint with both spectral bounds and a held-out margin**
(`review/flat_spectrum.md`, *Minibatch AdamW on the division table*). Search the
schedule from the first perfect binary64 epoch, 255, through its budget. The
three bounds apply to the weights at a single reached epoch. The source asked
for epochs 152 through 200 of the seed-17 run. In binary64 the code error of
this run stays above 331 at every epoch from 255 through 400, and its nuclear
excess above 15.8. -/
theorem division_adamW_nuclearGap :
    ∃ (epoch : ℕ) (s : DivisionAdamWState) (χ : MulChar (ZMod 97) ℂ),
      255 ≤ epoch ∧ epoch ≤ 400 ∧ divisionAdamWRun (10 * epoch) = some s ∧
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
(`review/flat_spectrum.md`, *Minibatch AdamW on the division table*). This tests
epoch 255, update 2,550, independently of spectral bounds. In binary64 the
least held-out margin there is 0.042. The source asked this of update 1,520
of the seed-17 run. -/
theorem division_adamW_epoch255_positiveMargin :
    ∃ s : DivisionAdamWState, divisionAdamWRun 2550 = some s ∧
      ∃ margin > 0, HasDivisionHeldoutMargin s margin := by
  sorry

end Transformer.Rotate90.CapriMicro
