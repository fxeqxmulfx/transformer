module

public import Transformer.CapriMilli.V3.ExistsHingeTable
public import Transformer.CapriMilli.V3.ExistsBlocks

/-!
# Weights that answer with SiLU: the checkpoint

Source: `experiments/capri_milli_mixed/src/model.rs`, `trace`, the network of the ten seeds of
`experiments/capri_milli_convergence/task.md`. The weights are written by hand and not trained.

The construction is that of `ExistsWeights`, with other units. Its table and its attention are kept
as they are. The units of a block write the same table (`Plan.stage`), `126` places of a line, with
hinges in place of switches (`ExistsHingeTable`), so `128` units are enough (`exists_writes`). What
the blocks do with it is in `ExistsHingeBlocks`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3.Plan

open Capri (Channel rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question)

variable {shape : Shape} (plan : Plan shape)
  (step : ℕ → ℕ → Channel (divisionShape shape).toShape → ℝ)

/-- **The checkpoint for SiLU**: `weights` with hinges in the units, whose columns of `Down` are
`step`. -/
noncomputable def hingeWeights (scale : ℝ) : Weights (divisionShape shape)
  | .up block input unit =>
    scale * spread plan.channels (plan.probeAt block (hingePlace (start block) 126 unit)) input
  | .down block unit output => step block unit output / scale
  | other => plan.weights 1 1 other

/-- The columns of `Down` write the stages of the blocks, and nothing to the channel of the
constant. -/
def Writes : Prop :=
  (∀ block unit, step block unit (plan.channels (.inr .constant)) = 0) ∧
    ∀ block output (place : ℕ), ∑ unit ∈ Finset.range (divisionShape shape).projectedWidth,
      max (plan.level block place - plan.level block (hingePlace (start block) 126 unit)) 0 *
        step block unit output = if start block ≤ place ∧ place < start block + 126 then
          unnormalize rowEps (spread plan.channels (plan.stage block place)) output else 0

variable {plan}

/-- With `128` units or more such columns exist. -/
theorem exists_writes (fits : plan.Fits) : ∃ step, plan.Writes step := by
  have enough : 126 + 2 ≤ (divisionShape shape).projectedWidth := fits.units
  choose step zeros written using fun (block : ℕ)
      (output : Channel (divisionShape shape).toShape) =>
    exists_hinge_steps (level_strictMono fits.small_pos block) (start block) 126 enough fun place =>
      unnormalize rowEps (spread plan.channels (plan.stage block (start block + place))) output
  refine ⟨fun block unit output => step block output unit, fun block unit => ?_,
    fun block output place => (written block output place).trans ?_⟩
  · refine congrFun (zeros block _ fun place _ => ?_) unit
    rw [unnormalize, spread_apply, stage_slot plan (by decide), mul_zero]
  · split_ifs with inside
    · rw [Nat.add_sub_cancel' inside.1]
    · rfl

/-- At a place that a block does not serve it has nothing to write, for the places of questions. -/
theorem stage_outside (question : Question) {block : ℕ}
    (outside : ¬ (start block ≤ plan.read question block ∧
      plan.read question block < start block + 126)) :
    plan.stage block (plan.read question block) = 0 := by
  rcases lt_or_ge (plan.read question block) (start block) with early | reached
  · exact stage_eq_zero early
  have past : start block + 126 ≤ plan.read question block := not_lt.1 fun less =>
    outside ⟨reached, less⟩
  have quotient_lt := ZMod.val_lt (quotientOf question)
  have summand_lt := ZMod.val_lt question.2
  unfold stage
  by_cases even : block % 2 = 0
  · simp only [start, even, ite_true] at past
    rw [ite_eq_right (by simp only [even, iff_true]; omega)]
  · simp only [start, even, ite_false] at past
    by_cases early : block < 2
    · rw [plan.quotient_eq_zero _ (by omega)]
      simp [early]
    · simp only [read, early, ite_false] at past
      omega

end Transformer.CapriMilli.V3.Plan
