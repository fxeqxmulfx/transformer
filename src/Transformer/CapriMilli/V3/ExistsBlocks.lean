module

public import Transformer.CapriMilli.V3.ExistsAttended

/-!
# Weights that answer: each block does its part

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, on the checkpoint of
`ExistsWeights.lean`. A block's staircase serves `128` places from its start on: it is silent before
them (`stage_eq_zero`) and has nothing new to write after them (`stage_settled`). So when the scale
of `Up` tends to infinity, the third row of the stream after a block tends to the next
`Plan.limitRow` (`tendsto_visit`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3.Plan

open Filter Topology
open Capri (Layer Row)
open Grokking.FlatSpectrum.DivisionSum (Question)

variable {shape : Shape} {plan : Plan shape} {activationBound : ℝ} (question : Question)

/-- Before its start a block writes nothing. -/
theorem stage_eq_zero {block place : ℕ} (early : place < start block) :
    plan.stage block place = 0 := by
  unfold start at early
  unfold stage
  split_ifs at early with even
  · omega
  · rw [ite_eq_right (by simp [even, early])]

/-- Past its last unit a block has nothing new to write. -/
theorem stage_settled (fits : plan.Fits) (block : ℕ)
    (past : start block + (divisionShape shape).projectedWidth ≤ plan.read question block) :
    plan.stage block (start block + ((divisionShape shape).projectedWidth - 1)) =
      plan.stage block (plan.read question block) := by
  have units := fits.units
  have quotient_lt := ZMod.val_lt (quotientOf question)
  have summand_lt := ZMod.val_lt question.2
  generalize (divisionShape shape).projectedWidth = count at units past ⊢
  unfold stage
  by_cases even : block % 2 = 0
  · simp only [start, even, ite_true] at past ⊢
    rw [ite_eq_right (by simp only [iff_true]; omega),
      ite_eq_right (by simp only [iff_true]; omega)]
  · simp only [start, even, ite_false] at past ⊢
    by_cases early : block < 2
    · rw [plan.quotient_eq_zero _ (by omega), plan.quotient_eq_zero _ (by omega)]
      have last : 127 ≤ 127 + (count - 1) := Nat.le_add_right _ _
      have place : 127 ≤ plan.read question block := (Nat.le_add_right _ _).trans past
      simp only [iff_false, not_lt, last, place, early, ite_true]
    · simp only [read, early, ite_false] at past
      omega

/-- **Each block does its part**: its units write the stage of the place they read. -/
theorem tendsto_visit (fits : plan.Fits) (bound_pos : 0 < activationBound)
    {block : Layer (divisionShape shape).toShape}
    {rows : ℝ → Fin 3 → Row (divisionShape shape).toShape ℝ}
    (converges : Tendsto (fun scale => rows scale 2) atTop
      (𝓝 (spread plan.channels (plan.limitRow question block.val))))
    (one : ∀ scale position, rows scale position (plan.channels (.inr .constant)) = 1)
    (fresh : block.val = 0 → ∀ scale position, rows scale position =
      tableRow (plan.weights activationBound scale) (questionTokens question position)) :
    Tendsto (fun scale =>
      visit activationBound (plan.weights activationBound scale) block (rows scale) 2)
      atTop (𝓝 (spread plan.channels (plan.limitRow question (block.val + 1)))) := by
  have middle := tendsto_afterAttention question fits converges one fresh
  have units : 0 < (divisionShape shape).projectedWidth := by linarith [fits.units]
  have write := tendsto_feedForwardWrite_staircase bound_pos (block := block)
    (weights := plan.weights activationBound) (start := start block.val)
    (probe := fun unit => spread plan.channels (plan.probe block unit))
    (write := fun place => spread plan.channels (plan.stage block place))
    (fun _ _ _ => rfl) (fun _ _ _ => rfl) middle
    (fun unit => reading_ne_zero question fits.small_pos block.val unit)
    (fun unit => reading_pos_iff question fits.small_pos block.val unit) units
    (fun place => fits.stage_below block.val place)
    (fun early => by rw [stage_eq_zero early, spread_zero])
    (fun past => by rw [stage_settled question fits block.val past])
  rw [limitRow_succ, spread_add_smul]
  exact tendsto_pi_nhds.2 fun channel => (tendsto_pi_nhds.1 middle channel).add
    ((tendsto_pi_nhds.1 write channel).const_mul _)

end Transformer.CapriMilli.V3.Plan
