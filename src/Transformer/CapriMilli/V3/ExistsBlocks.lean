module

public import Transformer.CapriMilli.V3.ExistsLimit

/-!
# Weights that answer: each block does its part

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, on the checkpoint of
`ExistsWeights.lean`. When the scale of `Up` tends to infinity, the third row of the stream after
each block tends to `Plan.limitRow` (`tendsto_visit`), and so does the row after the whole pass
(`tendsto_hidden`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3.Plan

open Filter Topology
open Capri (Channel Layer Row rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question)
open Landscape.Neural (dense meanSquare)

variable {shape : Shape} {plan : Plan shape} {activationBound : ℝ} (question : Question)

theorem card_channel_pos : (0 : ℝ) < Fintype.card (Channel (divisionShape shape).toShape) := by
  rw [card_channel]
  exact_mod_cast Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos)

/-- The rows of the table have mean square below `1`, so RMSNorm can write them. -/
theorem Fits.rowValues_below (fits : plan.Fits) (residue : ZMod 97) :
    meanSquare (spread plan.channels (plan.rowValues residue)) < 1 := by
  have logarithm_le : (plan.logarithm residue : ℝ) ≤ 200 := by
    exact_mod_cast plan.logarithm_le residue
  have residue_le : (residue.val : ℝ) ≤ 96 := by
    exact_mod_cast Nat.le_of_lt_succ (ZMod.val_lt residue)
  have first : (plan.small * plan.logarithm residue) ^ 2 ≤ (200 * plan.small) ^ 2 := by
    have := fits.small_pos
    rw [mul_comm plan.small]
    gcongr
  have second : (plan.small * residue.val) ^ 2 ≤ (96 * plan.small) ^ 2 := by
    have := fits.small_pos
    rw [mul_comm plan.small]
    gcongr
  rw [meanSquare_spread, div_lt_one card_channel_pos, sum_place]
  simp only [rowValues, ite_pow, zero_pow two_ne_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  linarith [fits.row_size]

/-- The writes of the blocks have mean square below `1`. -/
theorem Fits.stage_below (fits : plan.Fits) (block place : ℕ) :
    meanSquare (spread plan.channels (plan.stage block place)) < 1 := by
  have scale_pos := writeScale_pos (divisionShape shape)
  have silent : meanSquare (spread plan.channels (0 : Place → ℝ)) < 1 := by
    simp [meanSquare]
  unfold stage
  split_ifs
  · rw [meanSquare_spread_single, div_lt_one card_channel_pos]
    refine lt_of_le_of_lt ?_ fits.quotient_size
    have quotient_le : ((plan.quotient place).val : ℝ) ≤ 96 := by
      exact_mod_cast Nat.le_of_lt_succ (ZMod.val_lt _)
    have := fits.small_pos
    rw [mul_comm plan.small]
    gcongr
  · rw [meanSquare_spread_single, div_lt_one card_channel_pos]
    exact fits.push_size
  · exact silent
  · exact silent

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
    rw [ite_eq_right (by simp only [iff_true]; omega), ite_eq_right (by simp only [iff_true]; omega)]
  · simp only [start, even, ite_false] at past ⊢
    by_cases early : block < 2
    · rw [plan.quotient_eq_zero _ (by omega), plan.quotient_eq_zero _ (by omega)]
      have last : 127 ≤ 127 + (count - 1) := Nat.le_add_right _ _
      have place : 127 ≤ plan.read question block := (Nat.le_add_right _ _).trans past
      simp only [iff_false, not_lt, last, place, early, ite_true]
    · simp only [read, early, ite_false] at past
      omega

/-- The row that the units of a block read tends to its limit. The attention works in block `0`
only, which sees the rows of the table. -/
theorem tendsto_afterAttention (fits : plan.Fits) {block : Layer (divisionShape shape).toShape}
    {rows : ℝ → Fin 3 → Row (divisionShape shape).toShape ℝ}
    (converges : Tendsto (fun scale => rows scale 2) atTop
      (𝓝 (spread plan.channels (plan.limitRow question block.val))))
    (fresh : block.val = 0 → ∀ scale position, rows scale position =
      tableRow (plan.weights activationBound scale) (questionTokens question position)) :
    Tendsto (fun scale => afterAttention (plan.weights activationBound scale) block (rows scale) 2)
      atTop (𝓝 (spread plan.channels (plan.limitMiddle question block.val))) := by
  by_cases first : block.val = 0
  · have row (scale : ℝ) (position : Fin 3) (residue : ZMod 97)
        (token : questionTokens (shape := shape) question position = residueToken residue) :
        rows scale position = spread plan.channels (plan.rowValues residue) := by
      rw [fresh first, token, tableRow_weights _ _ _ _ (fits.rowValues_below residue)]
    have numerator (scale : ℝ) := row scale 0 question.1.1 rfl
    have denominator (scale : ℝ) := row scale 1 question.1.2 rfl
    have summand (scale : ℝ) := row scale 2 question.2 rfl
    refine tendsto_const_nhds.congr fun scale => ?_
    have attention := attentionWrite_weights plan activationBound scale fits.heads fits.mixes
      (visible := fun key : Fin (2 + 1) => rows scale key) (fun key => by
        fin_cases key
        · exact (congrFun (numerator scale) _).trans (spread_apply _ _ _)
        · exact (congrFun (denominator scale) _).trans (spread_apply _ _ _)
        · exact (congrFun (summand scale) _).trans (spread_apply _ _ _)) first
    refine Eq.trans ?_ (congrArg (addScaled (divisionShape shape) (rows scale 2)) attention).symm
    rw [first, limitMiddle, ite_eq_left rfl, attended, spread_add_smul, summand, numerator,
      denominator, spread_apply, spread_apply]
    rfl
  · refine (converges.congr fun scale => ?_).trans_eq (by simp [limitMiddle, first])
    unfold afterAttention addScaled
    rw [attentionWrite_weights_of_ne _ _ _ _ first]
    simp

/-- **Each block does its part**: its units write the stage of the place they read. -/
theorem tendsto_visit (fits : plan.Fits) (bound_pos : 0 < activationBound)
    {block : Layer (divisionShape shape).toShape}
    {rows : ℝ → Fin 3 → Row (divisionShape shape).toShape ℝ}
    (converges : Tendsto (fun scale => rows scale 2) atTop
      (𝓝 (spread plan.channels (plan.limitRow question block.val))))
    (fresh : block.val = 0 → ∀ scale position, rows scale position =
      tableRow (plan.weights activationBound scale) (questionTokens question position)) :
    Tendsto (fun scale =>
      visit activationBound (plan.weights activationBound scale) block (rows scale) 2)
      atTop (𝓝 (spread plan.channels (plan.limitRow question (block.val + 1)))) := by
  have middle := tendsto_afterAttention question fits converges fresh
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
  rw [limitRow, spread_add_smul]
  exact tendsto_pi_nhds.2 fun channel => (tendsto_pi_nhds.1 middle channel).add
    ((tendsto_pi_nhds.1 write channel).const_mul _)

end Transformer.CapriMilli.V3.Plan
