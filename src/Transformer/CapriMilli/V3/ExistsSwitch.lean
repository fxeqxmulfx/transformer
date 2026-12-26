module

public import Transformer.CapriMilli.V3.ExistsLimit

/-!
# Weights that answer: each unit switches at its own place

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, on the checkpoint of
`ExistsWeights.lean`. In the limit a unit of a block reads the level of the question's place minus
the level half a step before its own place (`reading_eq`). The level increases with the place
(`level_strictMono`), RMSNorm or not, so exactly the units up to the place of the question are on
(`reading_pos_iff`). The writes of the units, and the rows of the table, have mean square below `1`,
so RMSNorm reaches them (`Fits.rowValues_below`, `Fits.stage_below`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3.Plan

open Capri (Channel rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question)
open Landscape.Neural (meanSquare)

variable {shape : Shape} {plan : Plan shape} (question : Question)

theorem card_channel_pos : (0 : ℝ) < Fintype.card (Channel (divisionShape shape).toShape) := by
  rw [card_channel]
  exact_mod_cast Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos)

theorem level_strictMono (small_pos : 0 < plan.small) (block : ℕ) :
    StrictMono (plan.level block) := by
  intro low high less
  unfold level
  split_ifs
  · refine mul_lt_mul_of_pos_left (squash_strictMono rowEps_pos card_channel_pos ?_)
      (writeScale_pos _)
    exact mul_lt_mul_of_pos_left (by linarith) small_pos
  · exact mul_lt_mul_of_pos_left less small_pos

/-- What a unit whose reading is `0` at `place` reads in the limit. -/
theorem reading_at (block : ℕ) (place : ℝ) :
    ∑ channel, spread plan.channels (plan.limitMiddle question block) channel *
        spread plan.channels (plan.probeAt block place) channel =
      plan.level block (plan.read question block) - plan.level block place := by
  have constant : plan.limitMiddle question block (.inr .constant) = 1 := by
    rw [limitMiddle, Pi.add_apply, attended_slot question (by decide),
      limitRow_slot question (by decide) (by decide), rowValues, add_zero]
  have summand : plan.limitMiddle question block (.inr .summand) =
      plan.small * question.2.val := by
    rw [limitMiddle, Pi.add_apply, attended_slot question (by decide),
      limitRow_slot question (by decide) (by decide), rowValues, add_zero]
  rw [sum_spread_mul]
  simp only [spread_apply, sum_place, probeAt, constant, summand, limitMiddle_difference, mul_zero,
    Finset.sum_const_zero]
  by_cases early : block < 2
  · have inside : plan.logarithm (question.1.2 : ZMod 97) ≤ plan.logarithm question.1.1 + 95 :=
      (plan.unit_le question.1.2).trans (Nat.le_add_left _ _)
    simp only [early, ite_true, level, read, attended, Nat.cast_sub inside, Pi.smul_apply,
      Pi.single_eq_same, smul_eq_mul]
    push_cast
    ring_nf
  · obtain ⟨rest, rfl⟩ := Nat.exists_eq_add_of_le' (not_lt.1 early)
    have quotient : plan.limitMiddle question (rest + 2) (.inr .quotient) =
        plan.small * (quotientOf question).val := by
      rw [limitMiddle, Pi.add_apply, attended_slot question (by decide), limitRow_quotient,
        add_zero]
    simp only [early, ite_false, level, read, quotient]
    push_cast
    ring

/-- What a unit of the switches reads in the limit. -/
theorem reading_eq (block unit : ℕ) :
    ∑ channel, spread plan.channels (plan.limitMiddle question block) channel *
        spread plan.channels (plan.probe block unit) channel =
      plan.level block (plan.read question block) -
        plan.level block ((start block + unit : ℕ) - 1 / 2) :=
  reading_at question block _

/-- **The units up to the place of the question are on, the others off.** -/
theorem reading_pos_iff (small_pos : 0 < plan.small) (block unit : ℕ) :
    0 < ∑ channel, spread plan.channels (plan.limitMiddle question block) channel *
        spread plan.channels (plan.probe block unit) channel ↔
      start block + unit ≤ plan.read question block := by
  rw [reading_eq, sub_pos, (level_strictMono small_pos block).lt_iff_lt]
  constructor <;> intro less
  · by_contra later
    have above : (plan.read question block : ℝ) + 1 ≤ (start block + unit : ℕ) := by
      exact_mod_cast not_le.1 later
    linarith
  · have above : ((start block + unit : ℕ) : ℝ) ≤ plan.read question block := by
      exact_mod_cast less
    linarith

/-- No unit stands on the place of a question. -/
theorem reading_ne_zero (small_pos : 0 < plan.small) (block unit : ℕ) :
    ∑ channel, spread plan.channels (plan.limitMiddle question block) channel *
        spread plan.channels (plan.probe block unit) channel ≠ 0 := by
  rw [reading_eq, sub_ne_zero, (level_strictMono small_pos block).injective.ne_iff]
  intro same
  have doubled : (2 * plan.read question block + 1 : ℕ) = ((2 * (start block + unit) : ℕ) : ℝ) := by
    push_cast at same ⊢
    linarith
  have parity : 2 * plan.read question block + 1 = 2 * (start block + unit) := by
    exact_mod_cast doubled
  omega

/-- The rows of the table have mean square below `1`, so RMSNorm can write them. -/
theorem Fits.rowValues_below (fits : plan.Fits) (residue : ZMod 97) :
    meanSquare (spread plan.channels (plan.rowValues residue)) < 1 := by
  have small_pos := fits.small_pos
  have logarithm_le : (plan.logarithm residue : ℝ) ≤ 200 := by
    exact_mod_cast plan.logarithm_le residue
  have residue_le : (residue.val : ℝ) ≤ 96 := by
    exact_mod_cast Nat.le_of_lt_succ (ZMod.val_lt residue)
  have first : (plan.small * plan.logarithm residue) ^ 2 ≤ (200 * plan.small) ^ 2 := by
    rw [mul_comm plan.small]
    gcongr
  have second : (plan.small * residue.val) ^ 2 ≤ (96 * plan.small) ^ 2 := by
    rw [mul_comm plan.small]
    gcongr
  rw [meanSquare_spread, div_lt_one card_channel_pos, sum_place]
  simp only [rowValues, sum_sq_letters]
  linarith [fits.row_size]

/-- The writes of the units have mean square below `1`. -/
theorem Fits.stage_below (fits : plan.Fits) (block place : ℕ) :
    meanSquare (spread plan.channels (plan.stage block place)) < 1 := by
  have scale_pos := writeScale_pos (divisionShape shape)
  have small_pos := fits.small_pos
  have silent : meanSquare (spread plan.channels (0 : Place → ℝ)) < 1 := by
    simp [meanSquare]
  unfold stage
  split_ifs
  · rw [meanSquare_spread_single, div_lt_one card_channel_pos]
    refine lt_of_le_of_lt ?_ fits.quotient_size
    have quotient_le : ((plan.quotient place).val : ℝ) ≤ 96 := by
      exact_mod_cast Nat.le_of_lt_succ (ZMod.val_lt _)
    rw [mul_comm plan.small]
    gcongr
  · rw [meanSquare_letters, div_lt_one card_channel_pos]
    exact fits.push_size
  · exact silent
  · exact silent

end Transformer.CapriMilli.V3.Plan
