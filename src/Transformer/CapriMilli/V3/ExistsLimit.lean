module

public import Transformer.CapriMilli.V3.ExistsReadings

/-!
# Weights that answer: the stream in the limit, block by block

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, on the checkpoint of
`ExistsWeights.lean`. For a question `(a, b, c)` each block reads one place of a line (`Plan.read`):
the blocks `0` and `1` the place of `a / b` among the quotients, the later blocks the number
`a / b + c` before reduction modulo `97`. `Plan.limitRow` is the row of the third position after
some blocks when the scale of `Up` tends to infinity. Here are its values at the slots and the fact
that every unit switches at its own place (`reading_pos_iff`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3.Plan

open Capri (Channel Row rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Landscape.Neural (dense meanSquare)

variable {shape : Shape} (plan : Plan shape) (question : Question)

/-- What the construction asks of the shape and of the sizes. All of it can be checked on numbers;
`exists_fits` in `Exists.lean` finds sizes for every shape with enough heads, channels, blocks and
units. -/
structure Fits : Prop where
  small_pos : 0 < plan.small
  heads : 3 ≤ (shape.heads : ℕ)
  units : 128 ≤ (divisionShape shape).projectedWidth
  row_size : plan.letter ^ 2 + 1 + (200 * plan.small) ^ 2 + (96 * plan.small) ^ 2 <
    Fintype.card (Channel (divisionShape shape).toShape)
  quotient_size : (96 * plan.small / writeScale (divisionShape shape)) ^ 2 <
    Fintype.card (Channel (divisionShape shape).toShape)
  push_size : (plan.push / writeScale (divisionShape shape)) ^ 2 <
    Fintype.card (Channel (divisionShape shape).toShape)
  mixes : ∀ value : Fin 3 → ℝ, ∑ look, plan.mix look * ∑ earlier,
    Real.exp (lookScore (sharpness (divisionShape shape) 2) look earlier) /
      (∑ other, Real.exp (lookScore (sharpness (divisionShape shape) 2) look other)) *
        value earlier = value 0 - value 1

attribute [local instance] fact97 in
/-- The quotient `a / b`. -/
def quotientOf (question : Question) : ZMod 97 := question.1.1 / (question.1.2 : ZMod 97)

/-- The place that a block reads. -/
def read (block : ℕ) : ℕ :=
  if block < 2 then plan.logarithm question.1.1 + 95 - plan.logarithm (question.1.2 : ZMod 97)
  else (quotientOf question).val + question.2.val

/-- What the attention of block `0` adds to the stream. -/
noncomputable def attended : Place → ℝ :=
  writeScale (divisionShape shape) • Pi.single (.inr .difference)
    (squash rowEps (Fintype.card (Channel (divisionShape shape).toShape))
      (plan.small * plan.logarithm question.1.1 -
        plan.small * plan.logarithm (question.1.2 : ZMod 97)))

/-- The row of the third position after some blocks, in the limit. -/
noncomputable def limitRow : ℕ → Place → ℝ
  | 0 => plan.rowValues question.2
  | block + 1 => limitRow block + (if block = 0 then plan.attended question else 0) +
      writeScale (divisionShape shape) • plan.stage block (plan.read question block)

/-- The row that a block's units read. -/
noncomputable def limitMiddle (block : ℕ) : Place → ℝ :=
  plan.limitRow question block + if block = 0 then plan.attended question else 0

variable {plan}

theorem stage_slot {slot : Slot} (other : slot ≠ .quotient) (block place : ℕ) :
    plan.stage block place (.inr slot) = 0 := by
  unfold stage
  split_ifs <;> simp [other]

theorem limitMiddle_constant (block : ℕ) :
    plan.limitMiddle question block (.inr .constant) = 1 := by
  induction block with
  | zero => simp [limitMiddle, limitRow, rowValues, attended]
  | succ block step =>
    rw [← step]
    simp [limitMiddle, limitRow, stage_slot]

theorem limitMiddle_summand (block : ℕ) :
    plan.limitMiddle question block (.inr .summand) = plan.small * question.2.val := by
  induction block with
  | zero => simp [limitMiddle, limitRow, rowValues, attended]
  | succ block step =>
    rw [← step]
    simp [limitMiddle, limitRow, stage_slot]

/-- Every block after the attention of block `0` finds the difference of the logarithms. -/
theorem limitMiddle_difference (block : ℕ) :
    plan.limitMiddle question block (.inr .difference) =
      plan.attended question (.inr .difference) := by
  induction block with
  | zero => simp [limitMiddle, limitRow, rowValues]
  | succ block step =>
    rw [← step]
    simp [limitMiddle, limitRow, stage_slot]

/-- The blocks after `1` find the quotient: one of the blocks `0` and `1` has written it. -/
theorem limitRow_quotient (block : ℕ) : plan.limitRow question (block + 2) (.inr .quotient) =
    plan.small * (quotientOf question).val := by
  have scale_ne := (writeScale_pos (divisionShape shape)).ne'
  have line : plan.quotient (plan.read question 0) = quotientOf question :=
    plan.quotient_eq _ _
  have same : plan.read question 1 = plan.read question 0 := rfl
  induction block with
  | zero =>
    by_cases low : plan.read question 0 < 127 <;>
      simp [limitRow, attended, stage, same, low, line, rowValues, mul_div_cancel₀ _ scale_ne]
  | succ block step =>
    rw [show block + 1 + 2 = (block + 2) + 1 from rfl, limitRow, Pi.add_apply, Pi.add_apply, step]
    simp only [stage]
    split_ifs <;> simp_all

theorem level_strictMono (small_pos : 0 < plan.small) (block : ℕ) :
    StrictMono (plan.level block) := by
  have card_pos : (0 : ℝ) < Fintype.card (Channel (divisionShape shape).toShape) := by
    rw [card_channel]
    exact_mod_cast Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos)
  intro low high less
  unfold level
  split_ifs
  · refine mul_lt_mul_of_pos_left (squash_strictMono rowEps_pos card_pos ?_) (writeScale_pos _)
    exact mul_lt_mul_of_pos_left (by linarith) small_pos
  · exact mul_lt_mul_of_pos_left less small_pos

/-- What a unit reads in the limit. -/
theorem reading_eq (block unit : ℕ) :
    ∑ channel, spread plan.channels (plan.limitMiddle question block) channel *
        spread plan.channels (plan.probe block unit) channel =
      plan.level block (plan.read question block) -
        plan.level block ((start block + unit : ℕ) - 1 / 2) := by
  rw [sum_spread_mul]
  simp only [spread_apply, sum_place, probe, limitMiddle_constant, limitMiddle_summand,
    limitMiddle_difference, mul_zero, Finset.sum_const_zero]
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
      simp [limitMiddle, limitRow_quotient]
    simp only [early, ite_false, level, read, quotient]
    push_cast
    ring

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

end Transformer.CapriMilli.V3.Plan
