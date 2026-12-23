module

public import Transformer.CapriMilli.V3.ExistsErase

/-!
# Weights that answer: the stream in the limit, block by block

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, on the checkpoint of
`ExistsWeights.lean`. For a question `(a, b, c)` each block reads one place of a line (`Plan.read`):
the blocks `0` and `1` the place of `a / b` among the quotients, the later blocks the number
`a / b + c` before reduction modulo `97`. `Plan.limitRow` is the row of the third position after
some blocks when the scale of `Up` tends to infinity. Here are its values at the slots
(`limitMiddle_difference`, `limitRow_quotient`) and at the letters: after the blocks only the
letter of the answer is left (`limitRow_letter`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3.Plan

open Capri (Channel Row rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)

variable {shape : Shape} (plan : Plan shape) (question : Question)

/-- What the construction asks of the shape and of the sizes. All of it can be checked on numbers;
`exists_plan` in `Exists.lean` finds sizes for every shape with enough heads, channels and units. -/
structure Fits : Prop where
  small_pos : 0 < plan.small
  heads : 4 ≤ (shape.heads : ℕ)
  units : 128 ≤ (divisionShape shape).projectedWidth
  row_size : plan.letter ^ 2 + 1 + (200 * plan.small) ^ 2 + (96 * plan.small) ^ 2 <
    Fintype.card (Channel (divisionShape shape).toShape)
  quotient_size : (96 * plan.small / writeScale (divisionShape shape)) ^ 2 <
    Fintype.card (Channel (divisionShape shape).toShape)
  erased_size : plan.erased ^ 2 < Fintype.card (Channel (divisionShape shape).toShape)
  push_size : (plan.push / writeScale (divisionShape shape)) ^ 2 <
    Fintype.card (Channel (divisionShape shape).toShape)
  difference_mixes : ∀ value : Fin 3 → ℝ, ∑ look, plan.differenceMix look * ∑ position,
    gazeWeight (sharpness (divisionShape shape) 2) (differenceGaze look) position *
      value position = value 0 - value 1
  last_mixes : ∀ value : Fin 3 → ℝ, ∑ look, plan.lastMix look * ∑ position,
    gazeWeight (sharpness (divisionShape shape) 2) (lastGaze look) position *
      value position = value 2

attribute [local instance] fact97 in
/-- The quotient `a / b`. -/
def quotientOf (question : Question) : ZMod 97 := question.1.1 / (question.1.2 : ZMod 97)

/-- The place that a block reads. -/
def read (block : ℕ) : ℕ :=
  if block < 2 then plan.logarithm question.1.1 + 95 - plan.logarithm (question.1.2 : ZMod 97)
  else (quotientOf question).val + question.2.val

/-- What the attention of a block adds to the stream, in the limit. -/
noncomputable def attended (block : ℕ) : Place → ℝ :=
  writeScale (divisionShape shape) • if block = 0 then Pi.single (.inr .difference)
    (squash rowEps (Fintype.card (Channel (divisionShape shape).toShape))
      (plan.small * plan.logarithm question.1.1 -
        plan.small * plan.logarithm (question.1.2 : ZMod 97)))
  else if block < 3 then letters (-plan.erased) question.2 else 0

/-- The row of the third position after some blocks, in the limit. -/
noncomputable def limitRow : ℕ → Place → ℝ
  | 0 => plan.rowValues question.2
  | block + 1 => limitRow block + plan.attended question block +
      writeScale (divisionShape shape) • plan.stage block (plan.read question block)

/-- The row that a block's units read. -/
noncomputable def limitMiddle (block : ℕ) : Place → ℝ :=
  plan.limitRow question block + plan.attended question block

variable {plan}

theorem limitRow_succ (block : ℕ) : plan.limitRow question (block + 1) =
    plan.limitMiddle question block +
      writeScale (divisionShape shape) • plan.stage block (plan.read question block) := rfl

theorem attended_slot {slot : Slot} (other : slot ≠ .difference) (block : ℕ) :
    plan.attended question block (.inr slot) = 0 := by
  unfold attended
  split_ifs <;> simp [other]

/-- A slot that no block writes to keeps the value of the table. -/
theorem limitRow_slot {slot : Slot} (first : slot ≠ .difference) (second : slot ≠ .quotient)
    (block : ℕ) : plan.limitRow question block (.inr slot) =
      plan.rowValues question.2 (.inr slot) := by
  induction block with
  | zero => rfl
  | succ block step =>
    rw [limitRow, Pi.add_apply, Pi.add_apply, step, attended_slot question first, Pi.smul_apply,
      stage_slot plan second, smul_zero, add_zero, add_zero]

/-- Every block after the attention of block `0` finds the difference of the logarithms. -/
theorem limitMiddle_difference (block : ℕ) :
    plan.limitMiddle question block (.inr .difference) =
      plan.attended question 0 (.inr .difference) := by
  induction block with
  | zero => simp [limitMiddle, limitRow, rowValues]
  | succ block step =>
    rw [← step, limitMiddle, limitRow_succ]
    simp only [Pi.add_apply, Pi.smul_apply,
      stage_slot plan (by decide : Slot.difference ≠ .quotient)]
    by_cases early : block + 1 < 3 <;> simp [attended, early]

/-- The blocks after `1` find the quotient: one of the blocks `0` and `1` has written it. -/
theorem limitRow_quotient (block : ℕ) : plan.limitRow question (block + 2) (.inr .quotient) =
    plan.small * (quotientOf question).val := by
  have scale_ne := (writeScale_pos (divisionShape shape)).ne'
  have line : plan.quotient (plan.read question 0) = quotientOf question :=
    plan.quotient_eq _ _
  have same : plan.read question 1 = plan.read question 0 := rfl
  have silent (number : ℕ) : plan.attended question number (.inr .quotient) = 0 :=
    attended_slot question (by decide) number
  induction block with
  | zero =>
    simp only [limitRow, Pi.add_apply, silent]
    by_cases low : plan.read question 0 < 127 <;>
      simp [stage, same, low, line, rowValues, mul_div_cancel₀ _ scale_ne]
  | succ block step =>
    rw [show block + 1 + 2 = (block + 2) + 1 from rfl, limitRow, Pi.add_apply, Pi.add_apply, step,
      silent]
    simp only [stage]
    split_ifs <;> simp_all

/-- The attention of blocks `1` and `2` takes the letter of `c` away. -/
theorem limitRow_erased (index : Fin 49) :
    plan.limitRow question 1 (.inl index) = plan.letter * code question.2 index ∧
      plan.limitRow question 2 (.inl index) = plan.letter / 2 * code question.2 index ∧
        plan.limitMiddle question 2 (.inl index) = 0 := by
  have scale_ne := (writeScale_pos (divisionShape shape)).ne'
  have half : writeScale (divisionShape shape) * plan.erased = plan.letter / 2 :=
    mul_div_cancel₀ _ scale_ne
  have quiet (block place : ℕ) (early : block < 2) : plan.stage block place (.inl index) = 0 := by
    unfold stage
    split_ifs <;> simp
  have one : plan.limitRow question 1 (.inl index) = plan.letter * code question.2 index := by
    simp [limitRow, rowValues, attended, quiet 0]
  have two : plan.limitRow question 2 (.inl index) = plan.letter / 2 * code question.2 index := by
    rw [limitRow, Pi.add_apply, Pi.add_apply, one, Pi.smul_apply, quiet 1 _ (by decide)]
    simp only [attended, one_ne_zero, ite_false, Pi.smul_apply, smul_eq_mul]
    norm_num
    linear_combination -code question.2 index * half
  refine ⟨one, two, ?_⟩
  rw [limitMiddle, Pi.add_apply, two]
  simp only [attended, Pi.smul_apply, smul_eq_mul]
  norm_num
  linear_combination -code question.2 index * half

attribute [local instance] fact97 in
/-- **After block `3` only the letter of the answer is left.** -/
theorem limitRow_letter (block : ℕ) (index : Fin 49) :
    plan.limitRow question (block + 4) (.inl index) =
      plan.push * code (answer question) index := by
  have scale_ne := (writeScale_pos (divisionShape shape)).ne'
  have same : plan.read question 3 = plan.read question 2 := rfl
  have reduced : ((plan.read question 2 : ℕ) : ZMod 97) = answer question := by
    simp [read, answer, quotientOf]
  have quiet (number : ℕ) (late : 3 ≤ number) :
      plan.attended question number (.inl index) = 0 := by
    simp [attended, late.not_gt, show number ≠ 0 by omega]
  have whole : writeScale (divisionShape shape) * (plan.push / writeScale (divisionShape shape) *
      code (answer question) index) = plan.push * code (answer question) index := by
    rw [← mul_assoc, mul_div_cancel₀ _ scale_ne]
  induction block with
  | zero =>
    rw [show 0 + 4 = 3 + 1 from rfl, limitRow, Pi.add_apply, Pi.add_apply, quiet 3 le_rfl,
      limitRow_succ, Pi.add_apply, (limitRow_erased question index).2.2]
    by_cases low : plan.read question 2 < 127 <;>
      simp [stage, same, low, reduced, whole]
  | succ block step =>
    rw [show block + 1 + 4 = (block + 4) + 1 from rfl, limitRow, Pi.add_apply, Pi.add_apply, step,
      quiet _ (by omega)]
    simp [stage]

end Transformer.CapriMilli.V3.Plan
