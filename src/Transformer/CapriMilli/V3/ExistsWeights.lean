module

public import Transformer.CapriMilli.V3.Division
public import Transformer.CapriMilli.V3.ExistsAttention
public import Transformer.CapriMilli.V3.ExistsLogarithm
public import Transformer.CapriMilli.V3.ExistsStaircase

/-!
# Weights that answer: the checkpoint

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`; the task is that of
`Division.lean`. The checkpoint is written by hand, not trained.

It uses `102` channels: one for each residue (a one-hot letter, which is also what the readout
compares with) and five `Slot`s. The row of a residue `x` holds its letter, the constant `1`, its
logarithm and the number `x` itself, both times a small factor. Then, at the position of `c`,

* the attention of block `0` writes `log a - log b`, with the logarithms of `QuotientLine`;
* the units of blocks `0` and `1` turn this difference into the residue `a / b`, block `0` below
  the place `127` of the line and block `1` from there on;
* the units of blocks `2` and `3` turn the sum `a / b + c`, a number between `0` and `192`, into
  the letter of the answer, again below `127` and from there on.

All other writes are zero. The matrices `Up` carry a common factor `scale`, which will be large.
The offsets are `0` and the gains `1`, as before training.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Head HeadChannel Inner Layer Row rowEps)

/-- The channels that are not letters. -/
inductive Slot
  /-- Holds `1` in every row. -/
  | constant
  /-- The logarithm of the token. -/
  | exponent
  /-- The token as a number. -/
  | summand
  /-- What the attention writes. -/
  | difference
  /-- The quotient `a / b` as a number. -/
  | quotient
  deriving DecidableEq, Fintype

/-- A letter for each residue, and the slots. -/
abbrev Place := ZMod 97 ⊕ Slot

theorem card_place : Fintype.card Place = 102 := by
  rw [Fintype.card_sum, ZMod.card]
  rfl

theorem sum_place (values : Place → ℝ) : ∑ place, values place =
    ∑ residue, values (.inl residue) + (values (.inr .constant) + values (.inr .exponent) +
      values (.inr .summand) + values (.inr .difference) + values (.inr .quotient)) := by
  rw [Fintype.sum_sum_type]
  have slots : (Finset.univ : Finset Slot) =
      {.constant, .exponent, .summand, .difference, .quotient} := by decide
  rw [slots]
  simp [add_assoc]

/-- The choices of the construction: the channels, the mixture of the three heads, the size of a
letter in the table, the size of the answer's letter in the stream, and the small factor. -/
structure Plan (shape : Shape) extends QuotientLine where
  channels : Place ↪ Channel (divisionShape shape).toShape
  mix : Fin 3 → ℝ
  letter : ℝ
  push : ℝ
  small : ℝ

namespace Plan

variable {shape : Shape} (plan : Plan shape)

/-- The normalized row of a residue. -/
def rowValues (residue : ZMod 97) : Place → ℝ
  | .inl other => if other = residue then plan.letter else 0
  | .inr .constant => 1
  | .inr .exponent => plan.small * plan.logarithm residue
  | .inr .summand => plan.small * residue.val
  | .inr .difference | .inr .quotient => 0

/-- The first place that a block serves: `0` for the blocks `0` and `2`, `127` for `1` and `3`. -/
def start (block : ℕ) : ℕ := if block % 2 = 0 then 0 else 127

/-- The write of a block at a place of its line: the blocks `0` and `1` write the quotient, the
blocks `2` and `3` the letter of the answer, and the later blocks nothing. The division by `γ`
cancels the factor of the stream. -/
noncomputable def stage (block place : ℕ) : Place → ℝ :=
  if place < 127 ↔ block % 2 = 0 then
    if block < 2 then
      Pi.single (.inr .quotient)
        (plan.small * (plan.quotient place).val / writeScale (divisionShape shape))
    else if block < 4 then
      Pi.single (.inl (place : ZMod 97)) (plan.push / writeScale (divisionShape shape))
    else 0
  else 0

/-- What a block reads at a place of its line, as an increasing function of the place. The
difference of the logarithms has gone through RMSNorm and the factor `γ`; the sum has not. -/
noncomputable def level (block : ℕ) (place : ℝ) : ℝ :=
  if block < 2 then writeScale (divisionShape shape) *
    squash rowEps (Fintype.card (Channel (divisionShape shape).toShape))
      (plan.small * (place - 95))
  else plan.small * place

/-- What a unit reads, before the factor `scale`. It switches half a step before its place. -/
noncomputable def probe (block unit : ℕ) : Place → ℝ
  | .inl _ | .inr .exponent => 0
  | .inr .constant => -plan.level block ((start block + unit : ℕ) - 1 / 2)
  | .inr .difference => if block < 2 then 1 else 0
  | .inr .summand | .inr .quotient => if block < 2 then 0 else 1

/-- **The checkpoint.** -/
noncomputable def weights (activationBound scale : ℝ) : Weights (divisionShape shape)
  | .table token channel =>
    unnormalize rowEps (spread plan.channels (plan.rowValues (token.val : ZMod 97))) channel
  | .projection _ role input (head, output) =>
    if role = 0 then
      if input = plan.channels (.inr .constant) ∧ (head.val = 1 ∨ head.val = 2) then
        aim (divisionShape shape) (head.val - 2) output else 0
    else if role = 1 then
      if input = plan.channels (.inr .constant) then aim (divisionShape shape) 0 output else 0
    else if input = plan.channels (.inr .exponent) then aim (divisionShape shape) 0 output else 0
  | .out block (head, input) output =>
    if block.val = 0 ∧ output = plan.channels (.inr .difference) then
      (if few : head.val < 3 then plan.mix ⟨head.val, few⟩ else 0) *
        aim (divisionShape shape) 0 input
    else 0
  | .up block input unit => scale * spread plan.channels (plan.probe block unit) input
  | .down block unit output => staircaseStep activationBound (start block)
      (fun place => spread plan.channels (plan.stage block place)) unit output
  | .offset _ => 0
  | .gain _ _ => 1

end Plan

end Transformer.CapriMilli.V3
