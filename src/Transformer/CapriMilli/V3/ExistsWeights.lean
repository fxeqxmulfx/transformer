module

public import Transformer.CapriMilli.V3.Division
public import Transformer.CapriMilli.V3.ExistsAttention
public import Transformer.CapriMilli.V3.ExistsLetters
public import Transformer.CapriMilli.V3.ExistsLogarithm
public import Transformer.CapriMilli.V3.ExistsMix
public import Transformer.CapriMilli.V3.ExistsStaircase

/-!
# Weights that answer: the checkpoint

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`; the task is that of
`Division.lean`. The checkpoint is written by hand, not trained.

The table's row of a residue `x` holds its letter, the constant `1`, its logarithm and the number
`x` itself, the last two times a small factor. Then, at the position of `c`,

* the attention of block `0` writes `log a - log b`, with the logarithms of `QuotientLine`;
* the units of blocks `0` and `1` turn this difference into the residue `a / b`, block `0` below
  the place `126` of the line and block `1` from there on;
* the attention of blocks `1` and `2` takes the letter of `c` out of the stream, half of it each,
  since the readout would count it for the class `c`;
* the units of blocks `2` and `3` turn the sum `a / b + c`, a number between `0` and `192`, into
  the letter of the answer, again below `126` and from there on.

All other writes are zero. The matrices `Up` carry a common factor `scale`, which will be large.
The offsets are `0` and the gains `1`, as before training.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel HeadChannel rowEps)

/-- The choices of the construction: the channels, a place among the values of two pairs of heads
for each index of a letter, the mixtures of the heads, the size of a letter in the table, the size
of the answer's letter in the stream, and the small factor. -/
structure Plan (shape : Shape) extends QuotientLine where
  channels : Place ↪ Channel (divisionShape shape).toShape
  site : Fin 49 ↪ Fin 2 × HeadChannel (divisionShape shape).toShape
  differenceMix : Fin 3 → ℝ
  lastMix : Fin 2 → ℝ
  letter : ℝ
  push : ℝ
  small : ℝ

/-- Where a head looks: in block `0` the heads `1` and `2` at the positions of their numbers, in the
later blocks the odd heads between the first two positions, the other heads nowhere. -/
noncomputable def gazeOf (block head : ℕ) : Option ℝ :=
  if block = 0 then if head = 1 then some 1 else if head = 2 then some 2 else none
  else if head % 2 = 1 then some (1 / 2) else none

/-- The query of a head with a gaze, for the position `2`. -/
noncomputable def queryOf (shape : Shape) : Option ℝ → HeadChannel shape.toShape → ℝ
  | none => 0
  | some gaze => aim shape (gaze - 2)

/-- The first place that a block serves: `0` for the blocks `0` and `2`, `126` for `1` and `3`. -/
def start (block : ℕ) : ℕ := if block % 2 = 0 then 0 else 126

namespace Plan

variable {shape : Shape} (plan : Plan shape)

/-- The normalized row of a residue. -/
def rowValues (residue : ZMod 97) : Place → ℝ
  | .inl index => plan.letter * code residue index
  | .inr .constant => 1
  | .inr .exponent => plan.small * plan.logarithm residue
  | .inr .summand => plan.small * residue.val
  | .inr .difference | .inr .quotient => 0

/-- The write of a block's units at a place of its line: the blocks `0` and `1` write the quotient,
the blocks `2` and `3` the letter of the answer, and the later blocks nothing. The division by `γ`
cancels the factor of the stream. -/
noncomputable def stage (block place : ℕ) : Place → ℝ :=
  if place < 126 ↔ block % 2 = 0 then
    if block < 2 then
      Pi.single (.inr .quotient)
        (plan.small * (plan.quotient place).val / writeScale (divisionShape shape))
    else if block < 4 then letters (plan.push / writeScale (divisionShape shape)) place
    else 0
  else 0

theorem stage_slot {slot : Slot} (other : slot ≠ .quotient) (block place : ℕ) :
    plan.stage block place (.inr slot) = 0 := by
  unfold stage
  split_ifs <;> simp [other]

/-- What a block reads at a place of its line, as an increasing function of the place. The
difference of the logarithms has gone through RMSNorm and the factor `γ`; the sum has not. -/
noncomputable def level (block : ℕ) (place : ℝ) : ℝ :=
  if block < 2 then writeScale (divisionShape shape) *
    squash rowEps (Fintype.card (Channel (divisionShape shape).toShape))
      (plan.small * (place - 95))
  else plan.small * place

/-- What a unit reads, before the factor `scale`, whose reading is `0` at a place between those of the
line. -/
noncomputable def probeAt (block : ℕ) (place : ℝ) : Place → ℝ
  | .inl _ | .inr .exponent => 0
  | .inr .constant => -plan.level block place
  | .inr .difference => if block < 2 then 1 else 0
  | .inr .summand | .inr .quotient => if block < 2 then 0 else 1

/-- What a unit of the switches reads. It switches half a step before its place. -/
noncomputable def probe (block unit : ℕ) : Place → ℝ :=
  plan.probeAt block ((start block + unit : ℕ) - 1 / 2)

/-- Half the letter, before the factor `γ`: what each of the blocks `1` and `2` erases. -/
noncomputable def erased : ℝ := plan.letter / 2 / writeScale (divisionShape shape)

/-- The factor of `Out` that makes the normalized write half the letter. Block `1` reads the whole
letter and block `2` the remaining half. -/
noncomputable def eraser (block : ℕ) : ℝ :=
  √(rowEps / (1 - plan.erased ^ 2 / Fintype.card (Channel (divisionShape shape).toShape))) /
    writeScale (divisionShape shape) * if block = 1 then 1 / 2 else 1

/-- **The checkpoint.** -/
noncomputable def weights (activationBound scale : ℝ) : Weights (divisionShape shape)
  | .table token channel =>
    unnormalize rowEps (spread plan.channels (plan.rowValues (token.val : ZMod 97))) channel
  | .projection block role input (head, output) =>
    if role = 0 then if input = plan.channels (.inr .constant) then
      queryOf (divisionShape shape) (gazeOf block head) output else 0
    else if role = 1 then
      if input = plan.channels (.inr .constant) then aim (divisionShape shape) 0 output else 0
    else if block.val = 0 then
      if input = plan.channels (.inr .exponent) then aim (divisionShape shape) 0 output else 0
    else ∑ index, if input = plan.channels (.inl index) ∧ (plan.site index).1.val = head.val / 2 ∧
      (plan.site index).2 = output then 1 else 0
  | .out block (head, input) output =>
    if block.val = 0 then if output = plan.channels (.inr .difference) then
      (if few : head.val < 3 then plan.differenceMix ⟨head.val, few⟩ else 0) *
        aim (divisionShape shape) 0 input else 0
    else if block.val < 3 then
      ∑ index, if output = plan.channels (.inl index) ∧ (plan.site index).1.val = head.val / 2 ∧
        (plan.site index).2 = input then
          -plan.eraser block * plan.lastMix ⟨head.val % 2, Nat.mod_lt _ two_pos⟩ else 0
    else 0
  | .up block input unit => scale * spread plan.channels (plan.probe block unit) input
  | .down block unit output => staircaseStep activationBound (start block)
      (fun place => spread plan.channels (plan.stage block place)) unit output
  | .offset _ => 0
  | .gain _ _ => 1

end Plan

end Transformer.CapriMilli.V3
