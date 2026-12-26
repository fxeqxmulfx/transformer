module

public import Transformer.CapriMilli.V3.BlindConstant
public import Transformer.CapriMilli.V3.BlindWitness

/-!
# Capri-Milli v3 when only the values of one block have begun to move

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*, for the network of
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, at the recorded shape.

`valueWeights size` is a checkpoint that can be computed by hand. The table row of a number is `1`
in all channels, or `-1` for the numbers `1` and `2` (`sign`). All queries and keys are `0`, so
every attention takes the plain mean of its values; the values of the first block are `size` times
the rows and its output matrix copies them; all else is `0`.

* `residueScores_valueWeights`: the logit of a candidate is its sign times a number `level`, which
  the signs of `a`, `b` and `c` enter only through their sum.

At `size = 0` the attentions read nothing at all. `BlindOrder` asks in which power of `size` the
quotient first shows.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Finset
open Capri (Channel Layer Row Token rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question fact97)
open Landscape.Neural (dense rmsNorm tiedReadout)

attribute [local instance] fact97

/-- `-1` for the numbers `1` and `2`, and `1` for all others. -/
def numberSign (number : ZMod 97) : ℝ := if number = 1 ∨ number = 2 then -1 else 1

lemma constantNorm_numberSign (number : ZMod 97) :
    constantNorm (numberSign number) = numberSign number * constantNorm 1 := by
  unfold numberSign constantNorm
  split_ifs <;> norm_num
  ring

/-- The first block. -/
abbrev firstBlock : Layer trainedShape.toShape := (0 : Fin 4)

/-- The checkpoint whose attentions read nothing. -/
noncomputable def silentPoint : EuclideanSpace ℝ (Coordinate trainedShape) :=
  WithLp.toLp 2 fun
    | .table token _ => numberSign (token.val : ZMod 97)
    | .out block input output => if block = firstBlock then if input = output then 1 else 0 else 0
    | _ => 0

/-- The values of the first block begin to copy the rows. -/
noncomputable def valueDirection : EuclideanSpace ℝ (Coordinate trainedShape) :=
  WithLp.toLp 2 fun
    | .projection block role input output =>
      if block = firstBlock ∧ role = 2 then if input = output then 1 else 0 else 0
    | _ => 0

/-- The checkpoint after a move of `size` in the direction of the values. -/
noncomputable def valueWeights (size : ℝ) : Weights trainedShape :=
  WithLp.ofLp (silentPoint + size • valueDirection)

theorem silentPoint_reads : OnlyZeroRead (shape := trainedShape) (WithLp.ofLp silentPoint) :=
  onlyZeroRead_of_projections fun _ _ _ _ => rfl

lemma valueWeights_table (size : ℝ) (token : Token trainedShape.toShape)
    (channel : Channel trainedShape.toShape) :
    valueWeights size (.table token channel) = numberSign (token.val : ZMod 97) := by
  change numberSign (token.val : ZMod 97) + size * 0 = _
  rw [mul_zero, add_zero]

lemma valueWeights_projection (size : ℝ) (block : Layer trainedShape.toShape) (role : Fin 3)
    (input output : Channel trainedShape.toShape) :
    valueWeights size (.projection block role input output) =
      size * if block = firstBlock ∧ role = 2 then if input = output then 1 else 0 else 0 :=
  zero_add _

lemma valueWeights_out (size : ℝ) (block : Layer trainedShape.toShape)
    (input output : Channel trainedShape.toShape) :
    valueWeights size (.out block input output) =
      if block = firstBlock then if input = output then 1 else 0 else 0 := by
  change (if block = firstBlock then if input = output then (1 : ℝ) else 0 else 0) + size * 0 = _
  rw [mul_zero, add_zero]

lemma valueWeights_down (size : ℝ) (block : Layer trainedShape.toShape)
    (input : Capri.Inner trainedShape.toShape) (output : Channel trainedShape.toShape) :
    valueWeights size (.down block input output) = 0 := by
  change (0 : ℝ) + size * 0 = 0
  rw [mul_zero, add_zero]

/-- The table row of a number: its sign, normalized, in all channels. -/
lemma tableRow_valueWeights (size : ℝ) (token : Token trainedShape.toShape) :
    tableRow (valueWeights size) token = fun _ => numberSign (token.val : ZMod 97) *
      constantNorm 1 := by
  simp only [tableRow, valueWeights_table]
  rw [rmsNorm_const, constantNorm_numberSign]

/-- **The first block on rows that are constant over the channels**, at the position of `c`: it adds
the normalized mean of the three rows, times `size`. -/
lemma visit_first (activationBound size : ℝ) (values : Fin 3 → ℝ) :
    visit activationBound (valueWeights size) firstBlock (fun position _ => values position) 2 =
      fun _ => values 2 + writeScale trainedShape *
        constantNorm (size * (values 0 + values 1 + values 2) / 3) := by
  have copies (row : Row trainedShape.toShape ℝ) :
      projected (valueWeights size) firstBlock 2 row = fun channel => size * row channel := by
    funext output
    simp only [projected, dense, valueWeights_projection, and_self, ite_true, mul_ite, mul_one,
      mul_zero, sum_ite_eq', mem_univ]
    ring
  have silent (role : Fin 3) (other : role ≠ 2) (input output : Channel trainedShape.toShape) :
      valueWeights size (.projection firstBlock role input output) = 0 := by
    simp [valueWeights_projection, other]
  have passes (row : Row trainedShape.toShape ℝ) :
      dense (fun input output => valueWeights size (.out firstBlock input output)) row = row := by
    funext output
    simp [dense, valueWeights_out]
  have hidden (row : Row trainedShape.toShape ℝ) :
      feedForwardWrite activationBound (valueWeights size) firstBlock row = 0 := by
    funext channel
    simp [feedForwardWrite, dense, rmsNorm, valueWeights_down]
  have write : attentionWrite (valueWeights size) firstBlock (2 : Fin 3)
      (fun key : Fin (((2 : Fin 3) : ℕ) + 1) => fun _ => values (key.castLE (2 : Fin 3).isLt)) =
        fun _ => constantNorm (size * (values 0 + values 1 + values 2) / 3) := by
    rw [attentionWrite, mixedValues_mean silent, passes]
    simp only [copies]
    rw [rmsNorm_const]
    funext _
    refine congrArg constantNorm ?_
    rw [← mul_sum]
    have three : ∑ key : Fin (((2 : Fin 3) : ℕ) + 1), values (key.castLE (2 : Fin 3).isLt) =
        values 0 + values 1 + values 2 := Fin.sum_univ_three _
    rw [three]
    norm_num
  funext channel
  simp only [visit, addScaled, hidden, Pi.zero_apply, mul_zero, add_zero, afterAttention]
  rw [write]

/-- **The logit of a candidate when the values have moved by `size`.** -/
theorem residueScores_valueWeights (activationBound size : ℝ) (question : Question)
    (candidate : ZMod 97) :
    residueScores (shape := trainedShape) activationBound (valueWeights size) question candidate =
      Fintype.card (Channel trainedShape.toShape) *
        ((numberSign question.2 * constantNorm 1 + writeScale trainedShape *
          constantNorm (size * constantNorm 1 * (numberSign question.1.1 +
            numberSign (question.1.2 : ZMod 97) + numberSign question.2) / 3)) *
          (numberSign candidate * constantNorm 1)) := by
  have idle (block : Layer trainedShape.toShape) (other : block ≠ firstBlock)
      (rows : Fin 3 → Row trainedShape.toShape ℝ) :
      visit activationBound (valueWeights size) block rows = rows :=
    visit_idle activationBound (fun _ _ => by rw [valueWeights_out, ite_eq_right other])
      (fun _ _ => valueWeights_down _ _ _ _) rows
  have whole (rows : Fin 3 → Row trainedShape.toShape ℝ) :
      pass activationBound (valueWeights size) rows =
        visit activationBound (valueWeights size) firstBlock rows :=
    (idle (3 : Fin 4) (show (3 : Fin 4) ≠ 0 by decide) _).trans
      ((idle (2 : Fin 4) (show (2 : Fin 4) ≠ 0 by decide) _).trans
        (idle (1 : Fin 4) (show (1 : Fin 4) ≠ 0 by decide) _))
  have cast (number : ZMod 97) :
      ((residueToken (shape := trainedShape) number).val : ZMod 97) = number :=
    ZMod.natCast_zmod_val number
  set values : Fin 3 → ℝ := fun position => numberSign
    ((questionTokens (shape := trainedShape) question position).val : ZMod 97) * constantNorm 1
  have stream : hidden activationBound (valueWeights size)
      (questionTokens (shape := trainedShape) question) 2 =
        fun _ => values 2 + writeScale trainedShape *
          constantNorm (size * (values 0 + values 1 + values 2) / 3) := by
    change pass activationBound (valueWeights size) (fun position => tableRow (valueWeights size)
      (questionTokens (shape := trainedShape) question position)) 2 = _
    simp only [tableRow_valueWeights]
    rw [whole]
    exact visit_first activationBound size values
  change tiedReadout (tableRow (valueWeights size)) (hidden activationBound (valueWeights size)
    (questionTokens (shape := trainedShape) question) 2) (residueToken (shape := trainedShape)
      candidate) = _
  rw [stream, tiedReadout, tableRow_valueWeights, cast]
  simp only [sum_const, card_univ, nsmul_eq_mul]
  have zero : values 0 = numberSign question.1.1 * constantNorm 1 :=
    congrArg (numberSign · * constantNorm 1) (cast question.1.1)
  have one : values 1 = numberSign (question.1.2 : ZMod 97) * constantNorm 1 :=
    congrArg (numberSign · * constantNorm 1) (cast _)
  have two : values 2 = numberSign question.2 * constantNorm 1 :=
    congrArg (numberSign · * constantNorm 1) (cast question.2)
  have mean : size * (values 0 + values 1 + values 2) / 3 = size * constantNorm 1 *
      (numberSign question.1.1 + numberSign (question.1.2 : ZMod 97) + numberSign question.2) /
        3 := by
    rw [zero, one, two]
    ring
  rw [mean, two]

end Transformer.CapriMilli.V3
