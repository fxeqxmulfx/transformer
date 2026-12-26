module

public import Transformer.CapriMilli.V3.BlindBend
public import Transformer.CapriMilli.V3.BlindBlocks
public import Transformer.CapriMilli.V3.Division

/-!
# Capri-Milli v3 with the answers of the standstill, by hand

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*: "The score stays near 2/97,
which is what `q = c` for `a = 0` and a guess elsewhere gives". The network is that of
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, at the recorded shape. The
weights are not from a run.

`guessPoint` answers so and has nearly the least loss that goes without `a`, `b` and `c` together
(`BlindGuessAnswers`). How it works, for the row at the position of `c`:

* The normalized row of a number (`guessRow`) has a `3` in a channel of its own, `flag`, which tells
  `0` from the rest, and small numbers `tilt` and `one`.
* Block `1`: the attention takes the mean of the three flags. With the flag of `c` itself this tells
  whether `a = 0`. If not, the unit of the number `c` takes `7 / 2` from the `3` that stands for
  `c`, so `c` falls below all others. The tilt decides among the rest.
* Block `0` has five units that wait for `carried`, a channel that is `0` here. The blocks `2` and
  `3` write nothing.

`guessDirection` lets the attention of block `0` copy to `carried` whether a number is `1`.
`BlindSecondOrder` follows the loss in this direction.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Inner Layer rowEps)

/-- The channels that are not a number's own. -/
inductive Mark
  /-- `-1 / 50` for the number `0` and `1 / 100` for the others: all that an attention reads. -/
  | flag
  /-- Grows with the number. It decides among answers that are otherwise alike. -/
  | tilt
  /-- Tells the number `1` from the others, in the readout. -/
  | one
  /-- What the attention of block `0` writes. -/
  | carried
  /-- What the attention of block `1` writes. -/
  | mean
  deriving DecidableEq, Fintype

/-- A channel for each number, and the marks. -/
abbrev GuessPlace := ZMod 97 ⊕ Mark

lemma card_guessPlace : Fintype.card GuessPlace = 102 := by
  rw [Fintype.card_sum, ZMod.card]
  rfl

lemma card_channel_trained : Fintype.card (Channel trainedShape.toShape) = 128 := by
  rw [Fintype.card_prod, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin, Fintype.card_fin]
  rfl

/-- The named channels of the stream, 102 of 128. -/
noncomputable def guessChannels : GuessPlace ↪ Channel trainedShape.toShape :=
  (Function.Embedding.nonempty_of_card_le
    (by rw [card_guessPlace, card_channel_trained]; norm_num)).some

/-- The units of block `1`, one for each number. -/
def numberUnits : ZMod 97 ↪ Inner trainedShape.toShape where
  toFun number := ⟨number.val, (ZMod.val_lt number).trans (by decide)⟩
  inj' _ _ same := ZMod.val_injective 97 (Fin.mk.inj same)

/-- The units of block `0`. -/
def bendUnits : Fin 5 ↪ Inner trainedShape.toShape := Fin.castLEEmb (by decide)

/-- The blocks that do something. -/
abbrev firstBlock : Layer trainedShape.toShape := (0 : Fin 4)

/-- The second block. -/
abbrev secondBlock : Layer trainedShape.toShape := (1 : Fin 4)

/-- The normalized row of a number. -/
noncomputable def guessRow (number : ZMod 97) : GuessPlace → ℝ
  | .inl other => if other = number then 3 else 0
  | .inr .flag => if number = 0 then -(1 / 50) else 1 / 100
  | .inr .tilt => (number.val + 1) / 10000
  | .inr .one => if number = 1 then 1 / 100 else 0
  | .inr .carried | .inr .mean => 0

/-- What the five units of block `0` read: the channel of the number `0`, and `carried`. -/
noncomputable def bendReads (unit : Fin 5) : GuessPlace → ℝ
  | .inl other => if other = 0 then ![0, 0, 2 / 3, 2 / 3, 2 / 3] unit else 0
  | .inr .carried => ![1, -1, 0, 1, -1] unit
  | .inr _ => 0

/-- What they write, to the channel `one`: together `bend`. -/
def bendWrites : Fin 5 → ℝ := ![1, 1, 2, -1, -1]

/-- What the unit of a number reads in block `1`: `1` if the number is `c`, less `2` if `a = 0`. -/
noncomputable def guessReads (number : ZMod 97) : GuessPlace → ℝ
  | .inl other => (if other = number then 1 / 3 else 0) - if other = 0 then 4 / 3 else 0
  | .inr .flag => -200
  | .inr .mean => 2 / (writeScale trainedShape * squash rowEps 128 (1 / 100))
  | .inr _ => 0

/-- What block `1` takes from the channel of `c`, before the factor of the stream. -/
noncomputable def erased : ℝ := 7 / 2 / writeScale trainedShape

/-- The entry of `Down` that writes `erased` after RMSNorm. -/
noncomputable def eraser (activationBound : ℝ) : ℝ :=
  √(rowEps / (1 - erased ^ 2 / 128)) * erased / boundedSilu activationBound 1

/-- An entry of a matrix that copies one named channel to another. -/
noncomputable def copies (read write : GuessPlace) (input output : Channel trainedShape.toShape) :
    ℝ :=
  spread guessChannels (Pi.single read 1) input * spread guessChannels (Pi.single write 1) output

/-- **A checkpoint with the answers of the standstill.** -/
noncomputable def guessPoint (activationBound : ℝ) :
    EuclideanSpace ℝ (Coordinate trainedShape) :=
  WithLp.toLp 2 fun
    | .table token channel =>
      unnormalize rowEps (spread guessChannels (guessRow (token.val : ZMod 97))) channel
    | .projection block role input output =>
      if block = secondBlock ∧ role = 2 then copies (.inr .flag) (.inr .mean) input output else 0
    | .out block input output =>
      if block = firstBlock then copies (.inr .carried) (.inr .carried) input output
      else if block = secondBlock then copies (.inr .mean) (.inr .mean) input output else 0
    | .up block input unit =>
      if block = firstBlock then
        spread bendUnits (fun name => spread guessChannels (bendReads name) input) unit
      else if block = secondBlock then
        spread numberUnits (fun number => spread guessChannels (guessReads number) input) unit
      else 0
    | .down block unit output =>
      if block = firstBlock then spread bendUnits (fun name =>
        spread guessChannels (Pi.single (.inr .one) (bendWrites name)) output) unit
      else if block = secondBlock then spread numberUnits (fun number =>
        spread guessChannels (Pi.single (.inl number) (-eraser activationBound)) output) unit
      else 0
    | .offset _ => 0
    | .gain _ _ => 1

/-- The attention of block `0` begins to copy whether a number is `1`. -/
noncomputable def guessDirection : EuclideanSpace ℝ (Coordinate trainedShape) :=
  WithLp.toLp 2 fun
    | .projection block role input output =>
      if block = firstBlock ∧ role = 2 then copies (.inl 1) (.inr .carried) input output else 0
    | _ => 0

/-- The checkpoint after a move of `size`. -/
noncomputable def guessWeights (activationBound size : ℝ) : Weights trainedShape :=
  WithLp.ofLp (guessPoint activationBound + size • guessDirection)

variable (activationBound size : ℝ)

lemma guessWeights_projection (block : Layer trainedShape.toShape) (role : Fin 3)
    (input output : Channel trainedShape.toShape) :
    guessWeights activationBound size (.projection block role input output) =
      (if block = secondBlock ∧ role = 2 then
        copies (.inr .flag) (.inr .mean) input output else 0) +
        size * if block = firstBlock ∧ role = 2 then
          copies (.inl 1) (.inr .carried) input output else 0 := rfl

/-- Nothing but the projections moves. -/
lemma guessWeights_eq {coordinate : Coordinate trainedShape}
    (other : ∀ block role input output, coordinate ≠ .projection block role input output) :
    guessWeights activationBound size coordinate = guessPoint activationBound coordinate := by
  have rest : guessDirection coordinate = 0 := by
    cases coordinate <;> first | rfl | exact absurd rfl (other _ _ _ _)
  change guessPoint activationBound coordinate + size * guessDirection coordinate = _
  rw [rest, mul_zero, add_zero]

end Transformer.CapriMilli.V3
