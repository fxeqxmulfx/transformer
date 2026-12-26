module

public import Transformer.CapriMilli.V3.BlindGuess
public import Transformer.CapriMilli.V3.BlindWitness

/-!
# The rows of the checkpoint with the standstill's answers, and what its attentions read

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for the weights of
`BlindGuess`.

* `tableRow_guess`: RMSNorm of the table gives the rows `guessRow`.
* `guessPoint_reads`: the attentions read of a number only whether it is `0` (`OnlyZeroRead`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (rowEps)

variable (activationBound : ℝ)

lemma sum_guessPlace (values : GuessPlace → ℝ) : ∑ place, values place =
    ∑ number, values (.inl number) + (values (.inr .flag) + values (.inr .tilt) +
      values (.inr .one) + values (.inr .carried) + values (.inr .mean)) := by
  have marks : (Finset.univ : Finset Mark) = {.flag, .tilt, .one, .carried, .mean} := by decide
  rw [Fintype.sum_sum_type, marks]
  simp [add_assoc]

/-- The normalized row of the table, from any weights with this table. -/
lemma tableRow_guess {weights : Weights trainedShape}
    (same : ∀ token channel, weights (.table token channel) =
      guessPoint activationBound (.table token channel)) (number : ZMod 97) :
    tableRow weights (residueToken (shape := trainedShape) number) =
      spread guessChannels (guessRow number) := by
  have below : Landscape.Neural.meanSquare (spread guessChannels (guessRow number)) < 1 := by
    have tilt : ((number.val : ℝ) + 1) / 10000 ≤ 1 / 100 := by
      have small : (number.val : ℝ) + 1 ≤ 97 := by exact_mod_cast ZMod.val_lt number
      linarith
    have tilt_nonneg : 0 ≤ ((number.val : ℝ) + 1) / 10000 := by positivity
    have code : ∑ other, guessRow number (.inl other) ^ 2 = 9 := by
      simp only [guessRow, ite_pow, zero_pow two_ne_zero, Finset.sum_ite_eq', Finset.mem_univ,
        ite_true]
      norm_num
    rw [meanSquare_spread, card_channel_trained, sum_guessPlace, code,
      div_lt_one (by norm_num)]
    simp only [guessRow]
    split_ifs <;> nlinarith
  have row : (fun channel => weights (.table (residueToken (shape := trainedShape) number)
      channel)) = unnormalize rowEps (spread guessChannels (guessRow number)) := by
    funext channel
    rw [same]
    change unnormalize rowEps (spread guessChannels (guessRow
      ((residueToken (shape := trainedShape) number).val : ZMod 97))) channel = _
    rw [show ((residueToken (shape := trainedShape) number).val : ZMod 97) = number from
      ZMod.natCast_zmod_val number]
  rw [tableRow, row]
  exact rmsNorm_unnormalize rowEps_pos below

/-- **The attentions of the checkpoint read of a number only whether it is `0`.** -/
theorem guessPoint_reads :
    OnlyZeroRead (shape := trainedShape) (WithLp.ofLp (guessPoint activationBound)) := by
  refine onlyZeroRead_of_channel (shape := trainedShape) (guessChannels (.inr .flag))
    (fun block role input output other => ?_) (fun block input => ?_)
    fun first second first_ne second_ne => ?_
  · change (if block = secondBlock ∧ role = 2 then
      copies (.inr .flag) (.inr .mean) input output else 0) = 0
    rw [copies, spread_single_of_ne guessChannels 1 other, zero_mul, ite_self]
  · have silent (place : GuessPlace) (other : place ≠ .inr .flag) (value : ℝ) :
        spread guessChannels (Pi.single place value) (guessChannels (.inr .flag)) = 0 := by
      rw [spread_apply, Pi.single_eq_of_ne other.symm]
    change (if block = firstBlock then spread bendUnits (fun name => spread guessChannels
      (Pi.single (.inr .one) (bendWrites name)) (guessChannels (.inr .flag))) input
        else if block = secondBlock then spread numberUnits (fun number => spread guessChannels
          (Pi.single (.inl number) (-eraser activationBound)) (guessChannels (.inr .flag))) input
            else 0) = 0
    have one : (fun name => spread guessChannels (Pi.single (.inr .one) (bendWrites name))
        (guessChannels (.inr .flag))) = 0 := funext fun _ => silent _ (by decide) _
    have two : (fun number => spread guessChannels (Pi.single (.inl number)
        (-eraser activationBound)) (guessChannels (.inr .flag))) = 0 :=
      funext fun _ => silent _ Sum.inl_ne_inr _
    rw [one, two, spread_zero, spread_zero]
    split_ifs <;> rfl
  · rw [tableRow_guess activationBound (fun _ _ => rfl),
      tableRow_guess activationBound (fun _ _ => rfl), spread_apply, spread_apply, guessRow,
        guessRow, ite_eq_right first_ne, ite_eq_right second_ne]

end Transformer.CapriMilli.V3
