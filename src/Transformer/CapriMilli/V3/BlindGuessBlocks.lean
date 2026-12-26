module

public import Transformer.CapriMilli.V3.BlindGuessRows

/-!
# The two blocks of the checkpoint with the standstill's answers

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for the weights of
`BlindGuess`, after a move of any size in `guessDirection`.

* `visit_firstBlock`: block `0` adds to a row, in the channel `carried`, the normalized mean of what
  its values read, and in the channel `one` what its five units make of it.
* `visit_secondBlock`: block `1` adds the normalized mean of the flags and `eraseWrite`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Finset
open Capri (Channel Row rowEps)
open Landscape.Neural (rmsNorm)

/-- What the units of block `1` write when the unit of `number` reads `reading number`. -/
noncomputable def eraseWrite (activationBound : ℝ) (reading : ZMod 97 → ℝ) :
    Row trainedShape.toShape ℝ :=
  rmsNorm rowEps (spread guessChannels (Sum.elim
    (fun number => boundedSilu activationBound (reading number) * -eraser activationBound) 0))

variable (activationBound size : ℝ)

/-- The two blocks change no projection of a query or a key from `0`, and copy by their values. -/
lemma projection_firstBlock (role : Fin 3) (input output : Channel trainedShape.toShape) :
    guessWeights activationBound size (.projection firstBlock role input output) = if role = 2 then
      spread guessChannels (Pi.single (.inl 1) size) input *
        spread guessChannels (Pi.single (.inr .carried) 1) output else 0 := by
  have apart : ¬ firstBlock = secondBlock := by decide
  rw [guessWeights_projection]
  by_cases values : role = 2
  · simp only [apart, values, and_true, ite_true, ite_false, zero_add, copies]
    rw [← mul_assoc, mul_spread_single guessChannels size, mul_one]
  · simp [values]

lemma projection_secondBlock (role : Fin 3) (input output : Channel trainedShape.toShape) :
    guessWeights activationBound size (.projection secondBlock role input output) =
      if role = 2 then spread guessChannels (Pi.single (.inr .flag) 1) input *
        spread guessChannels (Pi.single (.inr .mean) 1) output else 0 := by
  have apart : ¬ secondBlock = firstBlock := by decide
  rw [guessWeights_projection]
  by_cases values : role = 2 <;> simp [apart, values, copies]

/-- **Block `0` of the checkpoint.** -/
theorem visit_firstBlock (values : Fin 3 → GuessPlace → ℝ) (position : Fin 3) (carried : ℝ)
    (carried_eq : carried = values position (.inr .carried) + writeScale trainedShape *
      squash rowEps 128 ((∑ key : Fin ((position : ℕ) + 1),
        values (key.castLE position.isLt) (.inl 1) * size) / ((position : ℕ) + 1))) :
    visit activationBound (guessWeights activationBound size) firstBlock
        (fun place => spread guessChannels (values place)) position =
      spread guessChannels (Function.update (values position) (.inr .carried) carried +
        writeScale trainedShape • Pi.single (.inr .one) (squash rowEps 128
          (bend activationBound (2 / 3 * values position (.inl 0)) carried))) := by
  have after : afterAttention (guessWeights activationBound size) firstBlock
      (fun place => spread guessChannels (values place)) position =
        spread guessChannels (Function.update (values position) (.inr .carried) carried) := by
    have write := attentionWrite_copy guessChannels (.inl 1) (.inr .carried) size
      (projection_firstBlock activationBound size)
      (fun input output => guessWeights_eq activationBound size (by simp)) position
      fun key => spread guessChannels (values (key.castLE position.isLt))
    simp only [spread_apply] at write
    rw [afterAttention, write]
    refine (spread_add_smul guessChannels _ _ _).symm.trans (congrArg _ ?_)
    funext place
    by_cases same : place = .inr .carried
    · subst same
      simp [carried_eq]
    · simp [same]
  have units := feedForwardWrite_named guessChannels bendUnits activationBound bendReads
    (fun name => Pi.single (.inr .one) (bendWrites name)) (block := firstBlock)
    (weights := guessWeights activationBound size)
    (fun input name => (guessWeights_eq activationBound size (by simp)).trans
      (spread_apply bendUnits (fun name => spread guessChannels (bendReads name) input) name))
    (fun inner output => guessWeights_eq activationBound size (by simp))
    (spread guessChannels (Function.update (values position) (.inr .carried) carried))
  have together : (fun here => ∑ name, boundedSilu activationBound (∑ there, bendReads name there *
      spread guessChannels (Function.update (values position) (.inr .carried) carried)
        (guessChannels there)) * (Pi.single (.inr .one) (bendWrites name) : GuessPlace → ℝ) here) =
      (Pi.single (.inr .one) (bend activationBound (2 / 3 * values position (.inl 0)) carried) :
        GuessPlace → ℝ) := by
    funext here
    by_cases same : here = .inr .one
    · subst same
      simp only [spread_apply, sum_guessPlace, Pi.single_eq_same]
      simp [Fin.sum_univ_five, bendReads, bendWrites, bend]
      ring_nf
    · simp [same]
  rw [together, rmsNorm_single, card_channel_trained] at units
  rw [visit, after, units]
  exact (spread_add_smul guessChannels _ _ _).symm

/-- **Block `1` of the checkpoint**, for the row at the position of `c`. -/
theorem visit_secondBlock (values : Fin 3 → GuessPlace → ℝ) (mean : ℝ)
    (mean_eq : mean = values 2 (.inr .mean) + writeScale trainedShape * squash rowEps 128
      ((values 0 (.inr .flag) + values 1 (.inr .flag) + values 2 (.inr .flag)) / 3)) :
    visit activationBound (guessWeights activationBound size) secondBlock
        (fun place => spread guessChannels (values place)) 2 =
      addScaled trainedShape (spread guessChannels (Function.update (values 2) (.inr .mean) mean))
        (eraseWrite activationBound fun number => values 2 (.inl number) / 3 -
          4 / 3 * values 2 (.inl 0) - 200 * values 2 (.inr .flag) +
            2 / (writeScale trainedShape * squash rowEps 128 (1 / 100)) * mean) := by
  have after : afterAttention (guessWeights activationBound size) secondBlock
      (fun place => spread guessChannels (values place)) 2 =
        spread guessChannels (Function.update (values 2) (.inr .mean) mean) := by
    have write := attentionWrite_copy guessChannels (.inr .flag) (.inr .mean) 1
      (projection_secondBlock activationBound size)
      (fun input output => guessWeights_eq activationBound size (by simp)) (2 : Fin 3)
      fun key : Fin (((2 : Fin 3) : ℕ) + 1) =>
        spread guessChannels (values (key.castLE (2 : Fin 3).isLt))
    have three : ∑ key : Fin (((2 : Fin 3) : ℕ) + 1),
        values (key.castLE (2 : Fin 3).isLt) (.inr .flag) = values 0 (.inr .flag) +
          values 1 (.inr .flag) + values 2 (.inr .flag) := Fin.sum_univ_three _
    simp only [spread_apply, mul_one] at write
    rw [three] at write
    rw [afterAttention, write]
    refine (spread_add_smul guessChannels _ _ _).symm.trans (congrArg _ ?_)
    funext place
    by_cases same : place = .inr .mean
    · subst same
      norm_num [mean_eq]
    · simp [same]
  have units := feedForwardWrite_named guessChannels numberUnits activationBound guessReads
    (fun number => Pi.single (.inl number) (-eraser activationBound)) (block := secondBlock)
    (weights := guessWeights activationBound size)
    (fun input name => (guessWeights_eq activationBound size (by simp)).trans
      (spread_apply numberUnits (fun number => spread guessChannels (guessReads number) input)
        name))
    (fun inner output => guessWeights_eq activationBound size (by simp))
    (spread guessChannels (Function.update (values 2) (.inr .mean) mean))
  rw [visit, after, units, eraseWrite]
  congr 2
  refine congrArg (spread guessChannels) (funext fun here => ?_)
  have reading (number : ZMod 97) : ∑ there, guessReads number there *
      spread guessChannels (Function.update (values 2) (.inr .mean) mean) (guessChannels there) =
        values 2 (.inl number) / 3 - 4 / 3 * values 2 (.inl 0) - 200 * values 2 (.inr .flag) +
          2 / (writeScale trainedShape * squash rowEps 128 (1 / 100)) * mean := by
    simp only [spread_apply, sum_guessPlace]
    simp [guessReads, sub_mul, sum_sub_distrib]
    ring
  simp only [reading]
  rcases here with number | mark
  · rw [sum_eq_single number (fun other _ distinct => by
      rw [Pi.single_eq_of_ne fun same => distinct (Sum.inl_injective same).symm, mul_zero])
      (by simp), Pi.single_eq_same]
    rfl
  · simp

end Transformer.CapriMilli.V3
