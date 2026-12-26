module

public import Transformer.CapriMilli.V3.BlindGuessBlocks

/-!
# The scores of the checkpoint with the standstill's answers

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for the weights of
`BlindGuess`, after a move of any size in `guessDirection`.

`residueScores_guess`: the score of a candidate is `baseScore`, which knows of `a` only whether it
is `0` and does not know `b`, plus what the move adds. That is `0` but for `c = 0` and the candidate
`1`, and there it is a function of how many of `a` and `b` are `1`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Finset
open Capri (Row rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question fact97)
open Landscape.Neural (tiedReadout)

attribute [local instance] fact97

lemma squash_zero (epsilon width : ℝ) : squash epsilon width 0 = 0 := by simp [squash]

lemma squash_neg (epsilon width value : ℝ) :
    squash epsilon width (-value) = -squash epsilon width value := by
  rw [squash, squash, neg_sq, neg_div]

/-- `1` for the number `1` and `0` for the others. -/
def isOne (number : ZMod 97) : ℝ := if number = 1 then 1 else 0

/-- The scores of the checkpoint itself. In block `1` the unit of `c` reads `1` and the other units
`0`, and all of them `2` less when `a = 0`. -/
noncomputable def baseScore (activationBound : ℝ) (numerator summand candidate : ZMod 97) : ℝ :=
  (if candidate = summand then 9 else 0) + 3 * (writeScale trainedShape * eraseWrite activationBound
      (fun number => (if number = summand then 1 else 0) - if numerator = 0 then 2 else 0)
        (guessChannels (.inl candidate))) +
    guessRow summand (.inr .flag) * guessRow candidate (.inr .flag) +
      guessRow summand (.inr .tilt) * guessRow candidate (.inr .tilt) +
        guessRow summand (.inr .one) * guessRow candidate (.inr .one)

/-- What the five units of block `0` write when `carried` reads `load`, with the gate of `c = 0`
open or not. -/
noncomputable def carriedWrite (activationBound gate load : ℝ) : ℝ :=
  squash rowEps 128 (bend activationBound gate
    (writeScale trainedShape * squash rowEps 128 load))

variable (activationBound size : ℝ)

/-- The numbers of a question, in the order of the window. -/
def questionNumbers (question : Question) : Fin 3 → ZMod 97 :=
  ![question.1.1, (question.1.2 : ZMod 97), question.2]

lemma questionTokens_eq (question : Question) (position : Fin 3) :
    questionTokens (shape := trainedShape) question position =
      residueToken (shape := trainedShape) (questionNumbers question position) := by
  fin_cases position <;> rfl

/-- What the unit of a number reads in block `1`. -/
lemma reading_secondBlock (question : Question) (number : ZMod 97) :
    guessRow question.2 (.inl number) / 3 - 4 / 3 * guessRow question.2 (.inl 0) -
        200 * guessRow question.2 (.inr .flag) + 2 / (writeScale trainedShape *
          squash rowEps 128 (1 / 100)) * (writeScale trainedShape * squash rowEps 128
            ((guessRow question.1.1 (.inr .flag) + guessRow (question.1.2 : ZMod 97) (.inr .flag) +
              guessRow question.2 (.inr .flag)) / 3)) =
      (if number = question.2 then 1 else 0) - if question.1.1 = 0 then 2 else 0 := by
  have scale := (writeScale_pos trainedShape).ne'
  have full : squash rowEps 128 (1 / 100) ≠ 0 := by
    have order := squash_strictMono rowEps_pos (by norm_num : (0 : ℝ) < 128)
      (by norm_num : (0 : ℝ) < 1 / 100)
    rw [squash_zero] at order
    exact order.ne'
  have half : squash rowEps 128 (-(1 / 100)) = -squash rowEps 128 (1 / 100) := squash_neg _ _ _
  have cancel (value : ℝ) : 2 / (writeScale trainedShape * squash rowEps 128 (1 / 100)) *
      (writeScale trainedShape * value) = 2 * value / squash rowEps 128 (1 / 100) := by
    field_simp
  rw [cancel]
  by_cases first : question.1.1 = 0 <;> by_cases last : question.2 = 0 <;>
    simp only [guessRow, first, last, question.1.2.ne_zero, ite_true, ite_false,
      eq_comm (a := (0 : ZMod 97))]
  · rw [show (-(1 / 50) + 1 / 100 + -(1 / 50) : ℝ) / 3 = -(1 / 100) by norm_num, half]
    field_simp
    split_ifs <;> norm_num
  · rw [show (-(1 / 50) + 1 / 100 + 1 / 100 : ℝ) / 3 = 0 by norm_num, squash_zero]
    split_ifs <;> norm_num
  · rw [show (1 / 100 + 1 / 100 + -(1 / 50) : ℝ) / 3 = 0 by norm_num, squash_zero]
    split_ifs <;> norm_num
  · rw [show (1 / 100 + 1 / 100 + 1 / 100 : ℝ) / 3 = 1 / 100 by norm_num]
    field_simp
    split_ifs <;> norm_num

/-- **The scores after a move of `size`.** -/
theorem residueScores_guess (question : Question) (candidate : ZMod 97) :
    residueScores (shape := trainedShape) activationBound (guessWeights activationBound size)
        question candidate =
      baseScore activationBound question.1.1 question.2 candidate + writeScale trainedShape *
        carriedWrite activationBound (if question.2 = 0 then 2 else 0) (size * (isOne question.1.1 +
          isOne (question.1.2 : ZMod 97) + isOne question.2)) *
            guessRow candidate (.inr .one) := by
  have idle (block : Capri.Layer trainedShape.toShape) (first : block ≠ firstBlock)
      (second : block ≠ secondBlock) (rows : Fin 3 → Row trainedShape.toShape ℝ) :
      visit activationBound (guessWeights activationBound size) block rows = rows := by
    refine visit_idle activationBound (fun _ _ => ?_) (fun _ _ => ?_) rows <;>
      rw [guessWeights_eq activationBound size (by simp)] <;> simp [guessPoint, first, second]
  have whole (rows : Fin 3 → Row trainedShape.toShape ℝ) :
      pass activationBound (guessWeights activationBound size) rows =
        visit activationBound (guessWeights activationBound size) secondBlock
          (visit activationBound (guessWeights activationBound size) firstBlock rows) :=
    (idle (3 : Fin 4) (show (3 : Fin 4) ≠ 0 by decide) (show (3 : Fin 4) ≠ 1 by decide) _).trans
      (idle (2 : Fin 4) (show (2 : Fin 4) ≠ 0 by decide) (show (2 : Fin 4) ≠ 1 by decide) _)
  have table (number : ZMod 97) := tableRow_guess activationBound
    (weights := guessWeights activationBound size)
    (fun _ _ => guessWeights_eq activationBound size (by simp)) number
  set carried : Fin 3 → ℝ := fun position => writeScale trainedShape * squash rowEps 128
    ((∑ key : Fin ((position : ℕ) + 1), guessRow (questionNumbers question
      (key.castLE position.isLt)) (.inl 1) * size) / ((position : ℕ) + 1)) with carried_eq
  set middle : Fin 3 → GuessPlace → ℝ := fun position =>
    Function.update (guessRow (questionNumbers question position)) (.inr .carried)
      (carried position) + writeScale trainedShape • Pi.single (.inr .one) (squash rowEps 128
        (bend activationBound (2 / 3 * guessRow (questionNumbers question position) (.inl 0))
          (carried position))) with middle_eq
  have first : visit activationBound (guessWeights activationBound size) firstBlock
      (fun position => spread guessChannels (guessRow (questionNumbers question position))) =
        fun position => spread guessChannels (middle position) := funext fun position =>
    visit_firstBlock activationBound size (fun place => guessRow (questionNumbers question place))
      position _ (by simp [carried_eq, guessRow])
  have load : carried 2 = writeScale trainedShape * squash rowEps 128 (size * (isOne question.1.1 +
      isOne (question.1.2 : ZMod 97) + isOne question.2)) := by
    have three : ∑ key : Fin (((2 : Fin 3) : ℕ) + 1), guessRow (questionNumbers question
        (key.castLE (2 : Fin 3).isLt)) (.inl 1) * size =
          guessRow question.1.1 (.inl 1) * size + guessRow (question.1.2 : ZMod 97) (.inl 1) *
            size + guessRow question.2 (.inl 1) * size := Fin.sum_univ_three _
    simp only [carried_eq]
    rw [three]
    refine congrArg (fun value => writeScale trainedShape * squash rowEps 128 value) ?_
    simp only [guessRow, isOne, eq_comm (a := (1 : ZMod 97))]
    norm_num
    split_ifs <;> ring
  have flags (position : Fin 3) : middle position (.inr .flag) =
      guessRow (questionNumbers question position) (.inr .flag) := by
    simp [middle_eq]
  have second := visit_secondBlock activationBound size middle _ rfl
  have reading (number : ZMod 97) : middle 2 (.inl number) / 3 - 4 / 3 * middle 2 (.inl 0) -
      200 * middle 2 (.inr .flag) + 2 / (writeScale trainedShape * squash rowEps 128 (1 / 100)) *
        (middle 2 (.inr .mean) + writeScale trainedShape * squash rowEps 128
          ((middle 0 (.inr .flag) + middle 1 (.inr .flag) + middle 2 (.inr .flag)) / 3)) =
      (if number = question.2 then 1 else 0) - if question.1.1 = 0 then 2 else 0 := by
    rw [flags, flags, flags, ← reading_secondBlock question number]
    simp [middle_eq, questionNumbers, guessRow]
  simp only [reading] at second
  have row : hidden activationBound (guessWeights activationBound size)
      (questionTokens (shape := trainedShape) question) 2 =
        visit activationBound (guessWeights activationBound size) secondBlock
          (fun position => spread guessChannels (middle position)) 2 := by
    change pass activationBound (guessWeights activationBound size) (fun position => tableRow
      (guessWeights activationBound size)
        (questionTokens (shape := trainedShape) question position)) 2 = _
    simp only [questionTokens_eq, table]
    rw [whole, first]
  change tiedReadout (tableRow (guessWeights activationBound size)) (hidden activationBound
    (guessWeights activationBound size) (questionTokens (shape := trainedShape) question) 2)
      (residueToken (shape := trainedShape) candidate) = _
  have silent (mark : Mark) (reading : ZMod 97 → ℝ) :
      eraseWrite activationBound reading (guessChannels (.inr mark)) = 0 := by
    simp [eraseWrite, Landscape.Neural.rmsNorm]
  have gate : 2 / 3 * guessRow (questionNumbers question 2) (.inl 0) =
      if question.2 = 0 then 2 else 0 := by
    simp only [questionNumbers, guessRow, eq_comm (a := (0 : ZMod 97)), Matrix.cons_val]
    split_ifs <;> norm_num
  have own (number other : ZMod 97) :
      guessRow number (.inl other) = if other = number then 3 else 0 := rfl
  have none (number : ZMod 97) : guessRow number (.inr .carried) = 0 := rfl
  have no_mean (number : ZMod 97) : guessRow number (.inr .mean) = 0 := rfl
  rw [row, second, tiedReadout, table]
  refine (sum_congr rfl fun _ _ => mul_comm _ _).trans
    ((sum_spread_mul guessChannels (guessRow candidate) _).trans ?_)
  simp only [addScaled, spread_apply]
  rw [sum_guessPlace, sum_eq_single candidate (fun other _ distinct => by
    simp [guessRow, distinct]) (by simp)]
  simp only [silent, middle_eq, load, gate, Pi.add_apply, Pi.smul_apply, smul_eq_mul,
    Pi.single_apply, Function.update_apply, carriedWrite, baseScore]
  simp [questionNumbers, own, none, no_mean]
  split_ifs <;> ring

end Transformer.CapriMilli.V3
