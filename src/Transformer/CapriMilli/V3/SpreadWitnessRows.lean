module

public import Transformer.CapriMilli.V3.SpreadWitness

/-!
# What the hand-written weights answer

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, at the shape of the
recorded runs; the weights are `probeWeights`, written down by hand.

* `copyWeights` copy `c`: the row that the readout sees is the row of `c` in the table
  (`readoutRow_probe`), so the triples with `a = 0` are answered right and no others
  (`answersRight_copy_iff`). `experiments/capri_milli_v3/README.md` explains the runs that stay
  near 2% by a model that knows this and guesses elsewhere.
* `rereadingWeights` also answer `(0, 1, 5)` right, but answer `(0, 2, 5)`, of the same cell, wrong
  (`not_answersRight_rereading`): their last block reads `b` again.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Token rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Landscape.Neural (rmsNorm)
open scoped RealInnerProductSpace

/-- The stream of `probeWeights` at the position of `c`. -/
theorem hidden_probe_question (activationBound entry strength : ℝ) (question : Question) :
    hidden activationBound (probeWeights entry strength)
        (questionTokens (shape := trainedShape) question) 2 =
      Pi.single (tokenChannel (residueToken (shape := trainedShape) question.2))
          (tableHeight entry) +
        writeScale trainedShape • rmsNorm rowEps (Pi.single (tokenChannel 3)
          ((∑ key : Fin 3, if questionTokens (shape := trainedShape) question key = 2 then
            tableHeight entry * strength else 0) / 3)) := by
  rw [hidden_probe, afterAttention_probe]
  norm_num
  rfl

theorem answerRow_probe (entry strength : ℝ) (token : Token trainedShape.toShape) :
    answerRow (probeWeights entry strength) token =
      EuclideanSpace.single (tokenChannel token) (tableHeight entry) :=
  congrArg (WithLp.toLp 2) (tableRow_probe entry strength token)

/-- **Where the last block writes nothing, the readout sees the row of `c`**: at strength `0`, and
for the triples in which no token is `2`. -/
theorem readoutRow_probe (activationBound entry : ℝ) {strength : ℝ} {question : Question}
    (silent : strength = 0 ∨ ∀ position : Fin 3,
      questionTokens (shape := trainedShape) question position ≠ 2) :
    readoutRow (shape := trainedShape) activationBound (probeWeights entry strength) question =
      answerRow (probeWeights entry strength)
        (residueToken (shape := trainedShape) question.2) := by
  have nothing : (∑ key : Fin 3, if questionTokens (shape := trainedShape) question key = 2 then
      tableHeight entry * strength else 0) = 0 := by
    refine Finset.sum_eq_zero fun key _ => ?_
    rcases silent with zero | absent
    · rw [zero, mul_zero, ite_self]
    · rw [ite_eq_right (absent key)]
  rw [readoutRow, hidden_probe_question, nothing, zero_div, Pi.single_zero, rmsNorm_zero_row,
    smul_zero, add_zero, answerRow_probe]
  rfl

theorem inner_answerRow_probe (entry strength : ℝ) (first second : Token trainedShape.toShape) :
    ⟪answerRow (probeWeights entry strength) first,
      answerRow (probeWeights entry strength) second⟫ =
        if second = first then tableHeight entry ^ 2 else 0 := by
  rw [answerRow_probe, answerRow_probe, EuclideanSpace.inner_single_left]
  rcases eq_or_ne second first with rfl | different
  · simp [pow_two]
  · simp [different, (tokenChannel_injective.ne different).symm]

/-- Where the last block writes nothing and `a = 0`, every margin is the squared table entry. -/
theorem margin_probe (activationBound entry : ℝ) {strength : ℝ} {question : Question}
    (value : answer question = question.2)
    (silent : strength = 0 ∨ ∀ position : Fin 3,
      questionTokens (shape := trainedShape) question position ≠ 2)
    {wrong : ZMod 97} (different : wrong ≠ answer question) :
    margin (shape := trainedShape) activationBound (probeWeights entry strength) question wrong =
      tableHeight entry ^ 2 := by
  rw [margin_eq_inner, readoutRow_probe activationBound entry silent, answerGap, inner_sub_right,
    inner_answerRow_probe, inner_answerRow_probe, value, ite_eq_left rfl,
    ite_eq_right fun same => different (value ▸ residueToken_injective same), sub_zero]

attribute [local instance] fact97 in
theorem answer_of_numerator_eq_zero {question : Question} (zero : question.1.1 = 0) :
    answer question = question.2 := by rw [answer, zero, zero_div, zero_add]

/-- Weights that copy `c`: a table with the entry `1` in a channel for each residue, zeros else. -/
noncomputable def copyWeights : Weights trainedShape := probeWeights 1 0

attribute [local instance] fact97 in
/-- **Weights that copy `c` answer the triples with `a = 0` right and no others.** -/
theorem answersRight_copy_iff (activationBound : ℝ) (question : Question) :
    AnswersRight (shape := trainedShape) activationBound copyWeights question ↔
      question.1.1 = 0 := by
  have height := pow_pos (tableHeight_pos one_pos) 2
  refine ⟨fun right => ?_, fun zero wrong different => ?_⟩
  · by_contra nonzero
    have different : question.2 ≠ answer question := fun same => by
      rw [answer, right_eq_add, div_eq_zero_iff] at same
      exact same.elim nonzero question.1.2.ne_zero
    have positive := right question.2 different
    rw [copyWeights, margin_eq_inner, readoutRow_probe activationBound 1 (.inl rfl), answerGap,
      inner_sub_right, inner_answerRow_probe, inner_answerRow_probe, ite_eq_left rfl,
      ite_eq_right fun same => different (residueToken_injective same).symm] at positive
    linarith
  · rw [copyWeights, margin_probe activationBound 1 (answer_of_numerator_eq_zero zero) (.inl rfl)
      different]
    exact height

/-- The weights whose last block writes the direction of `3` where it sees the token `2`. -/
noncomputable def rereadingWeights : Weights trainedShape :=
  probeWeights (1 / 1000) (3 / tableHeight (1 / 1000))

theorem answersRight_rereading (activationBound : ℝ) :
    AnswersRight (shape := trainedShape) activationBound rereadingWeights ((0, 1), 5) :=
  fun wrong different => by
    rw [rereadingWeights, margin_probe activationBound _ (answer_of_numerator_eq_zero rfl)
      (.inr (by decide)) different]
    exact pow_pos (tableHeight_pos (by norm_num)) 2

/-- `2` as a unit modulo `97`. -/
def unitTwo : (ZMod 97)ˣ := ⟨2, 49, by decide, by decide⟩

/-- **The same weights answer `(0, 2, 5)` wrong**: the residue `3` has at least the logit of the
answer `5`. -/
theorem not_answersRight_rereading (activationBound : ℝ) :
    ¬ AnswersRight (shape := trainedShape) activationBound rereadingWeights ((0, unitTwo), 5) := by
  have height := tableHeight_pos (by norm_num : (0 : ℝ) < 1 / 1000)
  have only : (∑ key : Fin 3, if questionTokens (shape := trainedShape) ((0, unitTwo), 5) key = 2
      then tableHeight (1 / 1000) * (3 / tableHeight (1 / 1000)) else 0) / 3 = 1 := by
    have tokens : questionTokens (shape := trainedShape) ((0, unitTwo), 5) = ![0, 2, 5] := by decide
    rw [tokens, Fin.sum_univ_three, mul_div_cancel₀ _ height.ne']
    norm_num [Fin.ext_iff]
  have value : answer ((0, unitTwo), 5) = 5 := answer_of_numerator_eq_zero rfl
  have low : tableHeight (1 / 1000) ≤ 1 := by
    rw [tableHeight, rowEps, div_le_one (by positivity)]
    exact Real.le_sqrt_of_sq_le (by norm_num)
  have high : 1 ≤ writeScale trainedShape * (1 / √(rowEps + 1 ^ 2 / 128)) := by
    have scale : writeScale trainedShape = 1 / √8 := by
      rw [writeScale]
      norm_num
    rw [scale, rowEps, div_mul_div_comm, one_mul, ← Real.sqrt_mul (by norm_num),
      one_le_div (by positivity), Real.sqrt_le_one]
    norm_num
  intro right
  have positive := right 3 (by rw [value]; decide)
  rw [margin_eq_inner, readoutRow, rereadingWeights, hidden_probe_question, only, rmsNorm_piSingle,
    answerGap, answerRow_probe, answerRow_probe, value] at positive
  have places : tokenChannel (residueToken (shape := trainedShape) 5) ≠ tokenChannel 3 :=
    tokenChannel_injective.ne (by decide)
  have three : residueToken (shape := trainedShape) 3 = 3 := rfl
  simp only [inner_sub_right, EuclideanSpace.inner_single_right, three, conj_trivial, Pi.add_apply,
    Pi.smul_apply, smul_eq_mul, Pi.single_eq_same, Pi.single_eq_of_ne places,
    Pi.single_eq_of_ne places.symm, mul_zero, add_zero, zero_add] at positive
  generalize tableHeight (1 / 1000) = entry at *
  norm_num at positive high
  nlinarith

example := margin_probe 6 1 (answer_of_numerator_eq_zero (question := ((0, 1), 5)) rfl) (.inl rfl)
  (wrong := 3) (by rw [answer_of_numerator_eq_zero rfl]; decide)

example := readoutRow_probe 6 1 (question := ((3, 1), 5)) (.inl rfl)

example := feedForwardWrite_eq_zero (shape := trainedShape) 6 (weights := 0) (block := 0)
  (fun _ _ => rfl) 1

example (rows : Fin 3 → Capri.Row trainedShape.toShape ℝ) := visit_eq_self (shape := trainedShape) 6
  (weights := 0) (block := 0) (fun _ _ => rfl) (fun _ _ => rfl) rows

example := attentionWeight_of_gain_eq_zero (shape := trainedShape) (weights := 0) (block := 0)
  (head := 0) rfl 2 1 0

end Transformer.CapriMilli.V3
