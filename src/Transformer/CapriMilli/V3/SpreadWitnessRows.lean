module

public import Transformer.CapriMilli.V3.SpreadWitness

/-!
# What the hand-written weights answer

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, at the shape of the
recorded runs; the weights are `probeWeights`, written down by hand.

* `probeWeights 0` copies `c`: the row that the readout sees is the row of `c` in the table
  (`readoutRow_probe`), so the triples with `a = 0` are answered right and no others
  (`answersRight_copy_iff`). This is the behaviour that `experiments/capri_milli_v3/README.md` reports for the runs
  that stay near 2%.
* `rereadingWeights`, the same weights at a strength of `3` table entries, also answer `(0, 1, 5)`
  right, but answer `(0, 2, 5)`, of the same cell, wrong (`not_answersRight_rereading`): their last
  block reads `b` again.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Token rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Landscape.Neural (rmsNorm)
open scoped RealInnerProductSpace

/-- The stream of `probeWeights` at the position of `c`. -/
theorem hidden_probe_question (activationBound strength : ℝ) (question : Question) :
    hidden activationBound (probeWeights strength) (questionTokens (shape := trainedShape) question)
        2 = Pi.single (tokenChannel (residueToken (shape := trainedShape) question.2)) tableHeight +
      writeScale trainedShape • rmsNorm rowEps (Pi.single (tokenChannel 3)
        ((∑ key : Fin 3, if questionTokens (shape := trainedShape) question key = 2 then
          tableHeight * strength else 0) / 3)) := by
  rw [hidden_probe, afterAttention_probe]
  norm_num
  rfl

theorem answerRow_probe (strength : ℝ) (token : Token trainedShape.toShape) :
    answerRow (probeWeights strength) token =
      EuclideanSpace.single (tokenChannel token) tableHeight :=
  congrArg (WithLp.toLp 2) (tableRow_probe strength token)

/-- **Where the last block writes nothing, the readout sees the row of `c`**: at strength `0`, and
for the triples in which no token is `2`. -/
theorem readoutRow_probe (activationBound : ℝ) {strength : ℝ} {question : Question}
    (silent : strength = 0 ∨ ∀ position : Fin 3,
      questionTokens (shape := trainedShape) question position ≠ 2) :
    readoutRow (shape := trainedShape) activationBound (probeWeights strength) question =
      answerRow (probeWeights strength) (residueToken (shape := trainedShape) question.2) := by
  have nothing : (∑ key : Fin 3, if questionTokens (shape := trainedShape) question key = 2 then
      tableHeight * strength else 0) = 0 := by
    refine Finset.sum_eq_zero fun key _ => ?_
    rcases silent with zero | absent
    · rw [zero, mul_zero, ite_self]
    · rw [ite_eq_right (absent key)]
  rw [readoutRow, hidden_probe_question, nothing, zero_div, Pi.single_zero, rmsNorm_zero, smul_zero,
    add_zero, answerRow_probe]
  rfl

theorem inner_answerRow_probe (strength : ℝ) (first second : Token trainedShape.toShape) :
    ⟪answerRow (probeWeights strength) first, answerRow (probeWeights strength) second⟫ =
      if second = first then tableHeight ^ 2 else 0 := by
  rw [answerRow_probe, answerRow_probe, EuclideanSpace.inner_single_left]
  rcases eq_or_ne second first with rfl | different
  · simp [pow_two]
  · simp [different, (tokenChannel_injective.ne different).symm]

attribute [local instance] fact97 in
/-- **The triples with `a = 0` are answered right** where the last block writes nothing. -/
theorem answersRight_probe (activationBound : ℝ) {strength : ℝ} {question : Question}
    (zero : question.1.1 = 0)
    (silent : strength = 0 ∨ ∀ position : Fin 3,
      questionTokens (shape := trainedShape) question position ≠ 2) :
    AnswersRight (shape := trainedShape) activationBound (probeWeights strength) question := by
  have value : answer question = question.2 := by rw [answer, zero, zero_div, zero_add]
  intro wrong different
  rw [margin_eq_inner, readoutRow_probe activationBound silent, answerGap, inner_sub_right,
    inner_answerRow_probe, inner_answerRow_probe, value, ite_eq_left rfl,
    ite_eq_right fun same => different (value ▸ residueToken_injective same), sub_zero]
  exact pow_pos tableHeight_pos 2

attribute [local instance] fact97 in
/-- **Weights that copy `c` answer the triples with `a = 0` right and no others.** -/
theorem answersRight_copy_iff (activationBound : ℝ) (question : Question) :
    AnswersRight (shape := trainedShape) activationBound (probeWeights 0) question ↔
      question.1.1 = 0 := by
  refine ⟨fun right => ?_, fun zero => answersRight_probe activationBound zero (.inl rfl)⟩
  by_contra nonzero
  have different : question.2 ≠ answer question := fun same => by
    rw [answer, right_eq_add, div_eq_zero_iff] at same
    exact same.elim nonzero question.1.2.ne_zero
  have positive := right question.2 different
  rw [margin_eq_inner, readoutRow_probe activationBound (.inl rfl), answerGap, inner_sub_right,
    inner_answerRow_probe, inner_answerRow_probe, ite_eq_left rfl,
    ite_eq_right fun same => different (residueToken_injective same).symm] at positive
  linarith [pow_pos tableHeight_pos 2]

/-- The weights whose last block writes the direction of `3` where it sees the token `2`. -/
noncomputable def rereadingWeights : Weights trainedShape := probeWeights (3 / tableHeight)

theorem answersRight_rereading_first (activationBound : ℝ) :
    AnswersRight (shape := trainedShape) activationBound rereadingWeights ((0, 1), 5) :=
  answersRight_probe activationBound rfl (.inr (by decide))

/-- `2` as a unit modulo `97`. -/
def unitTwo : (ZMod 97)ˣ := ⟨2, 49, by decide, by decide⟩

attribute [local instance] fact97 in
/-- **The same weights answer `(0, 2, 5)` wrong**: the residue `3` has at least the logit of the
answer `5`. -/
theorem not_answersRight_rereading (activationBound : ℝ) :
    ¬ AnswersRight (shape := trainedShape) activationBound rereadingWeights ((0, unitTwo), 5) := by
  have height := tableHeight_pos
  have only : (∑ key : Fin 3, if questionTokens (shape := trainedShape) ((0, unitTwo), 5) key = 2
      then tableHeight * (3 / tableHeight) else 0) / 3 = 1 := by
    have tokens : questionTokens (shape := trainedShape) ((0, unitTwo), 5) = ![0, 2, 5] := by decide
    rw [tokens, Fin.sum_univ_three, mul_div_cancel₀ _ height.ne']
    norm_num [Fin.ext_iff]
  have value : answer ((0, unitTwo), 5) = 5 := by simp only [answer, zero_div, zero_add]
  have low : tableHeight ≤ 1 := by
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
  rw [margin_eq_inner, readoutRow, rereadingWeights, hidden_probe_question, only, rmsNorm_single,
    answerGap, answerRow_probe, answerRow_probe, value] at positive
  have places : tokenChannel (residueToken (shape := trainedShape) 5) ≠ tokenChannel 3 :=
    tokenChannel_injective.ne (by decide)
  have three : residueToken (shape := trainedShape) 3 = 3 := rfl
  simp only [inner_sub_right, EuclideanSpace.inner_single_right, three, conj_trivial, Pi.add_apply,
    Pi.smul_apply, smul_eq_mul, Pi.single_eq_same, Pi.single_eq_of_ne places,
    Pi.single_eq_of_ne places.symm, mul_zero, add_zero, zero_add] at positive
  norm_num at positive high
  nlinarith

end Transformer.CapriMilli.V3
