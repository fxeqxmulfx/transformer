module

public import Transformer.CapriMilli.V3.Division

/-!
# Capri-Milli v3 on `(a / b + c) mod 97`: margins as inner products

Source: `experiments/capri_milli_v3/README.md`, the second task and *Pairs never met in training*,
and `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`. The README notes that the
answer depends only on `x = a / b` and `c`, so that each of the `97 · 97` pairs `(x, c)`, a cell
here (`cell`), comes back in 96 triples.

The logit of a residue is the inner product of the row of the stream at the position of `c`
(`readoutRow`) with the normalized row of the table (`answerRow`), as `questionLogits_eq_inner`
says. So the margin of the right answer over a wrong residue is the inner product with the
difference of two rows of the table (`answerGap`), which all triples of a cell share
(`answerGap_congr`). Two triples of one cell therefore differ in a margin by exactly
`⟨h - h', e_answer - e_wrong⟩` (`margin_sub_margin`).

Every row of the table has squared norm below the width, so a gap is shorter than `2 √width`
(`norm_answerGap_lt`), whatever the weights are.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Token rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Landscape.Neural (meanSquare rmsNorm tiedReadout)
open scoped RealInnerProductSpace

variable {shape : Shape}

/-- The pair `(a / b, c)`, which the answer depends on. -/
def cell (question : Question) : ZMod 97 × ZMod 97 :=
  (answer question - question.2, question.2)

/-- The triples of a cell have one answer. -/
theorem answer_eq_of_cell_eq {first second : Question} (same : cell first = cell second) :
    answer first = answer second := by
  obtain ⟨quotient, summand⟩ := Prod.ext_iff.1 same
  simp only [cell] at quotient summand
  rwa [summand, sub_left_inj] at quotient

attribute [local instance] fact97 in
/-- The first entry of `cell` is `a / b`. -/
theorem cell_eq (question : Question) :
    cell question = (question.1.1 / (question.1.2 : ZMod 97), question.2) := by
  rw [cell, answer, add_sub_cancel_right]

/-- The normalized row of the table, as a point of the Euclidean space. -/
noncomputable def answerRow (weights : Weights shape) (token : Token shape.toShape) :
    EuclideanSpace ℝ (Channel shape.toShape) :=
  WithLp.toLp 2 (tableRow weights token)

/-- The row that the readout sees: the stream at the position of `c` after the last pass. -/
noncomputable def readoutRow (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) : EuclideanSpace ℝ (Channel (divisionShape shape).toShape) :=
  WithLp.toLp 2 (hidden activationBound weights (questionTokens question) 2)

/-- The right answer's row of the table minus the row of the residue `wrong`. -/
noncomputable def answerGap (weights : Weights (divisionShape shape)) (question : Question)
    (wrong : ZMod 97) : EuclideanSpace ℝ (Channel (divisionShape shape).toShape) :=
  answerRow weights (residueToken (answer question)) - answerRow weights (residueToken wrong)

/-- The logit of the right answer minus the logit of the residue `wrong`. -/
noncomputable def margin (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) (wrong : ZMod 97) : ℝ :=
  questionLogits activationBound weights question (residueToken (answer question)) -
    questionLogits activationBound weights question (residueToken wrong)

/-- The network answers a triple right: every wrong residue has a smaller logit than `a / b + c`. -/
def AnswersRight (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) : Prop :=
  ∀ wrong, wrong ≠ answer question → 0 < margin activationBound weights question wrong

theorem residueToken_surjective :
    Function.Surjective (residueToken : ZMod 97 → Token (divisionShape shape).toShape) :=
  fun token => ⟨(token.val : ZMod 97), Fin.ext (ZMod.val_cast_of_lt token.isLt)⟩

/-- `AnswersRight` says that the class of the answer is the only one with the largest logit. -/
theorem answersRight_iff (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) : AnswersRight activationBound weights question ↔
      ∀ token, token ≠ residueToken (answer question) →
        questionLogits activationBound weights question token <
          questionLogits activationBound weights question (residueToken (answer question)) := by
  refine ⟨fun right token different => ?_, fun largest wrong different => ?_⟩
  · obtain ⟨wrong, rfl⟩ := residueToken_surjective token
    exact sub_pos.1 (right wrong fun same => different (congrArg _ same))
  · exact sub_pos.2 (largest _ fun same => different (residueToken_injective same))

/-- **The logit is an inner product** of the row that the readout sees and a row of the table. -/
theorem questionLogits_eq_inner (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) (token : Token (divisionShape shape).toShape) :
    questionLogits activationBound weights question token =
      ⟪readoutRow activationBound weights question, answerRow weights token⟫ := by
  simp only [questionLogits, logits, tiedReadout, readoutRow, answerRow, PiLp.inner_apply,
    RCLike.inner_apply, conj_trivial, mul_comm]

/-- The margin is the inner product with a difference of two rows of the table. -/
theorem margin_eq_inner (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) (wrong : ZMod 97) : margin activationBound weights question wrong =
      ⟪readoutRow activationBound weights question, answerGap weights question wrong⟫ := by
  rw [margin, questionLogits_eq_inner, questionLogits_eq_inner, answerGap, inner_sub_right]

theorem answerGap_congr (weights : Weights (divisionShape shape)) {first second : Question}
    (same : cell first = cell second) (wrong : ZMod 97) :
    answerGap weights first wrong = answerGap weights second wrong := by
  rw [answerGap, answerGap, answer_eq_of_cell_eq same]

/-- **Two triples of a cell differ in a margin by `⟨h - h', e_answer - e_wrong⟩`**, exactly. -/
theorem margin_sub_margin (activationBound : ℝ) (weights : Weights (divisionShape shape))
    {first second : Question} (same : cell first = cell second) (wrong : ZMod 97) :
    margin activationBound weights first wrong - margin activationBound weights second wrong =
      ⟪readoutRow activationBound weights first - readoutRow activationBound weights second,
        answerGap weights first wrong⟫ := by
  rw [margin_eq_inner, margin_eq_inner, ← answerGap_congr weights same, inner_sub_left]

/-- A normalized row has squared norm below the width. -/
theorem norm_sq_rmsNorm_lt (row : Capri.Row shape.toShape ℝ) :
    ‖WithLp.toLp 2 (rmsNorm rowEps row)‖ ^ 2 < shape.width := by
  have width_pos : 0 < shape.width :=
    Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos)
  have size := meanSquare_rmsNorm_lt rowEps_pos row
  have card : Fintype.card (Channel shape.toShape) = shape.width := by
    rw [Fintype.card_prod, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin, Fintype.card_fin]
    rfl
  rw [meanSquare, card, div_lt_one (by exact_mod_cast width_pos)] at size
  rw [EuclideanSpace.real_norm_sq_eq]
  exact size

/-- **A row of the table has squared norm below the width**, for all weights. -/
theorem norm_sq_answerRow_lt (weights : Weights shape) (token : Token shape.toShape) :
    ‖answerRow weights token‖ ^ 2 < shape.width := norm_sq_rmsNorm_lt _

/-- **A gap between two rows of the table is shorter than `2 √width`**, for all weights. -/
theorem norm_answerGap_lt (weights : Weights (divisionShape shape)) (question : Question)
    (wrong : ZMod 97) :
    ‖answerGap weights question wrong‖ < 2 * √(divisionShape shape).width := by
  have size (token) : ‖answerRow weights token‖ < √(divisionShape shape).width :=
    Real.lt_sqrt_of_sq_lt (norm_sq_answerRow_lt weights token)
  rw [two_mul]
  exact (norm_sub_le _ _).trans_lt (add_lt_add (size _) (size _))

/-! The witnesses: `0 / 1 = 0 / 2`, so `(0, 1, 5)` and `(0, 2, 5)` are two triples of a cell. -/

attribute [local instance] fact97 in
/-- The triples with `a = 0` and one `c` form a cell. -/
theorem cell_zero_eq (summand : ZMod 97) (first second : (ZMod 97)ˣ) :
    cell ((0, first), summand) = cell ((0, second), summand) := by
  simp only [cell_eq, zero_div]

example : answer ((0, 1), 5) = answer ((0, -1), 5) := answer_eq_of_cell_eq (cell_zero_eq 5 1 (-1))

example (weights : Weights trainedShape) := answerGap_congr (shape := trainedShape) weights
  (cell_zero_eq 5 1 (-1))

example (weights : Weights trainedShape) := margin_sub_margin (shape := trainedShape) 6 weights
  (cell_zero_eq 5 1 (-1)) 3

end Transformer.CapriMilli.V3
