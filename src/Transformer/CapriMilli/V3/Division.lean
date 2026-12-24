module

public import Transformer.CapriMilli.V3.Layout
public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs

/-!
# Capri-Milli v3 on the task `(a / b + c) mod 97`

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division` and `shuffled_triples`. The
program sets the vocabulary to the `97` residues and the window to three tokens
(`divisionShape`). A window is `a, b, c` with `b ≠ 0`, and the target `q = a / b + c`, that is
`(q - c) b = a` (`answer_sub_mul`), is asked at the position of `c`, over all `97` classes. The
loss of a set of seen questions is their mean cross-entropy (`meanLoss`).

The questions are those of `DivisionSum.Question`, whose denominator is a unit modulo `97`, so any
`b ≠ 0` (`question_of_ne_zero`). The recorded runs have `trainedShape`: 4 blocks, 4 heads of 16
bands (width 128), 128 units, one pass, with `405664` parameters (`card_coordinate_trained`).

A checkpoint whose table is zero gives all classes the logit `0` and has the loss `log 97`
(`questionLoss_of_table_eq_zero`, `meanLoss_zero`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Landscape.Neural (crossEntropy crossEntropy_nonneg meanCrossEntropy rmsNorm tiedReadout)

/-- `config.vocab = MODULUS, config.context = 3`; the rest of the shape is free. -/
abbrev divisionShape (shape : Shape) : Shape :=
  { shape with vocab := 97, context := 3 }

/-- The shape of the recorded division runs: 4 heads of 16 bands, 4 blocks, 128 units, one pass. -/
abbrev trainedShape : Shape := ⟨⟨97, 4, 16, 4, 3, some 128⟩, 1⟩

theorem divisionShape_trainedShape : divisionShape trainedShape = trainedShape := rfl

theorem width_trainedShape : trainedShape.width = 128 := rfl

/-- **The recorded runs have `405664` parameters.** -/
theorem card_coordinate_trained : Fintype.card (Coordinate trainedShape) = 405664 :=
  (card_coordinate trainedShape).trans rfl

variable {shape : Shape}

/-- The token of a residue, its representative in `0, …, 96`. -/
def residueToken (residue : ZMod 97) : Token (divisionShape shape).toShape :=
  ⟨residue.val, ZMod.val_lt residue⟩

/-- The window `a, b, c`. -/
def questionTokens (question : Question) : Fin 3 → Token (divisionShape shape).toShape :=
  ![residueToken question.1.1, residueToken (question.1.2 : ZMod 97), residueToken question.2]

/-- The logits of the classes at the position of `c`. -/
noncomputable def questionLogits (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) : Token (divisionShape shape).toShape → ℝ :=
  logits activationBound weights (questionTokens question) 2

/-- The cross-entropy of one triple `(a, b, c)`, `b ≠ 0`, against `a / b + c`. -/
noncomputable def questionLoss (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) : ℝ :=
  crossEntropy (questionLogits activationBound weights question) (residueToken (answer question))

/-- **The training loss**: the mean cross-entropy over the seen triples, as a function on the
Euclidean space of the parameters. -/
noncomputable def meanLoss (activationBound : ℝ) (seen : Finset Question)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) : ℝ :=
  meanCrossEntropy seen (questionLogits activationBound (WithLp.ofLp parameters))
    fun question => residueToken (answer question)

theorem meanLoss_eq (activationBound : ℝ) (seen : Finset Question)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    meanLoss activationBound seen parameters =
      (∑ question ∈ seen, questionLoss activationBound (WithLp.ofLp parameters) question) /
        seen.card := rfl

theorem residueToken_injective :
    Function.Injective (residueToken : ZMod 97 → Token (divisionShape shape).toShape) :=
  fun _ _ same => ZMod.val_injective 97 (congrArg Fin.val same)

attribute [local instance] fact97 in
/-- `shuffled_triples` takes for `q - c` the residue `quotient` with `quotient · b = a`. -/
theorem answer_sub_mul (question : Question) :
    (answer question - question.2) * (question.1.2 : ZMod 97) = question.1.1 := by
  rw [answer, add_sub_cancel_right, div_mul_cancel₀ _ question.1.2.ne_zero]

attribute [local instance] fact97 in
/-- A question is a triple with `b ≠ 0`. -/
theorem question_of_ne_zero (numerator : ZMod 97) {denominator : ZMod 97}
    (nonzero : denominator ≠ 0) (summand : ZMod 97) :
    ∃ question : Question, question.1.1 = numerator ∧ (question.1.2 : ZMod 97) = denominator ∧
      question.2 = summand ∧ answer question = numerator / denominator + summand :=
  ⟨((numerator, Units.mk0 denominator nonzero), summand), rfl, rfl, rfl, rfl⟩

/-- The loss reads the three tokens and nothing after them: a longer window with the same first
three tokens has the same logits at the position of `c`. -/
theorem questionLogits_eq_of_prefix (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) {length : ℕ} (longer : 2 < length)
    {tokens : Fin length → Token (divisionShape shape).toShape}
    (same : ∀ position : Fin 3,
      tokens (position.castLE longer) = questionTokens question position) :
    logits activationBound weights tokens ⟨2, longer⟩ =
      questionLogits activationBound weights question :=
  logits_congr activationBound weights longer (by decide) fun earlier le =>
    same ⟨earlier, Nat.lt_succ_of_le le⟩

theorem questionLoss_nonneg (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) : 0 ≤ questionLoss activationBound weights question :=
  crossEntropy_nonneg _ _

/-- A checkpoint with a zero table has the logits `0`, whatever the blocks do. -/
theorem logits_of_table_eq_zero (activationBound : ℝ) {weights : Weights shape}
    (zero_table : ∀ token channel, weights (.table token channel) = 0) {length : ℕ}
    (tokens : Fin length → Token shape.toShape) (position : Fin length) :
    logits activationBound weights tokens position = 0 := by
  funext category
  simp [logits, tiedReadout, tableRow, rmsNorm, zero_table]

/-- **A checkpoint with a zero table has the loss `log 97`** on every triple. -/
theorem questionLoss_of_table_eq_zero (activationBound : ℝ)
    {weights : Weights (divisionShape shape)}
    (zero_table : ∀ token channel, weights (.table token channel) = 0) (question : Question) :
    questionLoss activationBound weights question = Real.log 97 := by
  simp [questionLoss, questionLogits, logits_of_table_eq_zero activationBound zero_table,
    crossEntropy]

/-- **The zero checkpoint has the training loss `log 97`.** -/
theorem meanLoss_zero (activationBound : ℝ) {seen : Finset Question} (nonempty : seen.Nonempty) :
    meanLoss (shape := shape) activationBound seen 0 = Real.log 97 := by
  have count : (seen.card : ℝ) ≠ 0 := by exact_mod_cast nonempty.card_ne_zero
  rw [meanLoss_eq, Finset.sum_congr rfl fun question _ =>
    questionLoss_of_table_eq_zero activationBound (fun _ _ => rfl) question, Finset.sum_const,
    nsmul_eq_mul, mul_div_cancel_left₀ _ count]

/-! The witnesses, at the trained shape. -/

example := question_of_ne_zero 5 (by decide : (1 : ZMod 97) ≠ 0) 7

example (weights : Weights trainedShape) (question : Question) :=
  questionLogits_eq_of_prefix (shape := trainedShape) 6 weights question (length := 4) (by decide)
    (tokens := ![residueToken question.1.1, residueToken (question.1.2 : ZMod 97),
      residueToken question.2, residueToken 0]) fun position => by fin_cases position <;> rfl

example (tokens : Fin 3 → Token trainedShape.toShape) :=
  logits_of_table_eq_zero (shape := trainedShape) 6 (weights := 0) (fun _ _ => rfl) tokens 2

example (question : Question) := questionLoss_of_table_eq_zero (shape := trainedShape) 6
  (weights := 0) (fun _ _ => rfl) question

example := meanLoss_zero (shape := trainedShape) 6 (Finset.singleton_nonempty ((0, 1), 0))

end Transformer.CapriMilli.V3
