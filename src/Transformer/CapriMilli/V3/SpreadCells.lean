module

public import Transformer.CapriMilli.V3.SpreadWitnessRows

/-!
# Right answers pass from seen to unseen triples of a cell

Source: `experiments/capri_milli_v3/README.md`, the second task and *Pairs never met in training*,
where the held-out half is answered through a table of the pairs `(a / b, c)`; the network is that of
`experiments/capri_milli_v3/capri_milli_v3.cu`. The theorems below are not in the source.

Let `h` be the row that the readout sees and `h'` that of another triple of the same cell.

* **Exactly** (`answersRight_iff_of_cell_eq`): the other triple is answered right if and only if
  `⟨h - h', e_answer - e_wrong⟩` is below the margin of the first over every wrong residue.
* **By norms** (`answersRight_of_spread`): it is enough that `‖h - h'‖ ‖e_answer - e_wrong‖` is below
  the margin. The norm of the gap is below `2 √width` for all weights (`answersRight_of_lt_margin`).
* **All triples** (`answersRight_of_cells`): if every triple of a set has such a seen triple in its
  cell, the whole set is answered right; for the set of all triples, `903264` right answers
  (`card_answersRight_eq_iff` is the exact form of this).

The condition can be checked on given weights: it is a finite list of strict inequalities between
numbers that the program computes. Checking it costs a pass over all triples, as much as reading the
answers off, so it is an explanation of right answers and not a cheaper test. It is known to hold
for hand-written weights on the triples with `a = 0` (the examples below); whether some weights
satisfy it on all cells is not shown here. It says nothing about a cell without a seen triple, and
nothing about whether training reaches such weights.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question answer card_question fact97)
open scoped RealInnerProductSpace

variable {shape : Shape} {activationBound : ℝ} {weights : Weights (divisionShape shape)}
  {first second : Question}

/-- **The exact condition within a cell.** A triple is answered right if and only if its row differs
from the row of another triple of the cell by less than the margin of that triple, measured along
the difference of the right and the wrong row of the table. -/
theorem answersRight_iff_of_cell_eq (same : cell first = cell second) :
    AnswersRight activationBound weights second ↔ ∀ wrong, wrong ≠ answer first →
      ⟪readoutRow activationBound weights first - readoutRow activationBound weights second,
        answerGap weights first wrong⟫ < margin activationBound weights first wrong := by
  rw [AnswersRight, ← answer_eq_of_cell_eq same]
  refine forall₂_congr fun wrong _ => ?_
  rw [← margin_sub_margin activationBound weights same]
  exact ⟨fun positive => by linarith, fun below => by linarith⟩

/-- **A small spread passes a right answer on.** If the distance of the rows of two triples of a cell,
times the length of the gap between the right and each wrong row of the table, is below the margin
of the first triple, the second is answered right. -/
theorem answersRight_of_spread (same : cell first = cell second)
    (small : ∀ wrong, wrong ≠ answer first →
      ‖readoutRow activationBound weights first - readoutRow activationBound weights second‖ *
        ‖answerGap weights first wrong‖ < margin activationBound weights first wrong) :
    AnswersRight activationBound weights second :=
  (answersRight_iff_of_cell_eq same).2 fun wrong different =>
    (real_inner_le_norm _ _).trans_lt (small wrong different)

/-- The same with the bound `2 √width` for the gap, which holds for all weights: at the width of the
recorded runs the rows may be apart by the margin divided by `2 √128 < 22.7`. -/
theorem answersRight_of_lt_margin (same : cell first = cell second)
    (small : ∀ wrong, wrong ≠ answer first →
      ‖readoutRow activationBound weights first - readoutRow activationBound weights second‖ *
        (2 * √(divisionShape shape).width) < margin activationBound weights first wrong) :
    AnswersRight activationBound weights second :=
  answersRight_of_spread same fun wrong different => (mul_le_mul_of_nonneg_left
    (norm_answerGap_lt weights first wrong).le (norm_nonneg _)).trans_lt (small wrong different)

/-- **From the seen triples to all triples of a set.** If each triple of the set has a seen triple in
its cell whose margins exceed the distance of the two rows times the gap, the whole set is answered
right. The seen triple may be the triple itself. -/
theorem answersRight_of_cells {seen questions : Set Question}
    (near : ∀ question ∈ questions, ∃ known ∈ seen, cell known = cell question ∧
      ∀ wrong, wrong ≠ answer known →
        ‖readoutRow activationBound weights known - readoutRow activationBound weights question‖ *
          ‖answerGap weights known wrong‖ < margin activationBound weights known wrong) :
    ∀ question ∈ questions, AnswersRight activationBound weights question := by
  intro question member
  obtain ⟨known, _, same, small⟩ := near question member
  exact answersRight_of_spread same small

open scoped Classical in
/-- The same as a count: at least as many triples are answered right as the set has. -/
theorem card_le_card_answersRight {seen : Set Question} {questions : Finset Question}
    (near : ∀ question ∈ questions, ∃ known ∈ seen, cell known = cell question ∧
      ∀ wrong, wrong ≠ answer known →
        ‖readoutRow activationBound weights known - readoutRow activationBound weights question‖ *
          ‖answerGap weights known wrong‖ < margin activationBound weights known wrong) :
    questions.card ≤ Fintype.card {question // AnswersRight activationBound weights question} := by
  rw [Fintype.card_subtype]
  refine Finset.card_le_card fun question member => ?_
  rw [Finset.mem_filter_univ]
  exact answersRight_of_cells (questions := (questions : Set Question)) near question member

open scoped Classical in
/-- **All `903264` triples, exactly.** Choose one seen triple in every cell. The network answers all
`903264` triples right if and only if, within each cell, every triple's row differs from the row of
the chosen one by less than the margins of the chosen one, along the gaps of the table. -/
theorem card_answersRight_eq_iff {known : ZMod 97 × ZMod 97 → Question}
    (known_cell : ∀ place, cell (known place) = place) :
    Fintype.card {question // AnswersRight activationBound weights question} = 903264 ↔
      ∀ question wrong, wrong ≠ answer question →
        ⟪readoutRow activationBound weights (known (cell question)) -
            readoutRow activationBound weights question, answerGap weights question wrong⟫ <
          margin activationBound weights (known (cell question)) wrong := by
  have exact_condition (question : Question) :
      AnswersRight activationBound weights question ↔ ∀ wrong, wrong ≠ answer question →
        ⟪readoutRow activationBound weights (known (cell question)) -
            readoutRow activationBound weights question, answerGap weights question wrong⟫ <
          margin activationBound weights (known (cell question)) wrong := by
    rw [answersRight_iff_of_cell_eq (known_cell (cell question)),
      answer_eq_of_cell_eq (known_cell (cell question))]
    simp only [answerGap_congr weights (known_cell (cell question))]
  rw [← card_question, Fintype.card_subtype, ← Finset.card_univ, Finset.card_filter_eq_iff]
  simp only [Finset.mem_univ, true_imp_iff, exact_condition]

/-! The witnesses: the weights that copy `c`, and the seen triples `(0, 1, c)`. -/

example := answersRight_iff_of_cell_eq (shape := trainedShape) (activationBound := 6)
  (weights := probeWeights 0) (cell_zero_eq 5 (-1) 1)

/-- The rows of the triples `(0, b, c)` are equal and the margins of the seen one positive. -/
theorem copy_spread (summand : ZMod 97) (denominator : (ZMod 97)ˣ) (wrong : ZMod 97)
    (different : wrong ≠ answer ((0, 1), summand)) (length : ℝ) :
    ‖readoutRow (shape := trainedShape) 6 (probeWeights 0) ((0, 1), summand) -
      readoutRow (shape := trainedShape) 6 (probeWeights 0) ((0, denominator), summand)‖ * length <
        margin (shape := trainedShape) 6 (probeWeights 0) ((0, 1), summand) wrong := by
  rw [readoutRow_probe 6 (.inl rfl), readoutRow_probe 6 (.inl rfl), sub_self, norm_zero, zero_mul]
  exact answersRight_probe 6 rfl (.inl rfl) wrong different

example : AnswersRight (shape := trainedShape) 6 (probeWeights 0) ((0, -1), 5) :=
  answersRight_of_spread (cell_zero_eq 5 1 (-1)) fun wrong different =>
    copy_spread 5 (-1) wrong different _

example : AnswersRight (shape := trainedShape) 6 (probeWeights 0) ((0, -1), 5) :=
  answersRight_of_lt_margin (cell_zero_eq 5 1 (-1)) fun wrong different =>
    copy_spread 5 (-1) wrong different _

/-- The seen triples `(0, 1, c)` serve all triples with `a = 0`. -/
theorem copy_near (question : Question) (zero : question.1.1 = 0) :
    ∃ known ∈ {known : Question | known.1 = (0, 1)}, cell known = cell question ∧
      ∀ wrong, wrong ≠ answer known →
        ‖readoutRow (shape := trainedShape) 6 (probeWeights 0) known -
          readoutRow (shape := trainedShape) 6 (probeWeights 0) question‖ *
            ‖answerGap (shape := trainedShape) (probeWeights 0) known wrong‖ <
          margin (shape := trainedShape) 6 (probeWeights 0) known wrong := by
  obtain ⟨⟨numerator, denominator⟩, summand⟩ := question
  obtain rfl : numerator = 0 := zero
  exact ⟨((0, 1), summand), rfl, cell_zero_eq summand 1 denominator, fun wrong different =>
    copy_spread summand denominator wrong different _⟩

example : ∀ question ∈ {question : Question | question.1.1 = 0},
    AnswersRight (shape := trainedShape) 6 (probeWeights 0) question :=
  answersRight_of_cells copy_near

example := card_le_card_answersRight (shape := trainedShape) (activationBound := 6)
  (weights := probeWeights 0) (questions := {((0, -1), 5)}) fun question member =>
    copy_near question (by rw [Finset.mem_singleton.1 member])

/-- The triple `(x, 1, c)` of the cell `(x, c)`. -/
def unitTriple (place : ZMod 97 × ZMod 97) : Question := ((place.1, 1), place.2)

attribute [local instance] fact97 in
theorem cell_unitTriple (place : ZMod 97 × ZMod 97) : cell (unitTriple place) = place := by
  rw [cell_eq, unitTriple, Units.val_one, div_one]

example (weights : Weights trainedShape) := card_answersRight_eq_iff (shape := trainedShape)
  (activationBound := 6) (weights := weights) cell_unitTriple

end Transformer.CapriMilli.V3
