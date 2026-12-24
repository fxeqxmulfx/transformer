module

public import Transformer.CapriMilli.V3.SpreadCells
public import Transformer.CapriMilli.V3.SpreadRadius

/-!
# Right answers from a small spread after the first blocks

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, and
`experiments/capri_milli_v3/README.md`, the second task. The theorems are not in the source.

Cut the visits of the blocks into earlier and later ones. If the rows at the position of `c` of two
triples of a cell are within `δ` after the earlier visits, the later visits leave them at most
`(product of growths) · (δ + sum of rereads)` apart (`SpreadLater.lean`). So if the first triple has
margins above this number times the gaps of the table, the second is answered right
(`answersRight_of_early_spread`); and if every triple of a set has such a seen triple in its cell,
the whole set is (`answersRight_of_early_spreads`).

The streams must stay in regions along the later visits. For the region `everywhere` of
`SpreadBlock.lean` this is so for all weights (`staysInRegions_everywhere`), so the condition can be
asked of any weights without a fact about their streams. It is then a harsh one, because no floor
and no small share of the attention helps. The condition is met by hand-written weights on the
triples with `a = 0` (the examples); it is not known here for trained weights, nor for any weights
on all triples.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Layer Row Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer)

variable {shape : Shape} {activationBound : ℝ} {weights : Weights (divisionShape shape)}

/-- The stream of a triple after the visits of some blocks. -/
noncomputable def questionStream (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (blocks : List (Layer (divisionShape shape).toShape)) (question : Question) :
    Fin 3 → Row (divisionShape shape).toShape ℝ :=
  streamAfter activationBound weights blocks fun position =>
    tableRow weights (questionTokens question position)

/-- **A small spread after the earlier blocks passes a right answer on.** Two triples of a cell
are given whose rows at the position of `c` are close after the earlier visits, and whose streams
stay in regions along the later ones. If the bound of `rowDistance_later_le` times each gap is below
the margin of the first triple, the second is answered right. -/
theorem answersRight_of_early_spread (bound_pos : 0 < activationBound)
    {earlier later : List (Layer (divisionShape shape).toShape)}
    (order : visitOrder (divisionShape shape) = earlier ++ later)
    {region : Layer (divisionShape shape).toShape → Region} {first second : Question}
    (same : cell first = cell second)
    (first_stays : StaysInRegions activationBound weights region 2 later
      (questionStream activationBound weights earlier first))
    (second_stays : StaysInRegions activationBound weights region 2 later
      (questionStream activationBound weights earlier second))
    (small : ∀ wrong, wrong ≠ answer first → totalGrowth weights region later *
      (rowDistance (questionStream activationBound weights earlier first 2)
        (questionStream activationBound weights earlier second 2) +
          totalReread weights region 2 later) * ‖answerGap weights first wrong‖ <
        margin activationBound weights first wrong) :
    AnswersRight activationBound weights second := by
  have cut (question : Question) : hidden activationBound weights (questionTokens question) =
      streamAfter activationBound weights later
        (questionStream activationBound weights earlier question) := by
    rw [hidden_eq_streamAfter, order, streamAfter, List.foldl_append]
    rfl
  have spread := rowDistance_later_le bound_pos later first_stays second_stays
  rw [← cut, ← cut] at spread
  exact answersRight_of_spread same fun wrong different =>
    (mul_le_mul_of_nonneg_right spread (norm_nonneg _)).trans_lt (small wrong different)

/-- **From the seen triples to a set, one part of the blocks earlier.** If each triple of the
set has a seen triple in its cell whose margins exceed the bound for the later visits times the
gaps, the whole set is answered right; with all triples for the set these are `903264` right
answers. -/
theorem answersRight_of_early_spreads (bound_pos : 0 < activationBound)
    {earlier later : List (Layer (divisionShape shape).toShape)}
    (order : visitOrder (divisionShape shape) = earlier ++ later)
    {region : Layer (divisionShape shape).toShape → Region} {seen questions : Set Question}
    (stays : ∀ question, StaysInRegions activationBound weights region 2 later
      (questionStream activationBound weights earlier question))
    (near : ∀ question ∈ questions, ∃ known ∈ seen, cell known = cell question ∧
      ∀ wrong, wrong ≠ answer known → totalGrowth weights region later *
        (rowDistance (questionStream activationBound weights earlier known 2)
          (questionStream activationBound weights earlier question 2) +
            totalReread weights region 2 later) * ‖answerGap weights known wrong‖ <
          margin activationBound weights known wrong) :
    ∀ question ∈ questions, AnswersRight activationBound weights question := by
  intro question member
  obtain ⟨known, _, same, small⟩ := near question member
  exact answersRight_of_early_spread bound_pos order same (stays known) (stays question) small

/-! The witnesses: the weights that copy `c`, cut before the last block. -/

/-- Before its last block `probeWeights` has written nothing. -/
theorem questionStream_probe (activationBound entry strength : ℝ) (question : Question) :
    questionStream (shape := trainedShape) activationBound (probeWeights entry strength) [0, 1, 2]
        question = fun position => tableRow (probeWeights entry strength)
          (questionTokens (shape := trainedShape) question position) := by
  have quiet {block : Layer trainedShape.toShape} (early : block ≠ 3)
      (rows : Fin 3 → Row trainedShape.toShape ℝ) :
      visit activationBound (probeWeights entry strength) block rows = rows :=
    visit_eq_self activationBound (fun input output => by simp [probeWeights, early])
      (fun input output => rfl) rows
  rw [questionStream, streamAfter, List.foldl_cons, List.foldl_cons, List.foldl_cons,
    List.foldl_nil, quiet (block := 0) (by decide), quiet (block := 1) (by decide),
    quiet (block := 2) (by decide)]

/-- The attention of `copyWeights` has nothing to write. -/
theorem totalReread_copy (region : Layer trainedShape.toShape → Region) :
    totalReread copyWeights region 2 [3] = 0 := by
  have empty : matrixSize (fun input output => copyWeights (.projection 3 2 input output)) = 0 := by
    refine le_antisymm ((matrixSize_le _).trans_eq ?_) (matrixSize_nonneg _)
    simp [copyWeights, probeWeights]
  simp [totalReread, reread, attentionStretch, empty]

theorem copy_stays (question : Question) : StaysInRegions 6 copyWeights
    (fun _ => everywhere (2 * streamRadius trainedShape)) 2 [3]
      (questionStream (shape := trainedShape) 6 copyWeights [0, 1, 2] question) :=
  staysInRegions_everywhere (shape := trainedShape) 6 copyWeights visitOrder_trained _ 2

theorem copy_early_spread (summand : ZMod 97) (denominator : (ZMod 97)ˣ) {wrong : ZMod 97}
    (different : wrong ≠ answer ((0, 1), summand)) (length : ℝ) :
    totalGrowth copyWeights (fun _ => everywhere (2 * streamRadius trainedShape)) [3] *
      (rowDistance (questionStream (shape := trainedShape) 6 copyWeights [0, 1, 2]
          ((0, 1), summand) 2)
        (questionStream (shape := trainedShape) 6 copyWeights [0, 1, 2]
          ((0, denominator), summand) 2) +
        totalReread copyWeights (fun _ => everywhere (2 * streamRadius trainedShape)) 2 [3]) *
          length < margin (shape := trainedShape) 6 copyWeights ((0, 1), summand) wrong := by
  have close : rowDistance (questionStream (shape := trainedShape) 6 copyWeights [0, 1, 2]
      ((0, 1), summand) 2) (questionStream (shape := trainedShape) 6 copyWeights [0, 1, 2]
        ((0, denominator), summand) 2) = 0 := by
    rw [copyWeights, questionStream_probe, questionStream_probe]
    exact rowDistance_self _
  rw [close, totalReread_copy, add_zero, mul_zero, zero_mul]
  exact (answersRight_copy_iff 6 _).2 rfl wrong different

example : AnswersRight (shape := trainedShape) 6 copyWeights ((0, -1), 5) :=
  answersRight_of_early_spread (by norm_num) visitOrder_trained (cell_zero_eq 5 1 (-1))
    (copy_stays _) (copy_stays _) fun _ different => copy_early_spread 5 (-1) different _

example (question : Question) :=
  rowDistance_later_le (by norm_num) [3] (copy_stays question) (copy_stays ((0, 1), 5))

example : ∀ question ∈ {question : Question | question.1.1 = 0},
    AnswersRight (shape := trainedShape) 6 copyWeights question :=
  answersRight_of_early_spreads (by norm_num) visitOrder_trained
    (seen := {question | question.1 = (0, 1)}) copy_stays
      fun ⟨⟨numerator, denominator⟩, summand⟩ zero => by
        obtain rfl : numerator = 0 := zero
        exact ⟨((0, 1), summand), rfl, cell_zero_eq summand 1 denominator, fun _ different =>
          copy_early_spread summand denominator different _⟩

end Transformer.CapriMilli.V3
