module

public import Transformer.CapriMilli.V3.SpreadCells

/-!
# The spread condition on all cells

Source: `experiments/capri_milli_v3/README.md`, the second task: `903264` triples in `9409` cells
`(a / b, c)`; the network is that of `experiments/capri_milli_v3/capri_milli_v3.cu`. The theorems
are not in the source.

`SmallSpread` asks the condition of `SpreadCells.lean` of every two triples of every cell: the
distance of the rows that the readout sees, times each gap of the table, is below the margin. With
it one seen triple in every cell is enough for `903264` right answers
(`card_answersRight_of_spread`), and almost every half split has one (`SpreadSplit.lean`).

The condition can be checked on given weights, by one pass over the triples. It is stronger than
right answers: the exact form `card_answersRight_eq_iff` looks only at the components of the
distance along the gaps. Hand-written weights that satisfy it are in `SpreadExists.lean`, which also
discharges the hypotheses of the two theorems here; they are found as a limit
(`eventually_smallSpread`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Capri (Channel Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer card_question)
open scoped RealInnerProductSpace

variable {shape : Shape} {activationBound : ℝ}

/-- **The spread is below the margins in every cell**: for any two triples of a cell, the distance
of their rows times the length of each gap of the table is below the margin of the first. -/
def SmallSpread (activationBound : ℝ) (weights : Weights (divisionShape shape)) : Prop :=
  ∀ known question, cell known = cell question → ∀ wrong, wrong ≠ answer known →
    ‖readoutRow activationBound weights known - readoutRow activationBound weights question‖ *
      ‖answerGap weights known wrong‖ < margin activationBound weights known wrong

open scoped Classical in
/-- **All `903264` triples are answered right** if each has a seen triple in its cell whose margins
exceed the distance of the two rows times the gaps of the table. -/
theorem card_answersRight_of_spread {weights : Weights (divisionShape shape)} {seen : Set Question}
    (near : ∀ question, ∃ known ∈ seen, cell known = cell question ∧
      ∀ wrong, wrong ≠ answer known →
        ‖readoutRow activationBound weights known - readoutRow activationBound weights question‖ *
          ‖answerGap weights known wrong‖ < margin activationBound weights known wrong) :
    Fintype.card {question // AnswersRight activationBound weights question} = 903264 := by
  have right (question) : AnswersRight activationBound weights question :=
    answersRight_of_cells (questions := Set.univ) (fun other _ => near other) question trivial
  rw [Fintype.card_congr (Equiv.subtypeUnivEquiv right), card_question]

/-- **The condition passes from a limit to the weights before it.** If the rows of a family of
weights with one table converge, and the limits satisfy the condition, so do the weights from some
point on: there are finitely many strict inequalities. -/
theorem eventually_smallSpread {family : ℝ → Weights (divisionShape shape)}
    {limit : Question → EuclideanSpace ℝ (Channel (divisionShape shape).toShape)}
    {table : ZMod 97 → EuclideanSpace ℝ (Channel (divisionShape shape).toShape)}
    (rows : ∀ question, Tendsto (fun scale => readoutRow activationBound (family scale) question)
      atTop (𝓝 (limit question)))
    (tables : ∀ scale residue, answerRow (family scale) (residueToken residue) = table residue)
    (small : ∀ known question, cell known = cell question → ∀ wrong, wrong ≠ answer known →
      ‖limit known - limit question‖ * ‖table (answer known) - table wrong‖ <
        ⟪limit known, table (answer known) - table wrong⟫) :
    ∀ᶠ scale in atTop, SmallSpread activationBound (family scale) := by
  refine eventually_all.2 fun known => eventually_all.2 fun question => ?_
  by_cases same : cell known = cell question
  · refine .mono (eventually_all.2 fun wrong : ZMod 97 => ?_) fun scale holds _ => holds
    by_cases different : wrong = answer known
    · exact .of_forall fun _ absurd => (absurd different).elim
    · have gap (scale : ℝ) : answerGap (family scale) known wrong =
          table (answer known) - table wrong := by rw [answerGap, tables, tables]
      have left := (((rows known).sub (rows question)).norm.mul_const
        ‖table (answer known) - table wrong‖)
      have right := (rows known).inner (𝕜 := ℝ)
        (tendsto_const_nhds (x := table (answer known) - table wrong))
      refine (left.eventually_lt right (small known question same wrong different)).mono
        fun scale below _ => ?_
      rwa [margin_eq_inner, gap]
  · exact .of_forall fun _ absurd => (same absurd).elim

end Transformer.CapriMilli.V3
