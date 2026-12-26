module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Minimizer
public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Padding

/-!
# A second-order limit with one unit in use, at every width, answers two residues at most

Source: as in `SharedReadout`, on the task `(a / b + c) mod 97` of
`experiments/capri_milli_v3/README.md`. The statements are not there.

The empty network is not the only bad second-order limit. One unit gives a question the logits
`factor · readout`, so the right residue is the largest entry of the readout or the least one, the same
two for all questions (`one_unit_answers`). Every residue is the answer of `9312` questions
(`ncard_answer_eq`), so one unit answers at most `18624` of the `903264`, two of `97`.

For a small decay a network with one unit has a second-order limit that is not empty: the least point
of the penalized loss, because one unit can lower the loss of one seen question. Units without weights
can be added (`padded_second_order`). So at every width there is a second-order limit that is not
empty and answers at most `2 / 97` of the questions (`exists_one_unit_limit`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Filter Topology
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Landscape.Neural (crossEntropy crossEntropy_nonneg)

attribute [local instance] fact97

/-- **One unit answers at most two residues.** -/
theorem one_unit_answers {pair summand candidate : Type*}
    (weights : SharedPlace pair summand candidate Unit → ℝ) (label : pair × summand → candidate) :
    ∃ most least : candidate → Prop, (∀ first second, most first → most second → first = second) ∧
      (∀ first second, least first → least second → first = second) ∧
      ∀ question, (∃ option, option ≠ label question) → (∀ option, option ≠ label question →
        sharedLogit weights question option < sharedLogit weights question (label question)) →
          most (label question) ∨ least (label question) := by
  refine ⟨fun chosen => ∀ option, option ≠ chosen →
      weights (.inr (.inr option), ()) < weights (.inr (.inr chosen), ()),
    fun chosen => ∀ option, option ≠ chosen →
      weights (.inr (.inr chosen), ()) < weights (.inr (.inr option), ()), ?_, ?_, ?_⟩
  · intro first second above below
    by_contra different
    exact lt_asymm (above second (Ne.symm different)) (below first different)
  · intro first second above below
    by_contra different
    exact lt_asymm (above second (Ne.symm different)) (below first different)
  · rintro question ⟨other, different⟩ right
    simp only [sharedLogit, Fintype.sum_unique, PUnit.default_eq_unit] at right
    obtain ⟨factor, factor_eq⟩ : ∃ factor, factor =
        weights (.inl question.1, ()) * weights (.inr (.inl question.2), ()) := ⟨_, rfl⟩
    rw [← factor_eq] at right
    rcases lt_trichotomy factor 0 with negative | zero | positive
    · exact Or.inr fun option wrong => lt_of_mul_lt_mul_of_nonpos_left (right option wrong) negative.le
    · have := right other different
      rw [zero, zero_mul, zero_mul] at this
      exact absurd this (lt_irrefl _)
    · exact Or.inl fun option wrong => lt_of_mul_lt_mul_of_nonneg_left (right option wrong) positive.le

/-- In a table `shift + column` every value stands once in each row. -/
lemma ncard_shift_eq {row group : Type*} [Fintype row] [AddCommGroup group] [Finite group]
    (shift : row → group) (value : group) :
    {cell : row × group | shift cell.1 + cell.2 = value}.ncard = Fintype.card row := by
  have image : {cell : row × group | shift cell.1 + cell.2 = value} =
      (fun other : row => (other, value - shift other)) '' Set.univ := by
    ext ⟨other, column⟩
    simp only [Set.mem_ofPred_eq, Set.image_univ, Set.mem_range, Prod.mk.injEq, exists_eq_left]
    exact ⟨fun same => by rw [← same, add_sub_cancel_left],
      fun same => by rw [← same, add_sub_cancel]⟩
  rw [image, Set.ncard_image_of_injective _ fun first second same => (Prod.mk.inj same).1,
    Set.ncard_univ, Nat.card_eq_fintype_card]

/-- Every residue is the answer of `9312` questions. -/
theorem ncard_answer_eq (residue : ZMod 97) :
    {question : Question | answer question = residue}.ncard = 9312 :=
  (ncard_shift_eq (fun pair : Pair => pair.1 / (pair.2 : ZMod 97)) residue).trans card_pair

/-- A property that holds for at most one label holds for the labels of at most `size` questions, if
every label has at most `size`. -/
lemma ncard_label_le {question label : Type*} [Finite question] (labelOf : question → label)
    {size : ℕ} (each : ∀ value, {asked | labelOf asked = value}.ncard ≤ size)
    {chosen : label → Prop} (unique : ∀ first second, chosen first → chosen second → first = second) :
    {asked | chosen (labelOf asked)}.ncard ≤ size := by
  by_cases some : ∃ value, chosen value
  · obtain ⟨value, holds⟩ := some
    have inclusion : {asked | chosen (labelOf asked)} ⊆ {asked | labelOf asked = value} :=
      fun asked member => unique _ _ member holds
    exact (Set.ncard_le_ncard inclusion (Set.toFinite _)).trans (each value)
  · have empty : {asked | chosen (labelOf asked)} = ∅ :=
      Set.eq_empty_of_forall_notMem fun asked member => some ⟨_, member⟩
    rw [empty, Set.ncard_empty]
    exact Nat.zero_le _

/-- **One unit answers at most `18624` of the `903264` questions**, two of `97`. -/
theorem ncard_one_unit_answers_le (weights : SharedPlace Pair (ZMod 97) (ZMod 97) Unit → ℝ) :
    {question : Question | ∀ option, option ≠ answer question → sharedLogit weights question option <
      sharedLogit weights question (answer question)}.ncard ≤ 18624 := by
  obtain ⟨most, least, most_unique, least_unique, right⟩ := one_unit_answers weights answer
  have wrong (question : Question) : ∃ option, option ≠ answer question :=
    ⟨answer question + 1, by simp [show (1 : ZMod 97) ≠ 0 by decide]⟩
  have first := ncard_label_le answer (fun value => (ncard_answer_eq value).le) most_unique
  have second := ncard_label_le answer (fun value => (ncard_answer_eq value).le) least_unique
  refine (Set.ncard_le_ncard (t := {question : Question | most (answer question)} ∪
    {question : Question | least (answer question)}) (fun question member =>
      right question (wrong question) member) (Set.toFinite _)).trans ?_
  refine (Set.ncard_union_le _ _).trans ?_
  omega

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
