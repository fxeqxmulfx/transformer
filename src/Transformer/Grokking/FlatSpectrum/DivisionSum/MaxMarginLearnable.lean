module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs

/-!
# What learnable questions give, and one unseen question

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`, with the condition
`Learnable` of `Defs`. A learnable `Ω` carries a transport plan with the row sums `97` and the
column sums `9312`, whose cells of positive mass connect the pairs with the summands. So `Ω`
itself is connected (`connected_of_learnable`), it has a question (`nonempty_of_learnable`), and
the plan reads as one on the cells of the seen questions, with the numbers of summands and of
pairs as its masses (`exists_plan_of_learnable`).

The witness is every question but `0 / 1 + 0` (`learnable_all_but_one`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- A pattern is connected when some of its cells already connect the rows with the columns. -/
lemma connected_of_subset {rows columns : Type*} {part whole : Set (rows × columns)}
    (subset : part ⊆ whole) (connected : (patternGraph part).Connected) :
    (patternGraph whole).Connected :=
  connected.mono fun first second adjacent => by
    rcases first with row | column <;> rcases second with row' | column'
    · exact absurd adjacent not_patternGraph_adj_inl_inl
    · exact patternGraph_adj_inl_inr.mpr (subset (patternGraph_adj_inl_inr.mp adjacent))
    · exact patternGraph_adj_inr_inl.mpr (subset (patternGraph_adj_inr_inl.mp adjacent))
    · exact absurd adjacent not_patternGraph_adj_inr_inr

/-- The cells of a learnable `Ω` connect the pairs with the summands. -/
lemma connected_of_learnable {Ω : Set Question} (seen : Learnable Ω) :
    (patternGraph Ω).Connected := by
  obtain ⟨plan, transport, connected⟩ := seen
  refine connected_of_subset (fun cell mass => ?_) connected
  by_contra outside
  exact (show 0 < plan cell.1 cell.2 from mass).ne' (transport.2.1 cell.1 cell.2 outside)

/-- A learnable `Ω` has a question: the pair `(0, 1)` sends its mass somewhere. -/
lemma nonempty_of_learnable {Ω : Set Question} (seen : Learnable Ω) : Nonempty Ω := by
  obtain ⟨plan, transport, -⟩ := seen
  by_contra empty
  have zero (summand : ZMod 97) : plan (0, 1) summand = 0 :=
    transport.2.1 _ _ fun inside => empty ⟨⟨_, inside⟩⟩
  have mass := transport.2.2.1 (0, 1)
  simp [zero] at mass

/-- The plan of a learnable `Ω`, with its masses written as the numbers of summands and pairs. -/
lemma exists_plan_of_learnable {Ω : Set Question} (seen : Learnable Ω) :
    ∃ plan : Pair → ZMod 97 → ℝ, IsTransportPlan (Set.range fun question : Ω => question.1)
      (fun _ => (Fintype.card (ZMod 97) : ℝ)) (fun _ => (Fintype.card Pair : ℝ)) plan := by
  obtain ⟨plan, transport, -⟩ := seen
  refine ⟨plan, ?_⟩
  rw [Subtype.range_coe, card_pair, ZMod.card]
  exact_mod_cast transport

/-! The witness: the question `0 / 1 + 0` alone is unseen. The plan is `1` at every cell, except
that it moves one unit along the square of the pairs `(0, 1)`, `(1, 1)` and the summands `0`, `1`:
it is `0` at `((0, 1), 0)` and `((1, 1), 1)`, and `2` at `((0, 1), 1)` and `((1, 1), 0)`. -/

/-- The unit moved along the square, a product of `±1` on two pairs and `±1` on two summands. -/
def squareShift (pair : Pair) (summand : ZMod 97) : ℝ :=
  ((if pair = (0, 1) then 1 else 0) - if pair = (1, 1) then 1 else 0) *
    ((if summand = 0 then 1 else 0) - if summand = 1 then 1 else 0)

/-- No unit moves along the summand `2`. -/
lemma squareShift_two (pair : Pair) : squareShift pair 2 = 0 := by
  have first : (2 : ZMod 97) ≠ 0 := by decide
  have second : (2 : ZMod 97) ≠ 1 := by decide
  simp [squareShift, first, second]

/-- No unit moves along the pair `(2, 1)`. -/
lemma squareShift_pair_two (summand : ZMod 97) : squareShift (2, 1) summand = 0 := by
  have first : (2 : ZMod 97) ≠ 0 := by decide
  have second : (2 : ZMod 97) ≠ 1 := by decide
  simp [squareShift, first, second]

/-- **All questions but `0 / 1 + 0` are learnable.** -/
theorem learnable_all_but_one : Learnable {question | question ≠ ((0, 1), 0)} := by
  refine ⟨fun pair summand => 1 - squareShift pair summand,
    ⟨fun pair summand => ?_, fun pair summand outside => ?_, fun pair => ?_, fun summand => ?_⟩, ?_⟩
  · dsimp only [squareShift]
    split_ifs <;> norm_num
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj (not_not.mp outside)
    simp [squareShift]
  · simp [squareShift, ← Finset.mul_sum, Finset.sum_sub_distrib]
  · simp only [squareShift, Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_const,
      Finset.card_univ, card_pair]
    simp
  · have column_edge (pair : Pair) : (patternGraph {cell : Question |
        0 < 1 - squareShift cell.1 cell.2}).Adj (.inl pair) (.inr 2) :=
      patternGraph_adj_inl_inr.mpr (by simp [squareShift_two])
    have row_edge (summand : ZMod 97) : (patternGraph {cell : Question |
        0 < 1 - squareShift cell.1 cell.2}).Adj (.inl (2, 1)) (.inr summand) :=
      patternGraph_adj_inl_inr.mpr (by simp [squareShift_pair_two])
    refine (SimpleGraph.connected_iff_exists_forall_reachable _).mpr ⟨.inr 2, ?_⟩
    rintro (pair | summand)
    · exact (column_edge pair).symm.reachable
    · exact (column_edge (2, 1)).symm.reachable.trans (row_edge summand).reachable

example := connected_of_subset (Set.subset_univ _) (connected_of_learnable learnable_all_but_one)

example := nonempty_of_learnable learnable_all_but_one

example := exists_plan_of_learnable learnable_all_but_one

end Transformer.Grokking.FlatSpectrum.DivisionSum
