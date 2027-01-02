module

public import Transformer.Rotate90.CapriNanoVersionTwo.RectangleBounds
public import Transformer.Rotate90.CapriNanoVersionTwo.SplitRecovery
public import Mathlib.Data.Finset.Max

/-!
# Recover the number of wrong additions from a fourth moment

Source: `experiments/capri_nano/winner_rectangles.md`, (5) and “How
far does the count work at 97 tokens?”. Minimize disagreement over
anchors without inspecting any labels. After deleting possible training
disagreements the minimizing reconstruction and the additive target agree.
The connected graph forces agreement everywhere.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Finset

variable {Token Label : Type*} [Fintype Token] [DecidableEq Token]
  [Nonempty Token] [AddCommGroup Label] [DecidableEq Label]
  {observed : Finset (Token × Token)}
  {winner : Token → Token → Label} {leftValue rightValue : Token → Label}

omit [DecidableEq Token] in
/-- Averaging the incident counts in (5) supplies an anchor whose
number of disagreements is at most the mean. -/
theorem anchorBelowAverage (size : Fintype.card Token = 97)
    (winner : Token → Token → Label) :
    ∃ anchor, 9409 * (anchorDisagreements winner anchor).card ≤ orderedViolations winner := by
  obtain ⟨anchor, _, least⟩ := exists_min_image univ
    (fun pair => (anchorDisagreements winner pair).card) univ_nonempty
  refine ⟨anchor, ?_⟩
  have bound := sum_le_sum least
  rw [orderedViolationsByAnchor]
  simpa only [sum_const, smul_eq_mul, card_univ, Fintype.card_prod, size] using bound

private def singleMistake (row column : Fin 97) : ℤ :=
  if (row, column) = (23, 32) then 48 else (row.val : ℤ) + column.val

example := anchorBelowAverage (Fintype.card_fin 97) singleMistake

omit [Nonempty Token] in
/-- Use the reconstruction itself as the additive table in (5),
before knowing whether it agrees with any training label. -/
theorem orderedLowerForAnchor (size : Fintype.card Token = 97)
    (winner : Token → Token → Label) (anchor : Token × Token) :
    let mistakes := (anchorDisagreements winner anchor).card
    4 * (mistakes * (96 * (97 - mistakes))) ≤ orderedViolations winner := by
  let left := fun row => winner row anchor.2
  let right := fun column => winner anchor.1 column - winner anchor.1 anchor.2
  have equal : anchorDisagreements winner anchor = winnerErrors winner left right := by
    simp only [anchorDisagreements, winnerErrors, anchoredWinner, left, right, add_sub_assoc]
  rw [equal]
  exact (orderedViolationBounds size winner left right).1

example := orderedLowerForAnchor (Fintype.card_fin 97) singleMistake (0, 0)

/-- The numerical cutoff in (5) for any budget through fifteen.
Averaging excludes the distant branch of the quadratic inequality. -/
theorem sparseAnchorBound {count violations budget : ℕ}
    (average : 9409 * count ≤ violations)
    (lower : 4 * (count * (96 * (97 - count))) ≤ violations)
    (small : budget ≤ 15)
    (below : violations < 4 * ((budget + 1) * (96 * (96 - budget)))) :
    count ≤ budget := by
  have maximum : (budget + 1) * (96 * (96 - budget)) ≤ 124416 := by
    have complement : 96 - budget + budget = 96 := by omega
    nlinarith
  have close : count ≤ 52 := by omega
  by_contra! beyond
  have remaining : 97 - count + count = 97 := by omega
  have complement : 96 - budget + budget = 96 := by omega
  have narrow : count ≤ 96 - budget := by omega
  nlinarith

example : 3 ≤ (10 : ℕ) :=
  sparseAnchorBound (violations := 4 * 27550) (by decide) (by decide) (by decide) (by decide)

/-- Under the graph test, at most fifteen possible training
disagreements between two additive tables can all be erased. -/
theorem recoverSmallAnchor (size : Fintype.card Token = 97)
    (covered : coversAdditionRectangles observed) (anchor : Token × Token)
    (few : (anchorDisagreements winner anchor).card +
      (observed ∩ winnerErrors winner leftValue rightValue).card ≤ 15) :
    anchorDisagreements winner anchor = winnerErrors winner leftValue rightValue := by
  let differences := anchorDisagreements winner anchor
  let mistakes := observed ∩ winnerErrors winner leftValue rightValue
  let remaining := observed \ (differences ∪ mistakes)
  have budget : (differences ∪ mistakes).card ≤ 15 :=
    (card_union_le differences mistakes).trans few
  have connected := connectedAfterErasures size covered budget
  have agrees : ∀ pair ∈ (↑remaining : Set (Token × Token)),
      anchoredWinner winner anchor.1 anchor.2 pair.1 pair.2 =
        leftValue pair.1 + rightValue pair.2 := by
    intro pair present
    obtain ⟨initial, survives⟩ := mem_sdiff.mp (mem_coe.mp present)
    have first : winner pair.1 pair.2 = anchoredWinner winner anchor.1 anchor.2 pair.1 pair.2 := by
      by_contra different
      exact survives (mem_union_left _ (mem_filter.mpr ⟨mem_univ _, different⟩))
    rw [← first]
    by_contra different
    exact survives (mem_union_right _ (mem_inter.mpr
      ⟨initial, mem_filter.mpr ⟨mem_univ _, different⟩⟩))
  exact anchoredErrorSet connected.preconnected agrees

example := recoverSmallAnchor (Fintype.card_fin 97) fullAdditionRectangles
  (winner := fun _ _ => (0 : ℤ)) (leftValue := fun _ => 0) (rightValue := fun _ => 0)
  (0, 0) (by simp [winnerErrors, anchorDisagreements, anchoredWinner])

/-- A count below the cutoff gives at most the specified number of
mistakes on the entire table. At budget 15 the cutoff is 4 × 124416. -/
theorem sparseWinnerCount (size : Fintype.card Token = 97)
    (covered : coversAdditionRectangles observed) {budget : ℕ}
    (training : budget + (observed ∩ winnerErrors winner leftValue rightValue).card ≤ 15)
    (below : orderedViolations winner < 4 * ((budget + 1) * (96 * (96 - budget)))) :
    (winnerErrors winner leftValue rightValue).card ≤ budget := by
  obtain ⟨anchor, average⟩ := anchorBelowAverage size winner
  have count := sparseAnchorBound (budget := budget) average (orderedLowerForAnchor size winner anchor) (by omega) below
  have equal := recoverSmallAnchor size covered anchor (winner := winner)
    (leftValue := leftValue) (rightValue := rightValue) (by omega)
  rw [← equal]
  exact count

omit [Nonempty Token] in
/-- A table with one edited prediction, as in the example for (1). -/
private theorem editedBound (leftValue rightValue : Token → Label)
    (position : Token × Token) (label : Label) :
    (winnerErrors (fun row column => if (row, column) = position then label else
      leftValue row + rightValue column) leftValue rightValue).card ≤ 1 := by
  have contained : winnerErrors (fun row column => if (row, column) = position then label else
      leftValue row + rightValue column) leftValue rightValue ⊆ {position} := by
    intro pair wrong
    apply mem_singleton.mpr
    by_contra different
    apply (mem_filter.mp wrong).2
    simp only [Prod.mk.eta, ite_eq_right different]
  exact (card_le_card contained).trans_eq (card_singleton _)

private theorem singleBound :
    (winnerErrors singleMistake (fun row => row.val) (fun column => column.val)).card ≤ 1 :=
  editedBound (fun row : Fin 97 => (row.val : ℤ)) (fun column => column.val) (23, 32) 48

private theorem smallExample : orderedViolations singleMistake < 4 * 90816 := by
  have upper := (orderedViolationBounds (Fintype.card_fin 97) singleMistake
    (fun row => row.val) (fun column => column.val)).2
  have bound := singleBound
  omega

example := sparseWinnerCount (Fintype.card_fin 97) fullAdditionRectangles
  (winner := singleMistake) (leftValue := fun row => row.val) (rightValue := fun column => column.val)
  (budget := 10) (by rw [univ_inter]; have bound := singleBound; omega) smallExample

/-- The integer ceiling formula after (5). At most five observed
errors are allowed. The ordered count is four times the unordered one. -/
theorem exactWinnerCount (size : Fintype.card Token = 97)
    (covered : coversAdditionRectangles observed)
    (training : (observed ∩ winnerErrors winner leftValue rightValue).card ≤ 5)
    (below : orderedViolations winner < 4 * 90816) :
    (winnerErrors winner leftValue rightValue).card = (orderedViolations winner + 36863) / 36864 := by
  have count := sparseWinnerCount size covered (budget := 10) (winner := winner)
    (leftValue := leftValue) (rightValue := rightValue) (by omega) below
  obtain ⟨lower, upper⟩ := orderedViolationBounds size winner leftValue rightValue
  generalize (winnerErrors winner leftValue rightValue).card = mistakes at *
  have positive : (mistakes - 1) * 36864 < orderedViolations winner ∨ mistakes = 0 := by
    by_cases zero : mistakes = 0
    · exact Or.inr zero
    left
    have rest : 97 - mistakes + mistakes = 97 := by omega
    have previous : mistakes - 1 + 1 = mistakes := by omega
    nlinarith
  omega

example := exactWinnerCount (Fintype.card_fin 97) fullAdditionRectangles
  (winner := singleMistake) (leftValue := fun row => row.val) (rightValue := fun column => column.val)
  (by rw [univ_inter]; have bound := singleBound; omega) smallExample

end Transformer.Rotate90.CapriNanoVersionTwo
