module

public import Transformer.Grokking.FlatSpectrum.PatternGraph
public import Transformer.Grokking.FlatSpectrum.PermutationRecovery
public import Mathlib.Data.Fintype.Prod
public import Mathlib.Tactic.Abel

/-!
# Sparse prediction errors from an anchored rectangle

Source: `experiments/capri_nano/winner_rectangles.md`, (1) and (4).
The observed cells connect rows to columns. A table reconstructed from
one predicted row and column is additive by construction. If it agrees
with the training labels, rigidity extends agreement to every cell.
A sparse set of errors always leaves a row and column available for
this construction. No choice of anchor needs access to unobserved labels.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Transformer.Grokking.FlatSpectrum

variable {Left Right Label : Type*} [AddCommGroup Label]
variable {observed : Set (Left × Right)} {winner : Left → Right → Label}
  {leftValue : Left → Label} {rightValue : Right → Label}

/-- Equation (4). Only the chosen row and column enter the reconstruction. -/
def anchoredWinner (winner : Left → Right → Label) (row : Left) (column : Right)
    (left : Left) (right : Right) : Label :=
  winner left column + winner row right - winner row column

/-- Agreement with the observed labels in (4) suffices on a connected
training graph. No additive assumption is made on the winners. -/
theorem anchoredWinnerRecovery (connected : (patternGraph observed).Preconnected)
    {row : Left} {column : Right}
    (agrees : ∀ pair ∈ observed, anchoredWinner winner row column pair.1 pair.2 =
      leftValue pair.1 + rightValue pair.2)
    (left : Left) (right : Right) :
    anchoredWinner winner row column left right = leftValue left + rightValue right := by
  let first := fun index => winner index column - leftValue index
  let second := fun index => winner row index - winner row column - rightValue index
  have split (input : Left) (partner : Right) :
      anchoredWinner winner row column input partner - (leftValue input + rightValue partner) =
        first input + second partner := by
    dsimp only [anchoredWinner, first, second]
    abel
  have edges : ∀ pair ∈ observed, first pair.1 + second pair.2 = 0 := by
    intro pair present
    rw [← split, agrees pair present, sub_self]
  apply sub_eq_zero.mp
  rw [split]
  exact rigid_of_preconnected connected first second edges left right

-- The only wrong cell is hidden from training and lies off both anchor axes.
private def exampleWinners (left right : Fin 2) : ℤ :=
  if left = 1 ∧ right = 0 then 5 else (left.val : ℤ) + right.val

example : anchoredWinner exampleWinners 0 1 1 0 = (1 : ℤ) + 0 := by
  have recovered := anchoredWinnerRecovery
    ((rigid_iff_connected _).mp rigid_ne_one_zero).preconnected
    (winner := exampleWinners) (leftValue := fun index => (index.val : ℤ))
    (rightValue := fun index => (index.val : ℤ)) (row := 0) (column := 1) (by decide)
  exact recovered 1 0

/-- Rectangle criterion (1) for strict winners. Training agreement
and equality of opposite sums are together equivalent to a full solution. -/
theorem perfectWinnersIff (connected : (patternGraph observed).Preconnected)
    (row : Left) (column : Right) :
    (∀ left right, winner left right = leftValue left + rightValue right) ↔
      (∀ pair ∈ observed, winner pair.1 pair.2 = leftValue pair.1 + rightValue pair.2) ∧
      (∀ first second left right, winner left right + winner first second =
        winner left second + winner first right) := by
  constructor
  · intro perfect
    refine ⟨fun pair _ => perfect pair.1 pair.2, ?_⟩
    intro first second left right
    simp only [perfect]
    abel
  · rintro ⟨training, rectangles⟩
    have identity (left : Left) (right : Right) :
        anchoredWinner winner row column left right = winner left right := by
      unfold anchoredWinner
      rw [← rectangles row column left right]
      abel
    have observedAgreement : ∀ pair ∈ observed, anchoredWinner winner row column pair.1 pair.2 =
        leftValue pair.1 + rightValue pair.2 := by
      intro pair present
      rw [identity, training pair present]
    intro left right
    rw [← identity]
    exact anchoredWinnerRecovery connected observedAgreement left right

example := perfectWinnersIff (winner := exampleWinners)
  (leftValue := fun index => (index.val : ℤ)) (rightValue := fun index => (index.val : ℤ))
  ((rigid_iff_connected _).mp rigid_ne_one_zero).preconnected 0 1

variable [Fintype Left] [Fintype Right] [DecidableEq Label]

/-- Positions where the predicted class differs from an additive target. -/
def winnerErrors (winner : Left → Right → Label)
    (leftValue : Left → Label) (rightValue : Right → Label) : Finset (Left × Right) :=
  Finset.univ.filter fun pair => winner pair.1 pair.2 ≠ leftValue pair.1 + rightValue pair.2

/-- In (4) the disagreements with any anchor that passes the training
test are exactly the errors, including their positions in the table. -/
theorem anchoredErrorSet (connected : (patternGraph observed).Preconnected)
    {row : Left} {column : Right}
    (agrees : ∀ pair ∈ observed, anchoredWinner winner row column pair.1 pair.2 =
      leftValue pair.1 + rightValue pair.2) :
    (Finset.univ.filter fun pair : Left × Right =>
      winner pair.1 pair.2 ≠ anchoredWinner winner row column pair.1 pair.2) =
      winnerErrors winner leftValue rightValue := by
  unfold winnerErrors
  apply Finset.filter_congr
  intro pair _
  rw [anchoredWinnerRecovery connected agrees]

example := anchoredErrorSet ((rigid_iff_connected _).mp rigid_ne_one_zero).preconnected
  (winner := exampleWinners) (leftValue := fun index => (index.val : ℤ))
  (rightValue := fun index => (index.val : ℤ)) (row := 0) (column := 1) (by decide)

/-- The sparse guarantee after (4). Fewer errors than rows and fewer
than columns suffice for some reconstruction to be exactly right.
No graph hypothesis is needed for existence of that reconstruction. -/
theorem sparseWinnerAnchor
    (fewRows : (winnerErrors winner leftValue rightValue).card < Fintype.card Left)
    (fewColumns : (winnerErrors winner leftValue rightValue).card < Fintype.card Right) :
    ∃ row column, ∀ left right, anchoredWinner winner row column left right =
      leftValue left + rightValue right := by
  classical
  let errors := winnerErrors winner leftValue rightValue
  have rows : (errors.image Prod.fst).card < (Finset.univ : Finset Left).card := by
    rw [Finset.card_univ]
    exact lt_of_le_of_lt Finset.card_image_le fewRows
  have columns : (errors.image Prod.snd).card < (Finset.univ : Finset Right).card := by
    rw [Finset.card_univ]
    exact lt_of_le_of_lt Finset.card_image_le fewColumns
  obtain ⟨row, _, cleanRow⟩ := Finset.exists_mem_notMem_of_card_lt_card rows
  obtain ⟨column, _, cleanColumn⟩ := Finset.exists_mem_notMem_of_card_lt_card columns
  have alongRow (right : Right) : winner row right = leftValue row + rightValue right := by
    by_contra wrong
    apply cleanRow
    exact Finset.mem_image.mpr ⟨(row, right), Finset.mem_filter.mpr ⟨Finset.mem_univ _, wrong⟩, rfl⟩
  have alongColumn (left : Left) : winner left column = leftValue left + rightValue column := by
    by_contra wrong
    apply cleanColumn
    exact Finset.mem_image.mpr ⟨(left, column), Finset.mem_filter.mpr ⟨Finset.mem_univ _, wrong⟩, rfl⟩
  refine ⟨row, column, ?_⟩
  intro left right
  unfold anchoredWinner
  rw [alongColumn, alongRow, alongRow]
  abel

example : ∃ row column, ∀ left right, anchoredWinner exampleWinners row column left right =
    (left.val : ℤ) + right.val := by
  apply sparseWinnerAnchor (winner := exampleWinners) (leftValue := fun index => (index.val : ℤ))
    (rightValue := fun index => (index.val : ℤ))
  · decide
  · decide

end Transformer.Rotate90.CapriNanoVersionTwo
