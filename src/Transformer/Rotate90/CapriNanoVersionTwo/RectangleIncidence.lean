module

public import Transformer.Rotate90.CapriNanoVersionTwo.IsolatedCorners
public import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Logic.Equiv.Prod
public import Mathlib.Tactic.Ring

/-!
# Counting a rectangle in all four orders

Source: `experiments/capri_nano/winner_rectangles.md`, (1), (3) and (5).
An ordered rectangle is given by a first cell and its opposite.
Reordering rows or columns permutes the universe of ordered rectangles.
The resulting sums apply to both single errors and arbitrary incidences.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Finset

/-- Two opposite corners specify the ordered row and column pairs.
Repeated indices are permitted and have zero violation count. -/
abbrev OrderedRectangle (Token : Type*) := (Token × Token) × (Token × Token)

variable {Token Label : Type*} [AddCommGroup Label] [DecidableEq Label]

/-- Reverse the order of the rows without changing the columns. -/
def exchangeRows : OrderedRectangle Token ≃ OrderedRectangle Token where
  toFun rectangle := ((rectangle.2.1, rectangle.1.2), (rectangle.1.1, rectangle.2.2))
  invFun rectangle := ((rectangle.2.1, rectangle.1.2), (rectangle.1.1, rectangle.2.2))
  left_inv _ := rfl
  right_inv _ := rfl

/-- Reverse the order of the columns without changing the rows. -/
def exchangeColumns : OrderedRectangle Token ≃ OrderedRectangle Token where
  toFun rectangle := ((rectangle.1.1, rectangle.2.2), (rectangle.2.1, rectangle.1.2))
  invFun rectangle := ((rectangle.1.1, rectangle.2.2), (rectangle.2.1, rectangle.1.2))
  left_inv _ := rfl
  right_inv _ := rfl

/-- Reverse both orders. -/
def exchangeCorners : OrderedRectangle Token ≃ OrderedRectangle Token :=
  Equiv.prodComm _ _

/-- The zero-one indicator of inequality in (1). -/
def rectangleViolation (winner : Token → Token → Label) (rectangle : OrderedRectangle Token) : ℕ :=
  if winner rectangle.1.1 rectangle.1.2 + winner rectangle.2.1 rectangle.2.2 =
      winner rectangle.1.1 rectangle.2.2 + winner rectangle.2.1 rectangle.1.2 then 0 else 1

/-- The sum of an incidence function over the four choices of first cell. -/
def fourOrientations (value : OrderedRectangle Token → ℕ) (rectangle : OrderedRectangle Token) : ℕ :=
  value rectangle + value (exchangeRows rectangle) + value (exchangeColumns rectangle) +
    value (exchangeCorners rectangle)

/-- Swapping the order of the axes cannot change the violation in (1). -/
theorem reorderViolations (winner : Token → Token → Label) (rectangle : OrderedRectangle Token) :
    rectangleViolation winner (exchangeRows rectangle) = rectangleViolation winner rectangle ∧
    rectangleViolation winner (exchangeColumns rectangle) = rectangleViolation winner rectangle ∧
    rectangleViolation winner (exchangeCorners rectangle) = rectangleViolation winner rectangle := by
  rcases rectangle with ⟨⟨row, column⟩, ⟨otherRow, otherColumn⟩⟩
  change rectangleViolation winner ((otherRow, column), (row, otherColumn)) = _ ∧
    rectangleViolation winner ((row, otherColumn), (otherRow, column)) = _ ∧
    rectangleViolation winner ((otherRow, otherColumn), (row, column)) = _
  unfold rectangleViolation
  simp only [add_comm (winner otherRow column) (winner row otherColumn),
    add_comm (winner otherRow otherColumn) (winner row column)]
  by_cases balanced : winner row column + winner otherRow otherColumn =
      winner row otherColumn + winner otherRow column
  · simp [balanced]
  · simp [balanced, Ne.symm balanced]

/-- If (1) fails, the two rows and the two columns must be distinct.
This is why repeated indices add no violations to the Fourier sum. -/
theorem violatedRectangleDistinct {winner : Token → Token → Label}
    {rectangle : OrderedRectangle Token} (failed : rectangleViolation winner rectangle ≠ 0) :
    rectangle.2.1 ≠ rectangle.1.1 ∧ rectangle.2.2 ≠ rectangle.1.2 := by
  constructor
  · intro same
    apply failed
    simp [rectangleViolation, same, add_comm]
  · intro same
    apply failed
    simp [rectangleViolation, same]

example := violatedRectangleDistinct (Token := Fin 2) (rectangle := ((0, 0), (1, 1)))
  (winner := fun row column => if row = column then (1 : ℤ) else 0) (by decide)

variable [Fintype Token]

/-- The factor four in the ordered sum, for any choice of incidence. -/
theorem sumFourOrientations (value : OrderedRectangle Token → ℕ) :
    (∑ rectangle, fourOrientations value rectangle) = 4 * ∑ rectangle, value rectangle := by
  unfold fourOrientations
  rw [sum_add_distrib, sum_add_distrib, sum_add_distrib, exchangeRows.sum_comp,
    exchangeColumns.sum_comp, exchangeCorners.sum_comp]
  ring

/-- The integer on the right of (3) subtracted from the fourth power
of the alphabet size. This is four times the unordered violation count. -/
def orderedViolations (winner : Token → Token → Label) : ℕ :=
  ∑ rectangle, rectangleViolation winner rectangle

/-- The positions where the reconstruction from a particular anchor
disagrees with the predictions, computed without any reference labels. -/
def anchorDisagreements (winner : Token → Token → Label) (anchor : Token × Token) :
    Finset (Token × Token) :=
  univ.filter fun pair =>
    winner pair.1 pair.2 ≠ anchoredWinner winner anchor.1 anchor.2 pair.1 pair.2

/-- The averaging identity preceding (5). Disagreement with the anchor
is precisely the rectangle test on its opposite cell. -/
theorem orderedViolationsByAnchor (winner : Token → Token → Label) :
    orderedViolations winner = ∑ anchor, (anchorDisagreements winner anchor).card := by
  rw [orderedViolations, Fintype.sum_prod_type]
  apply sum_congr rfl
  intro anchor _
  rw [anchorDisagreements, card_filter]
  apply sum_congr rfl
  intro pair _
  have equivalent :
      winner pair.1 pair.2 = anchoredWinner winner anchor.1 anchor.2 pair.1 pair.2 ↔
      winner anchor.1 anchor.2 + winner pair.1 pair.2 =
        winner anchor.1 pair.2 + winner pair.1 anchor.2 := by
    rw [anchoredWinner, eq_sub_iff_add_eq, add_comm (winner pair.1 pair.2),
      add_comm (winner pair.1 anchor.2)]
  by_cases equal : winner pair.1 pair.2 = anchoredWinner winner anchor.1 anchor.2 pair.1 pair.2
  · rw [rectangleViolation, ite_eq_left (equivalent.mp equal)]
    simp [equal]
  · rw [rectangleViolation, ite_eq_right (mt equivalent.mpr equal)]
    simp [equal]

variable [DecidableEq Token]

/-- A marked first cell and an allowed opposite cell contribute one. -/
def rectangleIncidence (errors : Finset (Token × Token))
    (allowed : Token × Token → Finset (Token × Token)) (rectangle : OrderedRectangle Token) : ℕ :=
  if rectangle.1 ∈ errors then if rectangle.2 ∈ allowed rectangle.1 then 1 else 0 else 0

/-- Count all incidences first by rectangle and then by marked cell.
The four reindexings give exactly the same total. -/
theorem sumRectangleIncidences (errors : Finset (Token × Token))
    (allowed : Token × Token → Finset (Token × Token)) :
    (∑ rectangle, fourOrientations (rectangleIncidence errors allowed) rectangle) =
      4 * ∑ corner ∈ errors, (allowed corner).card := by
  rw [sumFourOrientations, Fintype.sum_prod_type]
  have counted (corner : Token × Token) :
      (∑ opposite, rectangleIncidence errors allowed (corner, opposite)) =
        if corner ∈ errors then (allowed corner).card else 0 := by
    by_cases marked : corner ∈ errors
    · simp only [rectangleIncidence, marked, ite_eq_left, card_eq_sum_ite (subset_univ (allowed corner))]
    · simp [rectangleIncidence, marked]
  simp only [counted, sum_ite_mem, univ_inter]

end Transformer.Rotate90.CapriNanoVersionTwo
