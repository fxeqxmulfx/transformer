module

public import Transformer.Rotate90.CapriNanoVersionTwo.RectangleIncidence

/-!
# The two-sided fourth moment bound on mistakes

Source: `experiments/capri_nano/winner_rectangles.md`, (5).
The comparison table may be any additive table. The proof separates
the two logical steps. A violation has at least one wrong corner.
An isolated wrong corner certifies a violation exactly once.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Finset

variable {Token Label : Type*} [AddCommGroup Label] [DecidableEq Label]

/-- Reordering a rectangle preserves the sum of all four contributions.
The function assigning a contribution to one ordering is arbitrary. -/
theorem fourOrientationsInvariant (value : OrderedRectangle Token → ℕ)
    (rectangle : OrderedRectangle Token) :
    fourOrientations value (exchangeRows rectangle) = fourOrientations value rectangle ∧
    fourOrientations value (exchangeColumns rectangle) = fourOrientations value rectangle ∧
    fourOrientations value (exchangeCorners rectangle) = fourOrientations value rectangle := by
  unfold fourOrientations
  change value (exchangeRows rectangle) + value rectangle + value (exchangeCorners rectangle) +
      value (exchangeColumns rectangle) = _ ∧
    value (exchangeColumns rectangle) + value (exchangeCorners rectangle) + value rectangle +
      value (exchangeRows rectangle) = _ ∧
    value (exchangeCorners rectangle) + value (exchangeColumns rectangle) +
      value (exchangeRows rectangle) + value rectangle = _
  constructor
  · ring
  constructor <;> ring

variable [Fintype Token] [DecidableEq Token]
  {winner : Token → Token → Label} {leftValue rightValue : Token → Label}

/-- A zero incidence count at a corner of a violated rectangle
means that the prediction there was correct. -/
private theorem correctIfMissing {rectangle : OrderedRectangle Token}
    (failed : rectangleViolation winner rectangle ≠ 0)
    (missing : rectangleIncidence (winnerErrors winner leftValue rightValue)
      oppositeCorners rectangle = 0) :
    winner rectangle.1.1 rectangle.1.2 = leftValue rectangle.1.1 + rightValue rectangle.1.2 := by
  have distinct := violatedRectangleDistinct failed
  have selected : rectangle.2 ∈ oppositeCorners rectangle.1 :=
    mem_product.mpr ⟨mem_erase.mpr ⟨distinct.1, mem_univ _⟩, mem_erase.mpr ⟨distinct.2, mem_univ _⟩⟩
  by_contra wrong
  simp [rectangleIncidence, selected, winnerErrors, wrong] at missing

private def oneWrong (row column : Fin 2) : ℤ := if row = 1 ∧ column = 1 then 1 else 0

example := correctIfMissing (winner := oneWrong) (leftValue := fun _ => 0) (rightValue := fun _ => 0)
  (rectangle := ((0, 0), (1, 1))) (by decide) (by decide)

/-- The upper estimate in (5), before summation. At least one of the
four possible first cells of a violated rectangle is an error. -/
theorem violationLeIncidences (winner : Token → Token → Label) (leftValue rightValue : Token → Label)
    (rectangle : OrderedRectangle Token) :
    rectangleViolation winner rectangle ≤
      fourOrientations (rectangleIncidence (winnerErrors winner leftValue rightValue)
        oppositeCorners) rectangle := by
  by_contra! smaller
  have unit : rectangleViolation winner rectangle ≤ 1 := by
    unfold rectangleViolation
    split <;> decide
  have failed : rectangleViolation winner rectangle ≠ 0 := by omega
  let count := rectangleIncidence (winnerErrors winner leftValue rightValue) oppositeCorners
  change fourOrientations count rectangle < _ at smaller
  unfold fourOrientations at smaller
  obtain ⟨rows, columns, corners⟩ := reorderViolations winner rectangle
  have first := correctIfMissing (leftValue := leftValue) (rightValue := rightValue)
    failed (show count rectangle = 0 by omega)
  have second := correctIfMissing (winner := winner) (leftValue := leftValue) (rightValue := rightValue)
    (rectangle := exchangeCorners rectangle) (corners ▸ failed)
    (show count (exchangeCorners rectangle) = 0 by omega)
  have third := correctIfMissing (winner := winner) (leftValue := leftValue) (rightValue := rightValue)
    (rectangle := exchangeColumns rectangle) (columns ▸ failed)
    (show count (exchangeColumns rectangle) = 0 by omega)
  have fourth := correctIfMissing (winner := winner) (leftValue := leftValue) (rightValue := rightValue)
    (rectangle := exchangeRows rectangle) (rows ▸ failed)
    (show count (exchangeRows rectangle) = 0 by omega)
  change winner rectangle.2.1 rectangle.2.2 = leftValue rectangle.2.1 + rightValue rectangle.2.2 at second
  change winner rectangle.1.1 rectangle.2.2 = leftValue rectangle.1.1 + rightValue rectangle.2.2 at third
  change winner rectangle.2.1 rectangle.1.2 = leftValue rectangle.2.1 + rightValue rectangle.1.2 at fourth
  apply failed
  rw [rectangleViolation, ite_eq_left]
  rw [first, second, third, fourth]
  abel

/-- In (5) a single wrong corner forces a violation. None of the
other orderings can claim a second isolated error in that rectangle. -/
private theorem isolatedForcesViolation {rectangle : OrderedRectangle Token}
    (isolated : rectangleIncidence (winnerErrors winner leftValue rightValue)
      (isolatedCorners (winnerErrors winner leftValue rightValue)) rectangle ≠ 0) :
    fourOrientations (rectangleIncidence (winnerErrors winner leftValue rightValue)
      (isolatedCorners (winnerErrors winner leftValue rightValue))) rectangle =
        rectangleViolation winner rectangle := by
  let errors := winnerErrors winner leftValue rightValue
  have both : rectangle.1 ∈ errors ∧ rectangle.2 ∈ isolatedCorners errors rectangle.1 := by
    simpa [rectangleIncidence, errors] using isolated
  obtain ⟨other, horizontal, vertical⟩ := isolatedCornerClean both.2
  have failed : rectangleViolation winner rectangle = 1 := by
    have wrong := both.1
    simp [errors, winnerErrors] at other horizontal vertical wrong
    rw [rectangleViolation, ite_eq_right]
    rw [other, horizontal, vertical]
    intro equal
    apply wrong
    apply add_right_cancel (b := leftValue rectangle.2.1 + rightValue rectangle.2.2)
    rw [equal]
    abel
  rw [failed]
  change fourOrientations (rectangleIncidence errors (isolatedCorners errors)) rectangle = _
  simp only [fourOrientations, rectangleIncidence]
  have swapped : (exchangeCorners rectangle).1 ∉ errors := other
  have across : (exchangeColumns rectangle).1 ∉ errors := horizontal
  have down : (exchangeRows rectangle).1 ∉ errors := vertical
  simp [both, swapped, across, down]

example := isolatedForcesViolation (winner := oneWrong) (leftValue := fun _ => 0)
  (rightValue := fun _ => 0) (rectangle := ((1, 1), (0, 0))) (by decide)

/-- Lower estimate of (5) for each ordered rectangle. -/
theorem isolatedLeViolation (winner : Token → Token → Label) (leftValue rightValue : Token → Label)
    (rectangle : OrderedRectangle Token) :
    fourOrientations (rectangleIncidence (winnerErrors winner leftValue rightValue)
      (isolatedCorners (winnerErrors winner leftValue rightValue))) rectangle ≤
        rectangleViolation winner rectangle := by
  let errors := winnerErrors winner leftValue rightValue
  let count := rectangleIncidence errors (isolatedCorners errors)
  change fourOrientations count rectangle ≤ _
  have force (selected : OrderedRectangle Token) (positive : count selected ≠ 0) :
      fourOrientations count selected = rectangleViolation winner selected :=
    isolatedForcesViolation (leftValue := leftValue) (rightValue := rightValue) positive
  obtain ⟨rows, columns, corners⟩ := fourOrientationsInvariant count rectangle
  obtain ⟨first, second, third⟩ := reorderViolations winner rectangle
  by_cases start : count rectangle = 0
  · by_cases down : count (exchangeRows rectangle) = 0
    · by_cases across : count (exchangeColumns rectangle) = 0
      · by_cases diagonal : count (exchangeCorners rectangle) = 0
        · simp [fourOrientations, start, down, across, diagonal]
        · rw [← corners, force _ diagonal, third]
      · rw [← columns, force _ across, second]
    · rw [← rows, force _ down, first]
  · rw [force _ start]

/-- Both bounds in (5), retaining ordered rectangles on both sides
to avoid integer division. Applies to every additive comparison table. -/
theorem orderedViolationBounds (size : Fintype.card Token = 97)
    (winner : Token → Token → Label) (leftValue rightValue : Token → Label) :
    let mistakes := (winnerErrors winner leftValue rightValue).card
    4 * (mistakes * (96 * (97 - mistakes))) ≤ orderedViolations winner ∧
      orderedViolations winner ≤ 4 * (mistakes * 9216) := by
  let errors := winnerErrors winner leftValue rightValue
  have lower := sum_le_sum (s := univ) fun rectangle _ =>
    isolatedLeViolation winner leftValue rightValue rectangle
  have upper := sum_le_sum (s := univ) fun rectangle _ =>
    violationLeIncidences winner leftValue rightValue rectangle
  rw [sumRectangleIncidences] at lower upper
  rw [sumOppositeCornerCounts size] at upper
  exact ⟨(Nat.mul_le_mul_left 4 (sumIsolatedCornerCounts size errors)).trans lower, upper⟩

example := orderedViolationBounds (Fintype.card_fin 97)
  (fun row column => if row = 23 ∧ column = 32 then (48 : ℤ) else row.val + column.val)
  (fun row => row.val) (fun column => column.val)

end Transformer.Rotate90.CapriNanoVersionTwo
