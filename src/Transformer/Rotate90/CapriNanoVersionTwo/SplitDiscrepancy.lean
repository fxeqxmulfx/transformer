module

public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
public import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Data.Fintype.Prod
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring

/-!
# Rectangular discrepancy from the training mask

Source: `experiments/capri_nano/split_robustness.md`, (1) and (2).
An observed pair has sign one. A missing one has sign minus one.
A bound on the squared Gram entries off the diagonal controls the
number of observations inside every rectangle, including ones chosen
after seeing the mask.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Finset

variable {Token : Type*} [Fintype Token] [DecidableEq Token]

/-- The signs in (1), with the same convention for both axes. -/
noncomputable def observationSign (observed : Finset (Token × Token))
    (row column : Token) : ℝ :=
  2 * (if (row, column) ∈ observed then 1 else 0) - 1

/-- The dot product of two rows, with the common diagonal removed. -/
noncomputable def rowCorrelation (observed : Finset (Token × Token))
    (pair : Token × Token) : ℝ :=
  (∑ column, observationSign observed pair.1 column * observationSign observed pair.2 column) -
    if pair.1 = pair.2 then (Fintype.card Token : ℝ) else 0

/-- Equation (1) counts both orders of each pair of distinct rows. -/
noncomputable def squaredCorrelations (observed : Finset (Token × Token)) : ℝ :=
  ∑ pair, rowCorrelation observed pair ^ 2

/-- The diagonal in (1) is the number of columns because the signs square to one. -/
theorem rowCorrelationSelf (observed : Finset (Token × Token)) (row : Token) :
    rowCorrelation observed (row, row) = 0 := by
  have unit (column : Token) :
      observationSign observed row column * observationSign observed row column = 1 := by
    by_cases present : (row, column) ∈ observed <;> norm_num [observationSign, present]
  simp [rowCorrelation, unit]

omit [Fintype Token] in
/-- First line of (2), before applying Cauchy–Schwarz. -/
theorem sumObservationSigns (observed : Finset (Token × Token)) (rows columns : Finset Token) :
    (∑ column ∈ columns, ∑ row ∈ rows, observationSign observed row column) =
      2 * (((rows ×ˢ columns) ∩ observed).card : ℝ) - rows.card * columns.card := by
  rw [sum_comm, ← sum_product' rows columns (observationSign observed)]
  simp only [observationSign, sum_sub_distrib, ← mul_sum, sum_boole, Prod.mk.eta, filter_mem_eq_inter,
    sum_const, nsmul_eq_mul, mul_one, card_product, Nat.cast_mul]

/-- The middle equality in (2) retains only the off-diagonal
correlations between rows in the selected subset. -/
theorem sumSquaredColumnSums (observed : Finset (Token × Token)) (rows : Finset Token) :
    (∑ column, (∑ row ∈ rows, observationSign observed row column) ^ 2) =
      (∑ pair ∈ rows ×ˢ rows, rowCorrelation observed pair) +
        (rows.card : ℝ) * Fintype.card Token := by
  have diagonal :
      (∑ pair ∈ rows ×ˢ rows, if pair.1 = pair.2 then (Fintype.card Token : ℝ) else 0) =
        (rows.card : ℝ) * Fintype.card Token := by
    rw [sum_product]
    calc
      _ = ∑ _row ∈ rows, (Fintype.card Token : ℝ) := by
        apply sum_congr rfl
        intro row present
        rw [sum_ite_eq, ite_eq_left present]
      _ = _ := by rw [sum_const, nsmul_eq_mul]
  unfold rowCorrelation
  rw [sum_sub_distrib, diagonal, sub_add_cancel, sum_comm (s := rows ×ˢ rows)]
  apply sum_congr rfl
  intro column _
  rw [pow_two, sum_mul_sum, sum_product]

/-- Cauchy–Schwarz against a constant vector, with optional extra
indices in the squared sum on the right. Used twice in (2). -/
theorem selectedSumSquared {Index : Type*} [Fintype Index]
    (selected : Finset Index) (values : Index → ℝ) :
    (∑ index ∈ selected, values index) ^ 2 ≤
      (selected.card : ℝ) * ∑ index, values index ^ 2 := by
  have first := sum_mul_sq_le_sq_mul_sq selected (fun _ => (1 : ℝ)) values
  simp only [one_mul, one_pow, sum_const, nsmul_eq_mul, mul_one] at first
  refine first.trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
  exact sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun index _ _ => sq_nonneg (values index))

/-- Equation (2). A single bound on the whole mask controls every
choice of rows and columns. Empty subsets are allowed. -/
theorem splitDiscrepancy {observed : Finset (Token × Token)} {limit : ℝ}
    (nonnegative : 0 ≤ limit) (small : squaredCorrelations observed ≤ limit ^ 2)
    (rows columns : Finset Token) :
    (2 * (((rows ×ˢ columns) ∩ observed).card : ℝ) - rows.card * columns.card) ^ 2 ≤
      (rows.card : ℝ) * columns.card * (Fintype.card Token + limit) := by
  have bound : (∑ pair ∈ rows ×ˢ rows, rowCorrelation observed pair) ≤
      (rows.card : ℝ) * limit := by
    apply le_of_sq_le_sq _ (by positivity)
    refine (selectedSumSquared (rows ×ˢ rows) (rowCorrelation observed)).trans ?_
    unfold squaredCorrelations at small
    rw [card_product, Nat.cast_mul]
    calc
      _ ≤ (rows.card : ℝ) * rows.card * limit ^ 2 :=
        mul_le_mul_of_nonneg_left small (by positivity)
      _ = _ := by ring
  rw [← sumObservationSigns]
  refine (selectedSumSquared columns (fun column =>
    ∑ row ∈ rows, observationSign observed row column)).trans ?_
  rw [sumSquaredColumnSums]
  linarith only [mul_le_mul_of_nonneg_left bound (show (0 : ℝ) ≤ columns.card by positivity)]

private def threeCells : Finset (Fin 2 × Fin 2) := {(0, 0), (0, 1), (1, 0)}

private lemma orthogonalExample : squaredCorrelations threeCells ≤ 0 ^ 2 := by
  norm_num [squaredCorrelations, Fintype.sum_prod_type, Fin.sum_univ_two, rowCorrelationSelf,
    rowCorrelation, observationSign, threeCells]

example := splitDiscrepancy (by norm_num) orthogonalExample {0, 1} {0}

/-- The area test below (2) ensures that more observations than the
deletion budget occur inside a selected rectangle. -/
theorem observedCountExceedsBudget {observed : Finset (Token × Token)} {limit : ℝ}
    (nonnegative : 0 ≤ limit) (small : squaredCorrelations observed ≤ limit ^ 2)
    {rows columns : Finset Token} {budget : ℕ}
    (large : Fintype.card Token + limit + 4 * budget < (rows.card : ℝ) * columns.card) :
    budget < ((rows ×ˢ columns) ∩ observed).card := by
  have discrepancy := splitDiscrepancy nonnegative small rows columns
  by_contra! few
  have low : (((rows ×ˢ columns) ∩ observed).card : ℝ) ≤ budget := by exact_mod_cast few
  have positive : 0 < (rows.card : ℝ) * columns.card := by
    have baseline : (0 : ℝ) ≤ Fintype.card Token + limit + 4 * budget := by positivity
    exact lt_of_le_of_lt baseline large
  have slack : 0 < (rows.card : ℝ) * columns.card -
      (Fintype.card Token + limit + 4 * ((rows ×ˢ columns) ∩ observed).card) := by linarith
  linarith only [mul_pos positive slack, discrepancy,
    sq_nonneg ((((rows ×ˢ columns) ∩ observed).card : ℝ))]

example : 0 < (((univ : Finset (Fin 2)) ×ˢ univ) ∩ threeCells).card :=
  observedCountExceedsBudget (by norm_num) orthogonalExample (by norm_num)

end Transformer.Rotate90.CapriNanoVersionTwo
