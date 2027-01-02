module

public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Ring

/-!
# Centered real factors for a probability completion bound

Source: `experiments/capri_nano/probability_completion.md`, "How does the
training mask enter?" and "From centered interactions to the worst row".
Write the correct probability matrix as a sum of outer products. Each
factor pays half its squared norm. Scaling the two vectors of an outer
product to equal norms gives a cost equal to the product of their norms.
These lemmas work directly with the factors so a singular value decomposition
is unnecessary when a low-cost factorization is already available.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Finset

variable {Token : Type*} [Fintype Token]

/-- Equal-weight average over the token alphabet. -/
noncomputable def factorMean (values : Token → ℝ) : ℝ :=
  (∑ index, values index) / Fintype.card Token

/-- Subtract the constant component in the probability completion note. -/
noncomputable def centeredFactor (values : Token → ℝ) (index : Token) : ℝ :=
  values index - factorMean values

/-- The projection from the mask argument annihilates the constant
part of a factor. Its image has zero total over the token alphabet. -/
theorem centeredFactorSum [Nonempty Token] (values : Token → ℝ) :
    ∑ index, centeredFactor values index = 0 := by
  have positive : 0 < (Fintype.card Token : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  simp only [centeredFactor, factorMean, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
  rw [mul_comm, div_mul_cancel₀ _ positive.ne']
  ring

example := centeredFactorSum (fun index : Fin 2 => (index.val : ℝ))

/-- The contribution of one real outer product to the factorization cost. -/
noncomputable def factorEnergy (left right : Token → ℝ) : ℝ :=
  ((∑ index, left index ^ 2) + ∑ index, right index ^ 2) / 2

/-- Pair a real matrix with one outer product. -/
noncomputable def factorPairing (matrix : Token → Token → ℝ) (left right : Token → ℝ) : ℝ :=
  ∑ row, ∑ column, matrix row column * (left row * right column)

/-- Difference from the partner average used to bound one entry. -/
noncomputable def partnerDifference (token : Token) (partner values : Token → ℝ) : ℝ :=
  values token - ∑ index, partner index * values index

/-- Centering removes exactly the squared norm of the constant part,
as in the projection argument of the probability completion note. -/
theorem centeredFactorSquares (values : Token → ℝ) :
    ∑ index, centeredFactor values index ^ 2 =
      (∑ index, values index ^ 2) - 2 * factorMean values * (∑ index, values index) +
        Fintype.card Token * factorMean values ^ 2 := by
  simp only [centeredFactor, sub_sq, sum_add_distrib, sum_sub_distrib, sum_const, card_univ,
    nsmul_eq_mul, ← sum_mul, ← mul_sum]
  ring

example := centeredFactorSquares (fun index : Fin 2 => (index.val : ℝ))

/-- For one factor, the centered cost and the constant block are paid
by the full energy. This gives the factor version of the reflection
inequality in "How does the training mask enter?" -/
theorem centeredFactorEnergy [Nonempty Token] (left right : Token → ℝ) :
    (Fintype.card Token : ℝ) * factorEnergy (centeredFactor left) (centeredFactor right) +
      (∑ index, left index) * (∑ index, right index) ≤
      Fintype.card Token * factorEnergy left right := by
  have positive : 0 < (Fintype.card Token : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have totals (values : Token → ℝ) :
      ∑ index, values index = factorMean values * Fintype.card Token :=
    (div_mul_cancel₀ _ positive.ne').symm
  unfold factorEnergy
  rw [centeredFactorSquares, centeredFactorSquares, totals left, totals right]
  linarith only [sq_nonneg (factorMean left * Fintype.card Token -
    factorMean right * Fintype.card Token)]

example := centeredFactorEnergy (fun index : Fin 2 => (index.val : ℝ)) (fun _ => 1)

/-- The squared norm of a point mass minus a distribution is at most
one plus the squared norm of the distribution. -/
theorem partnerSquares [DecidableEq Token] (token : Token) (partner : Token → ℝ)
    (nonnegative : 0 ≤ partner token) :
    ∑ index, ((if token = index then (1 : ℝ) else 0) - partner index) ^ 2 ≤
      1 + ∑ index, partner index ^ 2 := by
  have expand (index : Token) :
      ((if token = index then (1 : ℝ) else 0) - partner index) ^ 2 =
        (if token = index then (1 - 2 * partner index) else 0) + partner index ^ 2 := by
    split <;> ring
  simp_rw [expand, sum_add_distrib, Fintype.sum_ite_eq]
  linarith only [nonnegative]

example := partnerSquares (0 : Fin 2) (fun _ => 1 / 2) (by norm_num)

/-- Bound the deviation from a training partner mean by the square
budget of the centered factor. The weight at the given token may vanish. -/
theorem partnerDifferenceSquared (token : Token) (partner values : Token → ℝ)
    (nonnegative : 0 ≤ partner token) (unit : ∑ index, partner index = 1)
    {bound : ℝ} (budget : 1 + ∑ index, partner index ^ 2 ≤ bound) :
    partnerDifference token partner values ^ 2 ≤
      bound * ∑ index, centeredFactor values index ^ 2 := by
  classical
  let difference := fun index => (if token = index then (1 : ℝ) else 0) - partner index
  have rewriteDifference : partnerDifference token partner values =
      ∑ index, difference index * centeredFactor values index := by
    simp only [difference, sub_mul, ite_mul, one_mul, zero_mul, sum_sub_distrib, Fintype.sum_ite_eq]
    simp only [partnerDifference, centeredFactor, mul_sub, sum_sub_distrib, ← sum_mul, unit, one_mul]
    ring
  rw [rewriteDifference]
  exact le_trans (sum_mul_sq_le_sq_mul_sq univ difference (centeredFactor values))
    (mul_le_mul_of_nonneg_right (le_trans (partnerSquares token partner nonnegative) budget)
      (sum_nonneg (fun _ _ => sq_nonneg _)))

example := partnerDifferenceSquared (1 : Fin 2) (fun _ => 1 / 2)
  (fun index => index.val) (by norm_num) (by norm_num [Fin.sum_univ_two])
  (bound := 3 / 2) (by norm_num [Fin.sum_univ_two])

/-- The cost of a product of contrasts uses exactly the same centered
energy as the mask estimate, by twice the product being at most the
sum of two squares. -/
theorem partnerDifferenceProduct (first second : Token)
    (rows columns left right : Token → ℝ)
    (firstSign : 0 ≤ rows first) (secondSign : 0 ≤ columns second)
    (rowsUnit : ∑ index, rows index = 1) (columnsUnit : ∑ index, columns index = 1)
    {bound : ℝ} (rowBudget : 1 + ∑ index, rows index ^ 2 ≤ bound)
    (columnBudget : 1 + ∑ index, columns index ^ 2 ≤ bound) :
    -(partnerDifference first rows left * partnerDifference second columns right) ≤
      bound * factorEnergy (centeredFactor left) (centeredFactor right) := by
  have rowBound := partnerDifferenceSquared first rows left firstSign rowsUnit rowBudget
  have columnBound := partnerDifferenceSquared second columns right secondSign columnsUnit columnBudget
  unfold factorEnergy
  linarith only [rowBound, columnBound,
    sq_nonneg (partnerDifference first rows left + partnerDifference second columns right)]

example := partnerDifferenceProduct (0 : Fin 2) 1 (fun _ => 1 / 2) (fun _ => 1 / 2)
  (fun index => index.val) (fun _ => 1) (by norm_num) (by norm_num)
  (by norm_num [Fin.sum_univ_two]) (by norm_num [Fin.sum_univ_two])
  (bound := 3 / 2) (by norm_num [Fin.sum_univ_two]) (by norm_num [Fin.sum_univ_two])

end Transformer.Rotate90.CapriNanoVersionTwo
