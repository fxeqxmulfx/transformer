module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Bilinear

/-!
# The gradient of one row, and the energies of the rows at a limit

Source: as in `Bilinear`; `review/flat_spectrum.md`, item WD20, for the energies. The statements are
not there.

`rowDirection` moves one row of the weights. Moving the code of a pair changes the logits of its own
questions, and moving the row of a candidate for a summand changes this one logit in the questions
with the summand. So the gradient of a row against a vector is a sum of residuals
(`sum_pairSlope_mul`, `sum_answerSlope_mul`).

The energy of a row is its gradient against itself, with a minus. The cross-entropy is convex and is
`log |candidates|` at equal logits, so the residuals of a question against its logits are at least
`-log |candidates|` (`neg_sum_residual_mul_logit_le`). A code sees every summand once, and the rows of
one summand see every pair once. This bounds the energies (`pair_energy_le`, `answer_energy_le`), the
second one if no energy is negative, as at a limit of AdamW.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Geometry (probability)
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Landscape.Neural (crossEntropy crossEntropy_nonneg)

variable {pair summand candidate width : Type*} [Fintype pair] [Fintype summand] [Fintype candidate]
  [Fintype width] [DecidableEq pair] [DecidableEq summand] [DecidableEq candidate]
  {seen : Finset (pair × summand)} {label : pair × summand → candidate}
  {weights : RowPlace pair summand candidate width → ℝ}

/-- The direction that moves one row by a vector. -/
def rowDirection (row : pair ⊕ summand × candidate) (vector : width → ℝ) :
    RowPlace pair summand candidate width → ℝ :=
  fun place => if place.1 = row then vector place.2 else 0

/-- A sum against a direction of one row. -/
lemma sum_mul_rowDirection (value : RowPlace pair summand candidate width → ℝ)
    (row : pair ⊕ summand × candidate) (vector : width → ℝ) :
    ∑ place, value place * rowDirection row vector place = ∑ unit, value (row, unit) * vector unit := by
  rw [Fintype.sum_prod_type]
  simp [rowDirection]

omit [Fintype pair] [Fintype summand] [Fintype candidate] in
lemma firstChange_pair (row : pair) (vector : width → ℝ) (question : pair × summand)
    (option : candidate) : firstChange weights (rowDirection (.inl row) vector) question option =
      if question.1 = row then ∑ unit, vector unit * weights (.inr (question.2, option), unit)
        else 0 := by
  split_ifs with same <;> simp [firstChange, rowDirection, same]

omit [Fintype pair] [Fintype summand] [Fintype candidate] in
lemma firstChange_answer (row : summand × candidate) (vector : width → ℝ) (question : pair × summand)
    (option : candidate) : firstChange weights (rowDirection (.inr row) vector) question option =
      if (question.2, option) = row then ∑ unit, weights (.inl question.1, unit) * vector unit
        else 0 := by
  split_ifs with same <;> simp [firstChange, rowDirection, same]

/-- **The gradient of the code of a pair against a vector.** -/
theorem sum_pairSlope_mul (row : pair) (vector : width → ℝ) :
    ∑ unit, lossField (bilinearLoss seen label) weights (.inl row, unit) * vector unit =
      ∑ column, if (row, column) ∈ seen then ∑ option, residual label weights (row, column) option *
        ∑ unit, vector unit * weights (.inr (column, option), unit) else 0 := by
  rw [← sum_mul_rowDirection, sum_lossField_bilinearLoss_mul, ← Finset.sum_ite_mem_eq,
    Fintype.sum_prod_type, Finset.sum_eq_single row (fun other _ different => by
      simp [firstChange_pair, different]) (by simp)]
  simp [firstChange_pair]

/-- **The gradient of the row of a candidate against a vector.** -/
theorem sum_answerSlope_mul (column : summand) (option : candidate) (vector : width → ℝ) :
    ∑ unit, lossField (bilinearLoss seen label) weights (.inr (column, option), unit) * vector unit =
      ∑ row, if (row, column) ∈ seen then residual label weights (row, column) option *
        ∑ unit, weights (.inl row, unit) * vector unit else 0 := by
  rw [← sum_mul_rowDirection, sum_lossField_bilinearLoss_mul, ← Finset.sum_ite_mem_eq,
    Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun row _ => ?_
  rw [Finset.sum_eq_single column (fun other _ different => by
    simp [firstChange_answer, different]) (by simp)]
  simp [firstChange_answer, Prod.ext_iff]

omit [Fintype pair] [Fintype summand] [DecidableEq pair] [DecidableEq summand] in
/-- The residuals of a question against its logits are at least `-log |candidates|`. -/
theorem neg_sum_residual_mul_logit_le (question : pair × summand) :
    -∑ option, residual label weights question option * bilinearLogit weights question option ≤
      Real.log (Fintype.card candidate) := by
  have tangent := crossEntropy_first_order (bilinearLogit weights question) (fun _ => 0)
    (label question)
  rw [crossEntropy_zero] at tangent
  have nonneg := crossEntropy_nonneg (bilinearLogit weights question) (label question)
  simp only [residual, sub_mul, ite_mul, one_mul, zero_mul, Finset.sum_sub_distrib,
    Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  simp only [zero_sub, mul_neg, Finset.sum_neg_distrib] at tangent
  linarith

/-- **The energy of the code of a pair** is at most `log |candidates|` for each summand. -/
theorem pair_energy_le (row : pair) :
    -∑ unit, lossField (bilinearLoss seen label) weights (.inl row, unit) *
        weights (.inl row, unit) ≤
      Fintype.card summand * Real.log (Fintype.card candidate) := by
  have logarithm : 0 ≤ Real.log (Fintype.card candidate) := Real.log_natCast_nonneg _
  rw [sum_pairSlope_mul, ← Finset.sum_neg_distrib]
  refine (Finset.sum_le_sum fun column _ => (?_ : _ ≤ Real.log (Fintype.card candidate))).trans_eq
    (by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul])
  split_ifs
  · exact neg_sum_residual_mul_logit_le (label := label) (weights := weights) (row, column)
  · rwa [neg_zero]

/-- **The energy of the row of a candidate** is at most `log |candidates|` for each pair, if no
row of a candidate has a negative energy. -/
theorem answer_energy_le (nonneg : ∀ other : summand × candidate,
      0 ≤ -∑ unit, lossField (bilinearLoss seen label) weights (.inr other, unit) *
        weights (.inr other, unit)) (column : summand) (option : candidate) :
    -∑ unit, lossField (bilinearLoss seen label) weights (.inr (column, option), unit) *
        weights (.inr (column, option), unit) ≤
      Fintype.card pair * Real.log (Fintype.card candidate) := by
  have logarithm : 0 ≤ Real.log (Fintype.card candidate) := Real.log_natCast_nonneg _
  refine (Finset.single_le_sum (f := fun option => -∑ unit, lossField (bilinearLoss seen label)
    weights (.inr (column, option), unit) * weights (.inr (column, option), unit))
      (fun other _ => nonneg (column, other)) (Finset.mem_univ option)).trans ?_
  simp only [sum_answerSlope_mul]
  rw [Finset.sum_neg_distrib, Finset.sum_comm, ← Finset.sum_neg_distrib]
  refine (Finset.sum_le_sum fun row _ => (?_ : _ ≤ Real.log (Fintype.card candidate))).trans_eq
    (by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul])
  split_ifs
  · exact neg_sum_residual_mul_logit_le (label := label) (weights := weights) (row, column)
  · simpa using logarithm

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
