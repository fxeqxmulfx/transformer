module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Answers
public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Minimizer

/-!
# Weights that satisfy the hypotheses of the theorems on free logits

Source: none; these are the closed examples of `Bilinear`, `Rows`, `SameCodes`, `Entry` and `Answers`.
Two pairs are seen with one summand, both with the first of two candidates as the answer, and the
width is `2`. The weights are the least point of the penalized loss (`exists_least_second_order`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Grokking.Geometry (probability)
open Transformer.Landscape.Neural (crossEntropy_nonneg)

/-- The two rows of the example each give the first candidate as their answer. -/
def firstLabel (question : Fin 2 × Fin 1) : Fin 2 :=
  (![![0], ![0]] : Fin 2 → Fin 1 → Fin 2) question.1 question.2

@[simp] lemma firstLabel_apply (question : Fin 2 × Fin 1) : firstLabel question = 0 := by
  fin_cases question <;> rfl

/-- **Weights at a second-order limit** for two pairs, one summand, two candidates and two units. -/
theorem exists_small_limit : ∃ weights : RowPlace (Fin 2) (Fin 1) (Fin 2) (Fin 2) → ℝ,
    (∀ place, 1 / 10 * weights place =
      -(lossField (bilinearLoss Finset.univ firstLabel) weights place /
        (|lossField (bilinearLoss Finset.univ firstLabel) weights place| + 1))) ∧
    ∀ direction, -0 * ∑ place, direction place ^ 2 ≤ penalizedCurvature
      (lossField (bilinearLoss Finset.univ firstLabel)) 1 (1 / 10) weights direction := by
  obtain ⟨weights, -, balance, curved⟩ := exists_least_second_order
    (analyticAt_bilinearLoss (Finset.univ : Finset (Fin 2 × Fin 1)) firstLabel (width := Fin 2))
      (fun point => Finset.sum_nonneg fun question _ => crossEntropy_nonneg _ _) one_pos
        (by norm_num : (0 : ℝ) < 1 / 10)
  exact ⟨weights, balance, fun direction => by simpa using curved direction⟩

/-- The hypotheses of `code_eq_of_same_questions`: the two pairs have one code. -/
example : ∃ weights : RowPlace (Fin 2) (Fin 1) (Fin 2) (Fin 2) → ℝ,
    ∀ unit, weights (.inl 0, unit) = weights (.inl 1, unit) := by
  obtain ⟨weights, limit, -⟩ := exists_small_limit
  exact ⟨weights, code_eq_of_same_questions one_pos (by norm_num) limit (fun _ => by simp)
    fun _ => rfl⟩

/-- The hypotheses of `exists_unit_kernel` and `residual_sq_le`. -/
example : ∃ weights : RowPlace (Fin 2) (Fin 1) (Fin 2) (Fin 2) → ℝ,
    ∀ question option, residual firstLabel weights question option ^ 2 ≤
      (Fintype.card (Fin 1) * ((2 * Real.log 2) / 1) ^ 2 +
        (4 * (1 * (1 / 10)) * (1 + 1 / 10 * (2 * Real.log 2) / 1) ^ 2 + 0)) *
          (4 * (1 * (1 / 10)) * (1 + 1 / 10 * (2 * Real.log 2) / 1) ^ 2 + 0) := by
  obtain ⟨weights, limit, curved⟩ := exists_small_limit
  obtain ⟨vector, length, kernel⟩ := exists_unit_kernel (fun _ => ()) one_pos (by norm_num) limit
    (fun _ _ _ _ => by simp) (fun _ _ _ _ => by simp) (by simp)
  have logarithm : 0 < Real.log 2 := Real.log_pos one_lt_two
  exact ⟨weights, fun question option => residual_sq_le one_pos (by norm_num) le_rfl limit curved
    length kernel (by simp) (by simp; linarith) (Finset.mem_univ question) option⟩

/-- The hypothesis of `answer_energy_le`: at a limit no row has a negative energy. -/
example : ∃ weights : RowPlace (Fin 2) (Fin 1) (Fin 2) (Fin 2) → ℝ, ∀ option,
    -∑ unit, lossField (bilinearLoss Finset.univ firstLabel) weights (.inr (0, option), unit) *
      weights (.inr (0, option), unit) ≤ Fintype.card (Fin 2) * Real.log (Fintype.card (Fin 2)) := by
  obtain ⟨weights, limit, -⟩ := exists_small_limit
  exact ⟨weights, answer_energy_le (fun other => by
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_nonneg fun unit _ => slope_mul_point_nonpos one_pos (by norm_num)
      (fun unit => limit (.inr other, unit)) unit) 0⟩

/-- The hypothesis of `logit_lt_of_residual`: one unit with the logits `4` and `-4`. -/
example : residual firstLabel (fun place : RowPlace (Fin 2) (Fin 1) (Fin 2) (Fin 1) =>
    if place.1 = .inr (0, 1) then -2 else (2 : ℝ)) (0, 0) 0 ^ 2 < 1 / 4 := by
  have value : residual firstLabel (fun place : RowPlace (Fin 2) (Fin 1) (Fin 2) (Fin 1) =>
      if place.1 = .inr (0, 1) then -2 else (2 : ℝ)) (0, 0) 0 =
        -(Real.exp (-4) / (Real.exp 4 + Real.exp (-4))) := by
    have total : Real.exp 4 + Real.exp (-4) ≠ 0 := by positivity
    norm_num [residual, firstLabel, probability, bilinearLogit, Fin.sum_univ_two]
    field_simp
    ring
  have ratio : Real.exp (-4) / (Real.exp 4 + Real.exp (-4)) < 1 / 2 := by
    rw [div_lt_iff₀ (by positivity)]
    linarith [Real.exp_lt_exp.2 (by norm_num : (-4 : ℝ) < 4)]
  have positive : 0 < Real.exp (-4) / (Real.exp 4 + Real.exp (-4)) := by positivity
  rw [value]
  nlinarith

/-- The hypotheses of `sum_fderiv_bilinearLoss_le`, with the first changes themselves as bounds. -/
example (weights direction : RowPlace (Fin 2) (Fin 1) (Fin 2) (Fin 2) → ℝ) :=
  sum_fderiv_bilinearLoss_le Finset.univ firstLabel weights direction
    (size := fun question => ∑ option, |firstChange weights direction question option|)
      fun question _ option => Finset.single_le_sum
        (f := fun option => |firstChange weights direction question option|)
          (fun _ _ => abs_nonneg _) (Finset.mem_univ option)

/-- The constants of `exists_rateBound_free_logits` for these questions. -/
example := exists_rateBound_free_logits (width := Fin 2) (Finset.univ : Finset (Fin 2 × Fin 1))
  (label := firstLabel) (fun _ => ()) (fun _ _ _ _ => by simp) (fun _ _ _ _ => by simp) (by simp)
  (count := 2) (eps := 1) (decay := 1 / 100) (energy := 2) two_pos one_pos (by norm_num)
  (by have := Real.log_two_lt_d9; norm_num; linarith)
  (by have := Real.log_two_lt_d9; norm_num; linarith) (by norm_num) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (by norm_num) (by norm_num) (by norm_num) (by norm_num) 10 (size := 1)
  (by norm_num)

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
