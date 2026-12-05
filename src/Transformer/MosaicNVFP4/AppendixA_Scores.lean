module

public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Algebra.Order.Ring.Abs
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith

/-!
# Downstream score comparisons in Mosaic NVFP4

Agrusa et al., arXiv:2610.24343v1, Appendix A.2.1–2, Eqs. (1)–(2) and
Table 4. These are deterministic comparisons of reported scores. The noise
reference is a three-run range and has no claimed statistical coverage.
-/

@[expose] public section

namespace Transformer.MosaicNVFP4

/-- Appendix A.2.2, Eq. (1), using the smallest and largest repeated scores. -/
def relativeRange (low high : ℚ) : ℚ := (high - low) / high

/-- Appendix A.2.2, Eq. (2), signed fractional improvement over NVIDIA '25. -/
def relativeChange (base newScore : ℚ) : ℚ := (newScore - base) / base

/-- The A.2.1 maximum absolute loss change across ordered pairs of runs
uses the smaller endpoint as denominator; Eq. (1) instead uses the larger
endpoint for score ranges. This bounds every pair of positive losses.
Equality is attained by the largest and smallest observations. -/
theorem repeat_loss_bound {low high a b : ℚ} (hl : 0 < low)
    (ha : low ≤ a) (hA : a ≤ high) (hb : low ≤ b) (hB : b ≤ high) :
    |a-b| / b ≤ (high-low)/low := by
  have d : |a-b| ≤ high-low := abs_le.mpr ⟨by linarith, by linarith⟩
  exact (div_le_div_of_nonneg_right d (hl.le.trans hb)).trans
    (div_le_div_of_nonneg_left (by linarith) hl hb)

example : |(12:ℚ)-10|/10 = (12-10)/10 ∧ relativeRange 10 12 = 1/6 := by
  norm_num [relativeRange]

/-- The category score is the arithmetic mean of its task scores, A.2.2. -/
def categoryMean {n : ℕ} (s : Fin n → ℚ) := (∑ i, s i) / n

/-- A.2.2: the relative change of category means equals the average of the
individual relative changes weighted by their baseline scores. Positivity
makes every per-task relative change well-defined. -/
theorem category_change {n : ℕ} (base newScore : Fin (n+1) → ℚ)
    (hbase : ∀ i, 0 < base i) :
    relativeChange (categoryMean base) (categoryMean newScore) =
      ∑ i, (base i / ∑ j, base j) * relativeChange (base i) (newScore i) := by
  have total : 0 < ∑ j, base j := Finset.sum_pos (fun i _ => hbase i) Finset.univ_nonempty
  have hn : (0:ℚ) < ((n+1 : ℕ) : ℚ) := by positivity
  calc
    _ = ((∑ i, newScore i) - ∑ i, base i) / ∑ i, base i := by
      unfold relativeChange categoryMean
      field_simp
    _ = ∑ i, (newScore i - base i) / ∑ j, base j := by rw [← Finset.sum_div, Finset.sum_sub_distrib]
    _ = _ := by
      apply Finset.sum_congr rfl
      intro i _
      unfold relativeChange
      field_simp [(hbase i).ne', total.ne']

example : ∀ i : Fin 2, 0 < (if i = 0 then (1 : ℚ) else 3) := by decide +kernel

/-- If every absolute task change falls inside its noise reference, the
category change falls inside the score-weighted reference used in Table 4. -/
theorem category_range_bound {n : ℕ} (base newScore tolerance : Fin (n+1) → ℚ)
    (hb : ∀ i, 0 < base i) (h : ∀ i, |relativeChange (base i) (newScore i)| ≤ tolerance i) :
    |relativeChange (categoryMean base) (categoryMean newScore)| ≤
      ∑ i, (base i / ∑ j, base j) * tolerance i := by
  rw [category_change _ _ hb]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro i _
  have total : 0 < ∑ j, base j := Finset.sum_pos (fun k _ => hb k) Finset.univ_nonempty
  have hw := (div_pos (hb i) total).le
  rw [abs_mul, abs_of_nonneg hw]
  exact mul_le_mul_of_nonneg_left (h i) hw

example : (∀ _ : Fin 1, (0:ℚ) < 10) ∧
    ∀ _ : Fin 1, |relativeChange 10 11| ≤ relativeRange 8 10 := by norm_num [relativeChange, relativeRange]

end Transformer.MosaicNVFP4
