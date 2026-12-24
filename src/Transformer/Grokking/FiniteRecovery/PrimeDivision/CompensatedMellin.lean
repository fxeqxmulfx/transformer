module

public import TauCeti.NumberTheory.LSeries.Summatory.CompensatedMellin
public import Mathlib.Analysis.MellinTransform
import TauCeti.Analysis.MellinTransform.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.MeasureTheory.Function.Floor

/-!
# Mellin continuation of a compensated sum

The Mellin transform of the summatory remainder converges holomorphically
to the right of the square-root exponent. This is the usual converse
argument in Davenport, *Multiplicative Number Theory*, Chapters 13–14.
-/

public section

open Asymptotics Complex Filter MeasureTheory Set
open scoped Topology

namespace Transformer.Grokking.FiniteRecovery

/-- The linear-main-term-subtracted summatory function, extended by zero below one. -/
@[expose] noncomputable def compensatedSummatory (a : ℕ → ℂ) (A : ℂ) : ℝ → ℂ :=
  (Ioi (1 : ℝ)).indicator fun t => (∑ n ∈ Finset.Icc 1 ⌊t⌋₊, a n) - A * t

/-- Mellin continuation of the pole-removed logarithmic derivative normalization. -/
@[expose] noncomputable def compensatedSummatoryMellin (a : ℕ → ℂ) (A : ℂ) (s : ℂ) : ℂ :=
  s * mellin (compensatedSummatory a A) (-s) + A

private theorem locallyIntegrableOn_compensatedSummatory (a : ℕ → ℂ) (A : ℂ) :
    LocallyIntegrableOn (compensatedSummatory a A) (Ioi 0) volume := by
  have hm : Measurable (compensatedSummatory a A) := by
    have hs : Measurable (fun n : ℕ => ∑ k ∈ Finset.Icc 1 n, a k) := measurable_of_countable _
    exact ((hs.comp Nat.measurable_floor).sub
      (measurable_const.mul measurable_ofReal)).indicator measurableSet_Ioi
  refine (locallyIntegrableOn_iff isOpen_Ioi.isLocallyClosed).mpr fun K hK hcompact => ?_
  obtain ⟨B, hB⟩ := hcompact.bddAbove
  refine Measure.integrableOn_of_bounded hcompact.measure_lt_top.ne hm.aestronglyMeasurable
    (M := (∑ n ∈ Finset.Icc 1 ⌊max B 0⌋₊, ‖a n‖) + ‖A‖ * max B 0) ?_
  filter_upwards [ae_restrict_mem hcompact.measurableSet] with t ht
  by_cases ht₁ : t ∈ Ioi (1 : ℝ)
  · have htpos : 0 ≤ t := (zero_lt_one.trans ht₁).le
    have htB : t ≤ max B 0 := (hB ht).trans (le_max_left _ _)
    rw [compensatedSummatory, indicator_of_mem ht₁]
    refine (norm_sub_le _ _).trans (add_le_add ?_ ?_)
    · refine (norm_sum_le _ _).trans (Finset.sum_le_sum_of_subset_of_nonneg ?_ (fun _ _ _ => norm_nonneg _))
      intro n hn
      obtain ⟨hl, hu⟩ := Finset.mem_Icc.mp hn
      exact Finset.mem_Icc.mpr ⟨hl, hu.trans (Nat.floor_mono htB)⟩
    · rw [norm_mul, norm_real, Real.norm_of_nonneg htpos]
      exact mul_le_mul_of_nonneg_left htB (norm_nonneg A)
  · rw [compensatedSummatory, indicator_of_notMem ht₁, norm_zero]
    positivity

/-- A summatory error of order `√x log² x` makes the compensated Mellin
transform holomorphic in `Re s > 1/2`. -/
theorem differentiableOn_compensatedSummatoryMellin {a : ℕ → ℂ} {A : ℂ}
    (h : compensatedSummatory a A =O[atTop] fun t => Real.sqrt t * Real.log t ^ 2) :
    DifferentiableOn ℂ (compensatedSummatoryMellin a A) {s | 1 / 2 < s.re} := by
  intro s hs
  have hsr : 1 / 2 < s.re := hs
  let p := (s.re + 1 / 2) / 2
  have hp : (1 / 2 : ℝ) < p := by dsimp [p]; linarith
  have hps : p < s.re := by dsimp [p]; linarith
  have hlog : (fun t : ℝ => Real.log t ^ 2) =O[atTop] (fun t => t ^ (p - 1 / 2)) := by
    simpa only [Real.rpow_two] using
      (isLittleO_log_rpow_rpow_atTop 2 (sub_pos.mpr hp)).isBigO
  have htop : compensatedSummatory a A =O[atTop] (fun t => t ^ (-(-p))) := by
    refine h.trans (((isBigO_refl (fun t : ℝ => Real.sqrt t) atTop).mul hlog).congr'
      EventuallyEq.rfl ?_)
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with t ht
    rw [neg_neg, Real.sqrt_eq_rpow, ← Real.rpow_add ht, add_sub_cancel]
  have hb : compensatedSummatory a A =O[𝓝[>] (0 : ℝ)] (fun t => t ^ (-(-s.re - 1))) := by
    apply IsBigO.of_bound 0
    filter_upwards [nhdsWithin_le_nhds (Iio_mem_nhds (show (0 : ℝ) < 1 by norm_num))] with t ht
    rw [compensatedSummatory, indicator_of_notMem (fun hmem => not_lt_of_ge ht.le hmem), norm_zero, zero_mul]
  have hd := mellin_differentiableAt_of_isBigO_rpow (s := -s)
    (locallyIntegrableOn_compensatedSummatory a A) htop
    (by simpa only [neg_re, neg_lt_neg_iff] using hps) hb (by rw [neg_re]; linarith)
  exact ((differentiableAt_id.mul (hd.comp s differentiableAt_id.neg)).add_const A).differentiableWithinAt

/-- In the half-plane of absolute convergence, the transform equals the
Dirichlet series with its pole term removed. -/
theorem compensatedSummatoryMellin_eq {a : ℕ → ℂ} (A : ℂ) {s : ℂ}
    (hs : 1 < s.re) (ha : LSeriesSummable a s) :
    compensatedSummatoryMellin a A s = LSeries a s - A / (s - 1) := by
  have hs₀ : s ≠ 0 := by rintro rfl; norm_num at hs
  have hs₁ : s ≠ 1 := by rintro rfl; norm_num at hs
  have h := TauCeti.LSeries.integral_summatory_sub_linear_mul_cpow A ha hs
  simp only [compensatedSummatoryMellin, compensatedSummatory,
    TauCeti.mellin_indicator_Ioi _ zero_le_one, smul_eq_mul]
  have he : (∫ t in Ioi (1 : ℝ), (t : ℂ) ^ (-s - 1) *
      ((∑ n ∈ Finset.Icc 1 ⌊t⌋₊, a n) - A * t)) = LSeries a s / s - A / (s - 1) := by
    simpa only [neg_add, sub_eq_add_neg, mul_comm] using h
  rw [he]
  field_simp [hs₀, sub_ne_zero.mpr hs₁]
  ring

example := compensatedSummatoryMellin_eq 0 (a := fun _ => 0) (s := 2) (by norm_num)
  (show LSeriesSummable (0 : ℕ → ℂ) 2 from LSeriesSummable_zero)

end Transformer.Grokking.FiniteRecovery
