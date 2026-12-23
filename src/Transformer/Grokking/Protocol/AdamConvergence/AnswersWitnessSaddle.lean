module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersAvoid
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersWitness

/-!
# AdamW with the source's moment decays leaves the saddle `(x² - y²) / 2`

Source: arXiv:1710.07406 (Lee et al.), §4; `review/flat_spectrum.md`, item WD17. The saddle
`(x² - y²) / 2` with `β₁ = 9/10`, `β₂ = 49/50`, ten updates of warmup, `ε = 1` and decay `1/2` has the
second-order form `(3/2) x² - (1/2) y²` at `0` (`saddleField_bends`). It satisfies the conditions
`SmallErrors` for small rates (`smallErrors_saddle`), so the theorems of `AnswersSaddle` apply:
almost no run that stays in the unit ball converges to `0`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Metric Filter MeasureTheory Topology

lemma saddleField_symmetric (center first second : Fin 2 → ℝ) :
    ∑ i, fderiv ℝ saddleField center first i * second i =
      ∑ i, first i * fderiv ℝ saddleField center second i := by
  rw [saddleField.fderiv]
  simp [saddleField, Fin.sum_univ_two]

lemma norm_saddleField_apply_le (point : Fin 2 → ℝ) : ‖saddleField point‖ ≤ 1 * ‖point‖ := by
  rw [one_mul]
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun coordinate => ?_
  fin_cases coordinate
  · simpa [saddleField] using norm_le_pi_norm point 0
  · simpa [saddleField] using norm_le_pi_norm point 1

/-- At `0` along `(0, 1)` the form of the saddle with `ε = 1` and decay `1/2` is `-1/2`. -/
lemma saddleField_bends : penalizedCurvature saddleField 1 (1 / 2) 0 ![0, 1] <
    -(1 / 4) * ∑ index, (![0, 1] : Fin 2 → ℝ) index ^ 2 := by
  rw [penalizedCurvature, saddleField.fderiv]
  norm_num [saddleField, Fin.sum_univ_two]

/-- The saddle with the source's `β₁`, `β₂` and warmup has small errors at small rates. -/
lemma smallErrors_saddle : ∃ (error precision : ℝ) (delay : ℕ), ∃ rate > 0, SmallErrors
    ⟨rate, 10, 9 / 10, 49 / 50, 1, 1 / 2⟩ saddleField 1 1 1 (fadeRatio (9 / 10) (49 / 50)) error
      precision (1 / 4) delay := by
  obtain ⟨error, precision, delay, rateBound, positive, errors⟩ := exists_rate_smallErrors
    (field := saddleField) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1) (decay := 1 / 2)
    (radius := 1) (lipschitz := 1) (bound := 1) (margin := 1 / 4) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) one_pos (by norm_num) (by norm_num) zero_le_one zero_le_one
    (fun first _ second _ => by
      rw [← map_sub]
      exact norm_saddleField_apply_le _)
    (fun point inside => (norm_saddleField_apply_le point).trans (by
      rw [one_mul]
      exact mem_closedBall_zero_iff.1 inside))
    fun point _ => by
      rw [saddleField.fderiv]
      exact ContinuousLinearMap.opNorm_le_bound _ zero_le_one norm_saddleField_apply_le
  exact ⟨error, precision, delay, rateBound / 2, half_pos positive,
    errors _ (half_pos positive) (half_lt_self positive) 10⟩

example := bendHeight_mul_lt (hyper := ⟨1 / 10, 0, 0, 0, 1, 1 / 2⟩) (field := saddleField)
  (margin := 1 / 4) one_pos (by norm_num) zero_le_one (by simp) saddleField_bends

/-- Almost no start has a run that stays near the saddle from some update on. -/
example : ∃ rate > (0 : ℝ), ∃ size > 0, ∀ enter, volume (stayingStarts
    ⟨rate, 10, 9 / 10, 49 / 50, 1, 1 / 2⟩ saddleField 1 (closedBall 0 size) enter) = 0 := by
  obtain ⟨_, _, _, rate, positive, errors⟩ := smallErrors_saddle
  exact ⟨rate, positive, exists_radius_volume_eq_zero saddleField.contDiff errors
    (mem_closedBall_self zero_le_one) (saddleField_symmetric 0) saddleField_bends⟩

/-- Almost no start has a run that stays in the unit ball and converges to the saddle. -/
example : ∃ rate > (0 : ℝ), ∀ᵐ start : Fin 2 → ℝ,
    (∀ step, adamIterate ⟨rate, 10, 9 / 10, 49 / 50, 1, 1 / 2⟩ saddleField start step ∈
      closedBall 0 1) →
    ¬ Tendsto (adamIterate ⟨rate, 10, 9 / 10, 49 / 50, 1, 1 / 2⟩ saddleField start) atTop (𝓝 0) := by
  obtain ⟨_, _, _, rate, positive, errors⟩ := smallErrors_saddle
  refine ⟨rate, positive, ?_⟩
  filter_upwards [ae_curvature_ge_of_small saddleField.contDiff saddleField_symmetric errors] with
    start above stays converges
  exact absurd (above stays 0 converges _) (not_le.2 saddleField_bends)

example := stretchMap_isSymmetric (decay := 1) (scale := 1) (saddleField_symmetric 0)

end Transformer.Grokking.Protocol.AdamConvergence
