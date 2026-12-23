module

public import Transformer.Landscape.SaddleAvoidance

/-!
# Gradient descent that stays in a compact set

Source: the convergence scheme along the orbit in `Transformer.Landscape.SaddleAvoidance`
(`ae_exists_tendsto_not_isStrictSaddle_or_tendsto_norm_of_segment_of_analyticOnNhd`), which rests on
Łojasiewicz's theorem and on the avoidance of strict saddles of arXiv:1710.07406.

`exists_rate_of_isCompact` puts it in the form used here. For an analytic loss and a compact region
there is a largest rate. Below it every step from the region lowers the loss by at least
`rate / 2 · ‖gradient‖²`, and almost every run that stays in the region converges to a critical
point that is not a strict saddle.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter MeasureTheory Metric Set
open scoped Topology
open Transformer.Landscape.SaddleAvoidance

/-- **Gradient descent that stays in a compact set converges to a critical point that is no strict
saddle**, from almost every start, when the rate is small. -/
theorem exists_rate_of_isCompact {space : Type*} [NormedAddCommGroup space]
    [InnerProductSpace ℝ space] [FiniteDimensional ℝ space] [MeasurableSpace space]
    [BorelSpace space] {loss : space → ℝ} (analytic : AnalyticOnNhd ℝ loss univ)
    {region : Set space} (compact : IsCompact region) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
      (∀ point ∈ region, loss (gradientStep loss rate point) ≤
        loss point - rate / 2 * ‖gradient loss point‖ ^ 2) ∧
      ∀ᵐ start, (∀ step, (gradientStep loss rate)^[step] start ∈ region) →
        ∃ limit ∈ region,
          Tendsto (fun step => (gradientStep loss rate)^[step] start) atTop (𝓝 limit) ∧
          gradient loss limit = 0 ∧ loss limit ≤ loss start ∧ ¬ IsStrictSaddle loss limit := by
  have hsmooth : ContDiff ℝ 2 loss := analytic.contDiff
  have hgradient := contDiff_gradient hsmooth
  obtain ⟨radius, hradius⟩ := compact.isBounded.subset_closedBall 0
  obtain ⟨slope, hslope⟩ := compact.exists_bound_of_continuousOn hgradient.continuous.continuousOn
  obtain ⟨curve, hcurve⟩ :=
    (isCompact_closedBall (0 : space) (radius + 1)).exists_bound_of_continuousOn
      (hgradient.continuous_fderiv one_ne_zero).continuousOn
  have hpositive : 0 < 2 * (|slope| + |curve| + 1) := by positivity
  refine ⟨1 / (2 * (|slope| + |curve| + 1)), by positivity, fun rate hrate hsmall => ?_⟩
  rw [lt_div_iff₀ hpositive] at hsmall
  have hslopesmall : rate * |slope| ≤ 1 := by nlinarith [mul_nonneg hrate.le (abs_nonneg curve)]
  have hcurvesmall : rate * |curve| ≤ 1 / 2 := by
    nlinarith [mul_nonneg hrate.le (abs_nonneg slope)]
  have hsegment : ∀ point ∈ region, ∀ other ∈ segment ℝ point (gradientStep loss rate point),
      ‖fderiv ℝ (gradient loss) other‖ ≤ |curve| := fun point hpoint other hother => by
    refine (hcurve other ?_).trans (le_abs_self _)
    have hpointball : point ∈ closedBall (0 : space) (radius + 1) :=
      closedBall_subset_closedBall (by linarith) (hradius hpoint)
    have hstepball : gradientStep loss rate point ∈ closedBall (0 : space) (radius + 1) := by
      rw [mem_closedBall, dist_zero_right, gradientStep]
      have h1 : ‖point‖ ≤ radius := by simpa using hradius hpoint
      have h2 : ‖rate • gradient loss point‖ ≤ 1 := by
        rw [norm_smul, Real.norm_of_nonneg hrate.le]
        exact (mul_le_mul_of_nonneg_left ((hslope point hpoint).trans (le_abs_self _))
          hrate.le).trans hslopesmall
      exact (norm_sub_le _ _).trans (add_le_add h1 h2)
    exact (convex_closedBall _ _).segment_subset hpointball hstepball hother
  refine ⟨fun point hpoint => ?_, ?_⟩
  · refine (le_sub_of_gradientStep_of_segment hsmooth (hsegment point hpoint)).trans ?_
    nlinarith [mul_nonneg hrate.le (sq_nonneg ‖gradient loss point‖)]
  · filter_upwards [ae_exists_tendsto_not_isStrictSaddle_or_tendsto_norm_of_segment_of_analyticOnNhd
      volume Measure.AbsolutelyContinuous.rfl analytic hrate
      (show rate * |curve| < 1 by linarith)] with start hstart hstays
    have hsegments : ∀ step, ∀ other ∈ segment ℝ ((gradientStep loss rate)^[step] start)
        ((gradientStep loss rate)^[step + 1] start),
        ‖fderiv ℝ (gradient loss) other‖ ≤ |curve| := fun step other hother => by
      rw [Function.iterate_succ_apply'] at hother
      exact hsegment _ (hstays step) other hother
    rcases hstart hsegments with ⟨limit, hlimit, hcritical, hle, hsaddle⟩ | hescape
    · exact ⟨limit, compact.isClosed.mem_of_tendsto hlimit (Eventually.of_forall hstays), hlimit,
        hcritical, hle, hsaddle⟩
    · obtain ⟨step, hstep⟩ := (hescape.eventually_gt_atTop radius).exists
      have := hradius (hstays step)
      rw [mem_closedBall, dist_zero_right] at this
      exact absurd hstep (not_lt.2 this)

example := exists_rate_of_isCompact (loss := fun point : ℝ => point ^ 2)
  (analyticOnNhd_id.fun_pow 2) (isCompact_Icc (a := -1) (b := 1))

end Transformer.TwoBases.SelfFound
