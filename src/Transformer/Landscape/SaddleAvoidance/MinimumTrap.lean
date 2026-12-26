module

public import Transformer.Landscape.SaddleAvoidance.Orbit
public import Transformer.Landscape.SaddleAvoidance.SublevelConvergence

/-!
# Saddle avoidance — local minima keep the runs that start near them

A local minimum of an analytic function need not be isolated: it can lie on a surface of points with
the same value, and then a run that starts near it does not come back to it. It still ends near it.

* `exists_pos_gradientStep_le`: for small steps every gradient step from a compact set lowers the
  function by a share of the squared gradient.
* `exists_tendsto_near_isLocalMin`: for small steps, from every start near a local minimum of an
  analytic function, gradient descent converges to a local minimum near it with the same value. The
  bound on the step is the same for all local minima in a compact set.

The second is the argument of Theorem 3.2 of Absil, Mahony and Andrews (SIAM J. Optim. 16, 2005)
with the Łojasiewicz inequality of `Landscape.SaddleAvoidance.LocalInequality`.
-/

@[expose] public section

open Filter Metric Set
open scoped Topology

namespace Transformer.Landscape.SaddleAvoidance

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  {loss : E → ℝ}

/-- For small steps every gradient step from a compact set lowers a `C²` function by at least half
of the step times the squared gradient. -/
lemma exists_pos_gradientStep_le (smooth : ContDiff ℝ 2 loss) {region : Set E}
    (compact : IsCompact region) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ point ∈ region,
      loss (gradientStep loss rate point) ≤
        loss point - rate * (1 / 2) * ‖gradient loss point‖ ^ 2 := by
  have slopeSmooth := contDiff_gradient smooth
  obtain ⟨slope, slope_le⟩ :=
    compact.exists_bound_of_continuousOn slopeSmooth.continuous.continuousOn
  obtain ⟨curve, curve_le⟩ := (compact.cthickening (r := 1)).exists_bound_of_continuousOn
    (slopeSmooth.continuous_fderiv one_ne_zero).continuousOn
  refine ⟨1 / (2 * (|slope| + |curve| + 1)), by positivity,
    fun rate positive less point member => ?_⟩
  rw [lt_div_iff₀ (by positivity)] at less
  have slopeSmall : rate * |slope| ≤ 1 := by nlinarith [mul_nonneg positive.le (abs_nonneg curve)]
  have curveSmall : rate * |curve| ≤ 1 / 2 := by
    nlinarith [mul_nonneg positive.le (abs_nonneg slope)]
  have segment_le : ∀ other ∈ segment ℝ point (gradientStep loss rate point),
      ‖fderiv ℝ (gradient loss) other‖ ≤ |curve| := fun other between => by
    refine (curve_le other ?_).trans (le_abs_self _)
    refine mem_cthickening_of_dist_le other point 1 region member ?_
    have near : segment ℝ point (gradientStep loss rate point) ⊆ closedBall point 1 := by
      refine (convex_closedBall point 1).segment_subset (mem_closedBall_self zero_le_one) ?_
      rw [mem_closedBall, dist_eq_norm, gradientStep, sub_sub_cancel_left, norm_neg, norm_smul,
        Real.norm_of_nonneg positive.le]
      exact (mul_le_mul_of_nonneg_left ((slope_le point member).trans (le_abs_self _))
        positive.le).trans slopeSmall
    exact near between
  refine (le_sub_of_gradientStep_of_segment smooth segment_le).trans ?_
  nlinarith [mul_nonneg positive.le (sq_nonneg ‖gradient loss point‖)]

/-- **From near a local minimum gradient descent ends near it.** For an analytic function and a
compact set there is a bound on the step below which every local minimum `bottom` in the set keeps
the runs that start near it: they converge to local minima near `bottom` with the same value. -/
theorem exists_tendsto_near_isLocalMin (analytic : AnalyticOnNhd ℝ loss univ) {region : Set E}
    (compact : IsCompact region) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ bottom ∈ region, IsLocalMin loss bottom →
      ∀ reach > 0, ∀ᶠ start in 𝓝 bottom, ∃ limit ∈ ball bottom reach,
        loss limit = loss bottom ∧ IsLocalMin loss limit ∧
          Tendsto (fun time => (gradientStep loss rate)^[time] start) atTop (𝓝 limit) := by
  have smooth : ContDiff ℝ 2 loss := analytic.contDiff
  have slopeContinuous : Continuous (gradient loss) := (contDiff_gradient smooth).continuous
  obtain ⟨largest, largest_pos, lower⟩ :=
    exists_pos_gradientStep_le smooth (compact.cthickening (r := 1))
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt bottom member least reach reach_pos => ?_⟩
  have critical : gradient loss bottom = 0 := by
    rw [gradient, least.fderiv_eq_zero, map_zero]
  obtain ⟨exponent, exponent_nonneg, exponent_lt, factor, factor_pos, room, room_pos, inequality⟩ :=
    exists_isLojasiewiczAt_of_analyticOnNhd analytic bottom
  have stepContinuous : Continuous (gradientStep loss rate) :=
    continuous_id.sub (slopeContinuous.const_smul rate)
  have fixed : gradientStep loss rate bottom = bottom := by simp [gradientStep, critical]
  have valueContinuous : Continuous loss := smooth.continuous
  have after : ∀ᶠ point in 𝓝 bottom, loss bottom ≤ loss (gradientStep loss rate point) := by
    have h : Tendsto (gradientStep loss rate) (𝓝 bottom) (𝓝 bottom) := by
      simpa only [fixed] using stepContinuous.tendsto bottom
    exact h.eventually least
  have low : ∀ᶠ point in 𝓝 bottom, loss point < loss bottom + room :=
    (valueContinuous.tendsto bottom).eventually_lt_const (lt_add_of_pos_right _ room_pos)
  have inside : ∀ᶠ point in 𝓝 bottom, point ∈ cthickening 1 region :=
    mem_of_superset (closedBall_mem_nhds bottom one_pos) fun point close =>
      mem_cthickening_of_dist_le point bottom 1 region member close
  obtain ⟨radius, radius_pos, all⟩ := Metric.nhds_basis_closedBall.eventually_iff.mp
    ((((least.and after).and low).and inside).and inequality)
  set margin := min (radius / 2) (reach / 2) with hmargin
  have margin_pos : 0 < margin := lt_min (by linarith) (by linarith)
  have good : ∀ point ∈ closedBall bottom margin, loss bottom ≤ loss point ∧
      loss bottom ≤ loss (gradientStep loss rate point) ∧
      loss (gradientStep loss rate point) ≤
        loss point - rate * (1 / 2) * ‖gradient loss point‖ ^ 2 ∧
      (loss bottom < loss point →
        factor * |loss point - loss bottom| ^ exponent ≤ ‖gradient loss point‖) :=
    fun point close => by
      obtain ⟨⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩, h₅⟩ := all (closedBall_subset_closedBall
        ((min_le_left _ _).trans (half_le_self radius_pos.le)) close)
      exact ⟨h₁, h₂, lower rate rate_pos rate_lt point h₄, fun h => h₅ h h₃⟩
  set pace := factor * (1 - exponent) * (1 / 2) with hpace
  have pace_pos : 0 < pace := mul_pos (mul_pos factor_pos (by linarith)) (by norm_num)
  let height : E → ℝ := fun point => max (loss point - loss bottom) 0 ^ (1 - exponent)
  have height_nonneg (point : E) : 0 ≤ height point := Real.rpow_nonneg (le_max_right _ _) _
  have startSmall : ∀ᶠ point in 𝓝 bottom,
      pace * ‖point - bottom‖ + height point < pace * margin := by
    have h : Continuous fun point => pace * ‖point - bottom‖ + height point :=
      (continuous_const.mul (continuous_id.sub continuous_const).norm).add
        (((valueContinuous.sub continuous_const).max continuous_const).rpow_const
          fun _ => .inr (by linarith))
    refine (h.tendsto bottom).eventually_lt_const ?_
    simp only [height, sub_self, norm_zero, mul_zero, max_self, zero_add]
    rw [Real.zero_rpow (by linarith)]
    positivity
  filter_upwards [startSmall] with start small
  set run : ℕ → E := fun time => (gradientStep loss rate)^[time] start with hrun
  have step (time : ℕ) (here : run time ∈ ball bottom margin) :
      pace * ‖run (time + 1) - run time‖ ≤ height (run time) - height (run (time + 1)) := by
    obtain ⟨h₁, h₂, h₃, h₄⟩ := good _ (ball_subset_closedBall here)
    simp only [height, hrun, Function.iterate_succ_apply'] at h₁ h₂ h₃ h₄ ⊢
    rw [max_eq_left (sub_nonneg.mpr h₁), max_eq_left (sub_nonneg.mpr h₂)]
    exact mul_norm_gradientStep_sub_le_of_le_sub rate_pos (by norm_num) exponent_nonneg exponent_lt
      h₃ h₄ h₂
  have stays := mem_ball_of_step (u := run) (φ := fun time => height (run time)) pace_pos
    (fun _ => height_nonneg _) step small
  have falls : Antitone fun time => height (run time) :=
    antitone_nat_of_succ_le fun time => by
      have := (mul_nonneg pace_pos.le (norm_nonneg _)).trans (step time (stays time))
      linarith
  have bounded : BddBelow (range fun time => height (run time)) :=
    ⟨0, by rintro _ ⟨time, rfl⟩; exact height_nonneg _⟩
  have heightLimit := tendsto_atTop_ciInf falls bounded
  set last := ⨅ time, height (run time) with hlast
  have cauchy : CauchySeq run := by
    refine cauchySeq_of_le_tendsto_0' (fun time => (height (run time) - last) / pace)
      (fun early late order => ?_) (by simpa using (heightLimit.sub_const last).div_const pace)
    rw [dist_comm, dist_eq_norm, le_div_iff₀ pace_pos, mul_comm]
    refine (mul_norm_sub_le_of_step (u := run) pace_pos.le
      (fun time => step time (stays time)) order).trans ?_
    exact sub_le_sub_left (ciInf_le bounded late) _
  obtain ⟨limit, tends⟩ := cauchySeq_tendsto_of_complete cauchy
  have near : limit ∈ closedBall bottom margin := isClosed_closedBall.mem_of_tendsto tends
    (Eventually.of_forall fun time => ball_subset_closedBall (stays time))
  have rest : gradient loss limit = 0 :=
    gradient_eq_zero_of_tendsto slopeContinuous rate_pos.ne' tends
  obtain ⟨above, -, -, slope⟩ := good limit near
  have value : loss limit = loss bottom := by
    refine le_antisymm (not_lt.mp fun h => ?_) above
    have := slope h
    rw [rest, norm_zero] at this
    exact this.not_gt
      (mul_pos factor_pos (Real.rpow_pos_of_pos (abs_pos.mpr (sub_pos.mpr h).ne') _))
  refine ⟨limit, closedBall_subset_ball ((min_le_right _ _).trans_lt (half_lt_self reach_pos)) near,
    value, ?_, tends⟩
  filter_upwards [isOpen_ball.mem_nhds (closedBall_subset_ball
    ((min_le_left _ _).trans_lt (half_lt_self radius_pos)) near)] with point close
  rw [value]
  exact (all (ball_subset_closedBall close)).1.1.1.1

/-- The double well `x ^ 4 / 4 - x ^ 2 / 2` on the line has the local minimum `1`. -/
example : IsLocalMin (fun x : ℝ => x ^ 4 / 4 - x ^ 2 / 2) 1 ∧
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ bottom ∈ ({1} : Set ℝ),
      IsLocalMin (fun x : ℝ => x ^ 4 / 4 - x ^ 2 / 2) bottom → ∀ reach > 0, ∀ᶠ start in 𝓝 bottom,
        ∃ limit ∈ ball bottom reach,
          limit ^ 4 / 4 - limit ^ 2 / 2 = bottom ^ 4 / 4 - bottom ^ 2 / 2 ∧
          IsLocalMin (fun x : ℝ => x ^ 4 / 4 - x ^ 2 / 2) limit ∧
          Tendsto (fun time =>
            (gradientStep (fun x : ℝ => x ^ 4 / 4 - x ^ 2 / 2) rate)^[time] start)
              atTop (𝓝 limit) :=
  ⟨Eventually.of_forall fun y => by nlinarith [sq_nonneg (y ^ 2 - 1)],
    exists_tendsto_near_isLocalMin (fun x _ => by fun_prop) isCompact_singleton⟩

end Transformer.Landscape.SaddleAvoidance
