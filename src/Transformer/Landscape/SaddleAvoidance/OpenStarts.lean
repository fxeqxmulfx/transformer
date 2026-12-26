module

public import Transformer.Landscape.SaddleAvoidance.MinimumTrap

/-!
# Saddle avoidance — one run inside a thin set decides for an open set of starts

* `exists_open_starts_tendsto_near`: let a closed set, which every gradient step maps into itself,
  contain a start whose sublevel set is compact, and let the critical points of this set below the
  start be local minima. Then the run from the start converges to one of them, and the runs from an
  open set of starts around it end near the same point.

So a run that is known only inside a thin set, such as a linear space of symmetric weights, says
where a set of starts of positive measure ends.
-/

@[expose] public section

open Filter Metric Set
open scoped Topology

namespace Transformer.Landscape.SaddleAvoidance

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  {loss : E → ℝ}

/-- **A run inside a thin set decides the end of an open set of starts.** Let `family` be a closed
set that every gradient step of an analytic loss maps into itself, `start` one of its points with a
compact sublevel set, and let every critical point of the family with a loss of at most `loss start`
be a local minimum of the loss on the whole space. Then for every small rate the run from `start`
converges to such a point `limit` of the family, and for every `reach > 0` the runs from an open set
around `start` converge to local minima within `reach` of `limit`, with the loss of `limit`.

The set of starts depends on the rate and on `reach`, and its size is not computed. -/
theorem exists_open_starts_tendsto_near (analytic : AnalyticOnNhd ℝ loss univ) {start : E}
    (compact : IsCompact {point | loss point ≤ loss start}) {family : Set E}
    (closed : IsClosed family) (start_mem : start ∈ family)
    (invariant : ∀ rate, ∀ point ∈ family, gradientStep loss rate point ∈ family)
    (minima : ∀ point ∈ family, gradient loss point = 0 → loss point ≤ loss start →
      IsLocalMin loss point) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∃ limit ∈ family,
      gradient loss limit = 0 ∧ loss limit ≤ loss start ∧
      Tendsto (fun time => (gradientStep loss rate)^[time] start) atTop (𝓝 limit) ∧
      ∀ reach > 0, ∃ starts : Set E, IsOpen starts ∧ start ∈ starts ∧ ∀ other ∈ starts,
        ∃ close ∈ ball limit reach, loss close = loss limit ∧ IsLocalMin loss close ∧
          Tendsto (fun time => (gradientStep loss rate)^[time] other) atTop (𝓝 close) := by
  have smooth : ContDiff ℝ 2 loss := analytic.contDiff
  obtain ⟨first, first_pos, lower⟩ := exists_pos_gradientStep_le smooth compact
  obtain ⟨second, second_pos, converge⟩ := exists_pos_tendsto_of_mapsTo smooth compact
    fun point _ _ => exists_isLojasiewiczAt_of_analyticOnNhd analytic point
  obtain ⟨third, third_pos, keep⟩ := exists_tendsto_near_isLocalMin analytic compact
  refine ⟨min first (min second third), lt_min first_pos (lt_min second_pos third_pos),
    fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨rate_first, rate_second, rate_third⟩ :=
    (lt_min_iff.mp rate_lt).imp_right lt_min_iff.mp
  have maps : MapsTo (gradientStep loss rate) {point | loss point ≤ loss start}
      {point | loss point ≤ loss start} := fun point below => by
    have h := lower rate rate_pos rate_first point below
    have below : loss point ≤ loss start := below
    show loss (gradientStep loss rate point) ≤ loss start
    nlinarith [mul_nonneg rate_pos.le (sq_nonneg ‖gradient loss point‖)]
  obtain ⟨limit, below, critical, tends⟩ :=
    converge rate rate_pos rate_second maps start (le_refl (loss start))
  have limit_mem : limit ∈ family := closed.mem_of_tendsto tends (Eventually.of_forall fun time =>
    MapsTo.iterate (s := family) (fun point member => invariant rate point member) time start_mem)
  refine ⟨limit, limit_mem, critical, below, tends, fun reach reach_pos => ?_⟩
  obtain ⟨near, inside, near_open, limit_near⟩ := _root_.eventually_nhds_iff.mp (keep rate rate_pos
    rate_third limit below (minima limit limit_mem critical below) reach reach_pos)
  obtain ⟨moment, arrived⟩ := (tends.eventually (near_open.mem_nhds limit_near)).exists
  have stepContinuous : Continuous (gradientStep loss rate) :=
    continuous_id.sub ((contDiff_gradient smooth).continuous.const_smul rate)
  refine ⟨(gradientStep loss rate)^[moment] ⁻¹' near,
    near_open.preimage (stepContinuous.iterate moment), arrived, fun other member => ?_⟩
  obtain ⟨close, within, value, least, later⟩ := inside _ member
  refine ⟨close, within, value, least, (tendsto_add_atTop_iff_nat moment).mp ?_⟩
  simpa only [Function.iterate_add_apply] using later

/-- For `‖x‖ ^ 2 / 2` on the line and the whole line as the family the only critical point is `0`.
-/

example := exists_open_starts_tendsto_near (loss := fun x : ℝ => (1 / 2 : ℝ) * ‖x‖ ^ 2) (start := 1)
  (family := univ) (fun x _ => by
    simp only [Real.norm_eq_abs, sq_abs]
    fun_prop)
  ((isCompact_closedBall (0 : ℝ) 1).of_isClosed_subset (isClosed_le (by fun_prop) continuous_const)
    fun x below => by
      have below : (1 / 2 : ℝ) * ‖x‖ ^ 2 ≤ 1 / 2 * ‖(1 : ℝ)‖ ^ 2 := below
      rw [norm_one] at below
      rw [mem_closedBall_zero_iff]
      nlinarith [norm_nonneg x])
  isClosed_univ (mem_univ _) (fun _ _ _ => mem_univ _) fun point _ critical _ => by
    rw [gradient_half_mul_norm_sq, id_eq] at critical
    subst critical
    exact Eventually.of_forall fun y => by
      beta_reduce
      rw [norm_zero, zero_pow two_ne_zero, mul_zero]
      positivity

end Transformer.Landscape.SaddleAvoidance
