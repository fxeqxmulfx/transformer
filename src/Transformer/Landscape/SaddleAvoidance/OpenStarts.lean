module

public import Transformer.Landscape.SaddleAvoidance.MinimumTrap

/-!
# Saddle avoidance — one run inside a thin set decides for an open set of starts

* `exists_tendsto_critical_le`: below a level with a compact sublevel set, and for small rates,
  every run converges to a critical point whose value is at most that of the start.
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

/-- **Every run below a level converges, and to a value not above its start.** The bound on the rate
is the same for all starts below the level. -/
theorem exists_tendsto_critical_le (analytic : AnalyticOnNhd ℝ loss univ) {level : ℝ}
    (compact : IsCompact {point | loss point ≤ level}) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ start, loss start ≤ level →
      ∃ limit, gradient loss limit = 0 ∧ loss limit ≤ loss start ∧
        Tendsto (fun time => (gradientStep loss rate)^[time] start) atTop (𝓝 limit) := by
  have smooth : ContDiff ℝ 2 loss := analytic.contDiff
  obtain ⟨first, first_pos, lower⟩ := exists_pos_gradientStep_le smooth compact
  obtain ⟨second, second_pos, converge⟩ := exists_pos_tendsto_of_mapsTo smooth compact
    fun point _ _ => exists_isLojasiewiczAt_of_analyticOnNhd analytic point
  refine ⟨min first second, lt_min first_pos second_pos, fun rate rate_pos rate_lt start low => ?_⟩
  have step (point : E) (below : loss point ≤ level) :
      loss (gradientStep loss rate point) ≤ loss point := by
    have h := lower rate rate_pos (rate_lt.trans_le (min_le_left _ _)) point below
    nlinarith [mul_nonneg rate_pos.le (sq_nonneg ‖gradient loss point‖)]
  obtain ⟨limit, -, critical, tends⟩ := converge rate rate_pos
    (rate_lt.trans_le (min_le_right _ _)) (fun point below => (step point below).trans below) start
    low
  have falls (time : ℕ) : loss ((gradientStep loss rate)^[time] start) ≤ loss start := by
    induction time with
    | zero => exact le_rfl
    | succ time ih =>
      rw [Function.iterate_succ_apply']
      exact (step _ (ih.trans low)).trans ih
  exact ⟨limit, critical,
    le_of_tendsto' ((smooth.continuous.tendsto limit).comp tends) falls, tends⟩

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
  obtain ⟨first, first_pos, converge⟩ := exists_tendsto_critical_le analytic compact
  obtain ⟨second, second_pos, keep⟩ := exists_tendsto_near_isLocalMin analytic compact
  refine ⟨min first second, lt_min first_pos second_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨limit, critical, below, tends⟩ :=
    converge rate rate_pos (rate_lt.trans_le (min_le_left _ _)) start le_rfl
  have limit_mem : limit ∈ family := closed.mem_of_tendsto tends (Eventually.of_forall fun time =>
    MapsTo.iterate (s := family) (fun point member => invariant rate point member) time start_mem)
  refine ⟨limit, limit_mem, critical, below, tends, fun reach reach_pos => ?_⟩
  obtain ⟨near, inside, near_open, limit_near⟩ := _root_.eventually_nhds_iff.mp
    (keep rate rate_pos (rate_lt.trans_le (min_le_right _ _)) limit below
      (minima limit limit_mem critical below) reach reach_pos)
  obtain ⟨moment, arrived⟩ := (tends.eventually (near_open.mem_nhds limit_near)).exists
  have stepContinuous : Continuous (gradientStep loss rate) :=
    continuous_id.sub ((contDiff_gradient analytic.contDiff).continuous.const_smul rate)
  refine ⟨(gradientStep loss rate)^[moment] ⁻¹' near,
    near_open.preimage (stepContinuous.iterate moment), arrived, fun other member => ?_⟩
  obtain ⟨close, within, value, least, later⟩ := inside _ member
  refine ⟨close, within, value, least, (tendsto_add_atTop_iff_nat moment).mp ?_⟩
  simpa only [Function.iterate_add_apply] using later

section PlaneWells

/-- Two wells in the plane, at `(1, 0)` and `(-1, 0)`, with a saddle between them. -/
def planeWells (point : EuclideanSpace ℝ (Fin 2)) : ℝ := (point 0 ^ 2 - 1) ^ 2 + point 1 ^ 2

lemma analyticOnNhd_planeWells : AnalyticOnNhd ℝ planeWells univ := by
  have weight (i : Fin 2) :
      AnalyticOnNhd ℝ (fun point : EuclideanSpace ℝ (Fin 2) => point i) univ :=
    (EuclideanSpace.proj i : EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ).analyticOnNhd _
  exact ((((weight 0).pow 2).sub analyticOnNhd_const).pow 2).add ((weight 1).pow 2)

/-- The two parts of the gradient. -/
lemma gradient_planeWells (point : EuclideanSpace ℝ (Fin 2)) :
    gradient planeWells point 0 = 4 * point 0 * (point 0 ^ 2 - 1) ∧
      gradient planeWells point 1 = 2 * point 1 := by
  have part (i : Fin 2) (value : ℝ) (line : HasDerivAt
      (fun time : ℝ => planeWells (point + time • EuclideanSpace.single i 1)) value 0) :
      gradient planeWells point i = value := by
    have slope := (analyticOnNhd_planeWells point (mem_univ _)).differentiableAt.hasGradientAt
    have move : HasDerivAt (fun time : ℝ => point + time • EuclideanSpace.single i (1 : ℝ))
        (EuclideanSpace.single i 1) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (EuclideanSpace.single i (1 : ℝ))).const_add
        point
    have coordinate : gradient planeWells point i =
        inner ℝ (gradient planeWells point) (EuclideanSpace.single i 1) := by
      rw [EuclideanSpace.inner_single_right]
      simp
    rw [coordinate]
    exact (slope.hasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) move (by simp)).unique line
  constructor
  · refine part 0 _ ?_
    have h := ((((hasDerivAt_id (0 : ℝ)).const_add (point 0)).pow 2).sub_const 1).pow 2
      |>.add_const (point 1 ^ 2)
    convert h using 1
    · ext time
      simp [planeWells]
    · simp
      ring
  · refine part 1 _ ?_
    have h := (((hasDerivAt_id (0 : ℝ)).const_add (point 1)).pow 2).const_add
      ((point 0 ^ 2 - 1) ^ 2)
    convert h using 1
    · ext time
      simp [planeWells]
    · simp

lemma isCompact_planeWells_le {level : ℝ} (level_le : level ≤ 1) :
    IsCompact {point | planeWells point ≤ level} := by
  refine (isCompact_closedBall (0 : EuclideanSpace ℝ (Fin 2)) 2).of_isClosed_subset
    (isClosed_le (continuousOn_univ.mp analyticOnNhd_planeWells.continuousOn) continuous_const)
    fun point below => ?_
  have below : (point 0 ^ 2 - 1) ^ 2 + point 1 ^ 2 ≤ level := below
  rw [mem_closedBall_zero_iff, EuclideanSpace.norm_eq, Real.sqrt_le_left (by norm_num)]
  simp only [Fin.sum_univ_two, Real.norm_eq_abs, sq_abs]
  nlinarith [sq_nonneg (point 0 ^ 2 - 2)]

/-- Every run from below the saddle, whose height is `1`, converges. -/
example := exists_tendsto_critical_le analyticOnNhd_planeWells (isCompact_planeWells_le le_rfl)

/-- The runs from an open set of starts around `(1 / 2, 0)` end near the bottom of a well, although
only the run on the axis `y = 0` is looked at: this line is kept by every step, and its critical
points below the start are the bottoms. -/
example := exists_open_starts_tendsto_near analyticOnNhd_planeWells
  (start := EuclideanSpace.single 0 (1 / 2)) (family := {point | point 1 = 0})
  (isCompact_planeWells_le (by norm_num [planeWells]))
  (isClosed_eq (EuclideanSpace.proj (1 : Fin 2) : EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ).continuous
    continuous_const)
  (by simp) (fun rate point (axis : point 1 = 0) => by
    show point 1 - rate * gradient planeWells point 1 = 0
    rw [(gradient_planeWells point).2, axis]
    ring)
  fun point (axis : point 1 = 0) critical below => by
    have slope := (gradient_planeWells point).1
    rw [critical] at slope
    norm_num [planeWells, axis] at below
    have bottom : point 0 ^ 2 - 1 = 0 := by
      refine (mul_eq_zero.mp slope.symm).resolve_left fun zero => ?_
      rw [(mul_eq_zero.mp zero).resolve_left (by norm_num)] at below
      norm_num at below
    exact Eventually.of_forall fun other => by
      simp only [planeWells, bottom, axis]
      nlinarith [sq_nonneg (other 0 ^ 2 - 1), sq_nonneg (other 1)]

end PlaneWells

end Transformer.Landscape.SaddleAvoidance
