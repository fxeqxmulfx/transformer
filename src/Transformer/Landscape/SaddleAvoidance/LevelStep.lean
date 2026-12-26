module

public import Transformer.Landscape.SaddleAvoidance.Convergence
public import Transformer.Landscape.SaddleAvoidance.GradientDescent
public import Transformer.Landscape.SaddleAvoidance.LevelParabola
public import Transformer.Landscape.SaddleAvoidance.LocalInequality

/-!
# Saddle avoidance — how large a step may be, when the loss bends little on a sublevel set

The steps of `mapsTo_gradientStep_sublevel` need a bound of the second derivative in a neighbourhood
of a sublevel set and a bound of the gradient. Here the sublevel set alone is enough. Go from a
point against its gradient. The loss falls at first, and as long as it stays below the level, its
second derivative along the ray is at most `bend` times the squared speed. So it stays below a
parabola that comes back to its start only at the time `2 / bend` (`le_parabola_of_level`), and up
to then the ray cannot leave the sublevel set.

* `BendsAtMost`: the second derivative along every line through the sublevel set is at most `bend`.
* `gradientStep_le_of_ray`: one step, when the bend is bounded only between its ends.
* `gradientStep_le_of_level`: a gradient step with `rate * bend ≤ 2` from a point of the sublevel
  set lowers the loss by at least `rate * (1 - rate * bend / 2) * ‖gradient‖²`.
* `run_antitone_of_level`: so the loss never rises along a run, with any rates of this kind.
* `tendsto_critical_of_level`: with one rate below `2 / bend` the run converges to a critical point,
  if the loss is analytic and the sublevel set compact.
-/

@[expose] public section

open Filter Set
open scoped Topology

namespace Transformer.Landscape.SaddleAvoidance

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {loss : E → ℝ}
  {level bend rate : ℝ} {point : E}

/-- **At every point of the sublevel set the loss bends at most by `bend`** in every direction: the
second derivative along a line is at most `bend` times the squared speed. -/
def BendsAtMost (loss : E → ℝ) (level bend : ℝ) : Prop :=
  ∀ point, loss point ≤ level → ∀ direction,
    deriv (deriv fun time : ℝ => loss (point + time • direction)) 0 ≤ bend * ‖direction‖ ^ 2

lemma BendsAtMost.mono (bends : BendsAtMost loss level bend) {lower : ℝ} (le : lower ≤ level) :
    BendsAtMost loss lower bend := fun point low => bends point (low.trans le)

variable [CompleteSpace E]

/-- **One step along a ray on which the loss bends little.** Only the points between `point` and the
next one count, and only those with a loss of at most `level`. -/
theorem gradientStep_le_of_ray (smooth : ContDiff ℝ 2 loss) (rate_nonneg : 0 ≤ rate)
    (rate_le : rate * bend ≤ 2) (low : loss point ≤ level)
    (bends : ∀ time ∈ Icc 0 rate, loss (gradientStep loss time point) ≤ level →
      deriv (deriv fun later : ℝ => loss (gradientStep loss time point +
        later • -gradient loss point)) 0 ≤ bend * ‖gradient loss point‖ ^ 2) :
    loss (gradientStep loss rate point) ≤
      loss point - rate * (1 - rate * bend / 2) * ‖gradient loss point‖ ^ 2 := by
  by_cases still : gradient loss point = 0
  · simp [gradientStep, still]
  set direction := -gradient loss point with direction_eq
  have stepped (time : ℝ) : gradientStep loss time point = point + time • direction := by
    rw [gradientStep, sub_eq_add_neg, ← smul_neg]
  simp only [stepped] at bends
  have line : ContDiff ℝ 2 fun time : ℝ => loss (point + time • direction) :=
    smooth.comp (contDiff_const.add (contDiff_id.smul contDiff_const))
  have slopes : ContDiff ℝ 1 (deriv fun time : ℝ => loss (point + time • direction)) :=
    line.deriv' (n := 1)
  have move : HasDerivAt (fun time : ℝ => point + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add point
  have falls : deriv (fun time : ℝ => loss (point + time • direction)) 0 =
      -‖gradient loss point‖ ^ 2 := by
    refine (((smooth.differentiable two_ne_zero point).hasGradientAt.hasFDerivAt
      |>.comp_hasDerivAt_of_eq (0 : ℝ) move (by simp)).deriv).trans ?_
    rw [direction_eq, InnerProductSpace.toDual_apply_apply, inner_neg_right,
      real_inner_self_eq_norm_sq]
  have h := le_parabola_of_level (level := level) (bend := bend) (last := rate)
    (fun time => (line.differentiable two_ne_zero time).hasDerivAt)
    (fun time => (slopes.differentiable one_ne_zero time).hasDerivAt) (by simpa using low) falls
    (by positivity) (fun time inside under => by
      have here := bends time inside under
      have shift : (fun later : ℝ => loss (point + time • direction + later • direction)) =
          fun later => loss (point + (time + later) • direction) :=
        funext fun later => by rw [add_smul, add_assoc]
      have once : deriv (fun later : ℝ => loss (point + (time + later) • direction)) =
          fun later => deriv (fun moment : ℝ => loss (point + moment • direction)) (time + later) :=
        funext fun later =>
          deriv_comp_const_add (fun moment : ℝ => loss (point + moment • direction)) time later
      rw [shift, once, deriv_comp_const_add, add_zero] at here
      exact here) rate_nonneg rate_le
  rw [stepped]
  simp only [zero_smul, add_zero] at h
  linarith

/-- **One step from the sublevel set.** The step may be as long as `2 / bend`. -/
theorem gradientStep_le_of_level (smooth : ContDiff ℝ 2 loss)
    (bends : BendsAtMost loss level bend) (rate_nonneg : 0 ≤ rate) (rate_le : rate * bend ≤ 2)
    (low : loss point ≤ level) :
    loss (gradientStep loss rate point) ≤
      loss point - rate * (1 - rate * bend / 2) * ‖gradient loss point‖ ^ 2 :=
  gradientStep_le_of_ray smooth rate_nonneg rate_le low fun time _ under => by
    simpa only [norm_neg] using bends _ under (-gradient loss point)

/-- **The loss never rises along a run** that starts in the sublevel set, when every rate is at most
`2 / bend`. The rates may differ from step to step. -/
theorem run_antitone_of_level (smooth : ContDiff ℝ 2 loss) (bends : BendsAtMost loss level bend)
    {rates : ℕ → ℝ} (rates_nonneg : ∀ step, 0 ≤ rates step)
    (rates_le : ∀ step, rates step * bend ≤ 2) {run : ℕ → E} (low : loss (run 0) ≤ level)
    (steps : ∀ step, run (step + 1) = gradientStep loss (rates step) (run step)) :
    Antitone fun step => loss (run step) := by
  have fall (step : ℕ) (under : loss (run step) ≤ level) :
      loss (run (step + 1)) ≤ loss (run step) := by
    rw [steps]
    have h := gradientStep_le_of_level smooth bends (rates_nonneg step) (rates_le step) under
    have : 0 ≤ rates step * (1 - rates step * bend / 2) * ‖gradient loss (run step)‖ ^ 2 :=
      mul_nonneg (mul_nonneg (rates_nonneg step) (by linarith [rates_le step])) (sq_nonneg _)
    linarith
  have under (step : ℕ) : loss (run step) ≤ level := by
    induction step with
    | zero => exact low
    | succ step previous => exact (fall step previous).trans previous
  exact antitone_nat_of_succ_le fun step => fall step (under step)

/-- **With one rate below `2 / bend` the run converges** to a critical point that is not above its
start, when the loss is analytic and the sublevel set compact. -/
theorem tendsto_critical_of_level [FiniteDimensional ℝ E] (analytic : AnalyticOnNhd ℝ loss univ)
    (compact : IsCompact {point | loss point ≤ level}) (bends : BendsAtMost loss level bend)
    (rate_pos : 0 < rate) (rate_lt : rate * bend < 2) (low : loss point ≤ level) :
    ∃ limit, gradient loss limit = 0 ∧ loss limit ≤ loss point ∧
      Tendsto (fun step => (gradientStep loss rate)^[step] point) atTop (𝓝 limit) := by
  have smooth : ContDiff ℝ 2 loss := analytic.contDiff
  have falls : Antitone fun step => loss ((gradientStep loss rate)^[step] point) :=
    run_antitone_of_level smooth bends (rates := fun _ => rate) (fun _ => rate_pos.le)
      (fun _ => rate_lt.le) low fun step => Function.iterate_succ_apply' _ _ _
  have under (step : ℕ) : loss ((gradientStep loss rate)^[step] point) ≤ level :=
    (falls (Nat.zero_le step)).trans low
  obtain ⟨limit, -, cluster⟩ := compact.exists_mapClusterPt (f := atTop)
    (u := fun step => (gradientStep loss rate)^[step] point)
    (tendsto_principal.2 (Eventually.of_forall under))
  obtain ⟨exponent, exponent_nonneg, exponent_lt, inequality⟩ :=
    exists_isLojasiewiczAt_of_analyticOnNhd analytic limit
  have tends := tendsto_of_isLojasiewiczAt_of_le_sub rate_pos
    (show 0 < 1 - rate * bend / 2 by linarith) exponent_nonneg exponent_lt inequality
    smooth.continuous.continuousAt (fun step => by
      rw [Function.iterate_succ_apply']
      exact gradientStep_le_of_level smooth bends rate_pos.le rate_lt.le (under step)) cluster
  exact ⟨limit,
    gradient_eq_zero_of_tendsto (contDiff_gradient smooth).continuous rate_pos.ne' tends,
    le_of_tendsto' ((smooth.continuous.tendsto limit).comp tends)
      fun step => falls (Nat.zero_le step), tends⟩

/-- The loss `‖point‖² / 2` on the line bends by `1` everywhere. -/
lemma bendsAtMost_half_mul_norm_sq (level : ℝ) :
    BendsAtMost (fun point : ℝ => (1 / 2 : ℝ) * ‖point‖ ^ 2) level 1 := by
  intro point _ direction
  have once : deriv (fun time : ℝ => (1 / 2 : ℝ) * ‖point + time • direction‖ ^ 2) =
      fun time => (point + time * direction) * direction := funext fun time => by
    simp only [Real.norm_eq_abs, sq_abs, smul_eq_mul]
    refine HasDerivAt.deriv ?_
    convert ((((hasDerivAt_id' time).mul_const direction).const_add point).fun_pow 2).const_mul
      (1 / 2 : ℝ) using 1
    simp
    ring
  rw [once, (((hasDerivAt_id' (0 : ℝ)).mul_const direction).const_add point |>.mul_const
    direction).deriv, Real.norm_eq_abs, sq_abs]
  linarith [sq direction]

/-- One step on the line with the rate `3 / 2`, from `1` to `-1 / 2`. -/
example := gradientStep_le_of_ray (loss := fun point : ℝ => (1 / 2 : ℝ) * ‖point‖ ^ 2) (point := 1)
  (level := 1 / 2) (rate := 3 / 2) (bend := 1) (by simp only [Real.norm_eq_abs, sq_abs]; fun_prop)
  (by norm_num) (by norm_num) (by norm_num) fun _ _ under => by
    simpa only [norm_neg] using bendsAtMost_half_mul_norm_sq _ _ under
      (-gradient (fun point : ℝ => (1 / 2 : ℝ) * ‖point‖ ^ 2) 1)

/-- With the rate `3 / 2`, which is more than `1 / bend`, the run on the line from `1` still
converges. -/
example := tendsto_critical_of_level (E := ℝ) (loss := fun point : ℝ => (1 / 2 : ℝ) * ‖point‖ ^ 2)
  (level := 1 / 2) (rate := 3 / 2) (point := 1)
  (by simp only [Real.norm_eq_abs, sq_abs]; exact fun point _ => by fun_prop)
  ((isCompact_closedBall (0 : ℝ) 1).of_isClosed_subset (isClosed_le (by fun_prop) continuous_const)
    fun point (low : (1 / 2 : ℝ) * ‖point‖ ^ 2 ≤ 1 / 2) => by
      rw [mem_closedBall_zero_iff]
      nlinarith [norm_nonneg point]) (bendsAtMost_half_mul_norm_sq _) (by norm_num) (by norm_num)
  (by norm_num)

end Transformer.Landscape.SaddleAvoidance
