module

public import Transformer.Landscape.SaddleAvoidance.Convergence
public import Transformer.Landscape.SaddleAvoidance.LevelStep
public import Transformer.Landscape.SaddleAvoidance.LocalInequality

/-!
# Saddle avoidance — gradient descent where the loss bends little on a sublevel set

`LevelStep` has one step. Here are the runs of such steps.

* `run_antitone_of_level`: the loss never rises along a run that starts in the sublevel set, with
  any rates between `0` and `2 / bend`.
* `tendsto_critical_of_level`: with one rate below `2 / bend` the run converges to a critical point,
  if the loss is analytic and the sublevel set compact.
-/

@[expose] public section

open Filter Set
open scoped Topology

namespace Transformer.Landscape.SaddleAvoidance

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {loss : E → ℝ}
  {level bend rate : ℝ} {point : E}

/-- **The loss never rises along a run** that starts in the sublevel set, when every rate is at most
`2 / bend`. The rates may differ from step to step. -/
theorem run_antitone_of_level [CompleteSpace E] (smooth : ContDiff ℝ 2 loss)
    (bends : BendsAtMost loss level bend)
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

/-- Runs on the line from `1` with a rate that changes, and is at every second step the largest one,
`2 = 2 / bend`. -/
example := run_antitone_of_level (loss := fun point : ℝ => (1 / 2 : ℝ) * ‖point‖ ^ 2)
  (rates := fun step => if Even step then 2 else 1 / 2)
  (run := fun step => step.rec (1 : ℝ) fun step point => gradientStep
    (fun point : ℝ => (1 / 2 : ℝ) * ‖point‖ ^ 2) (if Even step then 2 else 1 / 2) point)
  (by simp only [Real.norm_eq_abs, sq_abs]; fun_prop) (bendsAtMost_half_mul_norm_sq (1 / 2))
  (fun step => by split_ifs <;> norm_num)
  (fun step => by split_ifs <;> norm_num) (by norm_num) fun _ => rfl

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
