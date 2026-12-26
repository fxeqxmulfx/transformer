module

public import Transformer.TwoBases.SelfFound.SpeedLate

/-!
# A unit converges when all units are trained equally long

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed. All units of a layer take the same number `step` of steps, and `step` grows
(`IsLate` of `SpeedLate`).

`IsLate.tends_unit`: the unit after `step` steps, on what the units before leave after `step` steps,
goes to the end of its run for the limits. From three quarters on it hardly moves (`drift_le`), and
`step` steps on slightly wrong residuals move it little.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate RealInnerProductSpace

/-- An exponential that starts later still beats the number of steps. -/
lemma tendsto_mul_pow_sub {root : ℝ} (root_nonneg : 0 ≤ root) (root_lt : root < 1) (few : ℕ) :
    Tendsto (fun step : ℕ => (step : ℝ) * root ^ (step - few)) atTop (𝓝 0) := by
  refine (tendsto_add_atTop_iff_nat few).mp ?_
  have one := tendsto_self_mul_const_pow_of_lt_one root_nonneg root_lt
  have two := (tendsto_pow_atTop_nhds_zero_of_lt_one root_nonneg root_lt).const_mul (few : ℝ)
  have sum := one.add two
  rw [mul_zero, add_zero] at sum
  refine sum.congr fun step => ?_
  rw [Nat.add_sub_cancel]
  push_cast
  ring

variable {featureMass mass : ℝ}

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {other : ℕ → D → A → ℂ} {residual : ℕ → D → B → A → ℂ} {rest : ℕ → I → Matrix A A ℂ}
  {gap error : ℕ → ℝ} {start limit : ProductUnit A B A}

namespace IsLate

variable (late : IsLate features wave part other residual rest gap error)

include late

omit [DecidableEq A] in
lemma slack_small (reach : ℝ) : Tendsto (fun step : ℕ =>
    (step : ℝ) * slackOf (gap step) (error step) reach) atTop (𝓝 0) := by
  have sum := late.error_small.add (late.gap_small.mul_const (reach ^ 3))
  rw [zero_mul, add_zero] at sum
  refine sum.congr fun step => ?_
  rw [slackOf]
  ring

omit [DecidableEq A] in
lemma slight {reach : ℝ} (reach_nonneg : 0 ≤ reach) :
    ∀ᶠ step in atTop, IsSlight (gap step) (error step) reach := by
  have nonneg : ∀ᶠ step in atTop, 0 ≤ slackOf (gap step) (error step) reach := by
    filter_upwards [late.gap_nonneg, late.error_nonneg] with step gap_nonneg error_nonneg
    exact add_nonneg error_nonneg (mul_nonneg gap_nonneg (by positivity))
  have goes := (tendsto_of_mul nonneg (late.slack_small reach)).mul_const (reach ^ 3)
  rw [zero_mul] at goes
  filter_upwards [late.gap_nonneg, late.error_nonneg, goes.eventually_le_const one_pos]
    with step gap_nonneg error_nonneg small using ⟨gap_nonneg, error_nonneg, small⟩

variable (waves : IsOrthogonal wave mass)
  (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
  (numbers : LayerNumbers featureMass mass) {rate : ℝ} (rate_pos : 0 < rate)
  (small : 64 * featureMass * (totalSize start + 5) ^ 2 * rate ≤ 1)

include waves orthogonal numbers rate_pos small

/-- The unit stays within the reach of its start, however long the units before were trained. -/
lemma inside : ∀ᶠ step in atTop, ∀ few, Within (reachOf (totalSize start) 5)
    (vectorsOf ((dataDescend rate (other step) (residual step))^[few] start)) := by
  have total_nonneg := totalSize_nonneg start
  filter_upwards [late.near, late.slight (reach_facts total_nonneg).2.1.le]
    with step near slight few
  obtain ⟨low, bound, strength, bounded, low_ge, bound_le, strength_le⟩ :=
    near_bounds near.1 waves orthogonal numbers total_nonneg near.2 slight
  exact (dataDescend_stays bounded (margin := 5) (by norm_num) orthogonal.mass_pos
    (Real.sqrt_nonneg mass) (by
      rw [Real.sq_sqrt waves.mass_pos.le]
      linarith [numbers.mass_le]) low_ge bound_le strength_le (le_refl (totalSize start)) rate_pos
        small few).1

variable (parts : IsParts part) {i : I} (single : SingleWave wave part i limit)
  (tends : Tendsto (fun step => (dataDescend rate features (formData features wave part))^[step]
    start) atTop (𝓝 limit))

include parts single tends

/-- **The unit goes to the end of its run for the limits**, when it is trained as long as the units
before it. -/
theorem tends_unit : Tendsto (fun step =>
    (dataDescend rate (other step) (residual step))^[step] start) atTop (𝓝 limit) := by
  have total_nonneg := totalSize_nonneg start
  have reach_nonneg := (reach_facts total_nonneg).2.1.le
  obtain ⟨root_nonneg, root_lt⟩ := numbers.root_lt_one total_nonneg rate_pos small
  have drift_nonneg := driftOf_nonneg (featureMass := featureMass) (mass := mass) rate_pos
    reach_nonneg
  set drift := driftOf featureMass mass (reachOf (totalSize start) 5) rate
  set root := rootOf featureMass mass (reachOf (totalSize start) 5) rate
  have rest_pos : 0 < 1 - root := by linarith
  have product := mul_pos orthogonal.mass_pos waves.mass_pos
  suffices weights : Tendsto (fun step => unitOf.symm
      ((dataDescend rate (other step) (residual step))^[step] start)) atTop
        (𝓝 (unitOf.symm limit)) by
    have back := (unitOf.continuous.tendsto _).comp weights
    rw [ContinuousLinearEquiv.apply_symm_apply] at back
    exact back.congr fun step => unitOf.apply_symm_apply _
  refine Metric.tendsto_nhds.mpr fun distance distance_pos => ?_
  set first := min √(featureMass * mass / 8) (distance * (1 - root) / (4 * (drift + 1)))
  have first_pos : 0 < first := lt_min (Real.sqrt_pos.mpr (by positivity)) (by positivity)
  have first_sq : first ^ 2 ≤ featureMass * mass / 8 :=
    (pow_le_pow_left₀ first_pos.le (min_le_left _ _) 2).trans_eq (Real.sq_sqrt (by positivity))
  have first_le : drift * (first / (1 - root)) ≤ distance / 4 := by
    have one : first / (1 - root) ≤ distance / (4 * (drift + 1)) := by
      rw [div_le_iff₀ rest_pos]
      exact (min_le_right _ _).trans_eq (by ring)
    refine (mul_le_mul_of_nonneg_left one drift_nonneg).trans ?_
    rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num)]
    nlinarith
  have opens : IsOpen {unit : ProductUnit A B A |
      ‖unitOf.symm unit - unitOf.symm limit‖ < distance / 4} :=
    isOpen_lt ((unitOf.symm.continuous.sub continuous_const).norm) continuous_const
  obtain ⟨few, close, all⟩ := late.exists_small parts waves orthogonal rate_pos single tends
    (pow_pos first_pos 2) (opens.mem_nhds (by simpa using by positivity))
  have tiny := (late.slack_small (reachOf (totalSize start) 5)).const_mul drift
  rw [mul_zero] at tiny
  filter_upwards [late.near, late.slight reach_nonneg, late.inside waves orthogonal numbers rate_pos
    small, all, (late.tends_run rate start few).eventually_mem (opens.mem_nhds close),
    tiny.eventually_lt_const (show 0 < distance / 4 by positivity), eventually_ge_atTop few]
      with step near slight inside won here wrong enough
  have moved := drift_le near.1 waves orthogonal numbers total_nonneg near.2 slight rate_pos small
    (fun more => by
      rw [← Function.iterate_add_apply]
      exact inside (more + few)) first_pos.le won.1.le first_sq (step - few)
  rw [← Function.iterate_add_apply, Nat.sub_add_cancel enough, mul_add] at moved
  have slack_nonneg : 0 ≤ slackOf (gap step) (error step) (reachOf (totalSize start) 5) :=
    add_nonneg slight.error_nonneg (mul_nonneg slight.gap_nonneg (by positivity))
  have fewer : drift * (((step - few : ℕ) : ℝ) *
      slackOf (gap step) (error step) (reachOf (totalSize start) 5)) ≤ drift * ((step : ℝ) *
        slackOf (gap step) (error step) (reachOf (totalSize start) 5)) := by
    refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right ?_ slack_nonneg) drift_nonneg
    exact_mod_cast Nat.sub_le step few
  rw [dist_eq_norm]
  refine (norm_sub_le_norm_sub_add_norm_sub _ (unitOf.symm
    ((dataDescend rate (other step) (residual step))^[few] start)) _).trans_lt ?_
  have here' : ‖unitOf.symm ((dataDescend rate (other step) (residual step))^[few] start) -
    unitOf.symm limit‖ < distance / 4 := here
  linarith

end IsLate

end Transformer.TwoBases.SelfFound
