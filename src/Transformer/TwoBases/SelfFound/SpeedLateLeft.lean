module

public import Transformer.TwoBases.SelfFound.SpeedLateNext

/-!
# What a unit leaves is late again

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed. All units of a layer take the same number `step` of steps, and `step` grows
(`IsLate` of `SpeedLate`).

`IsLate.next`: the unit gets residuals whose distance from an exact one goes to zero faster than
`1 / step`. What it leaves after `step` steps has the same property, with one dimension less, for
what is missing falls like an exponential of `step`. So the next unit can be treated in the same
way.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate RealInnerProductSpace

variable {featureMass mass : ℝ}

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {other : ℕ → D → A → ℂ} {residual : ℕ → D → B → A → ℂ} {rest : ℕ → I → Matrix A A ℂ}
  {gap error : ℕ → ℝ} {start limit : ProductUnit A B A} {rate : ℝ} {i : I}

omit [Fintype B] [Fintype D] [DecidableEq A] in
/-- What the unit leaves converges. -/
lemma tendsto_left {C : Type*} [Fintype C] {residuals : ℕ → D → B → C → ℂ}
    {residual' : D → B → C → ℂ} {units : ℕ → ProductUnit A B C} {unit' : ProductUnit A B C}
    (one : Tendsto other atTop (𝓝 features)) (two : Tendsto residuals atTop (𝓝 residual'))
    (three : Tendsto units atTop (𝓝 unit')) :
    Tendsto (fun step => residuals step - contribution (other step) (units step)) atTop
      (𝓝 (residual' - contribution features unit')) := by
  have continuous : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      input.2.1 - contribution input.1 input.2.2 := by
    unfold contribution
    fun_prop
  have all : Tendsto (fun step => (other step, residuals step, units step)) atTop
      (𝓝 (features, residual', unit')) := one.prodMk_nhds (two.prodMk_nhds three)
  have h := (continuous.tendsto (features, residual', unit')).comp all
  rw [Function.comp_def] at h
  exact h

/-- **What the unit leaves is late again**, with one dimension less. -/
theorem IsLate.next (late : IsLate features wave part other residual rest gap error)
    (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (numbers : LayerNumbers featureMass mass) (rate_pos : 0 < rate)
    (small : 64 * featureMass * (totalSize start + 5) ^ 2 * rate ≤ 1) (parts : IsParts part)
    (single : SingleWave wave part i limit)
    (tends : Tendsto (fun step => (dataDescend rate features (formData features wave part))^[step]
      start) atTop (𝓝 limit)) :
    ∃ rest' error', IsLate features wave (takeOut part i limit.1) other (fun step => residual step -
        contribution (other step) ((dataDescend rate (other step) (residual step))^[step] start))
          rest' gap error' ∧
      ∀ᶠ step in atTop, ∑ j, (rest' step j).trace = ∑ j, (rest step j).trace - 1 := by
  have total_nonneg := totalSize_nonneg start
  have reach_nonneg := (reach_facts total_nonneg).2.1.le
  have gain_pos := orthogonal.mass_pos
  have product := mul_pos gain_pos waves.mass_pos
  obtain ⟨root_nonneg, root_lt⟩ := numbers.root_lt_one total_nonneg rate_pos small
  obtain ⟨shrink_pos, shrink_le⟩ := numbers.shrink_mem total_nonneg rate_pos small
  set reach := reachOf (totalSize start) 5
  set root := rootOf featureMass mass reach rate with root_eq
  have root_sq : root ^ 2 = 1 - shrinkOf featureMass mass reach rate :=
    Real.sq_sqrt (by linarith)
  obtain ⟨few, -, all⟩ := late.exists_small parts waves orthogonal rate_pos single tends
    (show 0 < featureMass * mass / 8 by positivity) univ_mem
  set error' := fun step : ℕ => error step + 3 / 2 * √mass * gap step +
    (root ^ (step - few) * √(5 * (featureMass * mass / 8)) +
      28 / 5 * (reach ^ 3 * slackOf (gap step) (error step) reach)) with error'_eq
  have found : ∀ᶠ step in atTop, ∃ rest' : I → Matrix A A ℂ, IsParts rest' ∧
      ∑ j, (rest' j).trace = ∑ j, (rest step j).trace - 1 ∧
        IsNear features (other step) (formData features wave rest') (residual step -
          contribution (other step) ((dataDescend rate (other step) (residual step))^[step] start))
            (gap step) (error' step) := by
    filter_upwards [late.near, late.slight reach_nonneg, late.inside waves orthogonal numbers
      rate_pos small, all, eventually_ge_atTop few] with step near slight inside won enough
    have fallen := missing_iterate_le near.1 waves orthogonal numbers total_nonneg near.2 slight
      rate_pos small (fun more => by
        rw [← Function.iterate_add_apply]
        exact inside (more + few)) won.1.le le_rfl (step - few)
    rw [← Function.iterate_add_apply, Nat.sub_add_cancel enough] at fallen
    obtain ⟨floor_nonneg, floor_le⟩ := slight.floor_le total_nonneg numbers
    have root_floor := (slack_next_le numbers total_nonneg slight (rest := 0) le_rfl).1
    have power_nonneg : 0 ≤ root ^ (step - few) := pow_nonneg root_nonneg _
    have power_le : (root ^ (step - few)) ^ 2 ≤ 1 :=
      pow_le_one₀ power_nonneg (pow_le_one₀ root_nonneg root_lt.le)
    rw [← root_sq, ← pow_mul, mul_comm 2, pow_mul] at fallen
    have quarter : missing wave (rest step) mass
        ((dataDescend rate (other step) (residual step))^[step] start) ≤ mass / 8 := by
      have := mul_le_mul_of_nonneg_left floor_le (sub_nonneg.mpr power_le)
      refine le_of_mul_le_mul_left ?_ gain_pos
      linarith
    set grown := 28 / 5 * (reach ^ 3 * slackOf (gap step) (error step) reach)
    have grown_nonneg : 0 ≤ grown := (Real.sqrt_nonneg _).trans root_floor
    set begun := root ^ (step - few) * √(5 * (featureMass * mass / 8)) with begun_eq
    have begun_nonneg : 0 ≤ begun := by positivity
    have begun_sq : begun ^ 2 = 5 * ((root ^ (step - few)) ^ 2 * (featureMass * mass / 8)) := by
      rw [begun_eq, mul_pow, Real.sq_sqrt (by positivity)]
      ring
    have won : 5 * (featureMass * missing wave (rest step) mass
        ((dataDescend rate (other step) (residual step))^[step] start)) ≤ (begun + grown) ^ 2 := by
      have square := (Real.sqrt_le_left grown_nonneg).mp root_floor
      have one := mul_le_mul_of_nonneg_right (sub_le_self 1 (sq_nonneg (root ^ (step - few))))
        floor_nonneg
      nlinarith [mul_nonneg begun_nonneg grown_nonneg]
    obtain ⟨j, function, within, nonzero, near'⟩ := near_takeOut near.1 waves orthogonal near.2
      slight.gap_nonneg quarter (add_nonneg begun_nonneg grown_nonneg) won
    exact ⟨takeOut (rest step) j function, near.1.takeOut within nonzero,
      sum_trace_takeOut _ _ nonzero, near'⟩
  obtain ⟨rest', all'⟩ := found.choice
  refine ⟨rest', error', ⟨all'.mono fun step h => ⟨h.1, h.2.2⟩, late.gap_small, ?_, ?_⟩,
    all'.mono fun step h => h.2.1⟩
  · have one := late.gap_small.const_mul (3 / 2 * √mass)
    have two := (tendsto_mul_pow_sub root_nonneg root_lt few).mul_const
      √(5 * (featureMass * mass / 8))
    have three := (late.slack_small reach).const_mul (28 / 5 * reach ^ 3)
    have sum := (late.error_small.add one).add (two.add three)
    rw [mul_zero, zero_mul, mul_zero, add_zero, add_zero] at sum
    refine sum.congr fun step => ?_
    rw [error'_eq]
    ring
  · have h := tendsto_left late.tends_features late.tends
      (late.tends_unit waves orthogonal numbers rate_pos small parts single tends)
    have critical := critical_of_tendsto rate_pos.ne' tends
    rwa [← formData_sub_contribution waves orthogonal single,
      scaled_eq_self critical (single.writes waves orthogonal)]

end Transformer.TwoBases.SelfFound
