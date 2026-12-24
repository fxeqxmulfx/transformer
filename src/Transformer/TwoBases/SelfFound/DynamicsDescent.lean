module

public import Transformer.TwoBases.SelfFound.DynamicsDrift
public import Transformer.TwoBases.SelfFound.DynamicsTrapped

/-!
# Gradient descent on one unit, in coordinates

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

* `run_stays`: a run from a ball stays in a compact region. A step moves the difference of two
  squared sizes by at most twice the rate times the fall of the loss, and the loss can fall only by
  a bounded amount in all.
* `descent_settles`: for a small rate almost every run from a ball converges. The limit is empty or
  settled on one place, and its loss is no higher than at the start. Without decay the limit is not
  empty when the first two functions start with squared sizes at least `gap` apart: the difference
  cannot be used up.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter MeasureTheory
open scoped Topology
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] {gain decay : ℝ}

/-- The loss is never below `-gain ^ 2 / 2`. -/
lemma modeLoss_ge (gain_nonneg : 0 ≤ gain) (decay_nonneg : 0 ≤ decay)
    (weights : RoleWeights mode) : -(gain ^ 2 / 2) ≤ modeLoss gain decay weights := by
  refine le_trans ?_ (meanSize_le_modeLoss gain_nonneg decay_nonneg weights)
  nlinarith [sq_nonneg (meanSize weights ^ 3 - gain),
    mul_nonneg decay_nonneg (sq_nonneg (meanSize weights))]

/-- How the difference of two sizes moves in a step that lowers the loss: what it gains is paid for
by the loss. -/
lemma abs_sub_step {rate slope before after lossBefore lossAfter factor : ℝ}
    (rate_pos : 0 < rate) (factor_le : |factor| ≤ 1)
    (moves : |after - factor * before| ≤ rate ^ 2 * slope)
    (lowers : lossAfter ≤ lossBefore - rate / 2 * slope) :
    |after| + 2 * rate * lossAfter ≤ |before| + 2 * rate * lossBefore := by
  have h1 : |after| ≤ |factor * before| + rate ^ 2 * slope := by
    have := abs_sub_abs_le_abs_sub after (factor * before)
    linarith
  have h2 : |factor * before| ≤ |before| := by
    rw [abs_mul]
    exact mul_le_of_le_one_left (abs_nonneg _) factor_le
  nlinarith [mul_le_mul_of_nonneg_left lowers rate_pos.le]

/-- **A run from a ball stays in a compact region**, and the differences of its sizes hardly move.
-/
lemma run_stays [DecidableEq mode] (gain_nonneg : 0 ≤ gain) (decay_nonneg : 0 ≤ decay)
    {level width rate : ℝ} (rate_pos : 0 < rate) (rate_decay : rate * decay ≤ 1)
    (rate_level : rate * (2 * level + gain ^ 2) ≤ 1)
    (lowers : ∀ weights ∈ (balancedRegion gain decay level (width + 1) : Set (RoleWeights mode)),
      modeLoss gain decay (gradientStep (modeLoss gain decay) rate weights) ≤
        modeLoss gain decay weights -
          rate / 2 * ‖gradient (modeLoss gain decay) weights‖ ^ 2)
    {start : RoleWeights mode} (low : modeLoss gain decay start ≤ level)
    (even : ∀ role other, |roleSquare start role - roleSquare start other| ≤ width) (step : ℕ) :
    (gradientStep (modeLoss gain decay) rate)^[step] start ∈
        balancedRegion gain decay level (width + 1) ∧
      modeLoss gain decay ((gradientStep (modeLoss gain decay) rate)^[step] start) ≤
        modeLoss gain decay start ∧
      ∀ role other, |roleSquare ((gradientStep (modeLoss gain decay) rate)^[step] start) role -
          roleSquare ((gradientStep (modeLoss gain decay) rate)^[step] start) other| +
          2 * rate * modeLoss gain decay ((gradientStep (modeLoss gain decay) rate)^[step] start) ≤
        |roleSquare start role - roleSquare start other| +
          2 * rate * modeLoss gain decay start := by
  have hregion : ∀ weights : RoleWeights mode,
      modeLoss gain decay weights ≤ modeLoss gain decay start →
      (∀ role other, |roleSquare weights role - roleSquare weights other| +
        2 * rate * modeLoss gain decay weights ≤
        |roleSquare start role - roleSquare start other| +
          2 * rate * modeLoss gain decay start) →
      weights ∈ balancedRegion gain decay level (width + 1) := fun weights h1 h2 =>
    ⟨h1.trans low, fun role other => by
      have h3 := modeLoss_ge gain_nonneg decay_nonneg weights
      have h4 := h2 role other
      have h5 := even role other
      nlinarith [mul_le_mul_of_nonneg_left h3 rate_pos.le,
        mul_le_mul_of_nonneg_left low rate_pos.le]⟩
  induction step with
  | zero => exact ⟨hregion start le_rfl fun _ _ => le_rfl, le_rfl, fun _ _ => le_rfl⟩
  | succ step ih =>
    obtain ⟨hmem, hle, heven⟩ := ih
    rw [Function.iterate_succ_apply']
    set weights := (gradientStep (modeLoss gain decay) rate)^[step] start
    have hstep := lowers weights hmem
    have hle' : modeLoss gain decay (gradientStep (modeLoss gain decay) rate weights) ≤
        modeLoss gain decay start := by
      nlinarith [mul_nonneg rate_pos.le (sq_nonneg ‖gradient (modeLoss gain decay) weights‖)]
    have heven' : ∀ role other,
        |roleSquare (gradientStep (modeLoss gain decay) rate weights) role -
          roleSquare (gradientStep (modeLoss gain decay) rate weights) other| +
          2 * rate * modeLoss gain decay (gradientStep (modeLoss gain decay) rate weights) ≤
        |roleSquare start role - roleSquare start other| + 2 * rate * modeLoss gain decay start :=
      fun role other => (abs_sub_step rate_pos (abs_le.2 ⟨by linarith,
        by nlinarith [mul_nonneg rate_pos.le decay_nonneg]⟩)
        (sub_roleSquare_gradientStep rate weights role other) hstep).trans (heven role other)
    exact ⟨hregion _ hle' heven', hle', heven'⟩

/-- **Gradient descent on one unit settles on one place or empties the unit**, for every small rate
and from almost every start in a ball. The largest rate depends on the radius of the ball and on
`gap`. -/
theorem descent_settles [DecidableEq mode] (gain_pos : 0 < gain) (decay_nonneg : 0 ≤ decay)
    (generic : 256 * decay ^ 3 ≠ 27 * gain ^ 4) (radius : ℝ) {gap : ℝ} (gap_pos : 0 < gap) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
      ∀ᵐ start : RoleWeights mode, ‖start‖ ≤ radius → ∃ limit,
        Tendsto (fun step => (gradientStep (modeLoss gain decay) rate)^[step] start) atTop
          (𝓝 limit) ∧
        modeLoss gain decay limit ≤ modeLoss gain decay start ∧
        (limit = 0 ∨ ∃ place amount, SettledOn gain decay limit place amount) ∧
        (decay = 0 → gap ≤ |roleSquare start 0 - roleSquare start 1| → limit ≠ 0) := by
  have hcontinuous : Continuous (modeLoss (mode := mode) gain decay) :=
    ((analyticOnNhd_modeLoss gain decay).contDiff (n := 1)).continuous
  obtain ⟨level, hlevel⟩ := (isCompact_closedBall (0 : RoleWeights mode)
    radius).exists_bound_of_continuousOn hcontinuous.continuousOn
  obtain ⟨largest, hlargest, hrate⟩ := exists_rate_of_isCompact
    (analyticOnNhd_modeLoss (mode := mode) gain decay)
    (isCompact_balancedRegion gain_pos.le decay_nonneg |level| (radius ^ 2 + 1))
  refine ⟨min largest (min (1 / (2 * |level| + gain ^ 2 + decay + 1)) (gap / (2 * |level| + 1))),
    by positivity, fun rate hrate0 hsmall => ?_⟩
  have h1 := hsmall.trans_le (min_le_left _ _)
  have h2 := hsmall.trans_le ((min_le_right _ _).trans (min_le_left _ _))
  have h3 := hsmall.trans_le ((min_le_right _ _).trans (min_le_right _ _))
  rw [lt_div_iff₀ (by positivity)] at h2 h3
  have hlevel0 := mul_nonneg hrate0.le (abs_nonneg level)
  have hgain0 := mul_nonneg hrate0.le (sq_nonneg gain)
  have hdecay0 := mul_nonneg hrate0.le decay_nonneg
  obtain ⟨hlowers, hsettles⟩ := hrate rate hrate0 h1
  filter_upwards [hsettles] with start hstart hball
  have hstartlevel : |modeLoss gain decay start| ≤ |level| :=
    (hlevel start (by simpa using hball)).trans (le_abs_self _)
  have heven : ∀ role other, |roleSquare start role - roleSquare start other| ≤ radius ^ 2 := by
    have hall : ∀ role, roleSquare start role ≤ radius ^ 2 := fun role => by
      have hnorm : ‖start‖ ^ 2 ≤ radius ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hball 2
      rw [norm_sq_eq_roleSquare] at hnorm
      have h0 := roleSquare_nonneg start 0
      have h1 := roleSquare_nonneg start 1
      have h2 := roleSquare_nonneg start 2
      fin_cases role <;> simp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk] <;> linarith
    exact fun role other => abs_le.2 ⟨by linarith [hall other, roleSquare_nonneg start role],
      by linarith [hall role, roleSquare_nonneg start other]⟩
  have hrun := run_stays gain_pos.le decay_nonneg hrate0 (by nlinarith) (by nlinarith) hlowers
    ((le_abs_self _).trans hstartlevel) heven
  obtain ⟨limit, -, hlimit, hcritical, hle, hsaddle⟩ := hstart fun step => (hrun step).1
  refine ⟨limit, hlimit, hle, ?_, fun hdecay hgap hzero => ?_⟩
  · rcases critical_cases gain_pos decay_nonneg generic hcritical with h | h | h
    · exact Or.inl h
    · exact Or.inr h
    · exact absurd h hsaddle
  · subst hdecay hzero
    have hback : ∀ step, |roleSquare start 0 - roleSquare start 1| - 2 * rate *
        modeLoss gain 0 start ≤
        |roleSquare ((gradientStep (modeLoss gain 0) rate)^[step] start) 0 -
          roleSquare ((gradientStep (modeLoss gain 0) rate)^[step] start) 1| -
          2 * rate * modeLoss gain 0 ((gradientStep (modeLoss gain 0) rate)^[step] start) := by
      intro step
      induction step with
      | zero => exact le_rfl
      | succ step ih =>
        refine ih.trans ?_
        rw [Function.iterate_succ_apply']
        set weights := (gradientStep (modeLoss gain 0) rate)^[step] start
        have hstep := hlowers weights (hrun step).1
        have hmove := sub_roleSquare_gradientStep (decay := 0) (gain := gain) rate weights 0 1
        rw [mul_zero, sub_zero, one_mul, abs_sub_comm] at hmove
        have hback := (abs_sub_abs_le_abs_sub _ _).trans hmove
        nlinarith [mul_le_mul_of_nonneg_left hstep hrate0.le]
    have hlim : Tendsto (fun weights : RoleWeights mode =>
        |roleSquare weights 0 - roleSquare weights 1| - 2 * rate * modeLoss gain 0 weights)
        (𝓝 0) (𝓝 (|roleSquare (0 : RoleWeights mode) 0 - roleSquare (0 : RoleWeights mode) 1| -
          2 * rate * modeLoss gain 0 (0 : RoleWeights mode))) :=
      ((((continuous_roleSquare 0).sub (continuous_roleSquare 1)).abs).sub
        (continuous_const.mul hcontinuous)).tendsto 0
    have hfinal := ge_of_tendsto (hlim.comp hlimit) (Eventually.of_forall hback)
    rw [modeLoss_zero] at hfinal
    simp only [roleSquare, PiLp.zero_apply, norm_zero, sub_self, abs_zero, mul_zero] at hfinal
    have := (le_abs_self _).trans hstartlevel
    simp only [roleSquare] at hgap
    nlinarith [mul_le_mul_of_nonneg_left this hrate0.le]

example := descent_settles (mode := Fin 2) one_pos le_rfl (by norm_num) 1 (gap := 1 / 4)
  (by norm_num)

end Transformer.TwoBases.SelfFound
