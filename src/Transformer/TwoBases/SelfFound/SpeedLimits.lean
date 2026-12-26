module

public import Transformer.TwoBases.SelfFound.SpeedEnd
public import Transformer.TwoBases.SelfFound.SpeedNear

/-!
# Limits of features, residuals, runs and errors

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed. When all units are trained longer and longer, the features and the residual
that a unit gets change with the number of steps. These are the limits that `SpeedLate` needs: a run
of a fixed length (`tendsto_run`) and what a unit has won (`tendsto_errorGain`) go to their limits
with the features and the residual, and tables whose distance goes to zero have the same limit.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate RealInnerProductSpace

variable {A B D : Type*} [Fintype A] [Fintype B] [Fintype D] {features : D → A → ℂ}
  {other : ℕ → D → A → ℂ} {gap : ℕ → ℝ}

/-- What goes to zero after a multiplication with `step` goes to zero. -/
lemma tendsto_of_mul {value : ℕ → ℝ} (nonneg : ∀ᶠ step in atTop, 0 ≤ value step)
    (small : Tendsto (fun step : ℕ => step * value step) atTop (𝓝 0)) :
    Tendsto value atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds small nonneg ?_
  filter_upwards [nonneg, eventually_ge_atTop 1] with step value_nonneg large
  exact le_mul_of_one_le_left value_nonneg (by exact_mod_cast large)

/-- What a unit changes goes to its limit with the features, the residual and the unit. -/
lemma tendsto_errorGain {C : Type*} [Fintype C] {residuals : ℕ → D → B → C → ℂ}
    {residual' : D → B → C → ℂ} {units : ℕ → ProductUnit A B C} {unit' : ProductUnit A B C}
    (one : Tendsto other atTop (𝓝 features)) (two : Tendsto residuals atTop (𝓝 residual'))
    (three : Tendsto units atTop (𝓝 unit')) :
    Tendsto (fun step => errorGain (other step) (residuals step) (units step)) atTop
      (𝓝 (errorGain features residual' unit')) := by
  have all : Tendsto (fun step => (other step, residuals step, units step)) atTop
      (𝓝 (features, residual', unit')) := one.prodMk_nhds (two.prodMk_nhds three)
  have h := ((continuous_errorGain (A := A) (B := B) (C := C) (D := D)).tendsto
    (features, residual', unit')).comp all
  rw [Function.comp_def] at h
  exact h

/-- A run of a fixed length goes to its limit with the features and the residual. -/
lemma tendsto_run {C : Type*} [Fintype C] {residuals : ℕ → D → B → C → ℂ}
    {residual' : D → B → C → ℂ} (one : Tendsto other atTop (𝓝 features))
    (two : Tendsto residuals atTop (𝓝 residual')) (rate : ℝ) (start : ProductUnit A B C)
    (few : ℕ) :
    Tendsto (fun step => (dataDescend rate (other step) (residuals step))^[few] start) atTop
      (𝓝 ((dataDescend rate features residual')^[few] start)) := by
  have both : Tendsto (fun step => (other step, residuals step)) atTop
      (𝓝 (features, residual')) := one.prodMk_nhds two
  have h := ((continuous_iterate_dataDescend (D := D) rate start few).tendsto
    (features, residual')).comp both
  rw [Function.comp_def] at h
  exact h

/-- Tables whose distance goes to zero have the same limit. -/
lemma tendsto_of_norm_tensorOf {C : Type*} [Fintype C] {first second : ℕ → D → B → C → ℂ}
    {end' : D → B → C → ℂ} {distance : ℕ → ℝ} (tends : Tendsto first atTop (𝓝 end'))
    (small : Tendsto distance atTop (𝓝 0))
    (le : ∀ᶠ step in atTop, ‖tensorOf (first step - second step)‖ ≤ distance step) :
    Tendsto second atTop (𝓝 end') := by
  refine tendsto_pi_nhds.mpr fun d => tendsto_pi_nhds.mpr fun b => tendsto_pi_nhds.mpr fun c => ?_
  have own : Tendsto (fun step => first step d b c) atTop (𝓝 (end' d b c)) :=
    tendsto_pi_nhds.mp (tendsto_pi_nhds.mp (tendsto_pi_nhds.mp tends d) b) c
  have apart : Tendsto (fun step => first step d b c - second step d b c) atTop (𝓝 0) := by
    refine squeeze_zero_norm' ?_ small
    filter_upwards [le] with step le
    exact (PiLp.norm_apply_le (tensorOf (first step - second step)) (d, b, c)).trans le
  simpa using own.sub apart

/-- Features whose distance goes to zero converge. -/
lemma tendsto_of_featureSize (small : Tendsto gap atTop (𝓝 0))
    (le : ∀ᶠ step in atTop, featureSize (other step - features) ≤ gap step) :
    Tendsto other atTop (𝓝 features) := by
  refine tendsto_pi_nhds.mpr fun d => tendsto_pi_nhds.mpr fun i => ?_
  rw [tendsto_iff_norm_sub_tendsto_zero]
  refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ small
  filter_upwards [le] with step le
  refine le_trans (Real.le_sqrt_of_sq_le ?_) le
  have one := single_le_sum (f := fun j => ‖(other step - features) d j‖ ^ 2)
    (fun _ _ => sq_nonneg _) (mem_univ i)
  have two := single_le_sum (f := fun d => ∑ j, ‖(other step - features) d j‖ ^ 2)
    (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ d)
  exact one.trans two

end Transformer.TwoBases.SelfFound
