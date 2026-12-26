module

public import Transformer.TwoBases.SelfFound.DescentLayer
public import Transformer.TwoBases.SelfFound.SpeedCount

/-!
# A count of steps after which a layer is right, for a run that can be watched

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed, for the layers of `DescentLayer` with `descendFor`.

`EnoughSteps` is a condition on the actual run of a layer. For every unit there is a step, its
crossing, at which the squared error of the layer is a fixed amount below what it was before the
unit was added, more than three quarters of what one unit can win. The comparison is with the
weights of the unit at zero, not with its start: from there the error may fall as far while nothing
is won (`blindFirst_falls` of `SpeedBlindSecond`). After the crossing the unit takes a number of
steps that is written down in the sizes of the starts and the rates. Both parts can be read off
from the run and its start.

`leftOnData_near`: then the layer leaves less than `growthOf reach ^ width` times the small number
that it began with. No condition on the waves, on which characters are found or on the differences
of the sizes is needed.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

variable {featureMass mass total : ℝ} {width : ℕ}

/-- The run of unit `j` on what the units before it, which have stopped, leave. -/
noncomputable def stoppedRun {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]
    (features : D → A → ℂ) (labels : D → B → C → ℂ) (number stop : Fin width → ℕ)
    (start : Fin width → ProductUnit A B C) (j : Fin width) (step : ℕ) : ProductUnit A B C :=
  (dataDescend (1 / ((number j : ℝ) + 1)) features
    (leftOnData features labels (descendFor number stop start) j.castSucc))^[step] (start j)

/-- **Every unit of the layer has had enough steps.** `gain` is `1` in the first layer of
`a / b + c` and `96` in the second, `mass` is `96` and `97`, and `total` bounds the sums of the
three squared sizes of the starts. -/
structure EnoughSteps {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]
    (gain mass total : ℝ) (features : D → A → ℂ) (labels : D → B → C → ℂ)
    (number crossing stop : Fin width → ℕ) (start : Fin width → ProductUnit A B C) : Prop where
  /-- No start is larger than `total`. -/
  start_le : ∀ j, totalSize (start j) ≤ total
  /-- Every rate is small against the start of its unit. -/
  small : ∀ j, 64 * gain * (totalSize (start j) + 5) ^ 2 ≤ number j + 1
  /-- At its crossing the error of the layer with the unit is `2 / 5` of `gain * mass` or more below
  the error of the layer without it, that is with the weights of this unit at zero. -/
  crossed : ∀ j, dataError features
      (leftOnData features labels (descendFor number stop start) j.castSucc)
      (stoppedRun features labels number stop start j (crossing j)) + 2 / 5 * (gain * mass) ≤
    dataError features (leftOnData features labels (descendFor number stop start) j.castSucc) 0
  /-- After it every unit takes this many steps, or more. -/
  enough : ∀ j, 600 * (totalSize (start j) + 5) * (total + 5) * (number j + 1) ≤
    gain * ((stop j : ℝ) - (crossing j : ℝ))

/-- A unit without weights has the whole residual for its error. -/
lemma dataError_zero {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]
    (features : D → A → ℂ) (residual : D → B → C → ℂ) :
    dataError features residual 0 = 1 / 2 * ‖tensorOf residual‖ ^ 2 := by
  rw [norm_tensorOf_sq, dataError]
  simp [contribution]

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features other : D → A → ℂ}
  {residual labels : D → B → A → ℂ} {unit : ProductUnit A B A}
  {gap error : ℝ} {number crossing stop : Fin width → ℕ} {start : Fin width → ProductUnit A B A}

/-- **One unit with enough steps** hands on a residual that is near an exact one. -/
lemma EnoughSteps.next
    (enough : EnoughSteps featureMass mass total other labels number crossing stop start)
    (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (numbers : LayerNumbers featureMass mass) (total_nonneg : 0 ≤ total) (j : Fin width)
    (near : IsNear features other (formData features wave part)
      (leftOnData other labels (descendFor number stop start) j.castSucc) gap error)
    (slight : IsSlight gap error (reachOf total 5)) :
    ∃ i function error', part i *ᵥ function = function ∧ function ≠ 0 ∧ 0 ≤ error' ∧
      IsNear features other (formData features wave (takeOut part i function))
        (leftOnData other labels (descendFor number stop start) j.succ) gap error' ∧
      slackOf gap error' (reachOf total 5) + 1 / growthOf (reachOf total 5) ^ 196 ≤
        growthOf (reachOf total 5) *
          (slackOf gap error (reachOf total 5) + 1 / growthOf (reachOf total 5) ^ 196) := by
  have number_pos : 0 < (number j : ℝ) + 1 := by positivity
  have rate_pos : 0 < 1 / ((number j : ℝ) + 1) := by positivity
  have own_nonneg := totalSize_nonneg (start j)
  set own := totalSize (start j)
  have own_le : own ≤ total := enough.start_le j
  have small : 64 * featureMass * (own + 5) ^ 2 * (1 / ((number j : ℝ) + 1)) ≤ 1 := by
    rw [mul_one_div]
    exact div_le_one_of_le₀ (enough.small j) number_pos.le
  have gain_pos := orthogonal.mass_pos
  have growth_pos : 0 < growthOf (reachOf total 5) := by linarith [(growth_facts total_nonneg).1]
  set residual := leftOnData other labels (descendFor number stop start) j.castSucc
  set rate := 1 / ((number j : ℝ) + 1)
  set rest := 1 / growthOf (reachOf total 5) ^ 196
  have rest_nonneg : 0 ≤ rest := by positivity
  have reach_le : reachOf own 5 ^ 3 ≤ reachOf total 5 ^ 3 :=
    pow_le_pow_left₀ (Real.sqrt_nonneg _) (Real.sqrt_le_sqrt (by linarith)) 3
  have slack_nonneg : 0 ≤ slackOf gap error (reachOf own 5) :=
    add_nonneg slight.error_nonneg (mul_nonneg slight.gap_nonneg
      (pow_nonneg (Real.sqrt_nonneg _) 3))
  have slack_le : slackOf gap error (reachOf own 5) ≤ slackOf gap error (reachOf total 5) :=
    add_le_add le_rfl (mul_le_mul_of_nonneg_left reach_le slight.gap_nonneg)
  have slacker : slackOf gap error (reachOf own 5) * reachOf own 5 ^ 3 ≤
      slackOf gap error (reachOf total 5) * reachOf total 5 ^ 3 :=
    mul_le_mul slack_le reach_le (pow_nonneg (Real.sqrt_nonneg _) 3) (slack_nonneg.trans slack_le)
  have slight_own : IsSlight gap error (reachOf own 5) :=
    ⟨slight.gap_nonneg, slight.error_nonneg, slacker.trans slight.small⟩
  obtain ⟨low, bound, strength, bounded, low_ge, bound_le, strength_le⟩ :=
    near_bounds parts waves orthogonal numbers own_nonneg near slight_own
  have inside (step : ℕ) := (dataDescend_stays bounded (margin := 5) (by norm_num) gain_pos
    (Real.sqrt_nonneg mass) (by
      rw [Real.sq_sqrt waves.mass_pos.le]
      linarith [numbers.mass_le]) low_ge bound_le strength_le (le_refl (totalSize (start j)))
        rate_pos small step).1
  have late : crossing j ≤ stop j := by
    have h := enough.enough j
    have positive : 0 ≤ 600 * (own + 5) * (total + 5) * ((number j : ℝ) + 1) := by positivity
    have := nonneg_of_mul_nonneg_right (positive.trans h) gain_pos
    exact_mod_cast sub_nonneg.mp this
  have crossed : missing wave part mass ((dataDescend rate other residual)^[crossing j] (start j)) ≤
      mass / 8 := by
    refine missing_le_of_fall parts waves orthogonal numbers own_nonneg near slight_own ?_
    have h := enough.crossed j
    rw [dataError_zero] at h
    exact le_sub_iff_add_le.mpr h
  have fallen := missing_iterate_le parts waves orthogonal numbers own_nonneg near slight_own
    rate_pos small (fun step => by
      rw [← Function.iterate_add_apply]
      exact inside (step + crossing j)) (first := featureMass * mass / 8) (by
        have := mul_le_mul_of_nonneg_left crossed gain_pos.le
        linarith) le_rfl (stop j - crossing j)
  rw [← Function.iterate_add_apply, Nat.sub_add_cancel late] at fallen
  obtain ⟨shrink_pos, shrink_le⟩ := numbers.shrink_mem own_nonneg rate_pos small
  obtain ⟨floor_nonneg, floor_le⟩ := slight_own.floor_le own_nonneg numbers
  have few := shrink_pow_le numbers own_nonneg total_nonneg (enough.small j)
    (steps := stop j - crossing j) (by
    rw [Nat.cast_sub late]
    exact enough.enough j)
  have root_floor := (slack_next_le numbers own_nonneg slight_own rest_nonneg).1
  have next := (slack_next_le numbers total_nonneg slight rest_nonneg).2
  set left := (1 - shrinkOf featureMass mass (reachOf own 5) rate) ^ (stop j - crossing j)
  have left_nonneg : 0 ≤ left := pow_nonneg (by linarith) _
  have left_le : left ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  have quarter : missing wave part mass ((dataDescend rate other residual)^[stop j] (start j)) ≤
      mass / 8 := by
    have := mul_le_mul_of_nonneg_left floor_le (sub_nonneg.mpr left_le)
    refine le_of_mul_le_mul_left ?_ gain_pos
    linarith
  set grown := 28 / 5 * (reachOf own 5 ^ 3 * slackOf gap error (reachOf own 5))
  have grown_nonneg : 0 ≤ grown := (Real.sqrt_nonneg _).trans root_floor
  have grown_le : grown ≤ 28 / 5 * (reachOf total 5 ^ 3 * slackOf gap error (reachOf total 5)) :=
    mul_le_mul_of_nonneg_left (by simpa only [mul_comm] using slacker) (by norm_num)
  have won : 5 * (featureMass * missing wave part mass
      ((dataDescend rate other residual)^[stop j] (start j))) ≤ (rest + grown) ^ 2 := by
    have square := (Real.sqrt_le_left grown_nonneg).mp root_floor
    have one := mul_le_mul_of_nonneg_right (sub_le_self 1 left_nonneg) floor_nonneg
    nlinarith [mul_nonneg rest_nonneg grown_nonneg]
  obtain ⟨i, function, within, nonzero, near'⟩ := near_takeOut parts waves orthogonal near
    slight.gap_nonneg quarter (add_nonneg rest_nonneg grown_nonneg) won
  exact ⟨i, function, _, within, nonzero, (norm_nonneg _).trans (near'.residual.trans (by gcongr)),
    ⟨near'.features, near'.residual.trans (by gcongr)⟩, next⟩

end Transformer.TwoBases.SelfFound
