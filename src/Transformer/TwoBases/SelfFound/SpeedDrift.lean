module

public import Transformer.TwoBases.SelfFound.SpeedDecay

/-!
# How far a unit moves after three quarters

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed, for the steps `dataDescend` of `DescentData`.

`drift_le`: once at most a quarter is missing, all later steps together move the three functions by
at most a multiple of the root of what is missing, plus the number of steps times what the features
and the residual are wrong by. The numbers in it do not depend on the features, the residual or the
unit. With exact features and labels the run converges at once from here on.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

/-- How strongly one step moves a unit against what is missing. -/
noncomputable def driftOf (featureMass mass reach rate : ℝ) : ℝ :=
  √(2 * rate) * (1 + √(600 / mass) * reach ^ 3) + 2 * rate * (√(75 / 4 * featureMass) * reach ^ 2)

/-- The factor by which the root of what is missing falls at every step. -/
noncomputable def rootOf (featureMass mass reach rate : ℝ) : ℝ :=
  √(1 - shrinkOf featureMass mass reach rate)

variable {featureMass mass gap error total rate : ℝ}

lemma driftOf_nonneg (rate_pos : 0 < rate) (reach_nonneg : 0 ≤ reachOf total 5) :
    0 ≤ driftOf featureMass mass (reachOf total 5) rate := by
  unfold driftOf
  positivity

lemma LayerNumbers.root_lt_one (numbers : LayerNumbers featureMass mass) (total_nonneg : 0 ≤ total)
    (rate_pos : 0 < rate) (small : 64 * featureMass * (total + 5) ^ 2 * rate ≤ 1) :
    0 ≤ rootOf featureMass mass (reachOf total 5) rate ∧
      rootOf featureMass mass (reachOf total 5) rate < 1 := by
  obtain ⟨shrink_pos, -⟩ := numbers.shrink_mem total_nonneg rate_pos small
  refine ⟨Real.sqrt_nonneg _, ?_⟩
  rw [rootOf, Real.sqrt_lt' one_pos]
  linarith

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features other : D → A → ℂ}
  {residual : D → B → A → ℂ} {unit : ProductUnit A B A}

omit [DecidableEq A] in
/-- No unit wins more than all. -/
lemma missing_nonneg (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (unit : ProductUnit A B A) : 0 ≤ missing wave part mass unit := by
  have h := (abs_le.mp (abs_correlation_form_le parts waves unit)).2
  have square := sq_nonneg (volume3 unit - √mass)
  have root_sq := Real.sq_sqrt waves.mass_pos.le
  have own : √mass * (size unit.1 * size unit.2.1 * size unit.2.2) = √mass * volume3 unit := rfl
  rw [missing]
  nlinarith

omit [Fintype D] [DecidableEq A] in
/-- The length of the weights of a unit. -/
lemma norm_weights (unit : ProductUnit A B A) :
    ‖(unitOf (A := A) (B := B) (C := A)).symm unit‖ = √(lengthSq (vectorsOf unit)) := by
  rw [← Real.sqrt_sq (norm_nonneg (unitOf.symm unit)), norm_sq_eq_lengthSq,
    ContinuousLinearEquiv.apply_symm_apply]

variable (parts : IsParts part) (waves : IsOrthogonal wave mass)
  (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
  (numbers : LayerNumbers featureMass mass) (total_nonneg : 0 ≤ total)
  (near : IsNear features other (formData features wave part) residual gap error)
  (slight : IsSlight gap error (reachOf total 5)) (rate_pos : 0 < rate)
  (small : 64 * featureMass * (total + 5) ^ 2 * rate ≤ 1)

include parts waves orthogonal numbers total_nonneg near slight rate_pos small

/-- **One step is short** against what is missing. -/
lemma step_length_le (inside : Within (reachOf total 5) (vectorsOf unit)) {left : ℝ}
    (left_nonneg : 0 ≤ left) (missing_le : featureMass * missing wave part mass unit ≤
      left ^ 2 + floorOf mass gap error (reachOf total 5)) :
    ‖unitOf.symm (dataDescend rate other residual unit) - unitOf.symm unit‖ ≤
      driftOf featureMass mass (reachOf total 5) rate *
        (left + slackOf gap error (reachOf total 5)) := by
  obtain ⟨-, positive, -⟩ := reach_facts total_nonneg
  have gain_pos := orthogonal.mass_pos
  have mass_pos := waves.mass_pos
  have step := missing_step_le parts waves orthogonal numbers total_nonneg near slight rate_pos
    small inside
  have shift := gradient_shift_le parts waves orthogonal numbers total_nonneg near slight inside
  have later := mul_nonneg gain_pos.le
    (missing_nonneg parts waves (dataDescend rate other residual unit))
  have slack_nonneg : 0 ≤ slackOf gap error (reachOf total 5) :=
    add_nonneg slight.error_nonneg (mul_nonneg slight.gap_nonneg (by positivity))
  set reach := reachOf total 5
  set slack := slackOf gap error reach
  set exact_gradient := dataGradient features (formData features wave part) unit
  set gradient := dataGradient other residual unit
  set wrong := √(75 / 4 * featureMass) * reach ^ 2 * slack with wrong_eq
  have wrong_nonneg : 0 ≤ wrong := by positivity
  have wrong_sq : wrong ^ 2 = 75 / 4 * featureMass * (reach ^ 2 * slack) ^ 2 := by
    rw [wrong_eq, mul_assoc, mul_pow, Real.sq_sqrt (by positivity)]
  set lowest := √(600 / mass) * reach ^ 3 * slack with lowest_eq
  have lowest_nonneg : 0 ≤ lowest := by positivity
  have lowest_sq : lowest ^ 2 = floorOf mass gap error reach := by
    rw [lowest_eq, mul_assoc, mul_pow, Real.sq_sqrt (by positivity), floorOf]
    ring
  rw [← lowest_sq] at missing_le
  rw [← wrong_sq] at step shift
  have moved : unitOf.symm (dataDescend rate other residual unit) - unitOf.symm unit =
      -(rate • unitOf.symm gradient) := by
    rw [dataDescend, map_sub, map_smul]
    abel
  have far : rate * ‖(unitOf (A := A) (B := B) (C := A)).symm exact_gradient‖ ≤
      √(2 * rate) * (left + lowest) + rate * wrong := by
    refine le_of_abs_le (abs_le_of_sq_le_sq ?_ (by positivity))
    rw [mul_pow, norm_weights, Real.sq_sqrt (lengthSq_nonneg _), add_sq, mul_pow (√(2 * rate)),
      Real.sq_sqrt (by positivity)]
    have cross : 0 ≤ 2 * (√(2 * rate) * (left + lowest)) * (rate * wrong) := by positivity
    have both := mul_nonneg (mul_nonneg rate_pos.le left_nonneg) lowest_nonneg
    have scaled := mul_le_mul_of_nonneg_left
      (show rate / 2 * lengthSq (vectorsOf exact_gradient) ≤
        left ^ 2 + lowest ^ 2 + rate / 2 * wrong ^ 2 by linarith)
      (show 0 ≤ 2 * rate by positivity)
    nlinarith
  have near_gradient : ‖(unitOf (A := A) (B := B) (C := A)).symm gradient -
      unitOf.symm exact_gradient‖ ≤ wrong := by
    rw [norm_sub_rev, ← map_sub, norm_weights]
    exact Real.sqrt_le_iff.mpr ⟨wrong_nonneg, shift⟩
  have triangle := norm_le_insert' ((unitOf (A := A) (B := B) (C := A)).symm gradient)
    (unitOf.symm exact_gradient)
  have reached : rate * ‖(unitOf (A := A) (B := B) (C := A)).symm gradient‖ ≤
      rate * ‖(unitOf (A := A) (B := B) (C := A)).symm exact_gradient‖ + rate * wrong := by
    rw [← mul_add]
    exact mul_le_mul_of_nonneg_left (triangle.trans (by linarith)) rate_pos.le
  rw [moved, norm_neg, norm_smul, Real.norm_of_nonneg rate_pos.le]
  refine (reached.trans (add_le_add_left far _)).trans ?_
  have extra_one : 0 ≤ √(2 * rate) * slack := by positivity
  have extra_two : 0 ≤ √(2 * rate) * (√(600 / mass) * reach ^ 3) * left := by positivity
  have extra_three : 0 ≤ 2 * rate * (√(75 / 4 * featureMass) * reach ^ 2) * left := by positivity
  rw [driftOf, wrong_eq, lowest_eq]
  linarith

/-- **From three quarters on a unit hardly moves any more.** -/
theorem drift_le (inside : ∀ step, Within (reachOf total 5)
      (vectorsOf ((dataDescend rate other residual)^[step] unit)))
    {first : ℝ} (first_nonneg : 0 ≤ first) (first_ge : featureMass * missing wave part mass unit ≤
      first ^ 2) (first_le : first ^ 2 ≤ featureMass * mass / 8) (step : ℕ) :
    ‖unitOf.symm ((dataDescend rate other residual)^[step] unit) - unitOf.symm unit‖ ≤
      driftOf featureMass mass (reachOf total 5) rate *
        (first / (1 - rootOf featureMass mass (reachOf total 5) rate) +
          step * slackOf gap error (reachOf total 5)) := by
  obtain ⟨root_nonneg, root_lt⟩ := numbers.root_lt_one total_nonneg rate_pos small
  obtain ⟨shrink_pos, shrink_le⟩ := numbers.shrink_mem total_nonneg rate_pos small
  obtain ⟨floor_nonneg, -⟩ := slight.floor_le total_nonneg numbers
  obtain ⟨-, positive, -⟩ := reach_facts total_nonneg
  have drift_nonneg := driftOf_nonneg (featureMass := featureMass) (mass := mass) rate_pos
    positive.le
  set root := rootOf featureMass mass (reachOf total 5) rate with root_eq
  have root_sq : root ^ 2 = 1 - shrinkOf featureMass mass (reachOf total 5) rate :=
    Real.sq_sqrt (by linarith)
  have rest_pos : 0 < 1 - root := by linarith
  have all : ‖unitOf.symm ((dataDescend rate other residual)^[step] unit) - unitOf.symm unit‖ ≤
      driftOf featureMass mass (reachOf total 5) rate *
        (first * ((1 - root ^ step) / (1 - root)) +
          step * slackOf gap error (reachOf total 5)) := by
    induction step with
    | zero => simp
    | succ step ih =>
      have fallen := missing_iterate_le parts waves orthogonal numbers total_nonneg near slight
        rate_pos small inside first_ge first_le step
      rw [← root_sq, ← pow_mul, mul_comm 2 step, pow_mul] at fallen
      have next := step_length_le parts waves orthogonal numbers total_nonneg near slight rate_pos
        small (inside step) (left := root ^ step * first) (by positivity) (by
          have := mul_nonneg (sq_nonneg (root ^ step)) floor_nonneg
          rw [mul_pow]
          linarith)
      rw [Function.iterate_succ_apply' (dataDescend rate other residual)]
      refine (norm_sub_le_norm_sub_add_norm_sub _ (unitOf.symm
        ((dataDescend rate other residual)^[step] unit)) _).trans ((add_le_add next ih).trans_eq ?_)
      rw [← mul_add]
      congr 1
      push_cast
      field_simp
      ring
  refine all.trans (mul_le_mul_of_nonneg_left (add_le_add_left ?_ _) drift_nonneg)
  rw [mul_div_assoc']
  refine div_le_div_of_nonneg_right ?_ rest_pos.le
  exact mul_le_of_le_one_right first_nonneg (by linarith [pow_nonneg root_nonneg step])

end Transformer.TwoBases.SelfFound
