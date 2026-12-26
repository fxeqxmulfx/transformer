module

public import Transformer.TwoBases.SelfFound.SpeedCrossing

/-!
# From three quarters on what is missing falls by a fixed share in every step

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed, for the steps `dataDescend` of `DescentData`.

`missing_iterate_le`: once at most a quarter is missing, what is missing falls at every step by the
share `shrinkOf`, which is `rate * featureMass * mass / (64 * reach ^ 2)`, down to a floor that the
wrong parts of the features and of the residual set. With exact features and labels the floor is
zero. The number `first` bounds what is missing at the start of the count.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

/-- The share of what is missing that one step takes. -/
noncomputable def shrinkOf (featureMass mass reach rate : ℝ) : ℝ :=
  rate * (featureMass * mass) / (64 * reach ^ 2)

/-- What a unit with slightly wrong features and labels cannot win. -/
noncomputable def floorOf (mass gap error reach : ℝ) : ℝ :=
  600 * (reach ^ 3 * slackOf gap error reach) ^ 2 / mass

variable {featureMass mass gap error total rate : ℝ}

lemma LayerNumbers.shrink_mem (numbers : LayerNumbers featureMass mass) (total_nonneg : 0 ≤ total)
    (rate_pos : 0 < rate) (small : 64 * featureMass * (total + 5) ^ 2 * rate ≤ 1) :
    0 < shrinkOf featureMass mass (reachOf total 5) rate ∧
      shrinkOf featureMass mass (reachOf total 5) rate ≤ 1 := by
  obtain ⟨square, positive, -⟩ := reach_facts total_nonneg
  have gain_pos : 0 < featureMass := by linarith [numbers.one_le]
  have mass_pos : 0 < mass := by linarith [numbers.mass_ge]
  refine ⟨by unfold shrinkOf; positivity, ?_⟩
  rw [shrinkOf, div_le_one (by positivity), square]
  have one := mul_le_mul_of_nonneg_left numbers.mass_le (mul_pos rate_pos gain_pos).le
  have two : 25 ≤ (total + 5) ^ 2 := by nlinarith
  have three := mul_le_mul_of_nonneg_left two (mul_pos rate_pos gain_pos).le
  linarith

lemma IsSlight.floor_le (slight : IsSlight gap error (reachOf total 5)) (total_nonneg : 0 ≤ total)
    (numbers : LayerNumbers featureMass mass) :
    0 ≤ floorOf mass gap error (reachOf total 5) ∧
      floorOf mass gap error (reachOf total 5) ≤ featureMass * mass / 8 := by
  obtain ⟨-, positive, -⟩ := reach_facts total_nonneg
  have mass_pos : 0 < mass := by linarith [numbers.mass_ge]
  have slack_nonneg : 0 ≤ slackOf gap error (reachOf total 5) :=
    add_nonneg slight.error_nonneg (mul_nonneg slight.gap_nonneg (by positivity))
  refine ⟨by unfold floorOf; positivity, ?_⟩
  have one : (reachOf total 5 ^ 3 * slackOf gap error (reachOf total 5)) ^ 2 ≤ 1 := by
    rw [mul_comm]
    exact pow_le_one₀ (by positivity) slight.small
  rw [floorOf, div_le_iff₀ mass_pos]
  have two := mul_le_mul numbers.mass_ge numbers.mass_ge (by norm_num) mass_pos.le
  have three := mul_le_mul_of_nonneg_right numbers.one_le (mul_pos mass_pos mass_pos).le
  linarith

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features other : D → A → ℂ}
  {residual : D → B → A → ℂ} {unit : ProductUnit A B A}

variable (parts : IsParts part) (waves : IsOrthogonal wave mass)
  (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
  (numbers : LayerNumbers featureMass mass) (total_nonneg : 0 ≤ total)
  (near : IsNear features other (formData features wave part) residual gap error)
  (slight : IsSlight gap error (reachOf total 5)) (rate_pos : 0 < rate)
  (small : 64 * featureMass * (total + 5) ^ 2 * rate ≤ 1)

include parts waves orthogonal numbers total_nonneg near slight rate_pos small

/-- **What one step of the actual training does to what is missing.** -/
lemma missing_step_le (inside : Within (reachOf total 5) (vectorsOf unit)) :
    featureMass * missing wave part mass (dataDescend rate other residual unit) ≤
      featureMass * missing wave part mass unit - rate / 2 *
        lengthSq (vectorsOf (dataGradient features (formData features wave part) unit)) +
          rate / 2 * (75 / 4 * featureMass *
            (reachOf total 5 ^ 2 * slackOf gap error (reachOf total 5)) ^ 2) := by
  have gain_pos := orthogonal.mass_pos
  have root_nonneg := Real.sqrt_nonneg mass
  have gain_sq := Real.sq_sqrt gain_pos.le
  have root_sq : √mass ^ 2 ≤ 5 ^ 3 := by
    rw [Real.sq_sqrt waves.mass_pos.le]
    linarith [numbers.mass_le]
  have cube_nonneg : 27 * (0 : ℝ) ^ 2 ≤ total ^ 3 := by
    rw [zero_pow two_ne_zero, mul_zero]
    positivity
  have exact_bounded := isBounded_exact parts waves orthogonal
  have exact_small := (room_fits total_nonneg (by norm_num) gain_pos root_nonneg le_rfl cube_nonneg
    root_sq rate_pos small exact_bounded.low_pos exact_bounded.strength_nonneg (by linarith)
    (Real.sqrt_nonneg featureMass) (by linarith)
    (by nlinarith [mul_nonneg gain_pos.le root_nonneg])).1
  obtain ⟨low, bound, strength, bounded, low_ge, bound_le, strength_le⟩ :=
    near_bounds parts waves orthogonal numbers total_nonneg near slight
  have near_small := (room_fits total_nonneg (by norm_num) gain_pos root_nonneg le_rfl cube_nonneg
    root_sq rate_pos small bounded.low_pos bounded.strength_nonneg low_ge
    bounded.triple.bound_nonneg bound_le strength_le).1
  have short := (isSlope_vectorsOf other residual unit).short bounded.triple bounded.strength_nonneg
    bounded.strong inside rate_pos (near_small.trans (by norm_num))
  have h := tripleError_move_le (isSlope_vectorsOf features (formData features wave part) unit)
    exact_bounded.triple exact_bounded.strength_nonneg exact_bounded.strong inside rate_pos
    (exact_small.trans (by norm_num)) short
  have moved : vectorsOf unit - rate • vectorsOf (dataGradient other residual unit) =
      vectorsOf (dataDescend rate other residual unit) := rfl
  rw [moved, tripleError_vectorsOf, tripleError_vectorsOf,
    dataError_formData (mass := mass) orthogonal, dataError_formData (mass := mass) orthogonal] at h
  have shift := mul_le_mul_of_nonneg_left (gradient_shift_le parts waves orthogonal numbers
    total_nonneg near slight inside) (half_pos rate_pos).le
  linarith

/-- **From three quarters on what is missing falls by a fixed share in every step**, down to the
floor. -/
theorem missing_iterate_le (inside : ∀ step, Within (reachOf total 5)
      (vectorsOf ((dataDescend rate other residual)^[step] unit)))
    {first : ℝ} (first_ge : featureMass * missing wave part mass unit ≤ first)
    (first_le : first ≤ featureMass * mass / 8) (step : ℕ) :
    featureMass * missing wave part mass ((dataDescend rate other residual)^[step] unit) ≤
      (1 - shrinkOf featureMass mass (reachOf total 5) rate) ^ step * first +
        (1 - (1 - shrinkOf featureMass mass (reachOf total 5) rate) ^ step) *
          floorOf mass gap error (reachOf total 5) := by
  obtain ⟨shrink_pos, shrink_le⟩ := numbers.shrink_mem total_nonneg rate_pos small
  obtain ⟨floor_nonneg, floor_le⟩ := slight.floor_le total_nonneg numbers
  obtain ⟨-, positive, -⟩ := reach_facts total_nonneg
  have gain_pos := orthogonal.mass_pos
  have mass_pos := waves.mass_pos
  set shrink := shrinkOf featureMass mass (reachOf total 5) rate with shrink_eq
  set lowest := floorOf mass gap error (reachOf total 5) with lowest_eq
  set reach := reachOf total 5
  induction step with
  | zero =>
    simp only [pow_zero, one_mul, sub_self, zero_mul, add_zero, Function.iterate_zero_apply]
    exact first_ge
  | succ step ih =>
    set now := (dataDescend rate other residual)^[step] unit with now_eq
    have rest_nonneg : 0 ≤ (1 - shrink) ^ step := pow_nonneg (by linarith) _
    have rest_le : (1 - shrink) ^ step ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    have quarter : missing wave part mass now ≤ mass / 8 := by
      have := mul_le_mul_of_nonneg_left floor_le (sub_nonneg.mpr rest_le)
      have := mul_le_mul_of_nonneg_left first_le rest_nonneg
      refine le_of_mul_le_mul_left ?_ gain_pos
      linarith
    have next := missing_step_le parts waves orthogonal numbers total_nonneg near slight rate_pos
      small (inside step)
    rw [← now_eq] at next
    have long := mass_mul_missing_le_gradient orthogonal parts waves quarter (inside step)
    have taken : shrink * (featureMass * missing wave part mass now) ≤ rate / 2 *
        lengthSq (vectorsOf (dataGradient features (formData features wave part) now)) := by
      have scaled := mul_le_mul_of_nonneg_left long
        (div_nonneg rate_pos.le (show 0 ≤ 64 * reach ^ 2 by positivity))
      refine (Eq.trans_le ?_ scaled).trans_eq ?_
      · rw [shrink_eq, shrinkOf]
        ring
      · field_simp
        ring
    have lost : rate / 2 * (75 / 4 * featureMass * (reach ^ 2 * slackOf gap error reach) ^ 2) =
        shrink * lowest := by
      rw [shrink_eq, lowest_eq, shrinkOf, floorOf]
      field_simp
      ring
    rw [lost] at next
    rw [Function.iterate_succ_apply', ← now_eq]
    have := mul_le_mul_of_nonneg_left ih (show 0 ≤ 1 - shrink by linarith)
    rw [pow_succ]
    linarith

end Transformer.TwoBases.SelfFound
