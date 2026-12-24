module

public import Transformer.TwoBases.SelfFound.DescentTilt

/-!
# A unit that is no strict saddle has a single character, on a table of characters

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `descend` of `TrainingDescent` on `gain` times a table of `TrainingTables`.

`singleWave_of_critical`: a critical unit with three nonzero functions that is no strict saddle has
a single character (`SingleWave`), whatever the parts of the table are. They may be missing, as in
the residual that later units meet, and they may have more than one dimension, as the part of the
trivial character of the quotients has.

A critical unit with two characters is a strict saddle (`isStrictSaddle_of_tilt`). Tilt its three
functions along the parts of the two characters, one up and the other down, so that no size changes
to the first order. Then the correlation gains twice what the sizes cost.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass gain : ℝ}

/-- **A critical unit that can be tilted is a strict saddle.** The tilt leaves the correlation the
same to the first order and changes it to the second. -/
lemma isStrictSaddle_of_tilt (parts : IsParts part) (waves : IsOrthogonal wave mass)
    {weights : UnitWeights A B A}
    (critical : gradient (tableLoss ((gain : ℂ) • formTable wave part)) weights = 0)
    (tilt : I → ℝ) (balanced : ∑ i, tilt i * (gain * share wave part (unitOf weights) i) = 0)
    (moves : 0 < ∑ i, tilt i ^ 2 * (gain * share wave part (unitOf weights) i))
    (first_ne : (unitOf weights).1 ≠ 0) (second_ne : (unitOf weights).2.1 ≠ 0)
    (last_ne : (unitOf weights).2.2 ≠ 0) :
    IsStrictSaddle (tableLoss ((gain : ℂ) • formTable wave part)) weights := by
  have critical_unit : unitGradient ((gain : ℂ) • formTable wave part) (unitOf weights) = 0 := by
    rw [← unitOf_gradient, critical, map_zero]
  have held := share_eq parts waves critical_unit
  set unit := unitOf weights with hunit
  have first_pos := pow_pos (size_pos first_ne) 2
  have second_pos := pow_pos (size_pos second_ne) 2
  have last_pos := pow_pos (size_pos last_ne) 2
  have weigh {factor : ℝ} {value : I → ℝ} (weight : I → ℝ)
      (h : ∀ i, factor * value i = gain * share wave part unit i) :
      factor * ∑ i, weight i * value i = ∑ i, weight i * (gain * share wave part unit i) := by
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by rw [← h i]; ring
  have flat {factor : ℝ} (factor_pos : 0 < factor) {value : I → ℝ}
      (h : ∀ i, factor * value i = gain * share wave part unit i) :
      ∑ i, tilt i * value i = 0 :=
    (mul_eq_zero.mp ((weigh tilt h).trans balanced)).resolve_left factor_pos.ne'
  have flat_left := flat (mul_pos second_pos last_pos) fun i => (held i).1
  have flat_answer := flat (mul_pos first_pos second_pos) fun i => (held i).2.1
  have flat_right := flat (mul_pos first_pos last_pos) fun i => (held i).2.2
  have whole_left := weigh (fun i => tilt i ^ 2) fun i => (held i).1
  have whole_answer := weigh (fun i => tilt i ^ 2) fun i => (held i).2.1
  have whole_right := weigh (fun i => tilt i ^ 2) fun i => (held i).2.2
  have leftLine (time : ℝ) := size_tiltPart_line parts tilt unit.1 time
  have answerLine (time : ℝ) := size_tiltPart_line parts tilt (star unit.2.2) time
  have rightLine (time : ℝ) := size_tiltWave_line waves tilt unit.2.1 time
  simp only [flat_left, flat_answer, flat_right, mul_zero,
    add_zero] at leftLine answerLine rightLine
  set left := ∑ i, tilt i ^ 2 * size (part i *ᵥ unit.1) ^ 2
  set right := ∑ i, tilt i ^ 2 * (‖amount wave unit.2.1 i‖ ^ 2 / mass)
  set answer := ∑ i, tilt i ^ 2 * size (part i *ᵥ star unit.2.2) ^ 2
  set moved := ∑ i, tilt i ^ 2 * (gain * share wave part unit i)
  have line (time : ℝ) : unitOf (weights + time • unitOf.symm (tiltUnit wave part mass tilt unit)) =
      unit + time • tiltUnit wave part mass tilt unit := by
    rw [map_add, map_smul, ContinuousLinearEquiv.apply_symm_apply]
  have sizeOne (time : ℝ) : size (unit + time • tiltUnit wave part mass tilt unit).1 ^ 2 =
      size unit.1 ^ 2 + time ^ 2 * left := leftLine time
  have sizeTwo (time : ℝ) : size (unit + time • tiltUnit wave part mass tilt unit).2.1 ^ 2 =
      size unit.2.1 ^ 2 + time ^ 2 * right := rightLine time
  have sizeThree (time : ℝ) : size (unit + time • tiltUnit wave part mass tilt unit).2.2 ^ 2 =
      size unit.2.2 ^ 2 + time ^ 2 * answer := by
    have h := answerLine time
    rw [size_star, ← size_star] at h
    refine Eq.trans (congrArg (fun function => size function ^ 2) ?_) h
    rw [star_add, star_star, star_smul, star_trivial]
    rfl
  have gains (time : ℝ) : gain * ∑ i, (1 + time * tilt i) ^ 3 * share wave part unit i =
      gain * ∑ i, share wave part unit i + time ^ 2 * (3 * moved) +
        time ^ 3 * ∑ i, tilt i ^ 3 * (gain * share wave part unit i) := by
    have h : gain * ∑ i, (1 + time * tilt i) ^ 3 * share wave part unit i =
        gain * ∑ i, share wave part unit i +
          3 * time * ∑ i, tilt i * (gain * share wave part unit i) + time ^ 2 * (3 * moved) +
            time ^ 3 * ∑ i, tilt i ^ 3 * (gain * share wave part unit i) := by
      simp only [moved, mul_sum, ← sum_add_distrib]
      exact sum_congr rfl fun i _ => by ring
    rw [h, balanced]
    ring
  refine isStrictSaddle_of_line (analyticOnNhd_tableLoss _).contDiff critical
    (direction := unitOf.symm (tiltUnit wave part mass tilt unit))
    (second := -(3 / 2) * moved)
    (third := -∑ i, tilt i ^ 3 * (gain * share wave part unit i))
    (fourth := 1 / 2 * (left * right * size unit.2.2 ^ 2 + left * answer * size unit.2.1 ^ 2 +
      right * answer * size unit.1 ^ 2))
    (fifth := 0) (sixth := 1 / 2 * (left * right * answer)) (by linarith) fun time => ?_
  rw [tableLoss, tableLoss, line, squaredError_eq, squaredError_eq _ unit, sizeOne, sizeTwo,
    sizeThree, correlation_form parts, correlation_form parts]
  simp only [share_line parts waves]
  rw [gains]
  linear_combination time ^ 2 / 2 * (whole_left + whole_answer + whole_right)

/-- **A critical unit that keeps its three functions and is no strict saddle has a single
character.** -/
theorem singleWave_of_critical (parts : IsParts part) (waves : IsOrthogonal wave mass)
    {weights : UnitWeights A B A}
    (critical : gradient (tableLoss ((gain : ℂ) • formTable wave part)) weights = 0)
    (saddle : ¬ IsStrictSaddle (tableLoss ((gain : ℂ) • formTable wave part)) weights)
    (first_ne : (unitOf weights).1 ≠ 0) (second_ne : (unitOf weights).2.1 ≠ 0)
    (last_ne : (unitOf weights).2.2 ≠ 0) : ∃ i, SingleWave wave part i (unitOf weights) := by
  classical
  have critical_unit : unitGradient ((gain : ℂ) • formTable wave part) (unitOf weights) = 0 := by
    rw [← unitOf_gradient, critical, map_zero]
  have held := share_eq parts waves critical_unit
  have components := critical_components parts waves critical_unit
  have tilts := isStrictSaddle_of_tilt parts waves critical
  have first := sub_eq_zero.mp (congrArg Prod.fst critical_unit)
  have second := sub_eq_zero.mp (congrArg (fun unit => unit.2.1) critical_unit)
  have third := sub_eq_zero.mp (congrArg (fun unit => unit.2.2) critical_unit)
  simp only [pullLeft_form, pullRight_form, pullAnswer_form parts] at first second third
  set unit := unitOf weights
  have first_pos := pow_pos (size_pos first_ne) 2
  have second_pos := pow_pos (size_pos second_ne) 2
  have last_pos := pow_pos (size_pos last_ne) 2
  have scale_ne {one two : ℝ} (one_pos : 0 < one) (two_pos : 0 < two) : ((one * two : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (mul_pos one_pos two_pos).ne'
  have answer_gone {i : I} (none : gain * share wave part unit i = 0) :
      part i *ᵥ star unit.2.2 = 0 := by
    have h := (held i).2.1.trans none
    exact (size_eq_zero_iff _).mp (pow_eq_zero_iff two_ne_zero |>.mp
      ((mul_eq_zero.mp h).resolve_left (mul_pos first_pos second_pos).ne'))
  have amount_gone {i : I} (none : gain * share wave part unit i = 0) :
      amount wave unit.2.1 i = 0 := by
    have h := ((mul_eq_zero.mp ((held i).2.2.trans none)).resolve_left
      (mul_pos first_pos last_pos).ne')
    rw [div_eq_zero_iff, or_iff_left waves.mass_pos.ne'] at h
    exact norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp h)
  obtain ⟨i, active⟩ : ∃ i, gain * share wave part unit i ≠ 0 := by
    by_contra none
    push Not at none
    simp only [answer_gone (none _), smul_zero, sum_const_zero] at first
    exact first_ne ((smul_eq_zero.mp first).resolve_left (scale_ne second_pos last_pos))
  have nonneg (j : I) : 0 ≤ gain * share wave part unit j := (held j).1 ▸ by positivity
  have alone (j : I) (other : j ≠ i) : gain * share wave part unit j = 0 := by
    by_contra rival
    have i_pos := lt_of_le_of_ne (nonneg i) (Ne.symm active)
    have j_pos := lt_of_le_of_ne (nonneg j) (Ne.symm rival)
    let tilt : I → ℝ := fun place => if place = i then gain * share wave part unit j else
      if place = j then -(gain * share wave part unit i) else 0
    have pick (weight : I → ℝ) (zero : ∀ place, tilt place = 0 → weight place = 0) :
        ∑ place, weight place = weight i + weight j :=
      sum_eq_add i j other.symm (fun place _ far => zero place (by simp [tilt, far.1, far.2]))
        (by simp) (by simp)
    refine saddle (tilts tilt ?_ ?_ first_ne second_ne last_ne)
    · rw [pick _ fun place zero => by rw [zero, zero_mul]]
      simp only [tilt, ite_true, other, ite_false]
      ring
    · rw [pick _ fun place zero => by rw [zero]; ring]
      simp only [tilt, ite_true, other, ite_false]
      positivity
  have amounts : ∀ j ≠ i, amount wave unit.2.1 j = 0 := fun j other => amount_gone (alone j other)
  have within : part i *ᵥ unit.1 = unit.1 := by
    refine smul_right_injective _ (scale_ne second_pos last_pos) ?_
    refine (components i).1.trans (Eq.trans ?_ first.symm)
    rw [sum_eq_single i (fun j _ other => by rw [amounts j other, map_zero, zero_smul]) (by simp),
      smul_smul]
  refine ⟨i, within, first_ne, ?_, ?_⟩
  · rw [sum_eq_single i (fun j _ other => by
      rw [answer_gone (alone j other), dotProduct_zero, zero_smul]) (by simp), smul_smul] at second
    have value := (eq_inv_smul_iff₀ (scale_ne first_pos last_pos)).mpr second
    rw [smul_smul] at value
    exact ⟨_, fun zero => second_ne (by rw [value, zero, zero_smul]), value⟩
  · rw [sum_eq_single i (fun j _ other => by rw [amounts j other, zero_smul]) (by simp), within,
      star_smul, smul_smul] at third
    have value := (eq_inv_smul_iff₀ (scale_ne first_pos second_pos)).mpr third
    rw [smul_smul] at value
    exact ⟨_, fun zero => last_ne (by rw [value, zero, zero_smul]), value⟩

/-- The unit that answers at the only place of the diagonal table with one place. -/
example := singleWave_of_critical (gain := 1) isParts_diagonal (isOrthogonal_diagonal (J := Fin 1))
  (weights := unitOf.symm (diagonalUnit 0))
  (critical_of_fits (by simp [squaredError, formTable, diagonalUnit, diagonalWave, diagonalPart])).1
  (critical_of_fits (by simp [squaredError, formTable, diagonalUnit, diagonalWave, diagonalPart])).2
  (by simp [diagonalUnit]) (by simp [diagonalUnit]) (by simp [diagonalUnit])

end Transformer.TwoBases.SelfFound
