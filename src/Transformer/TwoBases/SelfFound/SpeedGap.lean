module

public import Transformer.TwoBases.SelfFound.SpeedTurn

/-!
# How long the gradient is while something is missing

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, on the tables of `TrainingTables`.

`mass_mul_missing_le`: as long as at most a quarter is missing, `mass` times what is missing is at
most `32 * reach ^ 2` times the squared length of the gradient, when the three functions are at most
`reach` in size. So from then on gradient descent takes a fixed share of the rest in every step. At
a mixture of two equal characters the gradient is zero and exactly half is missing, so without a
condition of this kind no such bound holds.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass reach : ℝ} {unit : ProductUnit A B A}
  {i : I}

/-- The gradient of one function from its turning part and the common force on the sizes. -/
lemma role_gradient_eq {function pull : A → ℂ} {others root agreement volume : ℝ}
    (size_pos : 0 < size function) (others_pos : 0 < others) (root_pos : 0 < root)
    (volume_eq : size function * others = volume)
    (paired : (star function ⬝ᵥ pull).re = agreement * (root * volume)) :
    size (((others ^ 2 : ℝ) : ℂ) • function - pull) ^ 2 = others ^ 2 * (root ^ 2 *
      (turning (WithLp.toLp 2 function) (WithLp.toLp 2 pull) / (root * others)) ^ 2 +
        (volume - root * agreement) ^ 2) := by
  have nonzero : (WithLp.toLp 2 function : EuclideanSpace ℂ A) ≠ 0 := by
    rw [← norm_pos_iff, norm_toLp]
    exact size_pos
  rw [← gradient_split nonzero others_pos root_pos (by rw [norm_toLp, volume_eq])
    (by rw [inner_toLp_eq, paired]), ← norm_toLp]
  rfl

/-- **While at most a quarter is missing the gradient is long**, against what is missing. -/
theorem mass_mul_missing_le (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (small : missing wave part mass unit ≤ mass / 8)
    (inside : ∀ role, roleSize unit role ≤ reach ^ 2) :
    mass * missing wave part mass unit ≤
      32 * reach ^ 2 * ∑ role, roleSize (unitGradient (formTable wave part) unit) role := by
  obtain ⟨i, led⟩ := isLed_of_missing parts waves small
  obtain ⟨one, two, three⟩ := led.sizes_pos waves
  have root_pos := Real.sqrt_pos.mpr waves.mass_pos
  have root_sq := Real.sq_sqrt waves.mass_pos.le
  set agreement := agreementOf wave part mass unit with agreement_eq
  have volume_pos : 0 < volume3 unit := mul_pos (mul_pos one two) three
  obtain ⟨turn_first, whole⟩ := led.turning_first parts waves
  have turn_second := led.turning_second parts waves
  have turn_third := led.turning_third parts waves
  have share_part (function : A → ℂ) : partShare part function i ^ 2 ≤ 1 :=
    (single_le_sum (f := fun j => partShare part function j ^ 2) (fun _ _ => sq_nonneg _)
      (mem_univ i)).trans (isShare_part parts function).sum_sq_le
  have share_wave : waveShare wave mass unit.2.1 i ^ 2 ≤ 1 :=
    (single_le_sum (f := fun j => waveShare wave mass unit.2.1 j ^ 2) (fun _ _ => sq_nonneg _)
      (mem_univ i)).trans (isShare_wave waves unit.2.1).sum_sq_le
  set turn_one := turning (WithLp.toLp 2 unit.1)
    (WithLp.toLp 2 (pullLeft (formTable wave part) unit.2.1 unit.2.2)) /
      (√mass * (size unit.2.1 * size unit.2.2)) with turn_one_eq
  set turn_two := turning (WithLp.toLp 2 unit.2.1)
    (WithLp.toLp 2 (pullRight (formTable wave part) unit.1 unit.2.2)) /
      (√mass * (size unit.1 * size unit.2.2)) with turn_two_eq
  set turn_three := turning (WithLp.toLp 2 unit.2.2)
    (WithLp.toLp 2 (pullAnswer (formTable wave part) unit.1 unit.2.1)) /
      (√mass * (size unit.1 * size unit.2.1)) with turn_three_eq
  have slopes := one_sub_sq_le (agreement := agreement)
    (rest := ![√(1 - partShare part unit.1 i ^ 2), √(1 - waveShare wave mass unit.2.1 i ^ 2),
      √(1 - partShare part (star unit.2.2) i ^ 2)]) (slope := ![turn_one, turn_two, turn_three])
    led.agreement_pos led.agreement_large
    (fun role => by fin_cases role <;> exact Real.sqrt_nonneg _)
    (fun role => by
      have lead {value : ℝ} (le : agreement ≤ value) (small : value ^ 2 ≤ 1) :
          √(1 - value ^ 2) ^ 2 ≤ 1 - agreement ^ 2 := by
        rw [Real.sq_sqrt (by linarith)]
        linarith [pow_le_pow_left₀ led.agreement_pos.le le 2]
      fin_cases role
      · exact lead led.first (share_part _)
      · exact lead led.second share_wave
      · exact lead led.third (share_part _))
    turn_first turn_second turn_third
    (by
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      rw [Real.sq_sqrt (by linarith), Real.sq_sqrt (by linarith [share_part (star unit.2.2)])]
      linarith)
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] at slopes
  rw [missing_eq waves volume_pos.ne', Fin.sum_univ_three, ← agreement_eq]
  set rest := (volume3 unit - √mass * agreement) ^ 2 with rest_eq
  have rest_nonneg : 0 ≤ rest := sq_nonneg _
  have far {others : ℝ} (role : Fin 3)
      (volume_eq : roleSize unit role * others ^ 2 = volume3 unit ^ 2) :
      mass / 4 ≤ reach ^ 2 * others ^ 2 := by
    have large := pow_le_pow_left₀ (by positivity) led.volume_ge 2
    rw [div_pow, root_sq, ← volume_eq] at large
    have := mul_le_mul_of_nonneg_right (inside role) (sq_nonneg others)
    linarith
  have role_one := role_gradient_eq (others := size unit.2.1 * size unit.2.2) (root := √mass)
    (agreement := agreement) (pull := pullLeft (formTable wave part) unit.2.1 unit.2.2) one
    (mul_pos two three) root_pos (volume := volume3 unit) (by rw [volume3]; ring) (by
      rw [← led.correlation_eq waves, show unit = (unit.1, unit.2.1, unit.2.2) from rfl,
        correlation_eq_left, ← inner_toLp_eq, real_inner_comm, inner_toLp])
  have role_two := role_gradient_eq (others := size unit.1 * size unit.2.2) (root := √mass)
    (agreement := agreement) (pull := pullRight (formTable wave part) unit.1 unit.2.2) two
    (mul_pos one three) root_pos (volume := volume3 unit) (by rw [volume3]; ring) (by
      rw [← led.correlation_eq waves, show unit = (unit.1, unit.2.1, unit.2.2) from rfl,
        correlation_eq_right, ← inner_toLp_eq, real_inner_comm, inner_toLp])
  have role_three := role_gradient_eq (others := size unit.1 * size unit.2.1) (root := √mass)
    (agreement := agreement) (pull := pullAnswer (formTable wave part) unit.1 unit.2.1) three
    (mul_pos one two) root_pos (volume := volume3 unit) (by rw [volume3]; ring) (by
      rw [← led.correlation_eq waves, show unit = (unit.1, unit.2.1, unit.2.2) from rfl,
        correlation_eq_answer, ← inner_toLp_eq, real_inner_comm, inner_toLp])
  rw [← turn_one_eq, root_sq, ← rest_eq, mul_pow] at role_one
  rw [← turn_two_eq, root_sq, ← rest_eq, mul_pow] at role_two
  rw [← turn_three_eq, root_sq, ← rest_eq, mul_pow] at role_three
  have all : roleSize (unitGradient (formTable wave part) unit) 0 +
      roleSize (unitGradient (formTable wave part) unit) 1 +
        roleSize (unitGradient (formTable wave part) unit) 2 =
      size unit.2.1 ^ 2 * size unit.2.2 ^ 2 * (mass * turn_one ^ 2 + rest) +
        size unit.1 ^ 2 * size unit.2.2 ^ 2 * (mass * turn_two ^ 2 + rest) +
          size unit.1 ^ 2 * size unit.2.1 ^ 2 * (mass * turn_three ^ 2 + rest) := by
    rw [← role_one, ← role_two, ← role_three]
    rfl
  have far_one := far (others := size unit.2.1 * size unit.2.2) 0 (by
    simp only [roleSize, Matrix.cons_val_zero, volume3]; ring)
  have far_two := far (others := size unit.1 * size unit.2.2) 1 (by
    simp only [roleSize, Matrix.cons_val_one, Matrix.cons_val_zero, volume3]; ring)
  have far_three := far (others := size unit.1 * size unit.2.1) 2 (by
    simp only [roleSize, Matrix.cons_val, volume3]; ring)
  rw [mul_pow] at far_one far_two far_three
  have mass_pos := waves.mass_pos
  have weigh {others turn : ℝ} (le : mass / 4 ≤ reach ^ 2 * others) :
      mass / 4 * (mass * turn ^ 2 + rest) ≤ reach ^ 2 * (others * (mass * turn ^ 2 + rest)) := by
    rw [← mul_assoc]
    exact mul_le_mul_of_nonneg_right le (by positivity)
  have weighed_one := weigh (turn := turn_one) far_one
  have weighed_two := weigh (turn := turn_two) far_two
  have weighed_three := weigh (turn := turn_three) far_three
  have scaled := mul_le_mul_of_nonneg_left slopes (mul_pos mass_pos mass_pos).le
  have extra := mul_nonneg mass_pos.le rest_nonneg
  rw [all]
  nlinarith

end Transformer.TwoBases.SelfFound
