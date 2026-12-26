module

public import Transformer.TwoBases.SelfFound.SpeedUnit

/-!
# A rate that is too large for its start

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
small the rate has to be, for the steps `dataDescend` of `DescentData`.

`FitsRate` is enough for the rate. Here is a condition that it must not meet. Let `least` be the
least of the three squared sizes of a unit at its start.

* `run_doubles`: if `gain * least ^ 2` is at least `6` times `number + 1`, and `least ^ 3` at least
  `4` times the wave mass, then every step of the rate `1 / (number + 1)` makes each of the three
  functions at least twice as large. The run does not converge (`run_diverges`).
* `no_rates_for_almost_every_start` of `SpeedLargeNetwork` draws the conclusion for the network.

**How far the two conditions are apart.** `FitsRate` asks that `number + 1` is at least
`64 * gain * (total + 5) ^ 2`, where `total` is the sum of the three squared sizes. For large starts
whose squared sizes stand in a fixed ratio both conditions grow with the square of `total`. So this
law is right up to a constant factor. The factor is large, `64 * 6 ^ 2 * 6 = 13824` for squared
sizes in the ratio `1 : 2 : 3`.

**What is not said.** What happens between the two conditions, and whether the other part of
`FitsRate` is needed, the cube of `total` over the least difference of two sizes.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate RealInnerProductSpace

section Form

variable {X Y Z H : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [NormedAddCommGroup Z] [InnerProductSpace ℝ Z]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- A step that overshoots far enough at least doubles the length. -/
private lemma double_le {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    {vector slope : V} {rate : ℝ} (vector_pos : 0 < ‖vector‖)
    (beyond : 3 * ‖vector‖ ^ 2 ≤ rate * ⟪slope, vector⟫) :
    2 * ‖vector‖ ≤ ‖vector - rate • slope‖ := by
  have h := (neg_le_abs _).trans (abs_real_inner_le_norm (vector - rate • slope) vector)
  rw [inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq] at h
  refine le_of_mul_le_mul_right ?_ vector_pos
  linarith

/-- **One step at a rate that is too large at least doubles all three vectors.** -/
lemma IsBounded.double {form : X → Y → Z → H} {target : H} {low bound strength rate least : ℝ}
    (bounded : IsBounded form target low bound strength) {point slope : X × Y × Z}
    (slopes : IsSlope form target point slope) (least_pos : 0 < least)
    (first : least ≤ ‖point.1‖) (second : least ≤ ‖point.2.1‖) (third : least ≤ ‖point.2.2‖)
    (weak : 2 * strength ≤ low ^ 2 * least ^ 3) (large : 6 ≤ rate * (low ^ 2 * least ^ 4)) :
    2 * ‖point.1‖ ≤ ‖(point - rate • slope).1‖ ∧ 2 * ‖point.2.1‖ ≤ ‖(point - rate • slope).2.1‖ ∧
      2 * ‖point.2.2‖ ≤ ‖(point - rate • slope).2.2‖ := by
  set value := form point.1 point.2.1 point.2.2 with value_eq
  set one := ‖point.1‖
  set two := ‖point.2.1‖
  set three := ‖point.2.2‖
  have one_pos := least_pos.trans_le first
  have two_pos := least_pos.trans_le second
  have three_pos := least_pos.trans_le third
  have low_pos := bounded.low_pos
  have rate_pos := pos_of_mul_pos_left (lt_of_lt_of_le (by norm_num) large) (by positivity)
  have common : ⟪value - target, value⟫ = ‖value‖ ^ 2 - ⟪target, value⟫ := by
    rw [inner_sub_left, real_inner_self_eq_norm_sq]
  have size := pow_le_pow_left₀ (by positivity) (bounded.low_le point.1 point.2.1 point.2.2) 2
  have pulls := (abs_le.mp (bounded.strong point.1 point.2.1 point.2.2)).2
  rw [← value_eq] at size pulls
  have volume : least ^ 3 ≤ one * two * three := by
    calc least ^ 3 = least * least * least := by ring
      _ ≤ one * two * three := by gcongr
  have force : low ^ 2 * (one * two * three) ^ 2 / 2 ≤ ⟪value - target, value⟫ := by
    have := mul_le_mul_of_nonneg_right (weak.trans (mul_le_mul_of_nonneg_left volume
      (sq_nonneg low))) (show 0 ≤ one * two * three by positivity)
    rw [common]
    nlinarith
  have enough {own other last : ℝ} (own_pos : 0 < own) (other_ge : least ≤ other)
      (last_ge : least ≤ last) (same : own * other * last = one * two * three) :
      3 * own ^ 2 ≤ rate * ⟪value - target, value⟫ := by
    have pair : least ^ 4 ≤ (other * last) ^ 2 := by
      calc least ^ 4 = (least * least) ^ 2 := by ring
        _ ≤ (other * last) ^ 2 := by
          have := least_pos.trans_le other_ge
          gcongr
    have step := large.trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left pair
      (sq_nonneg low)) rate_pos.le)
    have scaled := mul_le_mul_of_nonneg_right step (sq_nonneg own)
    have down := mul_le_mul_of_nonneg_left force rate_pos.le
    rw [← same] at down
    linarith
  refine ⟨double_le one_pos ?_, double_le two_pos ?_, double_le three_pos ?_⟩
  · rw [slopes.first]
    exact enough one_pos second third rfl
  · rw [slopes.second]
    exact enough two_pos first third (by ring)
  · rw [slopes.third]
    exact enough three_pos first second (by ring)

end Form

section Data

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [DecidableEq A] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass least : ℝ} {number : ℕ} {start : ProductUnit A B A}

/-- **A rate that is too large for its start** makes each function of the unit at least twice as
large in every step. -/
theorem run_doubles (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (start_ge : ∀ role, least ≤ roleSize start role) (heavy : 4 * mass ≤ least ^ 3)
    (large : 6 * ((number : ℝ) + 1) ≤ featureMass * least ^ 2) (step : ℕ) (role : Fin 3) :
    4 ^ step * least ≤ roleSize ((dataDescend (1 / ((number : ℝ) + 1)) features
      (formData features wave part))^[step] start) role := by
  have least_pos : 0 < least := (Odd.pow_pos_iff (by decide : Odd 3)).mp
    ((mul_pos four_pos waves.mass_pos).trans_le heavy)
  have root_pos := Real.sqrt_pos.mpr least_pos
  have root_sq := Real.sq_sqrt least_pos.le
  have gain_sq := Real.sq_sqrt orthogonal.mass_pos.le
  have bounded := isBounded_exact parts waves orthogonal
  have descent := isDescent_dataDescend features (formData features wave part)
    (1 / ((number : ℝ) + 1)) start
  have weak : 2 * (featureMass * √mass) ≤ √featureMass ^ 2 * √least ^ 3 := by
    have cube : 2 * √mass ≤ √least ^ 3 := by
      refine le_of_abs_le (abs_le_of_sq_le_sq ?_ (by positivity))
      rw [mul_pow, Real.sq_sqrt waves.mass_pos.le, ← pow_mul, mul_comm 3 2, pow_mul, root_sq]
      linarith
    rw [gain_sq]
    linarith [mul_le_mul_of_nonneg_left cube orthogonal.mass_pos.le]
  have strong : 6 ≤ 1 / ((number : ℝ) + 1) * (√featureMass ^ 2 * √least ^ 4) := by
    rw [gain_sq, show √least ^ 4 = (√least ^ 2) ^ 2 by ring, root_sq, one_div_mul_eq_div,
      le_div_iff₀ (by positivity)]
    exact large
  have square {length : ℝ} (nonneg : 0 ≤ length) (ge : least ≤ length ^ 2) : √least ≤ length :=
    (Real.sqrt_le_left nonneg).mpr ge
  have begin_ge (role : Fin 3) := start_ge role
  rw [← lengths_vectorsOf] at begin_ge
  have all : ∀ step : ℕ,
      let point := vectorsOf ((dataDescend (1 / ((number : ℝ) + 1)) features
        (formData features wave part))^[step] start)
      2 ^ step * √least ≤ ‖point.1‖ ∧ 2 ^ step * √least ≤ ‖point.2.1‖ ∧
        2 ^ step * √least ≤ ‖point.2.2‖ := by
    intro step
    induction step with
    | zero =>
      simp only [pow_zero, one_mul, Function.iterate_zero_apply]
      exact ⟨square (norm_nonneg _) (begin_ge 0), square (norm_nonneg _) (begin_ge 1),
        square (norm_nonneg _) (begin_ge 2)⟩
    | succ step ih =>
      obtain ⟨first, second, third⟩ := ih
      have grown : √least ≤ 2 ^ step * √least :=
        le_mul_of_one_le_left root_pos.le (one_le_pow₀ one_le_two)
      have next := bounded.double (descent.slopes step) root_pos (grown.trans first)
        (grown.trans second) (grown.trans third) weak strong
      rw [← descent.moves step] at next
      have twice : (2 : ℝ) ^ (step + 1) * √least = 2 * (2 ^ step * √least) := by ring
      rw [twice]
      exact ⟨(mul_le_mul_of_nonneg_left first zero_le_two).trans next.1,
        (mul_le_mul_of_nonneg_left second zero_le_two).trans next.2.1,
        (mul_le_mul_of_nonneg_left third zero_le_two).trans next.2.2⟩
  have scale : (4 : ℝ) ^ step * least = (2 ^ step * √least) ^ 2 := by
    rw [mul_pow, root_sq, ← pow_mul, mul_comm step 2, pow_mul]
    norm_num
  obtain ⟨first, second, third⟩ := all step
  have nonneg : 0 ≤ 2 ^ step * √least := by positivity
  rw [scale, ← lengths_vectorsOf]
  fin_cases role
  · exact pow_le_pow_left₀ nonneg first 2
  · exact pow_le_pow_left₀ nonneg second 2
  · exact pow_le_pow_left₀ nonneg third 2

/-- **Such a run does not converge.** -/
theorem run_diverges (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (start_ge : ∀ role, least ≤ roleSize start role) (heavy : 4 * mass ≤ least ^ 3)
    (large : 6 * ((number : ℝ) + 1) ≤ featureMass * least ^ 2) :
    ¬ ∃ unit, Tendsto (fun step => (dataDescend (1 / ((number : ℝ) + 1)) features
      (formData features wave part))^[step] start) atTop (𝓝 unit) := by
  rintro ⟨unit, tends⟩
  have least_pos : 0 < least := (Odd.pow_pos_iff (by decide : Odd 3)).mp
    ((mul_pos four_pos waves.mass_pos).trans_le heavy)
  refine not_tendsto_nhds_of_tendsto_atTop (tendsto_atTop_mono
    (fun step => run_doubles parts waves orthogonal start_ge heavy large step 0)
      ((tendsto_pow_atTop_atTop_of_one_lt (by norm_num : (1 : ℝ) < 4)).atTop_mul_const least_pos))
    (roleSize unit 0) (((continuous_roleSize 0).tendsto unit).comp tends)

end Data

/-- The rate `1 / 10` for eight data that share one channel, with three squared sizes of `4`. -/
example := run_diverges (number := 9) (least := 4) (start := ((fun _ : Fin 1 => 2), (fun _ => 2),
  fun _ => 2)) isParts_diagonal (isOrthogonal_diagonal (J := Fin 1))
  (features := fun (_ : Fin 8) _ => 1) isOrthogonal_shared
  (fun role => by fin_cases role <;> norm_num [roleSize, size]) (by norm_num) (by norm_num)

end Transformer.TwoBases.SelfFound
