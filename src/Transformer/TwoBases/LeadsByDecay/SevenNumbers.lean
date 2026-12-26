module

public import Mathlib.Tactic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# The volumes of the three waves modulo 7

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. The arithmetic of
`Seven`. Modulo 7 there are three pairs of waves, and a clock leads by `1` when three sums of their volumes
`x`, `y`, `z` are at least `1`; the weights in the sums are `(2/7) (1 - cos (2 π k / 7))` for `k = 1, 2, 3`, and
they go around. `three_le_sum_rpow` says that then `|x| ^ (2/3) + |y| ^ (2/3) + |z| ^ (2/3) ≥ 3`, which is
attained at `x = y = z = 1`.

The power `2/3` prefers few waves, and two waves would cost `3.04`: so modulo 7 three waves win by a little.
The proof compares the power with its secants, in the cube roots of the volumes, where they are polynomials.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

/-- A square is above its secant in the cube, up to `far`. -/
lemma secant_le {root far : ℝ} (one_le : 1 ≤ root) (le_far : root ≤ far) :
    (far + 1) * (root ^ 3 - 1) ≤ (far ^ 2 + far + 1) * (root ^ 2 - 1) := by
  nlinarith [mul_nonneg (mul_nonneg (sub_nonneg.mpr one_le) (sub_nonneg.mpr le_far))
    (show 0 ≤ far * root + far + root by nlinarith)]

/-- Below `1` the cube is less than the square. -/
lemma cube_le_sq {root : ℝ} (le_one : root ≤ 1) : root ^ 3 - 1 ≤ root ^ 2 - 1 := by
  nlinarith [mul_nonneg (sq_nonneg root) (sub_nonneg.mpr le_one)]

/-- The three weights, to four digits. -/
structure IsSevenWeights (first second third : ℝ) : Prop where
  sum : first + second + third = 1
  first_ge : 0.1075 ≤ first
  first_le : first ≤ 0.1076
  second_ge : 0.3492 ≤ second
  second_le : second ≤ 0.3493
  third_ge : 0.5431 ≤ third
  third_le : third ≤ 0.5432

variable {first second third u v w : ℝ}

/-- One loud wave. -/
lemma three_le_sum_sq_of_one (weights : IsSevenWeights first second third) (u_ge : 1 ≤ u) (v_nonneg : 0 ≤ v)
    (v_le : v ≤ 1) (w_nonneg : 0 ≤ w) (w_le : w ≤ 1)
    (row : 1 ≤ first * u ^ 3 + second * v ^ 3 + third * w ^ 3) : 3 ≤ u ^ 2 + v ^ 2 + w ^ 2 := by
  by_contra! small
  have u_le : u ≤ 7 / 4 := by nlinarith [sq_nonneg v, sq_nonneg w]
  have h₁ := secant_le u_ge u_le
  have h₂ := cube_le_sq v_le
  have h₃ := cube_le_sq w_le
  have u_cube : 0 ≤ u ^ 3 - 1 := sub_nonneg.mpr (one_le_pow₀ u_ge)
  have v_cube : v ^ 3 - 1 ≤ 0 := sub_nonpos.mpr (pow_le_one₀ v_nonneg v_le)
  have w_cube : w ^ 3 - 1 ≤ 0 := sub_nonpos.mpr (pow_le_one₀ w_nonneg w_le)
  linarith [weights.sum, mul_le_mul_of_nonneg_right weights.first_le u_cube,
    mul_le_mul_of_nonpos_right weights.second_ge v_cube, mul_le_mul_of_nonpos_right weights.third_ge w_cube]

/-- Two loud waves. -/
lemma three_le_sum_sq_of_two (weights : IsSevenWeights first second third) (u_ge : 1 ≤ u) (v_ge : 1 ≤ v)
    (w_nonneg : 0 ≤ w) (w_le : w ≤ 1) (row : 1 ≤ first * u ^ 3 + second * v ^ 3 + third * w ^ 3)
    (row' : 1 ≤ third * u ^ 3 + first * v ^ 3 + second * w ^ 3) : 3 ≤ u ^ 2 + v ^ 2 + w ^ 2 := by
  by_contra! small
  have h₃ := cube_le_sq w_le
  have u_cube : 0 ≤ u ^ 3 - 1 := sub_nonneg.mpr (one_le_pow₀ u_ge)
  have v_cube : 0 ≤ v ^ 3 - 1 := sub_nonneg.mpr (one_le_pow₀ v_ge)
  have w_cube : w ^ 3 - 1 ≤ 0 := sub_nonpos.mpr (pow_le_one₀ w_nonneg w_le)
  have bounds := And.intro (mul_le_mul_of_nonneg_right weights.first_le u_cube)
    (mul_le_mul_of_nonneg_right weights.second_le v_cube)
  have bounds' := And.intro (mul_le_mul_of_nonneg_right weights.third_le u_cube)
    (mul_le_mul_of_nonneg_right weights.first_le v_cube)
  have faint := And.intro (mul_le_mul_of_nonpos_right weights.third_ge w_cube)
    (mul_le_mul_of_nonpos_right weights.second_ge w_cube)
  rcases le_total u 1.19 with near | far
  · have v_le : v ≤ 1.4143 := by nlinarith [sq_nonneg w]
    have h₁ := secant_le u_ge near
    have h₂ := secant_le v_ge v_le
    norm_num at h₁ h₂ bounds bounds' faint
    linarith [weights.sum, bounds.1, bounds.2, bounds'.1, bounds'.2, faint.1, faint.2]
  · have v_le : v ≤ 1.2586 := by nlinarith [sq_nonneg w]
    have u_le : u ≤ 1.4143 := by nlinarith [sq_nonneg w]
    have h₁ := secant_le u_ge u_le
    have h₂ := secant_le v_ge v_le
    norm_num at h₁ h₂ bounds bounds' faint
    linarith [weights.sum, bounds.1, bounds.2, bounds'.1, bounds'.2, faint.1, faint.2]

/-- The inequality in the cube roots. -/
lemma three_le_sum_sq (weights : IsSevenWeights first second third) (u_nonneg : 0 ≤ u) (v_nonneg : 0 ≤ v)
    (w_nonneg : 0 ≤ w) (row₁ : 1 ≤ first * u ^ 3 + second * v ^ 3 + third * w ^ 3)
    (row₂ : 1 ≤ second * u ^ 3 + third * v ^ 3 + first * w ^ 3)
    (row₃ : 1 ≤ third * u ^ 3 + first * v ^ 3 + second * w ^ 3) : 3 ≤ u ^ 2 + v ^ 2 + w ^ 2 := by
  have row₁' : 1 ≤ first * w ^ 3 + second * u ^ 3 + third * v ^ 3 := by linarith
  have row₁'' : 1 ≤ first * v ^ 3 + second * w ^ 3 + third * u ^ 3 := by linarith
  have row₃' : 1 ≤ third * w ^ 3 + first * u ^ 3 + second * v ^ 3 := by linarith
  have row₃'' : 1 ≤ third * v ^ 3 + first * w ^ 3 + second * u ^ 3 := by linarith
  rcases le_total u 1 with hu | hu <;> rcases le_total v 1 with hv | hv <;> rcases le_total w 1 with hw | hw
  · have total : 3 ≤ u ^ 3 + v ^ 3 + w ^ 3 := by
      have h : (first + second + third) * (u ^ 3 + v ^ 3 + w ^ 3) = u ^ 3 + v ^ 3 + w ^ 3 := by
        rw [weights.sum, one_mul]
      linarith
    linarith [cube_le_sq hu, cube_le_sq hv, cube_le_sq hw]
  · linarith [three_le_sum_sq_of_one weights hw u_nonneg hu v_nonneg hv row₁']
  · linarith [three_le_sum_sq_of_one weights hv w_nonneg hw u_nonneg hu row₁'']
  · linarith [three_le_sum_sq_of_two weights hv hw u_nonneg hu row₁'' row₃'']
  · linarith [three_le_sum_sq_of_one weights hu v_nonneg hv w_nonneg hw row₁]
  · linarith [three_le_sum_sq_of_two weights hw hu v_nonneg hv row₁' row₃']
  · linarith [three_le_sum_sq_of_two weights hu hv w_nonneg hw row₁ row₃]
  · nlinarith

/-- **Three volumes that lead by `1` modulo 7 pay at least what three equal ones do.** -/
theorem three_le_sum_rpow (weights : IsSevenWeights first second third) {x y z : ℝ}
    (row₁ : 1 ≤ first * x + second * y + third * z) (row₂ : 1 ≤ second * x + third * y + first * z)
    (row₃ : 1 ≤ third * x + first * y + second * z) :
    3 ≤ |x| ^ (2 / 3 : ℝ) + |y| ^ (2 / 3 : ℝ) + |z| ^ (2 / 3 : ℝ) := by
  have cube (t : ℝ) : (|t| ^ (1 / 3 : ℝ)) ^ 3 = |t| := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (abs_nonneg t)]
    norm_num
  have square (t : ℝ) : (|t| ^ (1 / 3 : ℝ)) ^ 2 = |t| ^ (2 / 3 : ℝ) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (abs_nonneg t)]
    norm_num
  have first_pos : 0 ≤ first := le_trans (by norm_num) weights.first_ge
  have second_pos : 0 ≤ second := le_trans (by norm_num) weights.second_ge
  have third_pos : 0 ≤ third := le_trans (by norm_num) weights.third_ge
  have more {a b c : ℝ} (a_nonneg : 0 ≤ a) (b_nonneg : 0 ≤ b) (c_nonneg : 0 ≤ c)
      (row : 1 ≤ a * x + b * y + c * z) : 1 ≤ a * |x| + b * |y| + c * |z| := by
    linarith [mul_le_mul_of_nonneg_left (le_abs_self x) a_nonneg,
      mul_le_mul_of_nonneg_left (le_abs_self y) b_nonneg, mul_le_mul_of_nonneg_left (le_abs_self z) c_nonneg]
  have h := three_le_sum_sq (u := |x| ^ (1 / 3 : ℝ)) (v := |y| ^ (1 / 3 : ℝ)) (w := |z| ^ (1 / 3 : ℝ)) weights
    (by positivity) (by positivity) (by positivity)
    (by simpa only [cube] using more first_pos second_pos third_pos row₁)
    (by simpa only [cube] using more second_pos third_pos first_pos row₂)
    (by simpa only [cube] using more third_pos first_pos second_pos row₃)
  simpa only [square] using h

/-- At three equal volumes it is an equality. -/
example : (3 : ℝ) ≤ |1| ^ (2 / 3 : ℝ) + |1| ^ (2 / 3 : ℝ) + |1| ^ (2 / 3 : ℝ) :=
  three_le_sum_rpow (first := 0.1076) (second := 0.3493) (third := 0.5431)
    ⟨by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num⟩
    (by norm_num) (by norm_num) (by norm_num)

end Transformer.TwoBases.LeadsByDecay
