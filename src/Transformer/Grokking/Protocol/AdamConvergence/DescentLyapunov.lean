module

public import Transformer.Grokking.Protocol.AdamConvergence.DescentStep

/-!
# The gradient of the Lyapunov function of AdamW on a closed box

Source: `review/flat_spectrum.md`, items WD13 and WD17. On a closed box `|x i| ≤ radius` with
`decay · radius < 1` the slope `h'(x) = decay · x / (1 - decay · |x|)` of the penalty is at most
`1 / (1 - decay · radius)` (`abs_penaltySlope_le`) and Lipschitz with the constant
`decay / (1 - decay · radius)²` (`abs_penaltySlope_sub_le`), the largest value of its derivative.
So the gradient of `loss + ε Σ h` is Lipschitz on the box when the gradient of the loss is
(`lipschitzOnWith_penalizedGradient`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open scoped NNReal

variable {eps decay radius : ℝ}

/-- **The slope of the penalty is bounded in the box.** -/
theorem abs_penaltySlope_le (decay_nonneg : 0 ≤ decay) (radius_lt : decay * radius < 1)
    {coordinate : ℝ} (inside : |coordinate| ≤ radius) :
    |penaltySlope decay coordinate| ≤ 1 / (1 - decay * radius) := by
  have scaled : decay * |coordinate| ≤ decay * radius :=
    mul_le_mul_of_nonneg_left inside decay_nonneg
  rw [penaltySlope, abs_div, abs_mul, abs_of_nonneg decay_nonneg,
    abs_of_pos (by linarith : 0 < 1 - decay * |coordinate|)]
  exact div_le_div₀ zero_le_one (by linarith) (by linarith) (by linarith)

/-- **The slope of the penalty is Lipschitz in the box**, with the largest value of its
derivative `decay / (1 - decay · |x|)²` as the constant. -/
theorem abs_penaltySlope_sub_le (decay_nonneg : 0 ≤ decay) (radius_lt : decay * radius < 1)
    {first second : ℝ} (first_le : |first| ≤ radius) (second_le : |second| ≤ radius) :
    |penaltySlope decay first - penaltySlope decay second| ≤
      decay / (1 - decay * radius) ^ 2 * |first - second| := by
  have first_scaled := mul_le_mul_of_nonneg_left first_le decay_nonneg
  have second_scaled := mul_le_mul_of_nonneg_left second_le decay_nonneg
  have room : 0 < 1 - decay * radius := by linarith
  have first_room : 0 < 1 - decay * |first| := by linarith
  have second_room : 0 < 1 - decay * |second| := by linarith
  have difference : penaltySlope decay first - penaltySlope decay second =
      decay * ((first - second) - decay * (first * |second| - second * |first|)) /
        ((1 - decay * |first|) * (1 - decay * |second|)) := by
    rw [penaltySlope, penaltySlope]
    field_simp
    ring
  have numerator : |(first - second) - decay * (first * |second| - second * |first|)| ≤
      |first - second| := by
    have first_lt : decay * |first| ≤ 1 := by linarith
    have second_lt : decay * |second| ≤ 1 := by linarith
    rcases le_total 0 first with first_sign | first_sign <;>
      rcases le_total 0 second with second_sign | second_sign
    · rw [abs_of_nonneg first_sign, abs_of_nonneg second_sign]
      exact le_of_eq (by ring_nf)
    · rw [abs_of_nonneg first_sign, abs_of_nonpos second_sign] at *
      have product := mul_nonneg first_sign (neg_nonneg.2 second_sign)
      rw [abs_of_nonneg (by linarith : 0 ≤ first - second), abs_le]
      constructor <;> nlinarith [mul_nonneg decay_nonneg product,
        mul_le_mul_of_nonneg_right first_lt (neg_nonneg.2 second_sign),
        mul_le_mul_of_nonneg_right second_lt first_sign]
    · rw [abs_of_nonpos first_sign, abs_of_nonneg second_sign] at *
      have product := mul_nonneg second_sign (neg_nonneg.2 first_sign)
      rw [abs_of_nonpos (by linarith : first - second ≤ 0), abs_le]
      constructor <;> nlinarith [mul_nonneg decay_nonneg product,
        mul_le_mul_of_nonneg_right second_lt (neg_nonneg.2 first_sign),
        mul_le_mul_of_nonneg_right first_lt second_sign]
    · rw [abs_of_nonpos first_sign, abs_of_nonpos second_sign]
      exact le_of_eq (by ring_nf)
  rw [difference, abs_div, abs_mul, abs_of_nonneg decay_nonneg,
    abs_of_pos (mul_pos first_room second_room), div_mul_eq_mul_div]
  refine div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left numerator decay_nonneg)
    (by positivity) ?_
  rw [sq]
  exact mul_le_mul (by linarith) (by linarith) room.le first_room.le

/-- **The gradient of the Lyapunov function is Lipschitz in the box.** -/
theorem lipschitzOnWith_penalizedGradient {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
    (eps_nonneg : 0 ≤ eps) (decay_nonneg : 0 ≤ decay) (radius_lt : decay * radius < 1)
    {smoothness : ℝ≥0}
    (lipschitz : LipschitzOnWith smoothness (gradient loss) (closedBox ι radius)) :
    LipschitzOnWith (smoothness + (eps * (decay / (1 - decay * radius) ^ 2)).toNNReal)
      (penalizedGradient loss eps decay) (closedBox ι radius) := by
  have constant_nonneg : 0 ≤ eps * (decay / (1 - decay * radius) ^ 2) := by positivity
  refine LipschitzOnWith.of_dist_le_mul fun first first_mem second second_mem => ?_
  rw [NNReal.coe_add, Real.coe_toNNReal _ constant_nonneg, dist_eq_norm, dist_eq_norm]
  have split : penalizedGradient loss eps decay first - penalizedGradient loss eps decay second =
      (gradient loss first - gradient loss second) + WithLp.toLp 2 fun coordinate =>
        eps * (penaltySlope decay (first coordinate) -
          penaltySlope decay (second coordinate)) := by
    ext coordinate
    simp only [penalizedGradient, PiLp.sub_apply, PiLp.add_apply]
    ring
  rw [split, add_mul]
  refine (norm_add_le _ _).trans (add_le_add (lipschitz.norm_sub_le first_mem second_mem) ?_)
  refine norm_le_mul_norm_of_forall constant_nonneg fun coordinate => ?_
  rw [abs_mul, abs_of_nonneg eps_nonneg, mul_assoc, PiLp.sub_apply]
  exact mul_le_mul_of_nonneg_left (abs_penaltySlope_sub_le decay_nonneg radius_lt
    (first_mem coordinate) (second_mem coordinate)) eps_nonneg

/-! The witnesses: decay `1` and the box of radius `1/2`, with the slopes `1` and `-1` of the
penalty at `1/2` and `-1/2`, and the loss `‖x‖² / 2` on two coordinates. -/

example := abs_penaltySlope_le (decay := 1) (radius := 1 / 2) (coordinate := 1 / 2) zero_le_one
  (by norm_num) (by norm_num [abs_of_pos])

example := abs_penaltySlope_sub_le (decay := 1) (radius := 1 / 2) (first := 1 / 2)
  (second := -(1 / 2)) zero_le_one (by norm_num) (by norm_num [abs_of_pos])
  (by norm_num [abs_of_pos])

example := lipschitzOnWith_penalizedGradient (ι := Fin 2) (eps := 1) (decay := 1)
  (radius := 1 / 2) zero_le_one zero_le_one (by norm_num)
  (lipschitzOnWith_gradient_half_mul_norm_sq _)

end Transformer.Grokking.Protocol.AdamConvergence
