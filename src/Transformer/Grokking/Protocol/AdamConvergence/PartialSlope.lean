module

public import Transformer.Grokking.Protocol.AdamConvergence.DescentLyapunov
public import Transformer.Grokking.Protocol.AdamConvergence.PartialLyapunov

/-!
# The Lyapunov gradient of a partially decayed AdamW against the direction of its update

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `finish_backward`;
`review/flat_spectrum.md`, items WD13 and WD17. With exact moments a coordinate `x` with the
gradient `g`, the factor `c` of its gradient and the decay `d` moves by `-rate · u` with
`u = d x + φ(c g)`, `φ(s) = s / (|s| + ε)`, and the slope of the Lyapunov function is
`s = g + ε h'(x)`. Either the coordinate is decayed and `c = 1`, which is item WD17, or `d = 0`, the
slope is `g` and `u = φ(c g)`. In both cases, for `0 < c ≤ 1`,

* `ε u² ≤ s u` (`eps_mul_sq_dampedDirection_le`): for `d = 0` item WD17 at the slope `c g` gives
  `ε u² ≤ c g u`, and `c g u ≤ g u`;
* `|s| ≤ (M + ε)² / (ε c₀) · |u|` when `c ≥ c₀` and `|c g|`, `|ε h'(x)|` are at most `M`
  (`abs_totalSlope_le_dampedDirection`): for `d = 0` item WD17 bounds `|c g|`, and
  `|g| ≤ |c g| / c₀`.

On the box with `decay · radius < 1` the gradient of the Lyapunov function is Lipschitz
(`lipschitzOnWith_partialPenalizedGradient`): only the penalties of the decayed coordinates add to
the constant of the gradient of the loss.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open scoped NNReal

variable {eps decay : ℝ}

/-- **The direction of the update goes down the Lyapunov function** at one coordinate, which has no
decay or an unscaled gradient. -/
theorem eps_mul_sq_dampedDirection_le (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay)
    {coordinate factor : ℝ} (inside : decay * |coordinate| < 1) (factor_pos : 0 < factor)
    (factor_le : factor ≤ 1) (split : decay = 0 ∨ factor = 1) (slope : ℝ) :
    eps * (decay * coordinate + normalizedSlope eps (factor * slope)) ^ 2 ≤
      (slope + eps * penaltySlope decay coordinate) *
        (decay * coordinate + normalizedSlope eps (factor * slope)) := by
  have bound := eps_mul_sq_direction_le eps_pos decay_nonneg inside (factor * slope)
  rcases split with rfl | rfl
  · simp only [penaltySlope, zero_mul, zero_div, mul_zero, add_zero, zero_add] at bound ⊢
    set direction := normalizedSlope eps (factor * slope)
    have aligned : 0 ≤ factor * (slope * direction) := by
      rw [← mul_assoc]
      exact (mul_nonneg eps_pos.le (sq_nonneg direction)).trans bound
    have product := nonneg_of_mul_nonneg_right aligned factor_pos
    nlinarith [mul_le_mul_of_nonneg_right factor_le product]
  · rw [one_mul] at bound ⊢
    exact bound

/-- **The slope of the Lyapunov function is bounded by the direction** at one coordinate, which has
no decay or an unscaled gradient. -/
theorem abs_totalSlope_le_dampedDirection (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay)
    {coordinate factor least : ℝ} (inside : decay * |coordinate| < 1) (least_pos : 0 < least)
    (least_le : least ≤ 1) (le_factor : least ≤ factor) (split : decay = 0 ∨ factor = 1)
    {slope bound : ℝ} (slope_le : |factor * slope| ≤ bound)
    (penalty_le : |eps * penaltySlope decay coordinate| ≤ bound) :
    |slope + eps * penaltySlope decay coordinate| ≤ (bound + eps) ^ 2 / eps / least *
      |decay * coordinate + normalizedSlope eps (factor * slope)| := by
  have total := abs_totalSlope_le eps_pos decay_nonneg inside slope_le penalty_le
  rw [div_mul_eq_mul_div, le_div_iff₀ least_pos]
  refine le_trans ?_ total
  rcases split with rfl | rfl
  · simp only [penaltySlope, zero_mul, zero_div, mul_zero, add_zero]
    rw [abs_mul, abs_of_pos (least_pos.trans_le le_factor), mul_comm]
    exact mul_le_mul_of_nonneg_right le_factor (abs_nonneg _)
  · rw [one_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) least_le

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ} {decays : ι → Bool}
  {radius bound : ℝ}

omit [Fintype ι] in
/-- A decayed coordinate of a point of the box is in the open box of the decay. -/
lemma decay_mul_abs_lt_of_mem (decay_nonneg : 0 ≤ decay) (radius_lt : decay * radius < 1)
    {point : EuclideanSpace ℝ ι} (member : point ∈ coordinateBox (partialRadii decays radius bound))
    (coordinate : ι) (decayed : decays coordinate) : decay * |point coordinate| < 1 := by
  have position := member coordinate
  rw [partialRadii, ite_eq_left decayed] at position
  exact (mul_le_mul_of_nonneg_left position decay_nonneg).trans_lt radius_lt

/-- **The gradient of the Lyapunov function is Lipschitz in the box.** -/
theorem lipschitzOnWith_partialPenalizedGradient (eps_nonneg : 0 ≤ eps) (decay_nonneg : 0 ≤ decay)
    (radius_lt : decay * radius < 1) {smoothness : ℝ≥0}
    (lipschitz : LipschitzOnWith smoothness (gradient loss)
      (coordinateBox (partialRadii decays radius bound))) :
    LipschitzOnWith (smoothness + (eps * (decay / (1 - decay * radius) ^ 2)).toNNReal)
      (partialPenalizedGradient loss eps decay decays)
      (coordinateBox (partialRadii decays radius bound)) := by
  have constant_nonneg : 0 ≤ eps * (decay / (1 - decay * radius) ^ 2) := by positivity
  refine LipschitzOnWith.of_dist_le_mul fun first first_mem second second_mem => ?_
  rw [NNReal.coe_add, Real.coe_toNNReal _ constant_nonneg, dist_eq_norm, dist_eq_norm]
  have split : partialPenalizedGradient loss eps decay decays first -
      partialPenalizedGradient loss eps decay decays second =
      (gradient loss first - gradient loss second) + WithLp.toLp 2 fun coordinate =>
        eps * (penaltySlope (coordinateDecay decay decays coordinate) (first coordinate) -
          penaltySlope (coordinateDecay decay decays coordinate) (second coordinate)) := by
    ext coordinate
    simp only [partialPenalizedGradient, PiLp.sub_apply, PiLp.add_apply]
    ring
  rw [split, add_mul]
  refine (norm_add_le _ _).trans (add_le_add (lipschitz.norm_sub_le first_mem second_mem) ?_)
  refine norm_le_mul_norm_of_forall constant_nonneg fun coordinate => ?_
  rw [abs_mul, abs_of_nonneg eps_nonneg, mul_assoc, PiLp.sub_apply]
  refine mul_le_mul_of_nonneg_left ?_ eps_nonneg
  have first_le := first_mem coordinate
  have second_le := second_mem coordinate
  rcases decision : decays coordinate
  · simp only [coordinateDecay, decision, penaltySlope, zero_mul, zero_div, sub_self, abs_zero,
      Bool.false_eq_true, ite_false]
    positivity
  · simp only [partialRadii, decision, ite_true] at first_le second_le
    simpa [coordinateDecay, decision] using
      abs_penaltySlope_sub_le decay_nonneg radius_lt first_le second_le

omit [Fintype ι] in
/-- **The penalty of a coordinate of the box has a bounded slope.** -/
theorem abs_eps_mul_penaltySlope_le (eps_nonneg : 0 ≤ eps) (decay_nonneg : 0 ≤ decay)
    (radius_lt : decay * radius < 1) {point : EuclideanSpace ℝ ι}
    (member : point ∈ coordinateBox (partialRadii decays radius bound)) (coordinate : ι) :
    |eps * penaltySlope (coordinateDecay decay decays coordinate) (point coordinate)| ≤
      eps * (1 / (1 - decay * radius)) := by
  rw [abs_mul, abs_of_nonneg eps_nonneg]
  refine mul_le_mul_of_nonneg_left ?_ eps_nonneg
  have position := member coordinate
  rcases decision : decays coordinate
  · have : 0 < 1 - decay * radius := by linarith
    simpa [coordinateDecay, decision, penaltySlope] using this.le
  · simp only [partialRadii, decision, ite_true] at position
    simpa [coordinateDecay, decision] using abs_penaltySlope_le decay_nonneg radius_lt position

/-! The witnesses: `ε = 1`, the slope `1` with the factor `1/2` without decay, and with the factor
`1` at the coordinate `1/2` with decay `1`; the loss `‖x‖² / 2` on two coordinates of which the
first is decayed, in the box with the radii `1/2` and `3`. -/

example := eps_mul_sq_dampedDirection_le (eps := 1) (decay := 0) (coordinate := 5)
  (factor := 1 / 2) one_pos le_rfl (by norm_num) (by norm_num) (by norm_num) (Or.inl rfl) 1

example := eps_mul_sq_dampedDirection_le (eps := 1) (decay := 1) (coordinate := 1 / 2)
  (factor := 1) one_pos zero_le_one (by norm_num [abs_of_pos]) one_pos le_rfl (Or.inr rfl) 1

example := abs_totalSlope_le_dampedDirection (eps := 1) (decay := 0) (coordinate := 5)
  (factor := 1 / 2) (least := 1 / 4) (slope := 1) (bound := 1) one_pos le_rfl (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (Or.inl rfl) (by norm_num [abs_of_pos])
  (by norm_num [penaltySlope])

/-- The point `(1/2, 3)` is in the box with the radii `1/2` and `3`. -/
lemma half_three_mem_coordinateBox : (WithLp.toLp 2 ![1 / 2, 3] : EuclideanSpace ℝ (Fin 2)) ∈
    coordinateBox (partialRadii (fun index : Fin 2 => index = 0) (1 / 2) 3) := fun index => by
  fin_cases index <;> norm_num [partialRadii, abs_of_pos]

example := decay_mul_abs_lt_of_mem (decay := 1) zero_le_one (by norm_num)
  half_three_mem_coordinateBox 0 (by simp)

example := lipschitzOnWith_partialPenalizedGradient (eps := 1) (decay := 1) (radius := 1 / 2)
  (bound := 3) (decays := fun index : Fin 2 => index = 0) zero_le_one zero_le_one (by norm_num)
  (lipschitzOnWith_gradient_half_mul_norm_sq _)

example := abs_eps_mul_penaltySlope_le (eps := 1) (decay := 1) zero_le_one zero_le_one
  (by norm_num) half_three_mem_coordinateBox 1

end Transformer.Grokking.Protocol.AdamConvergence
