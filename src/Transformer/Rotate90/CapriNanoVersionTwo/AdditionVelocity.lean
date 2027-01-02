module

public import Transformer.Rotate90.CapriNanoVersionTwo.AdditionDerivative

/-!
# Test motions for normalized addition parameters

Source `experiments/capri_nano/gradient_average.md`, §2. Scale a single
coordinate direction by the radius, then scale the whole raw vector
by the squared radius. Their effective velocities remain bounded.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

/-- Raw radius of one row or column, with its corresponding offset. -/
noncomputable def additionRadius (weight : AdditionWeights) (group : AdditionGroup) : ℝ :=
  groupRadius (additionOffset group) (additionGroupRow weight group)

/-- Gradient average note, (3). Positivity also holds at the origin. -/
theorem additionRadiusPositive (weight : AdditionWeights) (group : AdditionGroup) :
    0 < additionRadius weight group :=
  Real.sqrt_pos.mpr (add_pos_of_pos_of_nonneg (additionOffsetPositive group)
    (Finset.sum_nonneg fun _ _ => sq_nonneg _))

/-- Gradient average note, (3). Squaring the raw radius recovers the
offset plus the squared group norm. -/
theorem additionRadiusSquare (weight : AdditionWeights) (group : AdditionGroup) :
    additionRadius weight group ^ 2 =
      additionOffset group + ∑ channel, weight (group, channel) ^ 2 :=
  Real.sq_sqrt (add_pos_of_pos_of_nonneg (additionOffsetPositive group)
    (Finset.sum_nonneg fun _ _ => sq_nonneg _)).le

/-- Gradient average note, (3). The group is in the componentwise unit box. -/
theorem additionDirectionBound (weight : AdditionWeights) (group : AdditionGroup)
    (channel : AdditionChannel) :
    |effectiveWeights additionOffset weight group channel| ≤ 1 :=
  (groupCoordinatesBounded (additionOffsetPositive group)
    (additionGroupRow weight group)).1 channel

/-- Gradient average note, (4). A motion of size `r` in one coordinate
has normalized velocity bounded by two in the maximum norm. -/
theorem additionCoordinateVelocity (weight : AdditionWeights) (group : AdditionGroup)
    (index : AdditionChannel) :
    ‖groupVelocity (additionOffset group) (additionGroupRow weight group)
      (fun channel => if channel = index then additionRadius weight group else 0)‖ ≤ 2 := by
  let radius := additionRadius weight group
  let direction := effectiveWeights additionOffset weight group
  have positive : 0 < radius := additionRadiusPositive weight group
  apply (pi_norm_le_iff_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)).mpr
  intro channel
  rw [Real.norm_eq_abs]
  change |((if channel = index then radius else 0) - direction channel *
    ∑ other, direction other * (if other = index then radius else 0)) / radius| ≤ 2
  simp only [mul_ite, mul_zero, Fintype.sum_ite_eq']
  have expression : ((if channel = index then radius else 0) -
      direction channel * (direction index * radius)) / radius =
      (if channel = index then 1 else 0) - direction channel * direction index := by
    split <;> field_simp
    ring
  rw [expression]
  apply le_trans (abs_sub _ _)
  have product : |direction channel * direction index| ≤ 1 := by
    rw [abs_mul]
    exact le_trans (mul_le_mul (additionDirectionBound weight group channel)
      (additionDirectionBound weight group index) (abs_nonneg _) zero_le_one) (by norm_num)
  split <;> simp only [abs_one, abs_zero] <;> linarith only [product]

/-- Gradient average note, (5). A raw motion `r² w` produces effective
velocity exactly `a u`. This uses the positive normalization offset. -/
theorem additionRadialVelocity (weight : AdditionWeights) (group : AdditionGroup) :
    ‖groupVelocity (additionOffset group) (additionGroupRow weight group)
      (fun channel => additionRadius weight group ^ 2 * weight (group, channel))‖ ≤
        additionOffset group := by
  let radius := additionRadius weight group
  let direction := effectiveWeights additionOffset weight group
  have positive : 0 < radius := additionRadiusPositive weight group
  have projection : (∑ channel, direction channel * (radius ^ 2 * weight (group, channel))) =
      radius * ∑ channel, weight (group, channel) ^ 2 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro channel _
    change weight (group, channel) / radius * (radius ^ 2 * weight (group, channel)) = _
    field_simp
  apply (pi_norm_le_iff_of_nonneg (additionOffsetPositive group).le).mpr
  intro channel
  rw [Real.norm_eq_abs]
  change |(radius ^ 2 * weight (group, channel) - direction channel *
    (∑ index, direction index * (radius ^ 2 * weight (group, index)))) / radius| ≤ _
  rw [projection]
  have expression : (radius ^ 2 * weight (group, channel) - direction channel *
      (radius * ∑ index, weight (group, index) ^ 2)) / radius =
      additionOffset group * direction channel := by
    have square : radius ^ 2 = additionOffset group + ∑ index, weight (group, index) ^ 2 :=
      additionRadiusSquare weight group
    change (radius ^ 2 * weight (group, channel) - weight (group, channel) / radius *
      (radius * ∑ index, weight (group, index) ^ 2)) / radius =
      additionOffset group * (weight (group, channel) / radius)
    field_simp
    rw [square]
    ring
  rw [expression, abs_mul, abs_of_pos (additionOffsetPositive group)]
  exact le_trans (mul_le_mul_of_nonneg_left (additionDirectionBound weight group channel)
    (additionOffsetPositive group).le) (mul_one _).le

/-- Gradient average note, §2. Move one group and keep all other
parameters fixed in the directional derivative. -/
noncomputable def additionRowMotion (group : AdditionGroup) (motion : AdditionState) :
    AdditionWeights :=
  WithLp.toLp 2 (fun coordinate => if coordinate.1 = group then motion coordinate.2 else 0)

/-- Gradient average note, §2. The inner product against an isolated
motion selects precisely the 32 entries of the requested group. -/
theorem additionRowMotionInner (weight : AdditionWeights) (group : AdditionGroup)
    (motion : AdditionState) :
    inner ℝ weight (additionRowMotion group motion) =
      ∑ channel, weight (group, channel) * motion channel := by
  rw [PiLp.inner_apply, Fintype.sum_prod_type]
  simp only [Real.inner_apply, additionRowMotion, PiLp.toLp_apply, mul_ite, mul_zero,
    Finset.sum_ite_irrel, Finset.sum_const_zero, Fintype.sum_ite_eq']

/-- Gradient average note, §2. Inactive groups have zero velocity,
so the whole product norm is controlled by that of the active group. -/
theorem additionRowMotionBound (weight : AdditionWeights) (group : AdditionGroup)
    (motion : AdditionState) :
    ‖fun other => groupVelocity (additionOffset other) (additionGroupRow weight other)
      (additionGroupRow (additionRowMotion group motion) other)‖ ≤
    ‖groupVelocity (additionOffset group) (additionGroupRow weight group) motion‖ := by
  apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr
  intro other
  by_cases same : other = group
  · subst other
    have equal : additionGroupRow (additionRowMotion group motion) group = motion := by
      funext index
      simp only [additionGroupRow, additionRowMotion, PiLp.toLp_apply, ite_eq_left]
    rw [equal]
  · have inactive : groupVelocity (additionOffset other) (additionGroupRow weight other)
        (additionGroupRow (additionRowMotion group motion) other) = 0 := by
      funext index
      simp only [groupVelocity, additionGroupRow, additionRowMotion, PiLp.toLp_apply,
        ite_eq_right same, mul_zero, Finset.sum_const_zero, sub_zero, zero_div]
      rfl
    rw [inactive, norm_zero]
    exact norm_nonneg _

end Transformer.Rotate90.CapriNanoVersionTwo
