module

public import Transformer.CapriMilli.V3.SpreadActivation
public import Mathlib.Analysis.Calculus.LHopital

/-!
# Five units that multiply, to second order

Source: `experiments/capri_milli_v3/README.md`, *The model*: the activation is
`f(x) = c tanh(x / c) σ(x)`. The combinations of units are not in the source; the checkpoint of
`BlindGuess` and its direction use them.

`bend c gate x = f(x) + f(-x) + 2 f(gate) - f(gate + x) - f(gate - x)` is what five units with the
readings `x`, `-x`, `gate`, `gate + x` and `gate - x` can add up to.

* `bend_gate_zero`, `bend_zero`: it is `0` for `gate = 0` whatever `x` is, and for `x = 0` whatever
  the gate is.
* `exists_tendsto_bend`: for `gate > 0` it grows with the square of `x`, because the activation is
  bent most at `0`: its second derivative is `1 / 2` there and less at every positive number.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology

@[simp] lemma boundedSilu_zero (activationBound : ℝ) : boundedSilu activationBound 0 = 0 := by
  simp [boundedSilu]

lemma boundedSilu_pos {activationBound value : ℝ} (bound_pos : 0 < activationBound)
    (value_pos : 0 < value) : 0 < boundedSilu activationBound value := by
  have inner : 0 < Real.tanh (value / activationBound) := by
    rw [Real.tanh_eq_sinh_div_cosh]
    exact div_pos (Real.sinh_pos_iff.2 (div_pos value_pos bound_pos)) (Real.cosh_pos _)
  exact mul_pos (mul_pos bound_pos inner) (Real.sigmoid_pos value)

lemma boundedSilu_neg (activationBound value : ℝ) : boundedSilu activationBound (-value) =
    -(activationBound * Real.tanh (value / activationBound) * Real.sigmoid (-value)) := by
  rw [boundedSilu, neg_div, Real.tanh_neg]
  ring

/-- **Below `-1` the activation comes back to `0`**: it is negative at `-1` and at `-2`, and nearer
to `0` at `-2`. -/
lemma boundedSilu_neg_one_le {activationBound : ℝ} (bound_pos : 0 < activationBound) :
    boundedSilu activationBound (-1) ≤ boundedSilu activationBound (-2) ∧
      boundedSilu activationBound (-2) ≤ 0 := by
  have small : 0 ≤ Real.tanh (1 / activationBound) := by
    rw [Real.tanh_eq_sinh_div_cosh]
    exact div_nonneg (Real.sinh_nonneg_iff.2 (by positivity)) (Real.cosh_pos _).le
  have twice : Real.tanh (2 / activationBound) ≤ 2 * Real.tanh (1 / activationBound) := by
    have formula : Real.tanh (2 / activationBound) = 2 * Real.tanh (1 / activationBound) /
        (1 + Real.tanh (1 / activationBound) ^ 2) := by
      have cosine := (Real.cosh_pos (1 / activationBound)).ne'
      rw [show 2 / activationBound = 2 * (1 / activationBound) by ring, Real.tanh_eq_sinh_div_cosh,
        Real.sinh_two_mul, Real.cosh_two_mul, Real.tanh_eq_sinh_div_cosh]
      field_simp
    rw [formula]
    exact div_le_self (by positivity) (by nlinarith [sq_nonneg (Real.tanh (1 / activationBound))])
  have half : 2 * Real.sigmoid (-2) ≤ Real.sigmoid (-1) := by
    have large := Real.exp_one_gt_d9
    have square : Real.exp 2 = Real.exp 1 * Real.exp 1 := by
      rw [← Real.exp_add]
      norm_num
    rw [Real.sigmoid_def, Real.sigmoid_def, neg_neg, neg_neg, ← one_div, ← one_div, mul_one_div,
      div_le_div_iff₀ (by positivity) (by positivity), square]
    nlinarith
  have large : 0 ≤ Real.tanh (2 / activationBound) := by
    rw [Real.tanh_eq_sinh_div_cosh]
    exact div_nonneg (Real.sinh_nonneg_iff.2 (by positivity)) (Real.cosh_pos _).le
  have below := Real.sigmoid_pos (-2)
  rw [boundedSilu_neg, boundedSilu_neg]
  refine ⟨neg_le_neg ?_, neg_nonpos.2 (by positivity)⟩
  calc activationBound * Real.tanh (2 / activationBound) * Real.sigmoid (-2) ≤
        activationBound * (2 * Real.tanh (1 / activationBound)) * Real.sigmoid (-2) := by gcongr
    _ = activationBound * Real.tanh (1 / activationBound) * (2 * Real.sigmoid (-2)) := by ring
    _ ≤ _ := by gcongr

/-- What five units with the readings `x`, `-x`, `gate`, `gate + x` and `gate - x` add up to. -/
noncomputable def bend (activationBound gate value : ℝ) : ℝ :=
  boundedSilu activationBound value + boundedSilu activationBound (-value) +
    2 * boundedSilu activationBound gate - boundedSilu activationBound (gate + value) -
      boundedSilu activationBound (gate - value)

lemma bend_gate_zero (activationBound value : ℝ) : bend activationBound 0 value = 0 := by
  simp [bend]

lemma bend_zero (activationBound gate : ℝ) : bend activationBound gate 0 = 0 := by
  simp [bend]
  ring

lemma continuous_bend {activationBound : ℝ} (bound_pos : 0 < activationBound) (gate : ℝ) :
    Continuous (bend activationBound gate) := by
  have smooth : Continuous (boundedSilu activationBound) :=
    continuous_iff_continuousAt.2 fun value => (boundedSilu_hasDerivAt bound_pos value).continuousAt
  unfold bend
  fun_prop

/-- **With an open gate the five units add up to a square**, up to smaller terms. -/
theorem exists_tendsto_bend {activationBound gate : ℝ} (bound_pos : 0 < activationBound)
    (gate_pos : 0 < gate) : ∃ curvature > 0, Tendsto (fun value =>
      bend activationBound gate value / value ^ 2) (𝓝[≠] 0) (𝓝 curvature) := by
  set slope := fun value : ℝ => (1 - Real.tanh (value / activationBound) ^ 2) * Real.sigmoid value +
    activationBound * Real.tanh (value / activationBound) *
      (Real.sigmoid value * (1 - Real.sigmoid value)) with slope_eq
  set curve := fun value : ℝ => -(2 / activationBound * Real.tanh (value / activationBound) *
      (1 - Real.tanh (value / activationBound) ^ 2) * Real.sigmoid value) +
    2 * ((1 - Real.tanh (value / activationBound) ^ 2) *
      (Real.sigmoid value * (1 - Real.sigmoid value))) -
    activationBound * Real.tanh (value / activationBound) *
      (Real.sigmoid value * (1 - Real.sigmoid value)) * (2 * Real.sigmoid value - 1) with curve_eq
  have first (value : ℝ) : HasDerivAt (boundedSilu activationBound) (slope value) value :=
    boundedSilu_hasDerivAt bound_pos value
  have second (value : ℝ) : HasDerivAt slope (curve value) value := by
    have inner : HasDerivAt (fun value => Real.tanh (value / activationBound))
        ((1 - Real.tanh (value / activationBound) ^ 2) * (1 / activationBound)) value := by
      have composed := (tanh_hasDerivAt (value / activationBound)).comp value
        ((hasDerivAt_id value).div_const activationBound)
      exact composed
    have sigma := Real.hasDerivAt_sigmoid value
    refine ((((inner.fun_pow 2).const_sub 1).fun_mul sigma).fun_add
      ((inner.const_mul activationBound).fun_mul
        (sigma.fun_mul (sigma.const_sub 1)))).congr_deriv ?_
    rw [curve_eq]
    field_simp
    ring
  have middle : curve 0 = 1 / 2 := by
    norm_num [curve_eq, Real.sigmoid_zero]
  have less : curve gate < 1 / 2 := by
    have tangent_pos : 0 < Real.tanh (gate / activationBound) := by
      rw [Real.tanh_eq_sinh_div_cosh]
      exact div_pos (Real.sinh_pos_iff.2 (div_pos gate_pos bound_pos)) (Real.cosh_pos _)
    have tangent_lt := Real.tanh_lt_one (gate / activationBound)
    have half : 1 / 2 < Real.sigmoid gate := by
      have order := Real.sigmoid_lt gate_pos
      rwa [Real.sigmoid_zero, ← one_div] at order
    have below := Real.sigmoid_lt_one gate
    have square : 0 < 1 - Real.tanh (gate / activationBound) ^ 2 := by nlinarith
    have weight : 0 < Real.sigmoid gate * (1 - Real.sigmoid gate) :=
      mul_pos (by linarith) (by linarith)
    have quarter : Real.sigmoid gate * (1 - Real.sigmoid gate) ≤ 1 / 4 := by
      nlinarith [sq_nonneg (Real.sigmoid gate - 1 / 2)]
    have one : 0 < 2 / activationBound * Real.tanh (gate / activationBound) *
        (1 - Real.tanh (gate / activationBound) ^ 2) * Real.sigmoid gate := by
      have positive : 0 < Real.sigmoid gate := by linarith
      positivity
    have two : 0 < activationBound * Real.tanh (gate / activationBound) *
        (Real.sigmoid gate * (1 - Real.sigmoid gate)) * (2 * Real.sigmoid gate - 1) :=
      mul_pos (by positivity) (by linarith)
    have three : (1 - Real.tanh (gate / activationBound) ^ 2) *
        (Real.sigmoid gate * (1 - Real.sigmoid gate)) ≤ 1 * (1 / 4) :=
      mul_le_mul (by nlinarith) quarter weight.le zero_le_one
    rw [curve_eq]
    linarith
  set change := fun value : ℝ => slope value - slope (-value) - slope (gate + value) +
    slope (gate - value) with change_eq
  have moves (value : ℝ) : HasDerivAt (bend activationBound gate) (change value) value := by
    have back := (first (-value)).comp value (hasDerivAt_neg value)
    have ahead := (first (gate + value)).comp value ((hasDerivAt_id value).const_add gate)
    have behind := (first (gate - value)).comp value ((hasDerivAt_id value).const_sub gate)
    refine ((((first value).add back).add_const
      (2 * boundedSilu activationBound gate)).sub ahead |>.sub behind).congr_deriv ?_
    rw [change_eq]
    ring
  have turns : HasDerivAt change (2 * (1 / 2 - curve gate)) 0 := by
    have here := second 0
    have back : HasDerivAt (fun value : ℝ => slope (-value)) (curve 0 * -1) 0 := by
      have outer : HasDerivAt slope (curve 0) (-0) := by simpa using second 0
      exact outer.comp (0 : ℝ) (hasDerivAt_neg 0)
    have ahead : HasDerivAt (fun value : ℝ => slope (gate + value)) (curve gate * 1) 0 := by
      have outer : HasDerivAt slope (curve gate) (gate + 0) := by simpa using second gate
      exact outer.comp (0 : ℝ) ((hasDerivAt_id (0 : ℝ)).const_add gate)
    have behind : HasDerivAt (fun value : ℝ => slope (gate - value)) (curve gate * -1) 0 := by
      have outer : HasDerivAt slope (curve gate) (gate - 0) := by simpa using second gate
      exact outer.comp (0 : ℝ) ((hasDerivAt_id (0 : ℝ)).const_sub gate)
    refine (((here.fun_sub back).fun_sub ahead).fun_add behind).congr_deriv ?_
    rw [middle]
    ring
  refine ⟨1 / 2 - curve gate, by linarith, HasDerivAt.lhopital_zero_nhdsNE
    (.of_forall moves) (.of_forall fun value => hasDerivAt_pow 2 value) ?_ ?_ ?_ ?_⟩
  · filter_upwards [self_mem_nhdsWithin] with value other
    simpa using other
  · simpa only [bend_zero] using
      ((continuous_bend bound_pos gate).tendsto 0).mono_left nhdsWithin_le_nhds
  · simpa using ((continuous_pow 2 : Continuous fun value : ℝ => value ^ 2).tendsto 0).mono_left
      nhdsWithin_le_nhds
  · have start : change 0 = 0 := by simp [change_eq]
    have limit := (hasDerivAt_iff_tendsto_slope_zero.1 turns).div_const 2
    rw [mul_div_cancel_left₀ _ two_ne_zero] at limit
    refine limit.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with value other
    rw [zero_add, start, sub_zero, smul_eq_mul]
    simp only [Nat.cast_ofNat, Nat.add_one_sub_one, pow_one]
    field_simp

example := exists_tendsto_bend (activationBound := 6) (gate := 2) (by norm_num) (by norm_num)

example := boundedSilu_neg_one_le (activationBound := 6) (by norm_num)

end Transformer.CapriMilli.V3
