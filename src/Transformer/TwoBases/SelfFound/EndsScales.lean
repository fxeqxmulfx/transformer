module

public import Transformer.TwoBases.SelfFound.JointWell
public import Mathlib.Topology.Order.IntermediateValue

/-!
# The scales at which a network with several waves rests

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`). This file is about real numbers.

* `exists_rest_scales`: for a weight decay below an explicit bound, a number `depth` near `1` and
  sizes `first` and `second` of the functions in the two layers at which a network with `count`
  waves is at rest. There each of its waves has the share `depth ^ 3` of what the labels ask for.
* `well_le_of_rest`: the value there, from above.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Set

/-- **The scales at rest.** -/
theorem exists_rest_scales {count decay root : ℝ} (count_pos : 0 < count) (decay_pos : 0 < decay)
    (root_pos : 0 < root) (small : decay * (√(864 * count) * root) < 4000 * count) :
    ∃ depth first second : ℝ, 0 < depth ∧ 0 < first ∧ 0 < second ∧
      942 / 1000 ≤ depth ∧ depth ^ 3 < 1 ∧
      decay * (√(864 * count) * root) = 9312 * count * (3 * (depth ^ 2 * (1 - depth ^ 3))) ∧
      first * second = root * depth ∧ 96 * first ^ 2 = count * second ^ 2 ∧
      decay * second ^ 2 = 9312 * (depth ^ 3 * (1 - depth ^ 3)) := by
  let pressure : ℝ → ℝ := fun x => 9312 * count * (3 * (x ^ 2 * (1 - x ^ 3)))
  have continuous : ContinuousOn pressure (Icc (942 / 1000) 1) := by
    unfold pressure; fun_prop
  obtain ⟨target, target_eq⟩ : ∃ target, target = decay * (√(864 * count) * root) := ⟨_, rfl⟩
  have target_pos : 0 < target := by rw [target_eq]; positivity
  rw [← target_eq] at small ⊢
  obtain ⟨depth, ⟨low, high⟩, value⟩ := intermediate_value_Icc' (by norm_num) continuous
    (show target ∈ Icc (pressure 1) (pressure (942 / 1000)) by
      constructor
      · simp only [pressure]; norm_num; exact target_pos.le
      · simp only [pressure]; norm_num; linarith)
  have depth_pos : 0 < depth := by linarith
  have shallow : depth ^ 3 < 1 := by
    refine pow_lt_one₀ depth_pos.le (lt_of_le_of_ne high fun one => ?_) three_ne_zero
    rw [one] at value
    simp only [pressure] at value
    norm_num at value
    linarith
  set stretch := √(96 / count) with hstretch
  have stretch_pos : 0 < stretch := by positivity
  have stretch_sq : stretch ^ 2 * count = 96 := by
    rw [hstretch, Real.sq_sqrt (by positivity)]; field_simp
  have product_pos : 0 < root * depth := mul_pos root_pos depth_pos
  set second := √(stretch * (root * depth)) with hsecond
  have second_pos : 0 < second := by positivity
  have second_sq : second ^ 2 = stretch * (root * depth) := Real.sq_sqrt (by positivity)
  have whole : √(864 * count) = 3 * count * stretch := by
    rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
    linear_combination -9 * count * stretch_sq
  refine ⟨depth, root * depth / second, second, depth_pos, by positivity, second_pos, low, shallow,
    value.symm, div_mul_cancel₀ _ second_pos.ne', ?_, ?_⟩
  · rw [div_pow, second_sq, mul_div_assoc', div_eq_iff (by positivity)]
    linear_combination -(root * depth) ^ 2 * stretch_sq
  · rw [second_sq]
    have h : 9312 * count * (3 * (depth ^ 2 * (1 - depth ^ 3))) = target := value
    rw [target_eq, whole] at h
    refine mul_left_cancel₀ (mul_pos three_pos count_pos).ne' ?_
    linear_combination -depth * h

/-- **The value at rest** is at most what the waves would leave at their full size, plus the weight
decay of that size. -/
lemma well_le_of_rest {depth : ℝ} (deep : 942 / 1000 ≤ depth) :
    well 1 depth depth ≤ -1 / 2 + 3 * (depth ^ 2 * (1 - depth ^ 3)) := by
  have slack : 0 ≤ 1 + 2 * depth + 3 * depth ^ 2 + 4 * depth ^ 3 + 5 * depth ^ 4 -
      2 * (1 + 2 * depth) := by
    have h₂ : (942 / 1000) ^ 2 ≤ depth ^ 2 := pow_le_pow_left₀ (by norm_num) deep 2
    have h₃ : (942 / 1000) ^ 3 ≤ depth ^ 3 := pow_le_pow_left₀ (by norm_num) deep 3
    have h₄ : (942 / 1000) ^ 3 * depth ≤ depth ^ 4 := by
      calc _ ≤ depth ^ 3 * depth := mul_le_mul_of_nonneg_right h₃ (by linarith)
        _ = _ := by ring
    norm_num at h₂ h₃ h₄
    linarith
  have h := mul_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2) (sq_nonneg (1 - depth))) slack
  rw [well]
  linear_combination h

/-- Half of the nonzero waves and weight decay `1`. -/
example := exists_rest_scales (count := 48) (decay := 1) (root := 5) (by norm_num) one_pos
  (by norm_num) (by
    have : √(864 * 48 : ℝ) < 204 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
    linarith)

end Transformer.TwoBases.SelfFound
