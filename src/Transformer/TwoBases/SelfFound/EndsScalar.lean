module

public import Transformer.TwoBases.SelfFound.JointWell
public import Mathlib.Topology.Order.IntermediateValue

/-!
# Several waves with one first layer: the inequalities between real numbers

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`). This file is about real numbers.

* `slack_le`: a mean of cubes from below with a square to spare, for one number.
* `sum_strength_le`: the same for the strengths of several units of the second layer.
* `level_le_mul`: what a lower bound of a sixth power says of a square.
* `mean_le`: the costs of the two layers together from below.
* `exists_rest_scales`: for a weight decay below an explicit bound, a number `depth` near `1` and
  sizes `first` and `second` of the functions in the two layers at which a network with `count`
  waves rests (`EndsMinimum`). There each of its waves has the share `depth ^ 3` of what the labels
  ask for.
* `well_le_of_rest`: the value there, from above.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Set

/-- One number against its inverse cube, with a square to spare. -/
lemma slack_le {value share : ℝ} (value_pos : 0 < value) (share_eq : share * value ^ 3 = 1)
    (share_le : share ≤ 2) :
    1 - (share - 1) / 3 + 1 / 9 * (share - 1) ^ 2 ≤ value := by
  have cube : 1 / 2 ≤ value ^ 3 := by nlinarith [pow_pos value_pos 3]
  have low : 79 / 100 ≤ value := by
    by_contra less
    have := pow_lt_pow_left₀ (not_le.mp less) value_pos.le three_ne_zero
    norm_num at this
    linarith
  have rest : 0 ≤ 9 * value ^ 5 + 5 * value ^ 4 + value ^ 3 - 3 * value ^ 2 - 2 * value - 1 := by
    have h₂ : (79 / 100) ^ 2 ≤ value ^ 2 := pow_le_pow_left₀ (by norm_num) low 2
    have h₃ : (79 / 100) ^ 3 ≤ value ^ 3 := pow_le_pow_left₀ (by norm_num) low 3
    have split :
        9 * value ^ 5 + 5 * value ^ 4 + value ^ 3 - 3 * value ^ 2 - 2 * value - 1 =
        value ^ 2 * (9 * value ^ 3 - 3) + (5 * value ^ 4 + value ^ 3 - 2 * value - 1) := by ring
    have fourth : (79 / 100) ^ 3 * value ≤ value ^ 4 := by
      calc _ ≤ value ^ 3 * value := mul_le_mul_of_nonneg_right h₃ value_pos.le
        _ = _ := by ring
    have first : (79 / 100) ^ 2 * (3 / 2) ≤ value ^ 2 * (9 * value ^ 3 - 3) :=
      mul_le_mul h₂ (by linarith) (by norm_num) (sq_nonneg value)
    rw [split]
    norm_num at h₃ fourth first
    linarith
  have key : 0 ≤ value ^ 6 * (value - (1 - (share - 1) / 3 + 1 / 9 * (share - 1) ^ 2)) := by
    have expand : value ^ 6 * (value - (1 - (share - 1) / 3 + 1 / 9 * (share - 1) ^ 2)) =
        1 / 9 * ((value - 1) ^ 2 *
          (9 * value ^ 5 + 5 * value ^ 4 + value ^ 3 - 3 * value ^ 2 - 2 * value - 1)) := by
      linear_combination (5 / 9 * value ^ 3 - 1 / 9 * (share * value ^ 3 + 1)) * share_eq
    rw [expand]
    positivity
  exact sub_nonneg.mp (nonneg_of_mul_nonneg_right key (pow_pos value_pos 6))

/-- **Strengths of several units with a given sum of inverse cubes.** `mean` is the strength that
all would have if they were equal, and `share r` says how far unit `r` is from it. -/
lemma sum_strength_le {J : Type*} [Fintype J] {strength share : J → ℝ} {mean : ℝ}
    (mean_pos : 0 < mean) (strength_pos : ∀ r, 0 < strength r)
    (share_eq : ∀ r, share r * strength r ^ 3 = mean ^ 3) (share_le : ∀ r, share r ≤ 2)
    (total : ∑ r, share r = Fintype.card J) :
    mean * (Fintype.card J + 1 / 9 * ∑ r, (share r - 1) ^ 2) ≤ ∑ r, strength r := by
  have term (r : J) : mean * (1 - (share r - 1) / 3 + 1 / 9 * (share r - 1) ^ 2) ≤ strength r := by
    have h := slack_le (value := strength r / mean) (div_pos (strength_pos r) mean_pos)
      (by rw [div_pow, ← mul_div_assoc, share_eq, div_self (pow_pos mean_pos 3).ne']) (share_le r)
    calc _ ≤ mean * (strength r / mean) := mul_le_mul_of_nonneg_left h mean_pos.le
      _ = _ := mul_div_cancel₀ _ mean_pos.ne'
  refine le_trans (le_of_eq ?_) (sum_le_sum fun r _ => term r)
  rw [← mul_sum]
  congr 1
  rw [sum_add_distrib, sum_sub_distrib, ← sum_div, sum_sub_distrib, total, ← mul_sum]
  simp

/-- A square from a sixth power that is only nearly full. -/
lemma level_le_mul {root level defect product : ℝ} (defect_nonneg : 0 ≤ defect)
    (defect_le : defect ≤ 1)
    (product_nonneg : 0 ≤ product)
    (cube : root ^ 6 * level ^ 6 / (1 + 6 * defect) ≤ product ^ 3) :
    (root * level * (1 - defect)) ^ 2 ≤ product := by
  have full : (1 - defect) ^ 6 * (1 + 6 * defect) ≤ 1 := by
    have h₁ : 1 - defect ≤ Real.exp (-defect) := by linarith [Real.add_one_le_exp (-defect)]
    have h₂ : 1 + 6 * defect ≤ Real.exp (6 * defect) := by
      linarith [Real.add_one_le_exp (6 * defect)]
    calc _ ≤ Real.exp (-defect) ^ 6 * Real.exp (6 * defect) :=
          mul_le_mul (pow_le_pow_left₀ (by linarith) h₁ 6) h₂ (by positivity) (by positivity)
      _ = 1 := by
          rw [← Real.exp_natCast_mul, ← Real.exp_add]
          simp
  refine le_of_pow_le_pow_left₀ three_ne_zero product_nonneg (le_trans ?_ cube)
  rw [le_div_iff₀ (by positivity)]
  calc _ = root ^ 6 * level ^ 6 * ((1 - defect) ^ 6 * (1 + 6 * defect)) := by ring
    _ ≤ root ^ 6 * level ^ 6 * 1 := mul_le_mul_of_nonneg_left full (by positivity)
    _ = _ := mul_one _

/-- **The costs of the two layers** `288 * first` and `3 * count * second` add up to at least twice
the root of their product. -/
lemma mean_le {first second count reach : ℝ} (first_nonneg : 0 ≤ first)
    (second_nonneg : 0 ≤ second) (count_nonneg : 0 ≤ count)
    (product : reach ^ 2 ≤ first * second) :
    2 * (√(864 * count) * reach) ≤ 288 * first + 3 * count * second := by
  refine le_of_sq_le_sq ?_ (by positivity)
  have root : √(864 * count) ^ 2 = 864 * count := Real.sq_sqrt (by positivity)
  calc _ = 4 * √(864 * count) ^ 2 * reach ^ 2 := by ring
    _ = 4 * (864 * count) * reach ^ 2 := by rw [root]
    _ ≤ 4 * (864 * count) * (first * second) := by gcongr
    _ ≤ _ := by nlinarith [sq_nonneg (288 * first - 3 * count * second)]

/-- Two strengths, both `1`. -/
example := sum_strength_le (J := Fin 2) (strength := fun _ => 1) (share := fun _ => 1) (mean := 1)
  one_pos (fun _ => one_pos) (by simp) (by norm_num) (by simp)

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
