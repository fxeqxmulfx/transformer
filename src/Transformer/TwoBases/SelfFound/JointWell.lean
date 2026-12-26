module

public import Transformer.TwoBases.SelfFound.SizeThree
public import Mathlib.Topology.Algebra.Order.LiminfLimsup

/-!
# The well of one unit of a table

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. This file is about real numbers.

A unit of the first layer that serves the second layer alone, with the product `x` of the sizes of
its six functions, changes the loss by `x ^ 2 / 2 - gain * x`, and the weight decay costs a multiple
of `x ^ (1 / 3)`. With `x = level ^ 3` this is the function `well`.

* `eventually_well_le`: its critical point `depth` is a local minimum when
  `2 * gain < 5 * depth ^ 3`.
* `sum_well_le`: the loss of any number of units with one common second layer is at least the sum of
  their wells. The common part of the weight decay is shared among the units.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology

/-- The loss of a unit whose six functions have a product of sizes `level ^ 3`, when its pull is
`gain` and the weight decay is the one that lets it rest at `depth`. -/
noncomputable def well (gain depth level : ℝ) : ℝ :=
  1 / 2 * level ^ 6 - gain * level ^ 3 + 3 * (depth ^ 2 * (gain - depth ^ 3)) * level

/-- **The well has a local minimum** at a `depth` that is not too small. -/
lemma eventually_well_le {gain depth : ℝ} (depth_pos : 0 < depth)
    (deep : 2 * gain < 5 * depth ^ 3) :
    ∀ᶠ level in 𝓝 depth, well gain depth depth ≤ well gain depth level := by
  let slack : ℝ → ℝ := fun level => level ^ 4 + 2 * level ^ 3 * depth + 3 * level ^ 2 * depth ^ 2 +
    4 * level * depth ^ 3 + 5 * depth ^ 4 - 2 * gain * (level + 2 * depth)
  have continuous : Continuous slack := by fun_prop
  have positive : 0 < slack depth := by
    have : slack depth = 3 * depth * (5 * depth ^ 3 - 2 * gain) := by simp only [slack]; ring
    rw [this]
    exact mul_pos (by linarith) (by linarith)
  filter_upwards [(continuous.tendsto depth).eventually_const_lt positive] with level hlevel
  have factor : well gain depth level - well gain depth depth =
      1 / 2 * (level - depth) ^ 2 * slack level := by
    simp only [well, slack]; ring
  have := mul_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2) (sq_nonneg (level - depth)))
    hlevel.le
  linarith

example := eventually_well_le (gain := 2) (depth := 1) one_pos (by norm_num)

/-- The square of a product of three sizes is at most the cube of the mean of their squares. -/
lemma mul_le_sqrt_mean_cube (x y z : ℝ) :
    x * y * z ≤ √((x ^ 2 + y ^ 2 + z ^ 2) / 3) ^ 3 := by
  have mean := mul_le_mean_cube (sq_nonneg x) (sq_nonneg y) (sq_nonneg z)
  refine le_of_sq_le_sq ?_ (by positivity)
  calc (x * y * z) ^ 2 = x ^ 2 * y ^ 2 * z ^ 2 := by ring
    _ ≤ ((x ^ 2 + y ^ 2 + z ^ 2) / 3) ^ 3 := mean
    _ = (√((x ^ 2 + y ^ 2 + z ^ 2) / 3) ^ 2) ^ 3 := by rw [Real.sq_sqrt (by positivity)]
    _ = _ := by ring

/-- **Units with one common second layer cost at least their wells.** `cost j` is the mean of the
squared sizes of the three functions of unit `j` of the first layer, `common` the same for the unit
of the second layer, and `product j` the product of the six sizes. -/
lemma sum_well_le {J : Type*} [Fintype J] [Nonempty J] {cost product : J → ℝ}
    {common gain depth : ℝ}
    (cost_nonneg : ∀ j, 0 ≤ cost j) (common_nonneg : 0 ≤ common)
    (product_le : ∀ j, product j ≤ (√(cost j) * √common) ^ 3)
    (small : ∀ j, (√(cost j) * √common) ^ 3 ≤ gain)
    (deep : ∀ j, well gain depth depth ≤ well gain depth (√(cost j) * √common))
    {decay : ℝ} (decay_eq : decay = √(Fintype.card J) * (depth ^ 2 * (gain - depth ^ 3)))
    (decay_nonneg : 0 ≤ decay) :
    Fintype.card J * well gain depth depth ≤
      ∑ j, (1 / 2 * product j ^ 2 - gain * product j) +
        decay / 2 * (∑ j, 3 * cost j + 3 * common) := by
  have card_pos : (0 : ℝ) < Fintype.card J := Nat.cast_pos.mpr Fintype.card_pos
  set root : ℝ := √(Fintype.card J) with hroot
  have root_pos : 0 < root := Real.sqrt_pos.mpr card_pos
  have root_sq : root ^ 2 = Fintype.card J := Real.sq_sqrt card_pos.le
  have shared : decay / 2 * (∑ j, 3 * cost j + 3 * common) =
      ∑ j, 3 * decay / 2 * (cost j + common / root ^ 2) := by
    rw [← mul_sum, ← mul_sum, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, root_sq]
    field_simp
  have term (j : J) : well gain depth depth ≤ 1 / 2 * product j ^ 2 - gain * product j +
      3 * decay / 2 * (cost j + common / root ^ 2) := by
    set level := √(cost j) * √common with hlevel
    have mean : 2 * level / root ≤ cost j + common / root ^ 2 := by
      have h := sq_nonneg (√(cost j) - √common / root)
      have h₁ := Real.sq_sqrt (cost_nonneg j)
      have h₂ := Real.sq_sqrt common_nonneg
      have expand : (√(cost j) - √common / root) ^ 2 =
          √(cost j) ^ 2 - 2 * level / root + √common ^ 2 / root ^ 2 := by rw [hlevel]; ring
      rw [expand, h₁, h₂] at h
      linarith
    have price := mul_le_mul_of_nonneg_left mean (by positivity : 0 ≤ 3 * decay / 2)
    have rebuilt : 3 * decay / 2 * (2 * level / root) =
        3 * (depth ^ 2 * (gain - depth ^ 3)) * level := by
      rw [decay_eq]; field_simp
    have bowl : 1 / 2 * (level ^ 3) ^ 2 - gain * level ^ 3 ≤
        1 / 2 * product j ^ 2 - gain * product j := by
      nlinarith [mul_nonneg (sub_nonneg.mpr (product_le j)) (sub_nonneg.mpr (small j)),
        sq_nonneg (level ^ 3 - product j)]
    have := deep j
    simp only [well] at this ⊢
    rw [rebuilt] at price
    linarith
  calc _ = ∑ _j : J, well gain depth depth := by simp
    _ ≤ _ := sum_le_sum fun j _ => term j
    _ = _ := by rw [sum_add_distrib, shared]

/-- One unit whose functions have the size `1`, with pull `2`. -/
example := sum_well_le (J := Fin 1) (cost := fun _ => 1) (product := fun _ => 1) (common := 1)
  (gain := 2) (depth := 1) (fun _ => zero_le_one) zero_le_one (by simp) (by simp) (by simp)
  (decay := 1) (by norm_num) zero_le_one

end Transformer.TwoBases.SelfFound
