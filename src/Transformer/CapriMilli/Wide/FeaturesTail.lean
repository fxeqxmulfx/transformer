module

public import Transformer.CapriMilli.V3.ExistsUnits

/-!
# Coefficients read off the growth at infinity

Part of target T9a. If `1 - g x` falls like `exp (-rate x)`, then in a vanishing combination of the
functions `g (speed · time)` with different positive speeds the constant `1` drops out, and the
slowest speed left dominates what remains. So its coefficient is zero, and then all are
(`coefficient_eq_zero_of_tail`). When speeds coincide, the coefficients of each speed add up to
zero (`fiber_sum_eq_zero_of_tail`).

Two such functions `g` are parts of the activation `f(x) = c tanh(x / c) σ(x)` of
`experiments/capri_milli_v3/capri_milli_v3.cu`: `tanh (x / c)` (`tendsto_tanh_tail`) and
`tanh (x / c) tanh (x / 2)` (`tendsto_product_tail`). `FeaturesProfile.lean` puts them together.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open Filter Topology
open Transformer.CapriMilli.V3 (tanh_eq_sigmoid)

/-- **The slowest function of a vanishing combination has the coefficient zero**, so all have. The
profile `g` is any function with `exp (rate x) (1 - g x) → size ≠ 0` at infinity. -/
theorem coefficient_eq_zero_of_tail {profile : ℝ → ℝ} {rate size : ℝ} (rate_pos : 0 < rate)
    (size_ne : size ≠ 0)
    (tail : Tendsto (fun time => Real.exp (rate * time) * (1 - profile time)) atTop (𝓝 size))
    {speeds : Finset ℝ} (positive : ∀ speed ∈ speeds, 0 < speed) {coefficient : ℝ → ℝ}
    (vanishes : ∀ time, ∑ speed ∈ speeds, coefficient speed * profile (speed * time) = 0) :
    ∀ speed ∈ speeds, coefficient speed = 0 := by
  by_contra! some_left
  have nonempty : (speeds.filter fun speed => coefficient speed ≠ 0).Nonempty :=
    let ⟨speed, member, left⟩ := some_left
    ⟨speed, Finset.mem_filter.2 ⟨member, left⟩⟩
  set slowest := (speeds.filter fun speed => coefficient speed ≠ 0).min' nonempty
  obtain ⟨slowest_mem, slowest_left⟩ := Finset.mem_filter.1 (Finset.min'_mem _ nonempty)
  have falls {number : ℝ} (negative : number < 0) :
      Tendsto (fun time => Real.exp (number * time)) atTop (𝓝 0) :=
    Real.tendsto_exp_atBot.comp (tendsto_id.const_mul_atTop_of_neg negative)
  have stretched {speed : ℝ} (speed_pos : 0 < speed) := tail.comp
    (tendsto_id.const_mul_atTop speed_pos)
  have one {speed : ℝ} (speed_pos : 0 < speed) :
      Tendsto (fun time => profile (speed * time)) atTop (𝓝 1) := by
    have product := (falls (neg_neg_of_pos (mul_pos rate_pos speed_pos))).mul (stretched speed_pos)
    have limit := product.const_sub 1
    rw [zero_mul, sub_zero] at limit
    refine limit.congr fun time => ?_
    simp only [Function.comp_apply, id]
    rw [← mul_assoc, ← Real.exp_add,
      show -(rate * speed) * time + rate * (speed * time) = 0 by ring, Real.exp_zero]
    ring
  have total : ∑ speed ∈ speeds, coefficient speed = 0 := by
    have limit := tendsto_finsetSum speeds fun speed member =>
      (one (positive speed member)).const_mul (coefficient speed)
    simp only [vanishes, mul_one] at limit
    exact (tendsto_nhds_unique limit tendsto_const_nhds)
  have scaled (time : ℝ) : ∑ speed ∈ speeds, coefficient speed *
      (Real.exp (rate * (slowest * time)) * (1 - profile (speed * time))) = 0 := by
    calc _ = Real.exp (rate * (slowest * time)) * (∑ speed ∈ speeds, coefficient speed -
          ∑ speed ∈ speeds, coefficient speed * profile (speed * time)) := by
          rw [← Finset.sum_sub_distrib, Finset.mul_sum]
          exact Finset.sum_congr rfl fun speed _ => by ring
      _ = 0 := by rw [total, vanishes, sub_zero, mul_zero]
  have each (speed : ℝ) (member : speed ∈ speeds) : Tendsto (fun time => coefficient speed *
      (Real.exp (rate * (slowest * time)) * (1 - profile (speed * time)))) atTop
      (𝓝 (if speed = slowest then coefficient slowest * size else 0)) := by
    split_ifs with same
    · subst same
      exact (stretched (positive _ member)).const_mul _
    by_cases left : coefficient speed = 0
    · simp only [left, zero_mul]
      exact tendsto_const_nhds
    have faster : slowest < speed := lt_of_le_of_ne
      (Finset.min'_le _ _ (Finset.mem_filter.2 ⟨member, left⟩)) (Ne.symm same)
    have product := ((falls (mul_neg_of_pos_of_neg rate_pos (sub_neg.2 faster))).mul
      (stretched (positive speed member))).const_mul (coefficient speed)
    rw [zero_mul, mul_zero] at product
    refine product.congr fun time => ?_
    simp only [Function.comp_apply, id]
    rw [← mul_assoc (Real.exp _), ← Real.exp_add]
    ring_nf
  have limit := tendsto_finsetSum speeds each
  simp only [scaled] at limit
  rw [Finset.sum_ite_eq_of_mem' _ _ _ slowest_mem] at limit
  exact mul_ne_zero slowest_left size_ne (tendsto_nhds_unique limit tendsto_const_nhds)

variable {index : Type*} [Fintype index]

/-- The same for a family whose speeds may coincide: the coefficients of one speed add up to
zero. -/
theorem fiber_sum_eq_zero_of_tail {profile : ℝ → ℝ} {rate size : ℝ} (rate_pos : 0 < rate)
    (size_ne : size ≠ 0)
    (tail : Tendsto (fun time => Real.exp (rate * time) * (1 - profile time)) atTop (𝓝 size))
    {speed : index → ℝ} (positive : ∀ item, 0 < speed item) {coefficient : index → ℝ}
    (vanishes : ∀ time, ∑ item, coefficient item * profile (speed item * time) = 0)
    (chosen : index) : ∑ item with speed item = speed chosen, coefficient item = 0 := by
  refine coefficient_eq_zero_of_tail (speeds := Finset.univ.image speed) rate_pos size_ne tail
    (coefficient := fun number => ∑ item with speed item = number, coefficient item)
    (by simpa using positive) (fun time => ?_) (speed chosen) (by simp)
  rw [← vanishes time, ← Finset.sum_fiberwise_of_maps_to (g := speed)
    (t := Finset.univ.image speed) (by simp)]
  refine Finset.sum_congr rfl fun number _ => ?_
  rw [Finset.sum_mul]
  exact Finset.sum_congr rfl fun item member => by rw [(Finset.mem_filter.1 member).2]

/-- `1 - tanh (x / c)` falls like `2 exp (-2 x / c)`. -/
theorem tendsto_tanh_tail {width : ℝ} (width_pos : 0 < width) :
    Tendsto (fun time => Real.exp (2 / width * time) * (1 - Real.tanh (time / width))) atTop
      (𝓝 2) := by
  have limit := (Real.tendsto_sigmoid_atTop.comp
    (tendsto_id.const_mul_atTop (div_pos two_pos width_pos))).const_mul 2
  rw [mul_one] at limit
  refine limit.congr fun time => ?_
  have flip := Real.sigmoid_mul_rexp_neg (-(2 / width * time))
  rw [neg_neg, Real.sigmoid_neg] at flip
  rw [tanh_eq_sigmoid, show 2 * (time / width) = 2 / width * time by ring, Function.comp_apply, id]
  linear_combination -2 * flip

/-- `1 - tanh (x / c) tanh (x / 2)` falls like `exp (-rate x)` with the smaller of the rates `2 / c`
and `1`. -/
theorem tendsto_product_tail {width : ℝ} (width_pos : 0 < width) : ∃ size ≠ 0,
    Tendsto (fun time => Real.exp (min (2 / width) 1 * time) *
      (1 - Real.tanh (time / width) * Real.tanh (time / 2))) atTop (𝓝 size) := by
  have shift {fast : ℝ} (slower : min (2 / width) 1 ≤ fast) : Tendsto
      (fun time => Real.exp ((min (2 / width) 1 - fast) * time)) atTop
      (𝓝 (if fast ≤ min (2 / width) 1 then 1 else 0)) := by
    split_ifs with same
    · rw [le_antisymm slower same, sub_self]
      simp
    · exact Real.tendsto_exp_atBot.comp
        (tendsto_id.const_mul_atTop_of_neg (sub_neg.2 (not_le.1 same)))
  have first := (shift (min_le_left _ _)).mul (tendsto_tanh_tail width_pos)
  have second := (shift (min_le_right _ _)).mul (tendsto_tanh_tail two_pos)
  have one : Tendsto (fun time => Real.tanh (time / width)) atTop (𝓝 1) := by
    have limit := ((Real.tendsto_sigmoid_atTop.comp
      (tendsto_id.const_mul_atTop (div_pos two_pos width_pos))).const_mul 2).sub_const 1
    rw [show (2 * 1 - 1 : ℝ) = 1 by norm_num] at limit
    refine limit.congr fun time => ?_
    rw [tanh_eq_sigmoid, show 2 * (time / width) = 2 / width * time by ring]
    rfl
  refine ⟨_, ?_, (first.add (one.mul second)).congr fun time => ?_⟩
  · rcases min_choice (2 / width) 1 with same | same
    · have least : 2 / width ≤ min (2 / width) 1 := same.ge
      simp only [least, ite_true]
      split_ifs <;> norm_num
    · have least : 1 ≤ min (2 / width) 1 := same.ge
      simp only [least, ite_true]
      split_ifs <;> norm_num
  · rw [← mul_assoc, ← Real.exp_add, ← mul_assoc (Real.exp _) (Real.exp _), ← Real.exp_add]
    ring_nf

/-! The witnesses. -/

example := coefficient_eq_zero_of_tail (div_pos two_pos (one_pos (α := ℝ))) two_ne_zero
  (tendsto_tanh_tail one_pos) (speeds := {1}) (by simp) (coefficient := 0) (by simp)

example := fiber_sum_eq_zero_of_tail (div_pos two_pos (one_pos (α := ℝ))) two_ne_zero
  (tendsto_tanh_tail one_pos) (speed := fun _ : Fin 2 => 1) (fun _ => one_pos)
  (coefficient := ![1, -1]) (by simp) 0

example := tendsto_product_tail (width := 6) (by norm_num)

end Transformer.CapriMilli.Wide
