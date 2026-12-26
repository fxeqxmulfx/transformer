module

public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# From every level to squares and cubes

Source: the arithmetic of `DecayCost`. The numbers are written as cubes, `value = root ^ 3`, so that
the power `2/3` is a square.

* `integral_level`: the square of a root is an integral over the levels at which its cube is cut off.
* `sum_cube_sub_le`: let two families of numbers, all at most `top ^ 3`, be such that at every level the
  first, cut off there, adds up to no more than the second. **If the second is larger by some amount in
  the squares of the roots, it is larger in the cubes by at most `3/2 · top` times that amount.** The
  first family may be counted with a `part`, the same for all its numbers.
* `sum_sq_le_of_levels`: and in the squares the second is never smaller.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open MeasureTheory intervalIntegral

/-- What one number gives at a level. -/
noncomputable def levelPart (root level : ℝ) : ℝ := min (root ^ 3) (level ^ 3) / level ^ 2

lemma levelPart_low {root level : ℝ} (level_nonneg : 0 ≤ level) (le : level ≤ root) :
    levelPart root level = level := by
  rw [levelPart, min_eq_right (pow_le_pow_left₀ level_nonneg le 3)]
  rcases level_nonneg.eq_or_lt with rfl | positive
  · norm_num
  · field_simp

lemma levelPart_high {root level : ℝ} (root_nonneg : 0 ≤ root) (le : root ≤ level) :
    levelPart root level = root ^ 3 * level ^ (-2 : ℤ) := by
  rw [levelPart, min_eq_left (pow_le_pow_left₀ root_nonneg le 3), zpow_neg, div_eq_mul_inv]
  norm_cast

lemma notMem_uIcc {root top : ℝ} (root_pos : 0 < root) (le : root ≤ top) :
    (0 : ℝ) ∉ Set.uIcc root top := by
  rw [Set.uIcc_of_le le]
  exact fun mem => mem.1.not_gt root_pos

lemma intervalIntegrable_levelPart {root top : ℝ} (root_nonneg : 0 ≤ root) (le : root ≤ top) :
    IntervalIntegrable (levelPart root) volume 0 top := by
  have low : IntervalIntegrable (levelPart root) volume 0 root := by
    refine (intervalIntegrable_id (a := 0) (b := root)).congr fun level mem => ?_
    rw [Set.uIoc_of_le root_nonneg] at mem
    exact (levelPart_low mem.1.le mem.2).symm
  rcases root_nonneg.eq_or_lt with rfl | root_pos
  · refine (intervalIntegrable_const (c := (0 : ℝ))).congr fun level mem => ?_
    rw [Set.uIoc_of_le le] at mem
    simp [levelPart, mem.1.le]
  refine low.trans (((intervalIntegrable_zpow (n := -2) (.inr (notMem_uIcc root_pos le))).const_mul
    (root ^ 3)).congr fun level mem => ?_)
  rw [Set.uIoc_of_le le] at mem
  exact (levelPart_high root_nonneg mem.1.le).symm

/-- **The square of a root from the levels.** -/
theorem integral_level {root top : ℝ} (root_nonneg : 0 ≤ root) (top_pos : 0 < top) (le : root ≤ top) :
    ∫ level in 0..top, levelPart root level = 3 / 2 * root ^ 2 - root ^ 3 / top := by
  rcases root_nonneg.eq_or_lt with rfl | root_pos
  · rw [integral_congr (g := fun _ => 0) fun level mem => ?_]
    · simp
    · rw [Set.uIcc_of_le le] at mem
      simp [levelPart, mem.1]
  have whole := intervalIntegrable_levelPart root_nonneg le
  have between : root ∈ Set.uIcc 0 top := by
    rw [Set.uIcc_of_le top_pos.le]
    exact ⟨root_nonneg, le⟩
  have low := whole.mono_set (Set.uIcc_subset_uIcc_left between)
  have high := whole.mono_set (Set.uIcc_subset_uIcc_right between)
  rw [← integral_add_adjacent_intervals low high,
    integral_congr (g := fun level => level) fun level mem => ?_,
    integral_congr (a := root) (g := fun level => root ^ 3 * level ^ (-2 : ℤ)) fun level mem => ?_,
    integral_id, intervalIntegral.integral_const_mul, integral_zpow (.inr ⟨by norm_num, notMem_uIcc root_pos le⟩)]
  · norm_num
    field_simp
    ring
  · rw [Set.uIcc_of_le le] at mem
    exact levelPart_high root_nonneg mem.1
  · rw [Set.uIcc_of_le root_nonneg] at mem
    exact levelPart_low mem.1 mem.2

lemma intervalIntegrable_sum_levelPart {index : Type*} [Fintype index] {root : index → ℝ} {top : ℝ}
    (root_nonneg : ∀ i, 0 ≤ root i) (le : ∀ i, root i ≤ top) :
    IntervalIntegrable (fun level => ∑ i, levelPart (root i) level) volume 0 top := by
  have sum := IntervalIntegrable.sum univ fun i _ =>
    intervalIntegrable_levelPart (root_nonneg i) (le i)
  rwa [sum_fn] at sum

variable {first second : Type*} [Fintype first] [Fintype second] {small : first → ℝ}
  {large : second → ℝ} {top : ℝ}

/-- **More in the squares by some amount is more in the cubes by at most `3/2 · top` times it.** -/
theorem sum_cube_sub_le {part : ℝ} (top_pos : 0 < top) (small_nonneg : ∀ i, 0 ≤ small i)
    (large_nonneg : ∀ j, 0 ≤ large j) (small_le : ∀ i, small i ≤ top) (large_le : ∀ j, large j ≤ top)
    (levels : ∀ level, 0 ≤ level →
      part * ∑ i, min (small i ^ 3) level ≤ ∑ j, min (large j ^ 3) level) :
    ∑ j, large j ^ 3 - part * ∑ i, small i ^ 3 ≤
      3 / 2 * top * (∑ j, large j ^ 2 - part * ∑ i, small i ^ 2) := by
  have integrals : ∫ level in 0..top, part * ∑ i, levelPart (small i) level ≤
      ∫ level in 0..top, ∑ j, levelPart (large j) level := by
    refine integral_mono_on top_pos.le
      ((intervalIntegrable_sum_levelPart small_nonneg small_le).const_mul part)
      (intervalIntegrable_sum_levelPart large_nonneg large_le) fun level mem => ?_
    simp only [levelPart, ← sum_div]
    rw [← mul_div_assoc]
    exact div_le_div_of_nonneg_right (levels _ (pow_nonneg mem.1 3)) (sq_nonneg _)
  rw [intervalIntegral.integral_const_mul,
    integral_finsetSum fun i _ => intervalIntegrable_levelPart (small_nonneg i) (small_le i),
    integral_finsetSum fun j _ => intervalIntegrable_levelPart (large_nonneg j) (large_le j),
    sum_congr rfl fun i _ => integral_level (small_nonneg i) top_pos (small_le i),
    sum_congr rfl fun j _ => integral_level (large_nonneg j) top_pos (large_le j)] at integrals
  simp only [sum_sub_distrib, ← mul_sum, ← sum_div] at integrals
  have scaled := mul_le_mul_of_nonneg_left integrals top_pos.le
  have cancel (total : ℝ) : top * (total / top) = total := mul_div_cancel₀ _ top_pos.ne'
  rw [mul_left_comm, mul_sub, mul_sub, cancel, mul_sub, cancel] at scaled
  linarith

/-- **In the squares the second family is never smaller.** -/
theorem sum_sq_le_of_levels {part : ℝ} (small_nonneg : ∀ i, 0 ≤ small i)
    (large_nonneg : ∀ j, 0 ≤ large j) (levels : ∀ level, 0 ≤ level →
      part * ∑ i, min (small i ^ 3) level ≤ ∑ j, min (large j ^ 3) level) :
    part * ∑ i, small i ^ 2 ≤ ∑ j, large j ^ 2 := by
  set top := 1 + (∑ i, small i + ∑ j, large j) with top_eq
  have small_sum := sum_nonneg fun i (_ : i ∈ univ) => small_nonneg i
  have large_sum := sum_nonneg fun j (_ : j ∈ univ) => large_nonneg j
  have small_le (i : first) : small i ≤ top := by
    linarith [single_le_sum (fun i _ => small_nonneg i) (mem_univ i)]
  have large_le (j : second) : large j ≤ top := by
    linarith [single_le_sum (fun j _ => large_nonneg j) (mem_univ j)]
  have top_pos : 0 < top := by linarith
  have cubes := sum_cube_sub_le top_pos small_nonneg large_nonneg small_le large_le levels
  have at_top := levels (top ^ 3) (by positivity)
  rw [sum_congr rfl fun i _ => min_eq_left (pow_le_pow_left₀ (small_nonneg i) (small_le i) 3),
    sum_congr rfl fun j _ => min_eq_left (pow_le_pow_left₀ (large_nonneg j) (large_le j) 3)] at at_top
  exact sub_nonneg.mp (nonneg_of_mul_nonneg_right (by linarith) (by positivity : 0 < 3 / 2 * top))

/-- The witness: one number against itself and another one. -/
example := sum_cube_sub_le (small := fun _ : Fin 1 => 1) (large := fun _ : Fin 2 => 1) (top := 1)
  (part := 1) one_pos (fun _ => zero_le_one) (fun _ => zero_le_one) (fun _ => le_rfl) (fun _ => le_rfl)
  fun level level_nonneg => by
    simp only [one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, one_mul]
    push_cast
    nlinarith [le_min zero_le_one level_nonneg]

end Transformer.TwoBases.HiddenPairs
