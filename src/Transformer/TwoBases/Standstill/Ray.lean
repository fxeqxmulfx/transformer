module

public import Mathlib.Analysis.Calculus.LocalExtr.Basic
public import Transformer.TwoBases.Standstill.Path
public import Transformer.TwoBases.Standstill.Stay

/-!
# The way out of the standstill, and how long it takes

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*: the time to leave the
saddle from a start of size `s`, for the model of `Flow`.

A `mode` is a setting of the units whose parts have the size `1` in the mean, whose scores have the
size `1`, that holds as much of what is left as any such setting can, `gain`, and whose scores no
table can make. Started small in the direction of a mode,

* `restLoss_ray`: the loss at `x · mode` is
  `‖rest‖ ^ 2 / 2 - gain · x ^ degree + x ^ (2 · degree) / 2`, so the first term that is not
  constant has the order `degree`;
* `exists_ray_power`, `exists_ray_log`: gradient flow stays on the ray, leaves the tables where they
  are, and goes from `start` to `finish` in at most `1 / (1 - finish ^ degree / gain)` times the
  least time that `stands_still_power` and `stands_still_log` allow for any start of that size.

So the bounds there are the best possible, constants included, up to a factor that goes to `1` for a
small `finish`. That the ray is kept needs no computation: the mode is a largest value, so the loss
moves there as a function of the size alone.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Set InnerProductSpace

variable {Table Weight Score : Type*} [NormedAddCommGroup Table] [InnerProductSpace ℝ Table]
  [NormedAddCommGroup Weight] [InnerProductSpace ℝ Weight]
  [NormedAddCommGroup Score] [InnerProductSpace ℝ Score]
  {tables : Table →L[ℝ] Score} {units : Weight → Score} {rest : Score} {gain : ℝ} {degree : ℕ}
  {mode : Weight}

/-- On the ray of a mode `partMean` is the factor. -/
lemma partMean_smul (degree_pos : 0 < degree) (long : ‖mode‖ ^ 2 = degree) {size : ℝ}
    (size_nonneg : 0 ≤ size) : partMean degree (size • mode) = size := by
  have count : (degree : ℝ) ≠ 0 := by exact_mod_cast degree_pos.ne'
  rw [partMean, norm_smul, mul_pow, long, mul_div_cancel_right₀ _ count, Real.norm_eq_abs, sq_abs,
    Real.sqrt_sq size_nonneg]

/-- **The loss on the ray of a mode.** Its first term that is not constant has the order `degree`.
-/
theorem restLoss_ray (apart : ∀ table, ⟪rest, tables table⟫_ℝ = 0)
    (products : ∀ (factor : ℝ) weight, units (factor • weight) = factor ^ degree • units weight)
    (holds : ⟪rest, units mode⟫_ℝ = gain) (one : ‖units mode‖ = 1) (size : ℝ) :
    restLoss tables units rest 0 (size • mode) =
      1 / 2 * ‖rest‖ ^ 2 - gain * size ^ degree + 1 / 2 * size ^ (2 * degree) := by
  rw [restLoss_eq apart, map_zero, zero_add, products, norm_smul, one, inner_smul_right, holds,
    mul_one, Real.norm_eq_abs, sq_abs, ← pow_mul, mul_comm degree 2]
  ring

/-- The slope of a power of `partMean`, on the ray of a mode. -/
lemma hasFDerivAt_partMean_pow (degree_pos : 0 < degree) (long : ‖mode‖ ^ 2 = degree) {size : ℝ}
    (size_pos : 0 < size) (exponent : ℕ) :
    HasFDerivAt (fun weight : Weight => partMean degree weight ^ exponent)
      ((exponent * size ^ (exponent - 1) / degree) • innerSL ℝ mode) (size • mode) := by
  have count : (0 : ℝ) < degree := by exact_mod_cast degree_pos
  have value : √(‖size • mode‖ ^ 2 * (degree : ℝ)⁻¹) = size :=
    partMean_smul degree_pos long size_pos.le
  have inside : ‖size • mode‖ ^ 2 * (degree : ℝ)⁻¹ ≠ 0 := fun zero => by
    rw [zero, Real.sqrt_zero] at value
    exact size_pos.ne value
  have root := (((hasStrictFDerivAt_norm_sq (size • mode)).hasFDerivAt.mul_const
    (degree : ℝ)⁻¹).sqrt inside).pow exponent
  refine root.congr_fderiv ?_
  ext direction
  simp only [value, smul_apply, innerSL_apply_apply, smul_eq_mul, nsmul_eq_mul,
    real_inner_smul_left, Nat.cast_ofNat]
  field_simp

section Gradient

variable [CompleteSpace Table] [CompleteSpace Weight]

omit [CompleteSpace Table] in
/-- **On the ray of a mode the loss pulls along the ray**, as if it depended on the size alone. -/
theorem gradient_ray (degree_pos : 0 < degree) (smooth : Differentiable ℝ units)
    (apart : ∀ table, ⟪rest, tables table⟫_ℝ = 0)
    (weak : ∀ weight, ⟪rest, units weight⟫_ℝ ≤ gain * partMean degree weight ^ degree)
    (short : ∀ weight, ‖units weight‖ ≤ partMean degree weight ^ degree)
    (products : ∀ (factor : ℝ) weight, units (factor • weight) = factor ^ degree • units weight)
    (long : ‖mode‖ ^ 2 = degree) (holds : ⟪rest, units mode⟫_ℝ = gain) (one : ‖units mode‖ = 1)
    {size : ℝ} (size_pos : 0 < size) :
    gradient (restLoss tables units rest 0) (size • mode) =
      -(gain * size ^ (degree - 1) - size ^ (2 * degree - 1)) • mode := by
  have count : (degree : ℝ) ≠ 0 := by exact_mod_cast degree_pos.ne'
  have value : partMean degree (size • mode) = size := partMean_smul degree_pos long size_pos.le
  have moves := (smooth (size • mode)).hasFDerivAt
  have held := (innerSL ℝ rest).hasFDerivAt.comp (size • mode) moves
  have square := moves.norm_sq
  have first :=
    ((hasFDerivAt_partMean_pow degree_pos long size_pos degree).const_mul gain).fun_sub held
  have second := (hasFDerivAt_partMean_pow degree_pos long size_pos (2 * degree)).fun_sub square
  have first_zero := IsLocalMin.hasFDerivAt_eq_zero (Filter.Eventually.of_forall fun weight => by
    simp only [Function.comp_apply, innerSL_apply_apply, value]
    rw [products, inner_smul_right, holds, mul_comm (size ^ degree), sub_self]
    linarith [weak weight]) first
  have second_zero := IsLocalMin.hasFDerivAt_eq_zero (Filter.Eventually.of_forall fun weight => by
    simp only [value]
    rw [products, norm_smul, one, mul_one, Real.norm_eq_abs, sq_abs, ← pow_mul, mul_comm degree 2,
      sub_self, sub_nonneg, mul_comm 2 degree, pow_mul]
    exact pow_le_pow_left₀ (norm_nonneg _) (short weight) 2) second
  rw [sub_eq_zero] at first_zero second_zero
  have total := ((square.const_mul (1 / 2 : ℝ)).const_add (1 / 2 * ‖rest‖ ^ 2)).fun_sub held
  have same : restLoss tables units rest 0 = fun weight =>
      1 / 2 * ‖rest‖ ^ 2 + 1 / 2 * ‖units weight‖ ^ 2 - ((innerSL ℝ rest) ∘ units) weight := by
    funext weight
    rw [restLoss_eq apart, map_zero, zero_add]
    rfl
  refine HasGradientAt.gradient (hasGradientAt_iff_hasFDerivAt.2 ?_)
  rw [same]
  refine total.congr_fderiv ?_
  rw [← first_zero, ← second_zero]
  ext direction
  simp only [sub_apply, smul_apply, innerSL_apply_apply,
    smul_eq_mul, toDual_apply_apply, real_inner_smul_left, Nat.cast_mul, Nat.cast_ofNat]
  field_simp
  ring

omit [CompleteSpace Weight] in
/-- **On the ray of a mode the tables rest**, for no table has any part of its scores. -/
theorem gradient_tables_ray (apart : ∀ table, ⟪rest, tables table⟫_ℝ = 0)
    (products : ∀ (factor : ℝ) weight, units (factor • weight) = factor ^ degree • units weight)
    (other : ∀ table, ⟪units mode, tables table⟫_ℝ = 0) (size : ℝ) :
    gradient (fun table => restLoss tables units rest table (size • mode)) 0 = 0 := by
  have moves := (((tables.hasFDerivAt (x := (0 : Table))).add_const (units (size • mode))).sub_const
    rest).norm_sq.const_mul (1 / 2 : ℝ)
  refine HasGradientAt.gradient (hasGradientAt_iff_hasFDerivAt.2 ?_)
  refine HasFDerivAt.congr_fderiv moves ?_
  ext table
  simp [products, other, apart]

variable {start finish : ℝ}

/-- **With three missing parts or more a mode grows in an inverse power of the start, and no more.**
From `start · mode` a gradient flow of the units and the tables together reaches `finish · mode` in
at most the time
`(1 / start ^ power - 1 / finish ^ power) / (power · (gain - finish ^ (power + 2)))`.
-/
theorem exists_ray_power {power : ℕ} (smooth : Differentiable ℝ units)
    (apart : ∀ table, ⟪rest, tables table⟫_ℝ = 0)
    (weak : ∀ weight, ⟪rest, units weight⟫_ℝ ≤ gain * partMean (power + 2) weight ^ (power + 2))
    (short : ∀ weight, ‖units weight‖ ≤ partMean (power + 2) weight ^ (power + 2))
    (products : ∀ (factor : ℝ) weight, units (factor • weight) =
      factor ^ (power + 2) • units weight)
    (long : ‖mode‖ ^ 2 = (power + 2 : ℕ)) (holds : ⟪rest, units mode⟫_ℝ = gain)
    (one : ‖units mode‖ = 1) (other : ∀ table, ⟪units mode, tables table⟫_ℝ = 0)
    (start_pos : 0 < start) (start_le : start ≤ finish) (below : finish ^ (power + 2) < gain) :
    ∃ (path : ℝ → ℝ) (duration : ℝ), 0 ≤ duration ∧ path 0 = start ∧ path duration = finish ∧
      IsJointFlow (restLoss tables units rest) duration (fun _ => 0)
      (fun time => path time • mode) ∧
      power * (gain - finish ^ (power + 2)) * duration ≤ (start ^ power)⁻¹ -
        (finish ^ power)⁻¹ := by
  obtain ⟨path, duration, nonneg, begins, ends, moves⟩ := exists_path start_pos start_le below
  refine ⟨path, duration, nonneg, begins, ends, fun time member => ⟨?_, ?_⟩,
    path_time_le_power start_pos nonneg begins ends moves⟩
  · rw [gradient_tables_ray apart products other, neg_zero]
    exact hasDerivAt_const _ _
  · rw [gradient_ray (Nat.succ_pos _) smooth apart weak short products long holds one
      (start_pos.trans_le (moves time member).1), neg_smul, neg_neg]
    exact (moves time member).2.2.smul_const mode

/-- **With two missing parts a mode grows in the logarithm of the inverse of the start, and no
more**: at most the time `log (finish / start) / (gain - finish ^ 2)`. -/
theorem exists_ray_log (smooth : Differentiable ℝ units)
    (apart : ∀ table, ⟪rest, tables table⟫_ℝ = 0)
    (weak : ∀ weight, ⟪rest, units weight⟫_ℝ ≤ gain * partMean 2 weight ^ 2)
    (short : ∀ weight, ‖units weight‖ ≤ partMean 2 weight ^ 2)
    (products : ∀ (factor : ℝ) weight, units (factor • weight) = factor ^ 2 • units weight)
    (long : ‖mode‖ ^ 2 = (2 : ℕ)) (holds : ⟪rest, units mode⟫_ℝ = gain) (one : ‖units mode‖ = 1)
    (other : ∀ table, ⟪units mode, tables table⟫_ℝ = 0) (start_pos : 0 < start)
    (start_le : start ≤ finish) (below : finish ^ 2 < gain) :
    ∃ (path : ℝ → ℝ) (duration : ℝ), 0 ≤ duration ∧ path 0 = start ∧ path duration = finish ∧
      IsJointFlow (restLoss tables units rest) duration (fun _ => 0)
      (fun time => path time • mode) ∧
      (gain - finish ^ 2) * duration ≤ Real.log (finish / start) := by
  obtain ⟨path, duration, nonneg, begins, ends, moves⟩ :=
    exists_path (power := 0) start_pos start_le below
  refine ⟨path, duration, nonneg, begins, ends, fun time member => ⟨?_, ?_⟩,
    path_time_le_log start_pos nonneg begins ends moves⟩
  · rw [gradient_tables_ray apart products other, neg_zero]
    exact hasDerivAt_const _ _
  · rw [gradient_ray two_pos smooth apart weak short products long holds one
      (start_pos.trans_le (moves time member).1), neg_smul, neg_neg]
    exact (moves time member).2.2.smul_const mode

end Gradient

end Transformer.TwoBases.Standstill
