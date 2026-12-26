module

public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Transformer.TwoBases.Standstill.Wait

/-!
# How long every start near the standstill stays there

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*: the time to leave the
saddle from a start of size `s`, for gradient flow on half the squared error.

The scores of the model are a linear map `tables` of some weights, plus `units` of the other
weights. The tables stand for all that needs only two of the numbers `a`, `b` and `c`; a unit is a
product of `degree` parts. What is left to learn, `rest`, is a direction that no table has any part
of (`apart`), and in which the units have at most `gain` times the power `degree` of their size
`partMean`, which is the root mean square of the sizes of the parts (`weak`). Then

* `restLoss_ge`: the loss is at least `‖rest‖ ^ 2 / 2 - gain · size ^ degree` for any tables. So no
  direction, and no curve, leads down faster than by the power `degree`;
* `stands_still_power`: with `degree = power + 2 ≥ 3` every gradient flow that starts with the size
  `start` and the tables at rest needs at least the time
  `(1 / start ^ power - 1 / finish ^ power) / (power · gain)` to reach the size `finish`;
* `stands_still_log`: with `degree = 2` it needs at least `log (finish / start) / gain`.

The bounds are the best possible, constants included (`Ray`). Time is the learning rate times the
number of steps, in the limit of small steps. AdamW and noise are not covered.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Set InnerProductSpace

variable {Table Weight Score : Type*} [NormedAddCommGroup Table] [InnerProductSpace ℝ Table]
  [NormedAddCommGroup Weight] [InnerProductSpace ℝ Weight]
  [NormedAddCommGroup Score] [InnerProductSpace ℝ Score]

/-- Half the squared error of the tables and the units against what is left to learn. -/
noncomputable def restLoss (tables : Table →L[ℝ] Score) (units : Weight → Score) (rest : Score)
    (table : Table) (weight : Weight) : ℝ :=
  1 / 2 * ‖tables table + units weight - rest‖ ^ 2

/-- The root mean square of the sizes of `degree` parts that make up the weights. -/
noncomputable def partMean (degree : ℕ) (weight : Weight) : ℝ := √(‖weight‖ ^ 2 / degree)

/-- **Gradient flow in the tables and the units together**, up to the time `duration`. -/
def IsJointFlow [CompleteSpace Table] [CompleteSpace Weight] (loss : Table → Weight → ℝ)
    (duration : ℝ) (table : ℝ → Table) (weight : ℝ → Weight) : Prop :=
  ∀ time ∈ Icc 0 duration,
    HasDerivAt table (-gradient (fun other => loss other (weight time)) (table time)) time ∧
      HasDerivAt weight (-gradient (loss (table time)) (weight time)) time

variable {tables : Table →L[ℝ] Score} {units : Weight → Score} {rest : Score} {gain : ℝ}

omit [NormedAddCommGroup Weight] [InnerProductSpace ℝ Weight] in
/-- The loss is what is left, half the square of the scores, less what they hold of the rest. -/
lemma restLoss_eq (apart : ∀ table, ⟪rest, tables table⟫_ℝ = 0) (table : Table) (weight : Weight) :
    restLoss tables units rest table weight =
      1 / 2 * ‖rest‖ ^ 2 + 1 / 2 * ‖tables table + units weight‖ ^ 2 - ⟪rest, units weight⟫_ℝ := by
  rw [restLoss, norm_sub_sq_real, real_inner_comm, inner_add_right, apart]
  ring

omit [InnerProductSpace ℝ Weight] in
/-- **The loss is flat at the standstill, to the order of the number of parts.** Whatever the tables
are, units with the mean size `x` lower the loss by at most `gain · x ^ degree`. -/
theorem restLoss_ge {degree : ℕ} (apart : ∀ table, ⟪rest, tables table⟫_ℝ = 0)
    (weak : ∀ weight, ⟪rest, units weight⟫_ℝ ≤ gain * partMean degree weight ^ degree)
    (table : Table) (weight : Weight) :
    1 / 2 * ‖rest‖ ^ 2 - gain * partMean degree weight ^ degree ≤
      restLoss tables units rest table weight := by
  rw [restLoss_eq apart]
  linarith [weak weight, sq_nonneg ‖tables table + units weight‖]

/-- A map that multiplies by `factor ^ degree` when the weights are multiplied by `factor` has
`degree` times its value as the slope along the weights themselves. -/
lemma fderiv_self {degree : ℕ} (smooth : Differentiable ℝ units)
    (products : ∀ (factor : ℝ) weight, units (factor • weight) = factor ^ degree • units weight)
    (weight : Weight) : fderiv ℝ units weight weight = (degree : ℝ) • units weight := by
  have line : HasDerivAt (fun factor : ℝ => factor • weight) weight 1 := by
    simpa using (hasDerivAt_id (1 : ℝ)).smul_const weight
  have first : HasDerivAt (fun factor : ℝ => units (factor • weight)) (fderiv ℝ units weight weight)
      1 := HasFDerivAt.comp_hasDerivAt 1 (by simpa using (smooth weight).hasFDerivAt) line
  have second : HasDerivAt (fun factor : ℝ => units (factor • weight)) ((degree : ℝ) • units weight)
      1 := by
    simp only [products]
    simpa using (hasDerivAt_pow degree (1 : ℝ)).smul_const (units weight)
  exact first.unique second

section Flow

variable [CompleteSpace Table] [CompleteSpace Weight] {duration : ℝ} {table : ℝ → Table}
  {weight : ℝ → Weight}

omit [NormedAddCommGroup Weight] [InnerProductSpace ℝ Weight] [CompleteSpace Weight] in
lemma inner_gradient_table (place : Table) (other : Weight) :
    ⟪place, gradient (fun table => restLoss tables units rest table other) place⟫_ℝ =
      ⟪tables place + units other - rest, tables place⟫_ℝ := by
  have moves := (((tables.hasFDerivAt (x := place)).add_const (units other)).sub_const
    rest).norm_sq.const_mul (1 / 2 : ℝ)
  rw [real_inner_comm, gradient, toDual_symm_apply,
    show fderiv ℝ (fun table => restLoss tables units rest table other) place = _ from moves.fderiv]
  simp only [smul_apply, ContinuousLinearMap.comp_apply, innerSL_apply_apply,
    smul_eq_mul, nsmul_eq_mul]
  push_cast
  ring

omit [CompleteSpace Table] in
lemma inner_gradient_weight {degree : ℕ} (smooth : Differentiable ℝ units)
    (products : ∀ (factor : ℝ) weight, units (factor • weight) = factor ^ degree • units weight)
    (place : Table) (other : Weight) :
    ⟪other, gradient (restLoss tables units rest place) other⟫_ℝ =
      degree * ⟪tables place + units other - rest, units other⟫_ℝ := by
  have moves := (((smooth other).hasFDerivAt.const_add (tables place)).sub_const
    rest).norm_sq.const_mul (1 / 2 : ℝ)
  rw [real_inner_comm, gradient, toDual_symm_apply,
    show fderiv ℝ (restLoss tables units rest place) other = _ from moves.fderiv]
  simp only [smul_apply, ContinuousLinearMap.comp_apply, innerSL_apply_apply,
    smul_eq_mul, nsmul_eq_mul, fderiv_self smooth products, inner_smul_right]
  push_cast
  ring

/-- Along the flow the squared sizes grow only by what the units hold of the rest. -/
lemma hasDerivAt_total {degree : ℕ} (degree_pos : 0 < degree) (smooth : Differentiable ℝ units)
    (products : ∀ (factor : ℝ) weight, units (factor • weight) = factor ^ degree • units weight)
    (apart : ∀ table, ⟪rest, tables table⟫_ℝ = 0)
    (flows : IsJointFlow (restLoss tables units rest) duration table weight) {time : ℝ}
    (member : time ∈ Icc 0 duration) :
    HasDerivAt (fun moment => ‖weight moment‖ ^ 2 / degree + ‖table moment‖ ^ 2)
      (2 * (⟪rest, units (weight time)⟫_ℝ - ‖tables (table time) + units (weight time)‖ ^ 2))
      time := by
  have count : (degree : ℝ) ≠ 0 := by exact_mod_cast degree_pos.ne'
  refine (((flows time member).2.norm_sq.div_const _).fun_add
    (flows time member).1.norm_sq).congr_deriv ?_
  rw [inner_neg_right, inner_neg_right, inner_gradient_table,
    inner_gradient_weight smooth products]
  have square := real_inner_self_eq_norm_sq (tables (table time) + units (weight time))
  have none := apart (table time)
  simp only [inner_sub_left, inner_add_left, inner_add_right] at square ⊢
  rw [none, ← square]
  field_simp
  ring

omit [InnerProductSpace ℝ Weight] [CompleteSpace Table] [CompleteSpace Weight] in
/-- The square of the mean size and of the tables grows no faster than the power of its root. -/
lemma total_slow {degree : ℕ} (gain_nonneg : 0 ≤ gain)
    (weak : ∀ weight, ⟪rest, units weight⟫_ℝ ≤ gain * partMean degree weight ^ degree)
    (place : Table) (other : Weight) :
    2 * (⟪rest, units other⟫_ℝ - ‖tables place + units other‖ ^ 2) ≤
      2 * gain * √(‖other‖ ^ 2 / degree + ‖place‖ ^ 2) ^ degree := by
  have wider : partMean degree other ^ degree ≤ √(‖other‖ ^ 2 / degree + ‖place‖ ^ 2) ^ degree :=
    pow_le_pow_left₀ (Real.sqrt_nonneg _)
      (Real.sqrt_le_sqrt (le_add_of_nonneg_right (sq_nonneg _))) _
  linarith [weak other, mul_le_mul_of_nonneg_left wider gain_nonneg,
    sq_nonneg ‖tables place + units other‖]

variable {start finish : ℝ}

/-- **With three missing parts or more every start stands still for a power of its size.** The units
are products of `power + 2` parts, and the squares of their mean size and of the tables add up to at
most `start ^ 2` at first. Up to the time
`(1 / start ^ power - 1 / finish ^ power) / (power · gain)` they add up to at most `finish ^ 2`, and
the loss has not fallen by more than `gain · finish ^ (power + 2)`. -/
theorem stands_still_power {power : ℕ} (power_pos : 0 < power) (smooth : Differentiable ℝ units)
    (products : ∀ (factor : ℝ) weight, units (factor • weight) =
      factor ^ (power + 2) • units weight)
    (apart : ∀ table, ⟪rest, tables table⟫_ℝ = 0) (gain_nonneg : 0 ≤ gain)
    (weak : ∀ weight, ⟪rest, units weight⟫_ℝ ≤ gain * partMean (power + 2) weight ^ (power + 2))
    (flows : IsJointFlow (restLoss tables units rest) duration table weight) (start_pos : 0 < start)
    (finish_pos : 0 < finish)
    (begins : ‖weight 0‖ ^ 2 / (power + 2 : ℕ) + ‖table 0‖ ^ 2 ≤ start ^ 2)
    (early : power * gain * duration ≤ (start ^ power)⁻¹ - (finish ^ power)⁻¹)
    (duration_nonneg : 0 ≤ duration) :
    ‖weight duration‖ ^ 2 / (power + 2 : ℕ) + ‖table duration‖ ^ 2 ≤ finish ^ 2 ∧
      1 / 2 * ‖rest‖ ^ 2 - gain * finish ^ (power + 2) ≤
        restLoss tables units rest (table duration) (weight duration) := by
  have small := power_wait (total := fun moment =>
      ‖weight moment‖ ^ 2 / (power + 2 : ℕ) + ‖table moment‖ ^ 2) power_pos
    (fun time _ => by positivity)
    (fun time member => hasDerivAt_total (Nat.succ_pos _) smooth products apart flows member)
    gain_nonneg (fun time _ => total_slow gain_nonneg weak (table time) (weight time)) start_pos
    finish_pos begins early duration_nonneg
  refine ⟨small, le_trans ?_ (restLoss_ge apart weak (table duration) (weight duration))⟩
  have size : partMean (power + 2) (weight duration) ≤ finish :=
    Real.sqrt_le_iff.2 ⟨finish_pos.le, le_trans (le_add_of_nonneg_right (sq_nonneg _)) small⟩
  have wider : partMean (power + 2) (weight duration) ^ (power + 2) ≤ finish ^ (power + 2) :=
    pow_le_pow_left₀ (Real.sqrt_nonneg _) size _
  linarith [mul_le_mul_of_nonneg_left wider gain_nonneg]

/-- **With two missing parts every start stands still for a logarithm of its size**: the same for
units that are products of two parts, up to the time `log (finish / start) / gain`. -/
theorem stands_still_log (smooth : Differentiable ℝ units)
    (products : ∀ (factor : ℝ) weight, units (factor • weight) = factor ^ 2 • units weight)
    (apart : ∀ table, ⟪rest, tables table⟫_ℝ = 0) (gain_nonneg : 0 ≤ gain)
    (weak : ∀ weight, ⟪rest, units weight⟫_ℝ ≤ gain * partMean 2 weight ^ 2)
    (flows : IsJointFlow (restLoss tables units rest) duration table weight) (start_pos : 0 < start)
    (finish_pos : 0 < finish) (begins : ‖weight 0‖ ^ 2 / (2 : ℕ) + ‖table 0‖ ^ 2 ≤ start ^ 2)
    (early : gain * duration ≤ Real.log (finish / start)) (duration_nonneg : 0 ≤ duration) :
    ‖weight duration‖ ^ 2 / (2 : ℕ) + ‖table duration‖ ^ 2 ≤ finish ^ 2 ∧
      1 / 2 * ‖rest‖ ^ 2 - gain * finish ^ 2 ≤
        restLoss tables units rest (table duration) (weight duration) := by
  have small := log_wait (total := fun moment =>
      ‖weight moment‖ ^ 2 / (2 : ℕ) + ‖table moment‖ ^ 2) (fun time _ => by positivity)
    (fun time member => hasDerivAt_total two_pos smooth products apart flows member) gain_nonneg
    (fun time _ => total_slow gain_nonneg weak (table time) (weight time)) start_pos
    finish_pos begins
    early duration_nonneg
  refine ⟨small, le_trans ?_ (restLoss_ge apart weak (table duration) (weight duration))⟩
  have size : partMean 2 (weight duration) ≤ finish :=
    Real.sqrt_le_iff.2 ⟨finish_pos.le, le_trans (le_add_of_nonneg_right (sq_nonneg _)) small⟩
  have wider : partMean 2 (weight duration) ^ 2 ≤ finish ^ 2 :=
    pow_le_pow_left₀ (Real.sqrt_nonneg _) size _
  linarith [mul_le_mul_of_nonneg_left wider gain_nonneg]

end Flow

end Transformer.TwoBases.Standstill
