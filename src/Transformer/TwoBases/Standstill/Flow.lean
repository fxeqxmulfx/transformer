module

public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.InnerProductSpace.Calculus

/-!
# The model of a saddle where a product of parts is missing

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*: the time to leave the
saddle from a start of size `s`, for gradient flow on half the squared error.

The scores of the model are a linear map `tables` of some weights, plus `units` of the other
weights. The tables stand for all that needs only two of the numbers `a`, `b` and `c`; a unit is a
product of `degree` parts. What is left to learn, `rest`, is a direction that no table has any part
of (`apart`), and in which the units have at most `gain` times the power `degree` of `partMean`
(`weak`).

`partMean` is the root mean square of the sizes of the `degree` kinds of part, and the size of a
kind is taken over all units together. So it is the length of all weights over `√degree`, and it
grows with the root of the number of units.

`restLoss_ge`: the loss is at least `‖rest‖ ^ 2 / 2 - gain · partMean ^ degree` for any tables. So
no direction, and no curve, leads down faster than by the power `degree`. `Stay` has the time that
follows.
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

/-- The root mean square of the sizes of the `degree` kinds of part that make up the weights, each
taken over all units together. -/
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
are, units with `partMean = x` lower the loss by at most `gain · x ^ degree`. -/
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

variable [CompleteSpace Table] [CompleteSpace Weight]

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

end Flow

end Transformer.TwoBases.Standstill
