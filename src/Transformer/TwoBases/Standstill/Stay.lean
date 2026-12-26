module

public import Transformer.TwoBases.Standstill.Flow
public import Transformer.TwoBases.Standstill.Wait

/-!
# How long every start near the standstill stays there

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*: the time to leave the
saddle from a start of size `s`, for the model of `Flow` and gradient flow on half the squared
error.

* `stands_still_power`: with `degree = power + 2 ≥ 3` every gradient flow that starts with
  `partMean = start` and the tables at rest needs at least the time
  `(1 / start ^ power - 1 / finish ^ power) / (power · gain)` until `partMean = finish`;
* `stands_still_log`: with `degree = 2` it needs at least `log (finish / start) / gain`.

The bounds are the best possible, constants included (`Ray`). Time is the learning rate times the
number of steps, in the limit of small steps, on the loss as it stands: a loss divided by a number
makes every time as many times longer. AdamW and noise are not covered.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Set InnerProductSpace

variable {Table Weight Score : Type*} [NormedAddCommGroup Table] [InnerProductSpace ℝ Table]
  [NormedAddCommGroup Weight] [InnerProductSpace ℝ Weight]
  [NormedAddCommGroup Score] [InnerProductSpace ℝ Score]
  {tables : Table →L[ℝ] Score} {units : Weight → Score} {rest : Score} {gain duration : ℝ}
  [CompleteSpace Table] [CompleteSpace Weight] {table : ℝ → Table} {weight : ℝ → Weight}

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
/-- The squares of `partMean` and of the tables together grow no faster than a power of their
root. -/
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

/-- **With three missing parts or more every start stands still for an inverse power of its size.**
The units are products of `power + 2` parts, and the squares of `partMean` and of the size of the
tables add up to at most `start ^ 2` at first. Up to the time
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

/-- **With two missing parts every start stands still for the logarithm of its inverse**: the same
for units that are products of two parts, up to the time `log (finish / start) / gain`. -/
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

end Transformer.TwoBases.Standstill
