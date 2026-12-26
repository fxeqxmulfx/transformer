module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchPath

/-!
# AdamW does not commute with rotations

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`. The theorem is not in the source.

The renamings of `Run` permute the numbers of the network, and AdamW commutes with them. The
gradient of a loss commutes with every rotation of the numbers, but AdamW does not: it divides each
number of the gradient by the size of that number, and this depends on the axes. The first update
moves each number by the rate times `g / (|g| + ε)` (`scheduledAdamRun_one`). Turn two numbers by
45°. The slope `(√2, 0)` becomes `(1, 1)`, and the first update at `(1, 1)` is not the turned first
update at `(√2, 0)` (`first_update_not_turned`). So the argument of this folder is one for
permutations of rows, and gives nothing for a change of the basis inside a row.
-/

@[expose] public section

namespace Transformer.CapriMilli.Renaming

open Grokking.Protocol.AdamConvergence (scheduledAdamRun)

/-- The first update of AdamW without decay, at any gradient. -/
theorem scheduledAdamRun_one {index : Type*} (rates : ℕ → ℝ) {beta1 beta2 : ℝ}
    (beta1_ne : beta1 ≠ 1) (beta2_ne : beta2 ≠ 1) (eps : ℝ) (slope start : index → ℝ)
    (place : index) :
    (scheduledAdamRun rates 0 beta1 beta2 eps (fun _ _ => slope) start 1).params place =
      start place - rates 1 * (slope place / (|slope place| + eps)) := by
  have first := sub_ne_zero.2 beta1_ne.symm
  have second := sub_ne_zero.2 beta2_ne.symm
  simp only [scheduledAdamRun, Pi.zero_apply, zero_mul, zero_add, mul_zero, pow_one,
    mul_div_cancel_left₀ _ first, mul_div_cancel_left₀ _ second, Real.sqrt_sq_eq_abs]

/-- The turn of two numbers by 45°. -/
noncomputable def turned (vector : Fin 2 → ℝ) : Fin 2 → ℝ :=
  ![(vector 0 - vector 1) / √2, (vector 0 + vector 1) / √2]

/-- **AdamW does not commute with the turn by 45°.** The turn takes the slope `(√2, 0)` to `(1, 1)`,
and yet the first update from `0` at the slope `(1, 1)` is not the turned first update at
`(√2, 0)`, for any rate but `0`, any constants `β ≠ 1` and any `ε ≥ 0`. -/
theorem first_update_not_turned {rates : ℕ → ℝ} (rate_ne : rates 1 ≠ 0) {beta1 beta2 eps : ℝ}
    (beta1_ne : beta1 ≠ 1) (beta2_ne : beta2 ≠ 1) (eps_nonneg : 0 ≤ eps) :
    turned ![√2, 0] = ![1, 1] ∧
      (scheduledAdamRun rates 0 beta1 beta2 eps (fun _ _ => ![1, 1]) 0 1).params ≠
        turned (scheduledAdamRun rates 0 beta1 beta2 eps (fun _ _ => ![√2, 0]) 0 1).params := by
  have root_pos : 0 < √(2 : ℝ) := by positivity
  have root_sq : √(2 : ℝ) * √2 = 2 := Real.mul_self_sqrt (by norm_num)
  have root_gt : 1 < √(2 : ℝ) := by
    rw [Real.lt_sqrt (by norm_num)]
    norm_num
  refine ⟨by simp [turned, root_pos.ne'], fun same => ?_⟩
  have first := congrFun same 0
  simp only [turned, scheduledAdamRun_one rates beta1_ne beta2_ne, Matrix.cons_val_zero,
    Matrix.cons_val_one, Pi.zero_apply, abs_one, abs_zero, zero_div, mul_zero, sub_zero,
    abs_of_pos root_pos, zero_sub, neg_div, neg_inj, mul_div_assoc] at first
  have steps := mul_left_cancel₀ rate_ne first
  rw [div_div, div_eq_div_iff (by positivity) (by positivity)] at steps
  nlinarith

/-! The witnesses: the constants of the runs at the rate `0.01`. -/

example (slope start : Fin 2 → ℝ) := scheduledAdamRun_one (fun _ => 1 / 100) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (by norm_num) (by norm_num) (1 / 10 ^ 8) slope start 0

example := first_update_not_turned (rates := fun _ => 1 / 100) (by norm_num) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (by norm_num) (by norm_num) (eps := 1 / 10 ^ 8) (by positivity)

end Transformer.CapriMilli.Renaming
