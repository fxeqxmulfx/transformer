module

public import Transformer.CapriMilli.Renaming.FirstStep

/-!
# AdamW commutes with some rotations and not with others

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`. The theorems are not in the source.

The renamings of `Run` permute the numbers of the network, and AdamW commutes with them. It also
commutes with a change of signs (`scheduledAdamRun_signed`), so with every signed permutation, a
quarter turn `(x, y) → (-y, x)` for example (`first_update_quarter_turned`).

A rotation that mixes two numbers is another matter. The gradient of a loss commutes with every
rotation, but AdamW divides each number of the gradient by the size of that number, and this depends
on the axes. The first update moves each number by the rate times `g / (|g| + ε)`
(`scheduledAdamRun_one`). Turn two numbers by 45°. The slope `(√2, 0)` becomes `(1, 1)`, and the
first update at `(1, 1)` is not the turned first update at `(√2, 0)` (`first_update_not_turned`).
So the argument of this folder is one for permutations of rows. It gives nothing for a change of
the basis inside a row that mixes channels.
-/

@[expose] public section

namespace Transformer.CapriMilli.Renaming

open Grokking.Protocol (AdamState)
open Grokking.Protocol.AdamConvergence (scheduledAdamRun)

/-- **AdamW commutes with a change of signs**, if the gradients move along, for any rates, decays
and constants: the weights and the first moment change their signs, and the second moment stays. -/
theorem scheduledAdamRun_signed {index : Type*} {sign : index → ℝ}
    (unit : ∀ place, sign place ^ 2 = 1) (rates : ℕ → ℝ) (decay : index → ℝ)
    (beta1 beta2 eps : ℝ) {first second : ℕ → (index → ℝ) → index → ℝ}
    (moved : ∀ step weights, second step (sign * weights) = sign * first step weights)
    (start : index → ℝ) (step : ℕ) :
    let run := scheduledAdamRun rates decay beta1 beta2 eps first start step
    scheduledAdamRun rates decay beta1 beta2 eps second (sign * start) step =
      ⟨sign * run.params, sign * run.first, run.second⟩ := by
  intro run
  induction step with
  | zero => simp [run, scheduledAdamRun]
  | succ step previous =>
    simp only [run, scheduledAdamRun, previous, moved, Pi.mul_apply, mul_pow, unit, one_mul,
      AdamState.mk.injEq, and_true]
    constructor <;> funext place <;> simp only [Pi.mul_apply] <;> ring

/-- The first update of AdamW without decay from `0`, at any gradient. -/
theorem params_first_update {index : Type*} (rates : ℕ → ℝ) {beta1 beta2 : ℝ}
    (beta1_ne : beta1 ≠ 1) (beta2_ne : beta2 ≠ 1) (eps : ℝ) (slope : index → ℝ) (place : index) :
    (scheduledAdamRun rates 0 beta1 beta2 eps (fun _ _ => slope) 0 1).params place =
      -(rates 1 * firstStep eps (slope place)) := by
  rw [scheduledAdamRun_one rates 0 beta1_ne beta2_ne]
  simp [firstUpdate]

/-- **A quarter turn commutes with the first update**, for every slope. -/
theorem first_update_quarter_turned (rates : ℕ → ℝ) {beta1 beta2 : ℝ} (beta1_ne : beta1 ≠ 1)
    (beta2_ne : beta2 ≠ 1) (eps : ℝ) (slope : Fin 2 → ℝ) :
    let update (slope : Fin 2 → ℝ) : Fin 2 → ℝ :=
      (scheduledAdamRun rates 0 beta1 beta2 eps (fun _ _ => slope) 0 1).params
    update ![-slope 1, slope 0] = ![-update slope 1, update slope 0] := by
  intro update
  funext place
  fin_cases place <;>
    simp [update, params_first_update rates beta1_ne beta2_ne, firstStep, neg_div]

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
  simp only [turned, params_first_update rates beta1_ne beta2_ne, firstStep, Matrix.cons_val_zero,
    Matrix.cons_val_one, abs_one, abs_zero, zero_div, mul_zero, neg_zero, sub_zero,
    abs_of_pos root_pos, neg_div, neg_inj, mul_div_assoc] at first
  have steps := mul_left_cancel₀ rate_ne first
  rw [div_div, div_eq_div_iff (by positivity) (by positivity)] at steps
  nlinarith

/-! The witnesses: the constants of the runs at the rate `0.01`, and the signs `1` and `-1` with a
slope that is the point. -/

example (start : Fin 2 → ℝ) (step : ℕ) := scheduledAdamRun_signed (sign := ![1, -1])
  (fun place => by fin_cases place <;> norm_num) (fun _ => 1 / 100) (fun _ => 1 / 100) (9 / 10)
  (49 / 50) (1 / 10 ^ 8) (first := fun _ weights => weights) (second := fun _ weights => weights)
  (fun _ _ => rfl) start step

example (slope : Fin 2 → ℝ) := params_first_update (fun _ => 1 / 100) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (by norm_num) (by norm_num) (1 / 10 ^ 8) slope

example (slope : Fin 2 → ℝ) := first_update_quarter_turned (fun _ => 1 / 100) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (by norm_num) (by norm_num) (1 / 10 ^ 8) slope

example := first_update_not_turned (rates := fun _ => 1 / 100) (by norm_num) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (by norm_num) (by norm_num) (eps := 1 / 10 ^ 8) (by positivity)

end Transformer.CapriMilli.Renaming
