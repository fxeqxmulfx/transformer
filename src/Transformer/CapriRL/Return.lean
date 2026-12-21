module

public import Transformer.CapriRL.Defs

/-!
# The λ-return and the advantage

Source: Field Notes, *Capri-RL: a push on the logits that does not fade*, § *Where the advantage
comes from* (`experiments/rotate90_analytic/blog/src/capri-rl.ts`).

* `lambdaReturn_eq_sum`, `sum_lambda_weights`: the λ-return is the average of the later value
  estimates and the outcome with the weights `(1 − λ) · λ^k` and `λ^n`, which sum to 1.
* `lambdaReturn_one`, `lambdaReturn_zero_succ`: at `λ = 1` it is the outcome, at `λ = 0` the next
  estimate.
* `lambdaReturn_mem_Icc`: an average stays between the smallest and the largest of its inputs.
* `lambdaReturn_sub_eq_sum`: the return minus the current value is the sum of the later changes of
  the value, the change `k` steps later weighted by `λ^k`.
* `advantage_mem_Icc`, `valueTarget_mem_Icc`: on the scale `[0, 1]` the advantage lies in `[−2, 2]`
  and the value target in `[0, 1]`.
-/

@[expose] public section

namespace Transformer.CapriRL

open Finset

/-- **The λ-return is an average** of the later estimates, `estimates k` with the weight
`(1 − λ) · λ^k`, and of the outcome with the weight `λ^n`. -/
theorem lambdaReturn_eq_sum (decay outcome : ℝ) (estimates : ℕ → ℝ) (remaining : ℕ) :
    lambdaReturn decay outcome estimates remaining =
      ∑ k ∈ Finset.range remaining, (1 - decay) * decay ^ k * estimates k +
        decay ^ remaining * outcome := by
  induction remaining generalizing estimates with
  | zero => simp [lambdaReturn]
  | succ remaining previous =>
    rw [lambdaReturn_succ, previous, Finset.sum_range_succ']
    simp only [pow_succ, pow_zero, mul_one]
    have shifted : ∑ k ∈ Finset.range remaining, (1 - decay) * (decay ^ k * decay) * estimates (k + 1) =
        decay * ∑ k ∈ Finset.range remaining, (1 - decay) * decay ^ k * estimates (k + 1) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun k _ => by ring
    rw [shifted]
    ring

/-- **The weights of the λ-return sum to 1.** -/
theorem sum_lambda_weights (decay : ℝ) (remaining : ℕ) :
    ∑ k ∈ Finset.range remaining, (1 - decay) * decay ^ k + decay ^ remaining = 1 := by
  induction remaining with
  | zero => simp
  | succ remaining previous =>
    rw [Finset.sum_range_succ, pow_succ]
    linear_combination previous

/-- At `λ = 1` the λ-return is the outcome. -/
theorem lambdaReturn_one (outcome : ℝ) (estimates : ℕ → ℝ) (remaining : ℕ) :
    lambdaReturn 1 outcome estimates remaining = outcome := by
  simp [lambdaReturn_eq_sum]

/-- At `λ = 0` the λ-return is the next estimate. -/
theorem lambdaReturn_zero_succ (outcome : ℝ) (estimates : ℕ → ℝ) (remaining : ℕ) :
    lambdaReturn 0 outcome estimates (remaining + 1) = estimates 0 := by
  simp [lambdaReturn_succ]

/-- **The λ-return stays between the bounds of its inputs** when `0 ≤ λ ≤ 1`. -/
theorem lambdaReturn_mem_Icc {decay outcome low high : ℝ} {estimates : ℕ → ℝ} {remaining : ℕ}
    (decay_nonneg : 0 ≤ decay) (decay_le_one : decay ≤ 1) (outcome_mem : outcome ∈ Set.Icc low high)
    (estimates_mem : ∀ k < remaining, estimates k ∈ Set.Icc low high) :
    lambdaReturn decay outcome estimates remaining ∈ Set.Icc low high := by
  induction remaining generalizing estimates with
  | zero => simpa [lambdaReturn] using outcome_mem
  | succ remaining previous =>
    have rest := previous (estimates := fun k => estimates (k + 1))
      fun k below => estimates_mem (k + 1) (by omega)
    have first := estimates_mem 0 (by omega)
    rw [lambdaReturn_succ]
    obtain ⟨first_low, first_high⟩ := first
    obtain ⟨rest_low, rest_high⟩ := rest
    have complement : 0 ≤ 1 - decay := by linarith
    constructor <;> nlinarith [mul_le_mul_of_nonneg_left first_low complement,
      mul_le_mul_of_nonneg_left first_high complement, mul_le_mul_of_nonneg_left rest_low decay_nonneg,
      mul_le_mul_of_nonneg_left rest_high decay_nonneg]

example : lambdaReturn (99 / 100) 1 (fun _ => 1 / 2) 3 ∈ Set.Icc (0 : ℝ) 1 :=
  lambdaReturn_mem_Icc (by norm_num) (by norm_num) (by norm_num) fun _ _ => by norm_num

/-- **The return minus the current value is the discounted sum of the later changes of the
value**: `values 0` is the current value, `values (k + 1)` the estimate `k + 1` decisions later. -/
theorem lambdaReturn_sub_eq_sum (decay outcome : ℝ) (values : ℕ → ℝ) (remaining : ℕ) :
    lambdaReturn decay outcome (fun k => values (k + 1)) remaining - values 0 =
      ∑ k ∈ Finset.range remaining, decay ^ k * (values (k + 1) - values k) +
        decay ^ remaining * (outcome - values remaining) := by
  induction remaining generalizing values with
  | zero => simp [lambdaReturn]
  | succ remaining previous =>
    have rest := previous (fun k => values (k + 1))
    rw [lambdaReturn_succ, Finset.sum_range_succ']
    simp only [pow_succ, pow_zero, one_mul] at rest ⊢
    have shifted : ∀ k ∈ Finset.range remaining,
        decay ^ k * decay * (values (k + 1 + 1) - values (k + 1)) =
          decay * (decay ^ k * (values (k + 1 + 1) - values (k + 1))) := fun k _ => by ring
    rw [Finset.sum_congr rfl shifted, ← Finset.mul_sum]
    linear_combination decay * rest

/-- **On the scale `[0, 1]` the advantage `2 · (G − V)` lies in `[−2, 2]`.** -/
theorem advantage_mem_Icc {returnValue value : ℝ} (return_mem : returnValue ∈ Set.Icc (0 : ℝ) 1)
    (value_mem : value ∈ Set.Icc (0 : ℝ) 1) :
    advantage returnValue value ∈ Set.Icc (-2 : ℝ) 2 := by
  obtain ⟨return_low, return_high⟩ := return_mem
  obtain ⟨value_low, value_high⟩ := value_mem
  constructor <;> unfold advantage <;> linarith

example : advantage 1 0 ∈ Set.Icc (-2 : ℝ) 2 :=
  advantage_mem_Icc (by norm_num) (by norm_num)

/-- **The value target `(outcome + G) / 2` lies in `[0, 1]`** when both do. -/
theorem valueTarget_mem_Icc {outcome returnValue : ℝ} (outcome_mem : outcome ∈ Set.Icc (0 : ℝ) 1)
    (return_mem : returnValue ∈ Set.Icc (0 : ℝ) 1) :
    valueTarget outcome returnValue ∈ Set.Icc (0 : ℝ) 1 := by
  obtain ⟨outcome_low, outcome_high⟩ := outcome_mem
  obtain ⟨return_low, return_high⟩ := return_mem
  constructor <;> unfold valueTarget <;> linarith

example : valueTarget 1 (1 / 2) ∈ Set.Icc (0 : ℝ) 1 :=
  valueTarget_mem_Icc (by norm_num) (by norm_num)

end Transformer.CapriRL
