module

public import Transformer.CapriRL.Score

/-!
# REINFORCE's push fades, the centered one does not

Source: Field Notes, *Capri-RL: a push on the logits that does not fade*, § *A push that does not
fade* (`experiments/rotate90_analytic/blog/src/capri-rl.ts`). Raise the drawn action's logit by
`t`. REINFORCE pushes that logit with `1 − p(a)`, and the centered term with `1 − q(a)`.

* `partitionFunction_moveLogit`: raising logit `a` by `t` changes only its own term of the partition
  function.
* `one_sub_softmax_moveLogit`: `1 − p(a)` is the share of the other actions, `R / (e^(z(a) + t) + R)`.
* `one_sub_softmax_moveLogit_le`: so REINFORCE's push is at most `(R / e^(z(a))) · e^(−t)`, where
  `R = Σ_{b ≠ a} e^(z(b))`: it fades exponentially in `t`.
* `deriv_centeredScore_self`: the centered push stays `1 − q(a)` for every `t`.
-/

@[expose] public section

namespace Transformer.CapriRL

open Finset

variable {Action : Type*} [Fintype Action] [DecidableEq Action]

/-- The partition function over the actions other than `action`, `R = Σ_{b ≠ a} e^(z(b))`. -/
noncomputable def othersPartition (logits : Action → ℝ) (action : Action) : ℝ :=
  ∑ other ∈ ({action}ᶜ : Finset Action), Real.exp (logits other)

theorem othersPartition_nonneg (logits : Action → ℝ) (action : Action) :
    0 ≤ othersPartition logits action :=
  Finset.sum_nonneg fun other _ => (Real.exp_pos (logits other)).le

theorem partitionFunction_eq_add_others (logits : Action → ℝ) (action : Action) :
    partitionFunction logits = Real.exp (logits action) + othersPartition logits action :=
  Fintype.sum_eq_add_sum_compl action _

/-- **Raising logit `a` by `t` changes only its own term** of the partition function. -/
theorem partitionFunction_moveLogit (logits : Action → ℝ) (action : Action) (step : ℝ) :
    partitionFunction (moveLogit logits action step) =
      Real.exp (logits action + step) + othersPartition logits action := by
  rw [partitionFunction_eq_add_others (moveLogit logits action step) action]
  congr 1
  · simp [moveLogit]
  · unfold othersPartition
    refine Finset.sum_congr rfl fun other member => ?_
    rw [Finset.mem_compl, Finset.mem_singleton] at member
    simp [moveLogit, member]

/-- **`1 − p(a)` is the share of the others**, `R / (e^(z(a) + t) + R)`. -/
theorem one_sub_softmax_moveLogit (logits : Action → ℝ) (action : Action) (step : ℝ) :
    1 - softmax (moveLogit logits action step) action =
      othersPartition logits action /
        (Real.exp (logits action + step) + othersPartition logits action) := by
  have positive : 0 < Real.exp (logits action + step) + othersPartition logits action :=
    add_pos_of_pos_of_nonneg (Real.exp_pos _) (othersPartition_nonneg logits action)
  rw [softmax, partitionFunction_moveLogit, one_sub_div positive.ne']
  simp [moveLogit]

/-- **REINFORCE's push on the drawn logit fades like `e^(−t)`**: it is at most
`(R / e^(z(a))) · e^(−t)`. -/
theorem one_sub_softmax_moveLogit_le (logits : Action → ℝ) (action : Action) (step : ℝ) :
    1 - softmax (moveLogit logits action step) action ≤
      othersPartition logits action / Real.exp (logits action) * Real.exp (-step) := by
  rw [one_sub_softmax_moveLogit]
  calc othersPartition logits action /
        (Real.exp (logits action + step) + othersPartition logits action)
      ≤ othersPartition logits action / Real.exp (logits action + step) :=
        div_le_div_of_nonneg_left (othersPartition_nonneg logits action) (Real.exp_pos _)
          (le_add_of_nonneg_right (othersPartition_nonneg logits action))
    _ = othersPartition logits action / Real.exp (logits action) * Real.exp (-step) := by
        rw [Real.exp_add, Real.exp_neg]
        field_simp

/-- **The centered push on the drawn logit stays `1 − q(a)`**, however far that logit has moved. -/
theorem deriv_centeredScore_self (logits sampling : Action → ℝ) (action : Action) (step : ℝ)
    (sampling_sum : ∑ other, sampling other = 1) :
    deriv (fun shift => centeredScore (moveLogit logits action shift) sampling action) step =
      1 - sampling action := by
  rw [(hasDerivAt_centeredScore logits sampling action action step sampling_sum).deriv]
  simp [indicator]

example : deriv (fun shift => centeredScore (moveLogit (fun _ : Fin 2 => (0 : ℝ)) 0 shift)
    (fun _ => 1 / 2) 0) 7 = 1 - 1 / 2 :=
  deriv_centeredScore_self _ _ _ _ (by norm_num [Fin.sum_univ_two])

end Transformer.CapriRL
