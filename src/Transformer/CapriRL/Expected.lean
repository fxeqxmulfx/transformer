module

public import Transformer.CapriRL.Score

/-!
# The expected push, the baseline and the sampler

Source: Field Notes, *Capri-RL: a push on the logits that does not fade*, §§ *Why the push climbs*
and *The baseline, and the distribution that drew the action*
(`experiments/rotate90_analytic/blog/src/capri-rl.ts`). Every action `a` has a return `G(a)`; the
push on logit `c` from a drawn `a` is `G(a) · ([a = c] − q(c))`.

* `hasDerivAt_softmax`: `p(a)` moves with logit `c` at the rate `p(a) · ([a = c] − p(c))`.
* `hasDerivAt_expectedReturn`: so the gradient of the expected return `Σ_a p(a) · G(a)` is the
  `p`-mean of `G(a) · (e_a − p)`: on the policy that draws, REINFORCE's expected push climbs it.
* `sum_mul_centeredGradient`: drawn from `q`, the push `e_a − q` averages to 0 …
* `expected_push_baseline`: … so a baseline `V` that does not depend on the action changes no
  expected push.
* `sum_sampler_mul_centeredGradient`, `expected_push_sampler`: drawn from another `s`, it averages
  to `s − q`, and the baseline adds the bias `−V · (s(c) − q(c))`.
-/

@[expose] public section

namespace Transformer.CapriRL

open Finset

variable {Action : Type*} [Fintype Action] [DecidableEq Action]

/-- The expected return `Σ_a p(a) · G(a)` of the softmax policy. -/
noncomputable def expectedReturn (logits returns : Action → ℝ) : ℝ :=
  ∑ action, softmax logits action * returns action

/-- **The rate of `p(a)` along logit `c` is `p(a) · ([a = c] − p(c))`.** -/
theorem hasDerivAt_softmax (logits : Action → ℝ) (action coordinate : Action) (step : ℝ) :
    HasDerivAt (fun shift => softmax (moveLogit logits coordinate shift) action)
      (softmax (moveLogit logits coordinate step) action *
        (indicator action coordinate - softmax (moveLogit logits coordinate step) coordinate)) step := by
  have : Nonempty Action := ⟨action⟩
  have exponential : (fun shift => softmax (moveLogit logits coordinate shift) action) =
      fun shift => Real.exp (logSoftmax (moveLogit logits coordinate shift) action) := by
    funext shift
    rw [logSoftmax_eq_log_softmax, Real.exp_log (softmax_pos _ _)]
  rw [exponential]
  convert (hasDerivAt_logSoftmax logits action coordinate step).exp using 1
  rw [logSoftmax_eq_log_softmax, Real.exp_log (softmax_pos _ _)]

/-- **The gradient of the expected return is the mean of `G(a) · (e_a − p)`** under `p`. -/
theorem hasDerivAt_expectedReturn (logits returns : Action → ℝ) (coordinate : Action) :
    HasDerivAt (fun shift => expectedReturn (moveLogit logits coordinate shift) returns)
      (∑ action, softmax logits action *
        (returns action * (indicator action coordinate - softmax logits coordinate))) 0 := by
  have terms : ∀ action ∈ (Finset.univ : Finset Action),
      HasDerivAt (fun shift => softmax (moveLogit logits coordinate shift) action * returns action)
        (softmax logits action * (indicator action coordinate - softmax logits coordinate) *
          returns action) 0 := by
    intro action _
    simpa [moveLogit_zero] using (hasDerivAt_softmax logits action coordinate 0).mul_const
      (returns action)
  convert HasDerivAt.fun_sum terms using 1
  · funext shift
    rfl
  · exact Finset.sum_congr rfl fun action _ => by ring

/-- **The push `e_a − q`, drawn from `q`, averages to 0.** -/
theorem sum_mul_centeredGradient (sampling : Action → ℝ) (coordinate : Action)
    (sampling_sum : ∑ other, sampling other = 1) :
    ∑ action, sampling action * (indicator action coordinate - sampling coordinate) = 0 := by
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, sampling_sum, one_mul, indicator,
    mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true, sub_self]

example : ∑ action : Fin 2, (1 / 2 : ℝ) * (indicator action 0 - 1 / 2) = 0 :=
  sum_mul_centeredGradient (fun _ => 1 / 2) 0 (by norm_num [Fin.sum_univ_two])

/-- **A baseline changes no expected push** when the actions are drawn from `q` itself. -/
theorem expected_push_baseline (sampling returns : Action → ℝ) (value : ℝ) (coordinate : Action)
    (sampling_sum : ∑ other, sampling other = 1) :
    ∑ action, sampling action *
        ((returns action - value) * (indicator action coordinate - sampling coordinate)) =
      ∑ action, sampling action * (returns action * (indicator action coordinate - sampling coordinate)) := by
  have zero := sum_mul_centeredGradient sampling coordinate sampling_sum
  calc ∑ action, sampling action *
          ((returns action - value) * (indicator action coordinate - sampling coordinate))
      = ∑ action, sampling action * (returns action * (indicator action coordinate - sampling coordinate)) -
          value * ∑ action, sampling action * (indicator action coordinate - sampling coordinate) := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun action _ => by ring
    _ = _ := by rw [zero, mul_zero, sub_zero]

example : ∑ action : Fin 2, (1 / 2 : ℝ) * (((fun _ => (1 : ℝ)) action - 3) *
      (indicator action 0 - 1 / 2)) =
    ∑ action : Fin 2, (1 / 2 : ℝ) * ((fun _ => (1 : ℝ)) action * (indicator action 0 - 1 / 2)) :=
  expected_push_baseline (fun _ => 1 / 2) (fun _ => 1) 3 0 (by norm_num [Fin.sum_univ_two])

/-- **Drawn from another `s`, the push `e_a − q` averages to `s − q`.** -/
theorem sum_sampler_mul_centeredGradient (sampler sampling : Action → ℝ) (coordinate : Action)
    (sampler_sum : ∑ other, sampler other = 1) :
    ∑ action, sampler action * (indicator action coordinate - sampling coordinate) =
      sampler coordinate - sampling coordinate := by
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, sampler_sum, one_mul, indicator,
    mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

example : ∑ action : Fin 2, ![(1 : ℝ) / 4, 3 / 4] action * (indicator action 0 - 1 / 2) =
    ![(1 : ℝ) / 4, 3 / 4] 0 - 1 / 2 :=
  sum_sampler_mul_centeredGradient _ (fun _ => 1 / 2) 0 (by norm_num [Fin.sum_univ_two])

/-- **With a mismatched sampler the baseline biases the push** by `−V · (s(c) − q(c))`. -/
theorem expected_push_sampler (sampler sampling returns : Action → ℝ) (value : ℝ)
    (coordinate : Action) (sampler_sum : ∑ other, sampler other = 1) :
    ∑ action, sampler action *
        ((returns action - value) * (indicator action coordinate - sampling coordinate)) =
      ∑ action, sampler action * (returns action * (indicator action coordinate - sampling coordinate)) -
        value * (sampler coordinate - sampling coordinate) := by
  rw [← sum_sampler_mul_centeredGradient sampler sampling coordinate sampler_sum, Finset.mul_sum,
    ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun action _ => by ring

example : ∑ action : Fin 2, ![(1 : ℝ) / 4, 3 / 4] action *
      (((fun _ => (0 : ℝ)) action - 1) * (indicator action 0 - 1 / 2)) =
    ∑ action : Fin 2, ![(1 : ℝ) / 4, 3 / 4] action *
      ((fun _ => (0 : ℝ)) action * (indicator action 0 - 1 / 2)) -
      1 * (![(1 : ℝ) / 4, 3 / 4] 0 - 1 / 2) :=
  expected_push_sampler _ (fun _ => 1 / 2) _ 1 0 (by norm_num [Fin.sum_univ_two])

end Transformer.CapriRL
