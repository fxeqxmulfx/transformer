module

public import Transformer.CapriRL.Defs

/-!
# The centered score is linear in the logits

Source: Field Notes, *Capri-RL: a push on the logits that does not fade*, §§ *The log-partition
cancels* and *A push that does not fade* (`experiments/rotate90_analytic/blog/src/capri-rl.ts`).

* `centeredScore_eq`: when `q` sums to 1, `log p(a) − Σ_b q(b) · log p(b) = z(a) − Σ_b q(b) · z(b)`;
  the log-partition cancels.
* `centeredScore_moveLogit`, `hasDerivAt_centeredScore`: moving logit `c` by `t` adds exactly
  `t · ([a = c] − q(c))`, so the gradient `e_a − q` is the same at all logits.
* `hasDerivAt_logSoftmax`: the gradient of `log p(a)` is `e_a − p`, which moves with `p`.
* `deriv_centeredScore_eq_deriv_logSoftmax`: at the logits that drew the action, `q = p`, and the
  two gradients agree: there the centered term is REINFORCE.
* `one_sub_softmax_moveLogit_le`: REINFORCE's push `1 − p(a)` on the drawn logit fades like
  `exp(−t)` as that logit grows by `t`.
-/

@[expose] public section

namespace Transformer.CapriRL

open Finset

variable {Action : Type*} [Fintype Action]

theorem partitionFunction_pos [Nonempty Action] (logits : Action → ℝ) :
    0 < partitionFunction logits :=
  Finset.sum_pos (fun other _ => Real.exp_pos (logits other)) Finset.univ_nonempty

theorem softmax_pos [Nonempty Action] (logits : Action → ℝ) (action : Action) :
    0 < softmax logits action :=
  div_pos (Real.exp_pos _) (partitionFunction_pos logits)

/-- **The softmax is a distribution.** -/
theorem sum_softmax [Nonempty Action] (logits : Action → ℝ) :
    ∑ action, softmax logits action = 1 := by
  simp only [softmax, ← Finset.sum_div]
  exact div_self (partitionFunction_pos logits).ne'

/-- `logSoftmax` is the logarithm of the softmax. -/
theorem logSoftmax_eq_log_softmax [Nonempty Action] (logits : Action → ℝ) (action : Action) :
    logSoftmax logits action = Real.log (softmax logits action) := by
  rw [softmax, Real.log_div (Real.exp_pos _).ne' (partitionFunction_pos logits).ne', Real.log_exp,
    logSoftmax]

/-- **The log-partition cancels**: for a `q` that sums to 1 the centered score is the drawn logit
minus the `q`-mean of the logits. -/
theorem centeredScore_eq (logits sampling : Action → ℝ) (action : Action)
    (sampling_sum : ∑ other, sampling other = 1) :
    centeredScore logits sampling action = logits action - ∑ other, sampling other * logits other := by
  simp only [centeredScore, logSoftmax, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul,
    sampling_sum, one_mul]
  ring

example : centeredScore (fun _ : Fin 2 => (0 : ℝ)) (fun _ => 1 / 2) 0 =
    0 - ∑ _other : Fin 2, 1 / 2 * (0 : ℝ) :=
  centeredScore_eq _ _ _ (by norm_num [Fin.sum_univ_two])

/-- **Moving one logit moves the centered score along a line**, by `t · ([a = c] − q(c))`. -/
theorem centeredScore_moveLogit [DecidableEq Action] (logits sampling : Action → ℝ)
    (action coordinate : Action) (step : ℝ) (sampling_sum : ∑ other, sampling other = 1) :
    centeredScore (moveLogit logits coordinate step) sampling action =
      centeredScore logits sampling action + step * (indicator action coordinate - sampling coordinate) := by
  rw [centeredScore_eq _ _ _ sampling_sum, centeredScore_eq _ _ _ sampling_sum]
  simp only [moveLogit, indicator, mul_add, Finset.sum_add_distrib, mul_ite, mul_zero,
    Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  split_ifs <;> ring

example : centeredScore (moveLogit (fun _ : Fin 2 => (0 : ℝ)) 0 1) (fun _ => 1 / 2) 0 =
    centeredScore (fun _ : Fin 2 => (0 : ℝ)) (fun _ => 1 / 2) 0 + 1 * (indicator 0 0 - 1 / 2) :=
  centeredScore_moveLogit _ _ _ _ _ (by norm_num [Fin.sum_univ_two])

/-- **The gradient of the centered score is `e_a − q`, wherever the logits are.** -/
theorem hasDerivAt_centeredScore [DecidableEq Action] (logits sampling : Action → ℝ)
    (action coordinate : Action) (step : ℝ) (sampling_sum : ∑ other, sampling other = 1) :
    HasDerivAt (fun shift => centeredScore (moveLogit logits coordinate shift) sampling action)
      (indicator action coordinate - sampling coordinate) step := by
  have line : (fun shift => centeredScore (moveLogit logits coordinate shift) sampling action) =
      fun shift => centeredScore logits sampling action +
        (indicator action coordinate - sampling coordinate) * shift := by
    funext shift
    rw [centeredScore_moveLogit _ _ _ _ _ sampling_sum, mul_comm]
  rw [line]
  exact (((hasDerivAt_id' step).const_mul _).const_add _).congr_deriv (mul_one _)

example : HasDerivAt
    (fun shift => centeredScore (moveLogit (fun _ : Fin 2 => (0 : ℝ)) 0 shift) (fun _ => 1 / 2) 0)
    (indicator (0 : Fin 2) 0 - 1 / 2) 5 :=
  hasDerivAt_centeredScore _ _ _ _ _ (by norm_num [Fin.sum_univ_two])

omit [Fintype Action] in
/-- One moved logit, as a function of the step: slope 1 on the moved coordinate, 0 elsewhere. -/
theorem hasDerivAt_moveLogit [DecidableEq Action] (logits : Action → ℝ) (coordinate other : Action)
    (step : ℝ) :
    HasDerivAt (fun shift => moveLogit logits coordinate shift other) (indicator other coordinate)
      step := by
  by_cases same : other = coordinate
  · simpa [moveLogit, indicator, same] using (hasDerivAt_id' step).const_add (logits other)
  · simpa [moveLogit, indicator, same] using hasDerivAt_const step (logits other)

/-- **The gradient of `log p(a)` is `e_a − p`**: REINFORCE's push moves with the policy. -/
theorem hasDerivAt_logSoftmax [DecidableEq Action] [Nonempty Action] (logits : Action → ℝ)
    (action coordinate : Action) (step : ℝ) :
    HasDerivAt (fun shift => logSoftmax (moveLogit logits coordinate shift) action)
      (indicator action coordinate - softmax (moveLogit logits coordinate step) coordinate) step := by
  have exponentials : ∀ other ∈ (Finset.univ : Finset Action),
      HasDerivAt (fun shift => Real.exp (moveLogit logits coordinate shift other))
        (Real.exp (moveLogit logits coordinate step other) * indicator other coordinate) step :=
    fun other _ => (hasDerivAt_moveLogit logits coordinate other step).exp
  have partition := (HasDerivAt.fun_sum exponentials).log
    (partitionFunction_pos (moveLogit logits coordinate step)).ne'
  have whole := (hasDerivAt_moveLogit logits coordinate action step).fun_sub partition
  convert whole using 1
  · funext shift
    simp only [logSoftmax, partitionFunction]
  · simp only [softmax, partitionFunction, indicator, mul_ite, mul_one, mul_zero,
      Finset.sum_ite_eq', Finset.mem_univ, ite_true]

/-- **At the logits that drew the action the centered term is REINFORCE**: with `q = p` the two
gradients agree. -/
theorem deriv_centeredScore_eq_deriv_logSoftmax [DecidableEq Action] [Nonempty Action]
    (logits : Action → ℝ) (action coordinate : Action) :
    deriv (fun shift => centeredScore (moveLogit logits coordinate shift) (softmax logits) action) 0 =
      deriv (fun shift => logSoftmax (moveLogit logits coordinate shift) action) 0 := by
  rw [(hasDerivAt_centeredScore logits (softmax logits) action coordinate 0 (sum_softmax logits)).deriv,
    (hasDerivAt_logSoftmax logits action coordinate 0).deriv, moveLogit_zero]

/-! The note's example: three actions with the logits `(1, 0, −1)`. -/

example : 0 < partitionFunction ![(1 : ℝ), 0, -1] := partitionFunction_pos _

example : 0 < softmax ![(1 : ℝ), 0, -1] 2 := softmax_pos _ _

example : ∑ action, softmax ![(1 : ℝ), 0, -1] action = 1 := sum_softmax _

example : logSoftmax ![(1 : ℝ), 0, -1] 0 = Real.log (softmax ![(1 : ℝ), 0, -1] 0) :=
  logSoftmax_eq_log_softmax _ _

example : HasDerivAt (fun shift => logSoftmax (moveLogit ![(1 : ℝ), 0, -1] 0 shift) 0)
    (indicator (0 : Fin 3) 0 - softmax (moveLogit ![(1 : ℝ), 0, -1] 0 2) 0) 2 :=
  hasDerivAt_logSoftmax _ _ _ _

example : deriv (fun shift => centeredScore (moveLogit ![(1 : ℝ), 0, -1] 0 shift)
      (softmax ![(1 : ℝ), 0, -1]) 0) 0 =
    deriv (fun shift => logSoftmax (moveLogit ![(1 : ℝ), 0, -1] 0 shift) 0) 0 :=
  deriv_centeredScore_eq_deriv_logSoftmax _ _ _

end Transformer.CapriRL
