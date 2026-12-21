module

public import Transformer.CapriRL.Expected

/-!
# KL0: the trainer must center on the distribution that drew

Source: Field Notes, *Capri-RL: a push on the logits that does not fade*, § *KL0: zero mismatch
between the sampler and the trainer* (`experiments/rotate90_analytic/blog/src/capri-rl.ts`). The
action is drawn from the sampler's distribution `s`; the trainer centers on its own copy `q`.
*KL0* is the requirement `KL(s ‖ q) = 0`, met in practice by computing `q` bit for bit as `s`.

* `sub_le_mul_log_div`, `sub_lt_mul_log_div`: `s − q ≤ s · log(s / q)`, strictly unless `s = q`.
* `klDivergence_nonneg`, `klDivergence_eq_zero_iff`: Gibbs' inequality; `KL(s ‖ q) = 0` exactly
  when `s = q`.
* `expected_push_baseline_of_klDivergence_eq_zero`: at KL0 the baseline adds no bias.
* `eq_of_forall_baseline_unbiased`: and with a baseline `V ≠ 0`, no bias at any logit forces
  `s = q`: any mismatch leaves the push `−V · (s − q)`.
* `expected_push_constant_return`: drift; when every action returns the same `g` the expected push
  is `(g − V) · (s − q)`, zero only at KL0 or at `V = g`.
* `centeredScore_eq_sub_mul_log`, `hasDerivAt_centeredScore_of_mass`: a `q` that lost the mass
  `δ = 1 − Σ_b q(b)`, for example by rounding, keeps `−δ · log Z` in the score and `−δ · p` in its
  gradient, a part that moves with `p` again.
-/

@[expose] public section

namespace Transformer.CapriRL

open Finset

variable {Action : Type*} [Fintype Action] [DecidableEq Action]

/-- The Kullback–Leibler divergence `KL(s ‖ q) = Σ_a s(a) · log(s(a) / q(a))`. -/
noncomputable def klDivergence (sampler sampling : Action → ℝ) : ℝ :=
  ∑ action, sampler action * Real.log (sampler action / sampling action)

omit [DecidableEq Action] in
/-- `KL(s ‖ s) = 0`. -/
theorem klDivergence_self (distribution : Action → ℝ) : klDivergence distribution distribution = 0 := by
  refine Finset.sum_eq_zero fun action _ => ?_
  by_cases zero : distribution action = 0
  · simp [zero]
  · rw [div_self zero, Real.log_one, mul_zero]

/-- **`s − q ≤ s · log(s / q)`** for positive `s` and `q`, from `log x ≤ x − 1` at `x = q / s`. -/
theorem sub_le_mul_log_div {sampler sampling : ℝ} (sampler_pos : 0 < sampler)
    (sampling_pos : 0 < sampling) :
    sampler - sampling ≤ sampler * Real.log (sampler / sampling) := by
  have bound := Real.log_le_sub_one_of_pos (div_pos sampling_pos sampler_pos)
  rw [Real.log_div sampling_pos.ne' sampler_pos.ne'] at bound
  rw [Real.log_div sampler_pos.ne' sampling_pos.ne']
  have scaled := mul_le_mul_of_nonneg_left bound sampler_pos.le
  have expand : sampler * (sampling / sampler - 1) = sampling - sampler := by
    rw [mul_sub, mul_div_cancel₀ _ sampler_pos.ne', mul_one]
  rw [expand, mul_sub] at scaled
  rw [mul_sub]
  linarith

example : (1 : ℝ) / 2 - 1 / 4 ≤ 1 / 2 * Real.log ((1 / 2) / (1 / 4)) :=
  sub_le_mul_log_div (by norm_num) (by norm_num)

/-- **Strictly, unless `s = q`.** -/
theorem sub_lt_mul_log_div {sampler sampling : ℝ} (sampler_pos : 0 < sampler)
    (sampling_pos : 0 < sampling) (different : sampler ≠ sampling) :
    sampler - sampling < sampler * Real.log (sampler / sampling) := by
  have ratio_ne : sampling / sampler ≠ 1 := fun same =>
    different ((div_eq_one_iff_eq sampler_pos.ne').mp same).symm
  have bound := Real.log_lt_sub_one_of_pos (div_pos sampling_pos sampler_pos) ratio_ne
  rw [Real.log_div sampling_pos.ne' sampler_pos.ne'] at bound
  rw [Real.log_div sampler_pos.ne' sampling_pos.ne']
  have scaled := mul_lt_mul_of_pos_left bound sampler_pos
  have expand : sampler * (sampling / sampler - 1) = sampling - sampler := by
    rw [mul_sub, mul_div_cancel₀ _ sampler_pos.ne', mul_one]
  rw [expand, mul_sub] at scaled
  rw [mul_sub]
  linarith

example : (1 : ℝ) / 2 - 1 / 4 < 1 / 2 * Real.log ((1 / 2) / (1 / 4)) :=
  sub_lt_mul_log_div (by norm_num) (by norm_num) (by norm_num)

omit [DecidableEq Action] in
/-- **Gibbs' inequality**: `KL(s ‖ q) ≥ 0` for positive distributions. -/
theorem klDivergence_nonneg {sampler sampling : Action → ℝ} (sampler_pos : ∀ action, 0 < sampler action)
    (sampling_pos : ∀ action, 0 < sampling action) (sampler_sum : ∑ action, sampler action = 1)
    (sampling_sum : ∑ action, sampling action = 1) :
    0 ≤ klDivergence sampler sampling := by
  have total : ∑ action, (sampler action - sampling action) = 0 := by
    rw [Finset.sum_sub_distrib, sampler_sum, sampling_sum, sub_self]
  rw [← total]
  exact Finset.sum_le_sum fun action _ =>
    sub_le_mul_log_div (sampler_pos action) (sampling_pos action)

example : 0 ≤ klDivergence (fun _ : Fin 2 => (1 : ℝ) / 2) (fun _ => 1 / 2) :=
  klDivergence_nonneg (fun _ => by norm_num) (fun _ => by norm_num)
    (by norm_num [Fin.sum_univ_two]) (by norm_num [Fin.sum_univ_two])

omit [DecidableEq Action] in
/-- **KL0 is `s = q`**: for positive distributions `KL(s ‖ q) = 0` exactly when they are equal. -/
theorem klDivergence_eq_zero_iff {sampler sampling : Action → ℝ}
    (sampler_pos : ∀ action, 0 < sampler action) (sampling_pos : ∀ action, 0 < sampling action)
    (sampler_sum : ∑ action, sampler action = 1) (sampling_sum : ∑ action, sampling action = 1) :
    klDivergence sampler sampling = 0 ↔ sampler = sampling := by
  refine ⟨fun zero => ?_, fun same => same ▸ klDivergence_self sampler⟩
  have gaps : ∑ action, (sampler action * Real.log (sampler action / sampling action) -
      (sampler action - sampling action)) = 0 := by
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, sampler_sum, sampling_sum]
    simpa [klDivergence] using zero
  rw [Finset.sum_eq_zero_iff_of_nonneg fun action _ =>
    sub_nonneg.mpr (sub_le_mul_log_div (sampler_pos action) (sampling_pos action))] at gaps
  funext action
  by_contra different
  have strict := sub_lt_mul_log_div (sampler_pos action) (sampling_pos action) different
  linarith [gaps action (Finset.mem_univ action)]

example : klDivergence (fun _ : Fin 2 => (1 : ℝ) / 2) (fun _ => 1 / 2) = 0 :=
  (klDivergence_eq_zero_iff (fun _ => by norm_num) (fun _ => by norm_num)
    (by norm_num [Fin.sum_univ_two]) (by norm_num [Fin.sum_univ_two])).mpr rfl

/-- **At KL0 the baseline adds no bias**, whichever distribution the trainer holds. -/
theorem expected_push_baseline_of_klDivergence_eq_zero {sampler sampling : Action → ℝ}
    (returns : Action → ℝ) (value : ℝ) (coordinate : Action)
    (sampler_pos : ∀ action, 0 < sampler action) (sampling_pos : ∀ action, 0 < sampling action)
    (sampler_sum : ∑ action, sampler action = 1) (sampling_sum : ∑ action, sampling action = 1)
    (zero : klDivergence sampler sampling = 0) :
    ∑ action, sampler action *
        ((returns action - value) * (indicator action coordinate - sampling coordinate)) =
      ∑ action, sampler action * (returns action * (indicator action coordinate - sampling coordinate)) := by
  obtain rfl := (klDivergence_eq_zero_iff sampler_pos sampling_pos sampler_sum sampling_sum).mp zero
  exact expected_push_baseline sampler returns value coordinate sampler_sum

example : ∑ action : Fin 2, (1 / 2 : ℝ) * (((fun _ => (1 : ℝ)) action - 3) *
      (indicator action 0 - 1 / 2)) =
    ∑ action : Fin 2, (1 / 2 : ℝ) * ((fun _ => (1 : ℝ)) action * (indicator action 0 - 1 / 2)) :=
  expected_push_baseline_of_klDivergence_eq_zero (sampler := fun _ => 1 / 2)
    (sampling := fun _ => 1 / 2) _ 3 0 (fun _ => by norm_num) (fun _ => by norm_num)
    (by norm_num [Fin.sum_univ_two]) (by norm_num [Fin.sum_univ_two]) (klDivergence_self _)

/-- **Any mismatch shows**: with a baseline `V ≠ 0`, a push unbiased at every logit forces
`s = q`. -/
theorem eq_of_forall_baseline_unbiased {sampler sampling : Action → ℝ} (returns : Action → ℝ)
    {value : ℝ} (value_ne : value ≠ 0) (sampler_sum : ∑ action, sampler action = 1)
    (unbiased : ∀ coordinate, ∑ action, sampler action *
        ((returns action - value) * (indicator action coordinate - sampling coordinate)) =
      ∑ action, sampler action * (returns action * (indicator action coordinate - sampling coordinate))) :
    sampler = sampling := by
  funext coordinate
  have bias := unbiased coordinate
  rw [expected_push_sampler sampler sampling returns value coordinate sampler_sum,
    sub_eq_self, mul_eq_zero] at bias
  exact sub_eq_zero.mp (bias.resolve_left value_ne)

example : (fun _ : Fin 2 => (1 : ℝ) / 2) = fun _ => 1 / 2 :=
  eq_of_forall_baseline_unbiased (fun _ => 0) one_ne_zero (by norm_num [Fin.sum_univ_two])
    fun coordinate => expected_push_baseline _ _ _ coordinate (by norm_num [Fin.sum_univ_two])

/-- **Drift**: when every action has the same return `g`, there is nothing to learn, yet the
expected push is `(g − V) · (s(c) − q(c))`. It vanishes at KL0. -/
theorem expected_push_constant_return (sampler sampling : Action → ℝ) (returnValue value : ℝ)
    (coordinate : Action) (sampler_sum : ∑ other, sampler other = 1) :
    ∑ action, sampler action *
        ((returnValue - value) * (indicator action coordinate - sampling coordinate)) =
      (returnValue - value) * (sampler coordinate - sampling coordinate) := by
  rw [← sum_sampler_mul_centeredGradient sampler sampling coordinate sampler_sum, Finset.mul_sum]
  exact Finset.sum_congr rfl fun action _ => by ring

example : ∑ action : Fin 2, ![(1 : ℝ) / 4, 3 / 4] action * ((1 - 1 / 2) *
      (indicator action 0 - 1 / 2)) = (1 - 1 / 2) * (![(1 : ℝ) / 4, 3 / 4] 0 - 1 / 2) :=
  expected_push_constant_return _ (fun _ => 1 / 2) 1 (1 / 2) 0 (by norm_num [Fin.sum_univ_two])

omit [DecidableEq Action] in
/-- **A `q` that lost mass brings the log-partition back**: with `Σ_b q(b) = 1 − δ` the centered
score keeps `−δ · log Z`. -/
theorem centeredScore_eq_sub_mul_log (logits sampling : Action → ℝ) (action : Action) :
    centeredScore logits sampling action =
      logits action - ∑ other, sampling other * logits other -
        (1 - ∑ other, sampling other) * Real.log (partitionFunction logits) := by
  simp only [centeredScore, logSoftmax, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  ring

/-- **And with it a push that moves with `p`**: the gradient of the centered score along logit `c`
is `[a = c] − q(c) − δ · p(c)`, where `δ = 1 − Σ_b q(b)`. -/
theorem hasDerivAt_centeredScore_of_mass (logits sampling : Action → ℝ) (action coordinate : Action)
    (step : ℝ) :
    HasDerivAt (fun shift => centeredScore (moveLogit logits coordinate shift) sampling action)
      (indicator action coordinate - sampling coordinate -
        (1 - ∑ other, sampling other) * softmax (moveLogit logits coordinate step) coordinate) step := by
  have : Nonempty Action := ⟨action⟩
  have terms : ∀ other ∈ (Finset.univ : Finset Action),
      HasDerivAt (fun shift => sampling other * logSoftmax (moveLogit logits coordinate shift) other)
        (sampling other * (indicator other coordinate -
          softmax (moveLogit logits coordinate step) coordinate)) step :=
    fun other _ => (hasDerivAt_logSoftmax logits other coordinate step).const_mul (sampling other)
  have whole := (hasDerivAt_logSoftmax logits action coordinate step).fun_sub
    (HasDerivAt.fun_sum terms)
  convert whole using 1
  · funext shift
    rfl
  · simp only [indicator, mul_sub, mul_ite, mul_one, mul_zero, Finset.sum_sub_distrib,
      Finset.sum_ite_eq', Finset.mem_univ, ite_true, ← Finset.sum_mul]
    ring

end Transformer.CapriRL
