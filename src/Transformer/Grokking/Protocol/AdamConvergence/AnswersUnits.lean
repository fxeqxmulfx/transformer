module

public import Transformer.Grokking.Protocol.Adam

/-!
# The unit of the loss and `ε`

Source: openai/grok at 3d64b1d8, `grok/training.py`: `CustomAdamW.step`, which adds `eps` to the
root of the corrected second moment, and `_step`, whose loss is the mean over the questions of the
batch and over the tokens right of `=`, the answer and the end token (`F.cross_entropy` with
`reduction="mean"`); `cross_entropy` of `experiments/capri_milli_v2/capri_milli_v2.cu`, which
divides by the number of scored rows. The theorem is not in these files.

Without `ε` AdamW does not see the unit of the loss. With `ε > 0` it does: a loss multiplied by
`factor` gives the same parameters after every update if `ε` is multiplied by `factor` too
(`adamRun_rescaled`). So a theorem about AdamW on a sum over `N` questions becomes one about the
mean over them if `N ε` is written for `ε`, and every condition that contains `ε` changes by the
factor `N`. This matters for the theorems of `FlatSpectrum.DivisionSum.AdamAnswers`, whose loss is
half a sum and whose programs take a mean. For openai/grok `N` is twice the number of questions,
because each has two such tokens; Capri-Milli scores one row for a question.

The rule fails for Capri-Milli's offsets: `finish_backward` divides their gradient by `max(‖·‖, 1)`,
and this `1` has the unit of the gradient. So it is stated for `adamRun` and not for the runs with a
cap (`PartialCap`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {ι : Type*}

/-- **A loss multiplied by `factor` and `ε` multiplied by `factor` give the same parameters** after
every update of `CustomAdamW.step`, for every start, every sequence of gradients and all other
constants; the first moments are multiplied by `factor` and the second ones by `factor²`. It does
not say what happens when the loss is multiplied and `ε` is not. -/
theorem adamRun_rescaled (hyper : Hyper) {factor : ℝ} (factor_pos : 0 < factor)
    (field : ℕ → (ι → ℝ) → ι → ℝ) (start : ι → ℝ) (step : ℕ) :
    adamRun { hyper with eps := factor * hyper.eps }
        (fun update point coordinate => factor * field update point coordinate) start step =
      ⟨(adamRun hyper field start step).params,
        fun coordinate => factor * (adamRun hyper field start step).first coordinate,
        fun coordinate => factor ^ 2 * (adamRun hyper field start step).second coordinate⟩ := by
  induction step with
  | zero => simp [adamRun, Pi.zero_def]
  | succ step previous =>
    rw [adamRun, previous]
    simp only [adamRun, adamStep, AdamState.mk.injEq]
    refine ⟨funext fun coordinate => ?_, funext fun coordinate => by ring,
      funext fun coordinate => by ring⟩
    set state := adamRun hyper field start step
    set slope := field (step + 1) state.params coordinate
    have root : √(hyper.beta2 * (factor ^ 2 * state.second coordinate) +
        (1 - hyper.beta2) * (factor * slope) ^ 2) =
        factor * √(hyper.beta2 * state.second coordinate + (1 - hyper.beta2) * slope ^ 2) := by
      rw [show hyper.beta2 * (factor ^ 2 * state.second coordinate) +
          (1 - hyper.beta2) * (factor * slope) ^ 2 = factor ^ 2 *
            (hyper.beta2 * state.second coordinate + (1 - hyper.beta2) * slope ^ 2) by ring,
        Real.sqrt_mul (sq_nonneg factor), Real.sqrt_sq factor_pos.le]
    have moment : hyper.beta1 * (factor * state.first coordinate) +
        (1 - hyper.beta1) * (factor * slope) =
          factor * (hyper.beta1 * state.first coordinate + (1 - hyper.beta1) * slope) := by ring
    rw [root, moment, mul_div_assoc factor (√_), ← mul_add, mul_div_mul_left _ _ factor_pos.ne']
    rfl

/-- **The mean of a loss over `count` questions**: AdamW on the field divided by `count` has after
every update the parameters of AdamW on the field itself with `count · ε` in the place of `ε`. -/
theorem adamRun_div_params (hyper : Hyper) {count : ℝ} (count_pos : 0 < count)
    (field : ℕ → (ι → ℝ) → ι → ℝ) (start : ι → ℝ) (step : ℕ) :
    (adamRun hyper (fun update point coordinate => field update point coordinate / count) start
        step).params =
      (adamRun { hyper with eps := count * hyper.eps } field start step).params := by
  have scaled := congrArg AdamState.params (adamRun_rescaled { hyper with eps := count * hyper.eps }
    (inv_pos.2 count_pos) field start step)
  simp only [inv_mul_cancel_left₀ count_pos.ne'] at scaled
  simpa only [div_eq_inv_mul] using scaled

/-- The source's constants with weight decay `1`, the field `x` on two coordinates and a mean over
`512` questions, the batch of `calculate_batchsize`. -/
example := adamRun_div_params (Hyper.source 1) (count := 512) (by norm_num)
  (fun _ => (id : (Fin 2 → ℝ) → Fin 2 → ℝ)) 1 3

example := adamRun_rescaled (Hyper.source 1) (factor := 512) (by norm_num)
  (fun _ => (id : (Fin 2 → ℝ) → Fin 2 → ℝ)) 1 3

end Transformer.Grokking.Protocol.AdamConvergence
