module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamAnswers
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersUnits

/-!
# AdamW on the mean loss learns to answer every question of `a / b + c` modulo 97

Source: openai/grok at 3d64b1d8, `grok/training.py`: `_step` (`F.cross_entropy` with
`reduction="mean"`) and `CustomAdamW.step`; `cross_entropy` of
`experiments/capri_milli_v2/capri_milli_v2.cu`, which divides by the number of scored rows; the task
`(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`.

Both programs minimize a mean over the questions. The loss of `Learnable.exists_adamW_answers` is
half the sum of the squared errors. For gradient descent the difference is a factor of the rate. For
AdamW it is a factor of `ε` (`adamRun_div_params`), and `ε` stands in both conditions on the decay.
So the statement for the mean is another one, and it is proved here
(`Learnable.exists_adamW_answers_mean`): the conditions are `count · ε · decay < threshold` and
`decay < threshold · (count · ε)`. For more questions the first is harder to meet and the second
easier. Whether the recorded decays meet the two conditions is not known. The threshold inside the
proof, at most about `3.5 · 10⁻⁹` by a reading that is not a Lean theorem, excludes them, since the
two conditions together force `decay < threshold` (`decay_lt_threshold` in `AdamConstants`). The
proved bounds on every threshold, `31` for the second-order theorem and `952` for the theorem about
runs, do not exclude `0.01` or `10⁻⁴` for a mean over `451632` questions; `952` does not exclude `1`
either. For models wider than `9409` the second condition is not needed at all (`AdamWideSeen`,
`AdamWideHidden`). At the complex width `128` these two decays and the recorded `ε` are enough for
the questions trained on (`AdamRecorded`); about the others that says nothing.

The target is the wave `ψ(a / b + c)` at one fixed frequency, one complex number for a question with
the squared distance as its error, and the answer is read off that wave as the nearest of its `97`
values. The programs have the cross-entropy over `97` free logits. So the theorem shows completion
of a given wave from the seen questions, not that training chooses waves. The model is a product of
two matrices.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

universe u

/-- **The gradient field of the squared loss divided by `count`** is the field of the factors
divided by `count`. -/
theorem lossField_coordsLoss_fitLoss_div (Ω : Set Question) (count : ℝ) {k : Type u} [Fintype k] :
    lossField (coordsLoss (k := k) fun X => fitLoss Ω answerKernel X / count) =
      fun point position => pairField (fun X => mask Ω (X - answerKernel)) point position / count := by
  rw [← lossField_coordsLoss_fitLoss]
  funext point position
  have smooth := (analyticAt_coordsLoss (k := k) (analyticAt_fitLoss Ω answerKernel)
    (WithLp.toLp 2 point)).differentiableAt
  have scaled : HasGradientAt (coordsLoss (k := k) fun X => fitLoss Ω answerKernel X / count)
      (count⁻¹ • gradient (coordsLoss (k := k) (fitLoss Ω answerKernel)) (WithLp.toLp 2 point))
      (WithLp.toLp 2 point) := by
    rw [hasGradientAt_iff_hasFDerivAt]
    refine ((smooth.hasGradientAt.hasFDerivAt).const_mul count⁻¹).congr_fderiv ?_ |>.congr_of_eventuallyEq
      (Eventually.of_forall fun nearby => ?_)
    · ext direction
      simp
    · simp only [coordsLoss, div_eq_inv_mul]
  rw [lossField, scaled.gradient, lossField, PiLp.smul_apply, smul_eq_mul, div_eq_inv_mul]

/-- **Full-batch AdamW on the mean of the squared errors learns to answer every question of
`a / b + c` modulo 97** (openai/grok, `_step` and `CustomAdamW.step`). The loss is the sum of the
squared errors over `Ω`, divided by `2 · count`; `count` is any positive number: the number of
questions of the update in Capri-Milli, twice that number in openai/grok, whose mean is also over
the two tokens right of `=`. The target is the wave `ψ(a / b + c)` at one fixed frequency, and the
answer is read off that wave.

Promised: for a learnable `Ω` there is a `threshold > 0`, which depends on `Ω` alone, with the
following property. Let `count · ε · decay < threshold` and `decay < threshold · (count · ε)`, let
the width be at least `98`, `0 ≤ β₁, β₂ < 1`, any warmup, and any box `|x i| ≤ size` with
`decay · size < 1`. Then there is a `rateBound > 0` such that for every constant rate below it
(after the warmup) almost every start in the box has a run that converges to factors that answer all
`903264` questions, and from some step on the model answers them all.

Not promised: that training chooses the wave, which is given with the loss; a value of `threshold`
or of `rateBound`; that the recorded constants meet the two conditions, which is not known
(`AdamConstants`); minibatches; the cross-entropy; a model that is not a product of two matrices. -/
theorem Learnable.exists_adamW_answers_mean {Ω : Set Question} (seen : Learnable Ω) :
    ∃ threshold > 0, ∀ count eps decay : ℝ, 0 < count → 0 < eps → 0 < decay →
      count * eps * decay < threshold → decay < threshold * (count * eps) →
      ∀ (k : Type u) [Fintype k], 97 < Fintype.card k →
        ∀ beta1 beta2 : ℝ, 0 ≤ beta1 → beta1 < 1 → 0 ≤ beta2 → beta2 < 1 → ∀ (warmup : ℕ) (size : ℝ),
          decay * size < 1 → ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
            ∀ᵐ start : (Pair × k ⊕ ZMod 97 × k) × Bool → ℝ,
              (∀ position, |start position| ≤ size) →
                let run := fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
                  (fun _ => lossField (coordsLoss fun X => fitLoss Ω answerKernel X / count))
                  start step).params
                ∃ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
                  Tendsto run atTop (𝓝 (pairCoords U V)) ∧
                  (∀ question, Answers (U * Vᴴ) question) ∧
                  ∀ᶠ step in atTop, ∀ question,
                    Answers (coordsU (run step) * (coordsV (run step))ᴴ) question := by
  obtain ⟨threshold, threshold_pos, trained⟩ := seen.exists_adamW_answers
  refine ⟨threshold, threshold_pos, fun count eps decay count_pos eps_pos decay_pos strength_lt
    decay_lt k _ wide beta1 beta2 beta1_nonneg beta1_lt beta2_nonneg beta2_lt warmup size size_lt => ?_⟩
  obtain ⟨rateBound, rateBound_pos, ends⟩ := trained (count * eps) decay (mul_pos count_pos eps_pos)
    decay_pos strength_lt decay_lt k wide beta1 beta2 beta1_nonneg beta1_lt beta2_nonneg beta2_lt
    warmup size size_lt
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [ends rate rate_pos rate_lt] with start run
  simpa only [lossField_coordsLoss_fitLoss_div, adamRun_div_params
    ⟨rate, warmup, beta1, beta2, eps, decay⟩ count_pos
      (fun _ => pairField fun X => mask Ω (X - answerKernel)) start] using run

/-- Width `128`, the source's `ε`, `β₁`, `β₂` and warmup, the questions whose answer is not `0` and
the mean over these `903264 - 9312 = 893952` questions: with some decay and some rate, almost every
start in `[-1, 1]` ends at a model that also gives the answer `0`, which it never saw. -/
example : ∃ decay > (0 : ℝ), ∃ rate > (0 : ℝ),
    ∀ᵐ start : (Pair × Fin 128 ⊕ ZMod 97 × Fin 128) × Bool → ℝ, (∀ position, |start position| ≤ 1) →
      let run := fun step => (adamRun ⟨rate, 10, 9 / 10, 49 / 50, 1 / 10 ^ 8, decay⟩ (fun _ =>
        lossField (coordsLoss fun X =>
          fitLoss {question | answer question ≠ 0} answerKernel X / 893952)) start step).params
      ∀ᶠ step in atTop, ∀ question,
        Answers (coordsU (run step) * (coordsV (run step))ᴴ) question := by
  obtain ⟨threshold, threshold_pos, trained⟩ :=
    learnable_answer_ne_zero.exists_adamW_answers_mean.{0}
  obtain ⟨decay, decay_pos, decay_lt⟩ := exists_between (lt_min (lt_min
    (div_pos threshold_pos (by norm_num : (0 : ℝ) < 893952 * (1 / 10 ^ 8)))
    (mul_pos threshold_pos (by norm_num : (0 : ℝ) < 893952 * (1 / 10 ^ 8)))) one_pos)
  simp only [lt_min_iff] at decay_lt
  obtain ⟨rateBound, rateBound_pos, ends⟩ := trained 893952 (1 / 10 ^ 8) decay (by norm_num)
    (by norm_num) decay_pos ((lt_div_iff₀' (by norm_num)).1 decay_lt.1.1) decay_lt.1.2 (Fin 128)
    (by simp) (9 / 10) (49 / 50) (by norm_num) (by norm_num) (by norm_num) (by norm_num) 10 1
    (by simpa using decay_lt.2)
  obtain ⟨rate, rate_pos, rate_lt⟩ := exists_between rateBound_pos
  refine ⟨decay, decay_pos, rate, rate_pos, ?_⟩
  filter_upwards [ends rate rate_pos rate_lt] with start run below
  exact (run below).elim fun _ limit => limit.elim fun _ facts => facts.2.2

end Transformer.Grokking.FlatSpectrum.DivisionSum
