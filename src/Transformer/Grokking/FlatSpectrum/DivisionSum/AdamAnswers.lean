module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamNearTable
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersNarrow
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSecondOrder
public import Transformer.Grokking.Protocol.AdamConvergence.Factors

/-!
# Full-batch AdamW learns to answer every question of `a / b + c` modulo 97

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`; the optimizer of
openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`; `review/flat_spectrum.md`, items
WD10, WD13, WD17, WD18 and WD20.

The model is `X = U Vᴴ` with a row for each of the `9312` pairs, a column for each of the `97`
summands and any width from `98 = 97 + 1` on. AdamW with both moments, bias correction, warmup,
`ε > 0` and decoupled decay runs on the real and imaginary parts of the entries of `U` and `V`, with
the full gradient of the squared loss over a learnable set `Ω` of questions.

* A point where a run can end and where the second-order form of `loss + ε Σ h` is nearly
  nonnegative comes within a factor `1 + near` of the table in the objective
  `loss + ε decay ‖X‖_S1` (`fitLoss_add_nuclearNorm_le_of_curvature`). For a small decay it
  therefore answers every question (`Learnable.exists_second_order_answers`).
* Below one bound on the rate almost every start of a box has a run that converges to such a point
  (`adamW_converges_to_second_order`), so the trained model answers all `903264` questions
  (`Learnable.exists_adamW_answers`).

The decay is small in two ways: `ε decay < threshold`, the strength of the nuclear norm in the
objective, and `decay < threshold · ε`, which keeps the limits away from the wall `decay |θ| = 1` of
the penalty. The threshold depends on `Ω` alone. It exists by compactness, and its value is not
computed.

What the programs do and this file does not, the largest difference first.

* The target is the wave `ψ(a / b + c)` at one fixed frequency: one complex number for a question,
  with the squared distance as its error, and the answer is read off that wave as the nearest of its
  `97` values. The programs have the cross-entropy over `97` free logits. So the theorem shows
  completion of a given wave from the seen questions, not that training chooses waves.
* The recorded constants, `ε = 10⁻⁸` with a decay of `1`, `0.01` or `10⁻⁴`, do not meet the second
  condition with this loss, half a sum. For the second-order theorem every threshold with the
  property is below `31` (`AdamConstants`), so at this `ε` the decay has to be below `3.1 · 10⁻⁷`.
  For the theorem about runs the proved bound is `952` (`AdamLargeDecay`), so the decay has to be
  below `9.52 · 10⁻⁶`. The threshold that the proof takes is far smaller, at most
  `1 / (320 · 903264) < 3.5 · 10⁻⁹`; that is read off the proof and is not a theorem. The two
  conditions together force `decay < threshold` whatever `ε` is.
* For a model wider than `9409` the second condition is not needed (`AdamWideSeen`,
  `AdamWideHidden`). At the complex width `128` and the recorded `ε`, with the mean and the decay
  `0.01` or `10⁻⁴`, the seen questions are answered (`AdamRecorded`), and nothing is known about the
  others. The programs have the width `128` in real numbers; `RealFactors` has two real matrices of
  that width at the decay `10⁻⁴`.
* The loss is half the sum of the squared errors over `Ω`, where the programs take a mean. For AdamW
  with `ε > 0` that is another run and not only another rate; `AdamMeanLoss` has the theorem for the
  mean, with `count · ε` in the place of `ε` in both conditions.
* Every number is decayed, as in openai/grok and not as in Capri-Milli.

Nothing is proved here for widths below `98`, for minibatches, for a rate that is not small, for the
cross-entropy of the programs, or for a model that is not a product of two factors. `FreeLogits` has
the cross-entropy over `97` free logits, for two factors at a very small decay, and for sums of
three-fold products, where the second-order points do not all answer the seen questions.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

universe u

/-- **Every second-order point where AdamW can end answers every question.** For a learnable `Ω`
there is a `threshold > 0` with the following property. Let `ε decay < threshold` and
`decay < threshold · ε`, let the width be at least `98`, and let `(U, V)` satisfy the identity
`decay · θ = -g / (|g| + ε)` of a limit of AdamW on the squared loss over `Ω`. If the second-order
form of `loss + ε Σ h` at `(U, V)` is at least `-(ε decay threshold) · |d|²`, then `U Vᴴ` answers
all questions, seen or not. -/
theorem Learnable.exists_second_order_answers {Ω : Set Question} (seen : Learnable Ω) :
    ∃ threshold > 0, ∀ eps decay : ℝ, 0 < eps → 0 < decay → eps * decay < threshold →
      decay < threshold * eps → ∀ (k : Type u) [Fintype k], 97 < Fintype.card k →
        ∀ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
          (∀ q, decay * pairCoords U V q =
            -(pairField (fun X => mask Ω (X - answerKernel)) (pairCoords U V) q /
              (|pairField (fun X => mask Ω (X - answerKernel)) (pairCoords U V) q| + eps))) →
          (∀ direction, -(eps * decay * threshold) * ∑ q, direction q ^ 2 ≤ penalizedCurvature
            (pairField fun X => mask Ω (X - answerKernel)) eps decay (pairCoords U V) direction) →
          ∀ question, Answers (U * Vᴴ) question := by
  obtain ⟨near, near_pos, answers⟩ := seen.exists_forall_near_answers
  obtain ⟨slack, slack_pos, slack_le_half, slack_le_near⟩ :
      ∃ slack : ℝ, 0 < slack ∧ slack ≤ 1 / 2 ∧ 16 * slack ≤ near :=
    ⟨min (1 / 2) (near / 16), by positivity, min_le_left _ _, by
      have := min_le_right (1 / 2) (near / 16)
      linarith⟩
  have table_nonneg : 0 ≤ 80 * nuclearNorm answerKernel ^ 2 := by positivity
  obtain ⟨room, room_pos, room_mul⟩ := exists_small_mul_le (80 * nuclearNorm answerKernel ^ 2)
    (pow_pos slack_pos 2)
  refine ⟨min near (min slack room), by positivity, fun eps decay eps_pos decay_pos strength_lt
    decay_lt k _ wide U V limit curved question => ?_⟩
  set threshold := min near (min slack room)
  have threshold_nonneg : 0 ≤ threshold := by positivity
  have strength_pos : 0 < eps * decay := mul_pos eps_pos decay_pos
  have threshold_le : threshold ≤ slack := (min_le_right _ _).trans (min_le_left _ _)
  have small : 80 * nuclearNorm answerKernel ^ 2 * decay ≤ slack ^ 2 * eps := by
    have := mul_le_mul_of_nonneg_right (room_mul threshold threshold_nonneg
      ((min_le_right _ _).trans (min_le_right _ _))) eps_pos.le
    nlinarith [mul_le_mul_of_nonneg_left decay_lt.le table_nonneg]
  have objective := fitLoss_add_nuclearNorm_le_of_curvature Ω answerKernel eps_pos decay_pos
    (by rwa [ZMod.card]) limit slack_pos slack_le_half small
    (mul_nonneg strength_pos.le threshold_nonneg)
    (mul_le_of_le_one_right strength_pos.le (by linarith)) curved
  refine answers (eps * decay) strength_pos (strength_lt.trans_le (min_le_left _ _)) _
    (objective.trans (mul_le_mul_of_nonneg_right ?_ (nuclearNorm_nonneg _))) question
  have room_pos : 0 < 1 - slack := by linarith
  have inverse : 1 / (1 - slack) ^ 2 ≤ 1 + 6 * slack := by
    rw [div_le_iff₀ (pow_pos room_pos 2)]
    nlinarith [mul_nonneg (mul_nonneg slack_pos.le (by linarith : 0 ≤ 1 - 2 * slack))
      (by linarith : 0 ≤ 4 - 3 * slack)]
  have factor : (1 / (1 - slack) ^ 2 + threshold) / (1 - slack) ≤ 1 + 16 * slack := by
    rw [div_le_iff₀ room_pos]
    nlinarith [mul_nonneg slack_pos.le (by linarith : 0 ≤ 1 - 2 * slack)]
  calc (eps * decay / (1 - slack) ^ 2 + eps * decay * threshold) / (1 - slack)
      = eps * decay * ((1 / (1 - slack) ^ 2 + threshold) / (1 - slack)) := by ring
    _ ≤ eps * decay * (1 + near) := mul_le_mul_of_nonneg_left (by linarith) strength_pos.le

/-- The gradient field of the squared loss on the coordinates of the factors. -/
lemma lossField_coordsLoss_fitLoss (Ω : Set Question) {k : Type u} [Fintype k] :
    lossField (coordsLoss (k := k) (fitLoss Ω answerKernel)) =
      pairField fun X => mask Ω (X - answerKernel) := by
  funext point coordinate
  rw [lossField, gradient_coordsLoss (fitLoss_first_order Ω answerKernel)
    (continuous_mask_sub Ω answerKernel) (analyticAt_fitLoss Ω answerKernel)]

/-- **Full-batch AdamW learns to answer every question of `a / b + c` modulo 97.** Let `Ω` be a
learnable set of questions. There is a `threshold > 0`, which depends on `Ω` alone, with the
following property. Let `ε > 0` and `decay > 0` with `ε decay < threshold` and
`decay < threshold · ε`, let the width be at least `98`, let `0 ≤ β₁, β₂ < 1`, take any warmup and
any box `|x i| ≤ size` with `decay · size < 1`. Then there is a `rateBound > 0`, which depends on
all of these, such that for every constant rate below it (after the warmup), almost every start in
the box has a run of AdamW on half the sum of the squared errors over `Ω` that converges, and its
limit answers all `903264` questions, those outside `Ω` included. From some step on the model
answers them all. "Almost every" refers to the Lebesgue measure on the real and imaginary parts of
the entries of both factors. The target is the wave `ψ(a / b + c)` at one fixed frequency, and the
answer is read off that wave.

Not promised: that training chooses the wave, which is given with the loss: the theorem is about its
completion from the seen questions; a value of `threshold` or `rateBound`, or a number of steps;
anything at the recorded constants, which fail `decay < threshold · ε` (`AdamConstants`,
`AdamLargeDecay`). -/
theorem Learnable.exists_adamW_answers {Ω : Set Question} (seen : Learnable Ω) :
    ∃ threshold > 0, ∀ eps decay : ℝ, 0 < eps → 0 < decay → eps * decay < threshold →
      decay < threshold * eps → ∀ (k : Type u) [Fintype k], 97 < Fintype.card k →
        ∀ beta1 beta2 : ℝ, 0 ≤ beta1 → beta1 < 1 → 0 ≤ beta2 → beta2 < 1 → ∀ (warmup : ℕ) (size : ℝ),
          decay * size < 1 → ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
            ∀ᵐ start : (Pair × k ⊕ ZMod 97 × k) × Bool → ℝ,
              (∀ position, |start position| ≤ size) →
                let run := fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
                  (fun _ => pairField fun X => mask Ω (X - answerKernel)) start step).params
                ∃ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
                  Tendsto run atTop (𝓝 (pairCoords U V)) ∧
                  (∀ question, Answers (U * Vᴴ) question) ∧
                  ∀ᶠ step in atTop, ∀ question,
                    Answers (coordsU (run step) * (coordsV (run step))ᴴ) question := by
  obtain ⟨threshold, threshold_pos, answers⟩ := seen.exists_second_order_answers
  refine ⟨threshold, threshold_pos, fun eps decay eps_pos decay_pos strength_lt decay_lt k _ wide
    beta1 beta2 beta1_nonneg beta1_lt beta2_nonneg beta2_lt warmup size size_lt => ?_⟩
  obtain ⟨rateBound, rateBound_pos, converges⟩ := adamW_converges_to_second_order
    (analyticAt_coordsLoss (k := k) (analyticAt_fitLoss Ω answerKernel)) warmup beta1_nonneg beta1_lt
    beta2_nonneg beta2_lt eps_pos decay_pos size_lt
    (mul_pos (mul_pos eps_pos decay_pos) threshold_pos)
  rw [lossField_coordsLoss_fitLoss] at converges
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [converges rate rate_pos rate_lt] with start run_converges start_le
  obtain ⟨limit, tends, balance, curved⟩ := run_converges start_le
  rw [← pairCoords_coords limit] at tends balance curved
  have correct := answers eps decay eps_pos decay_pos strength_lt decay_lt k wide (coordsU limit)
    (coordsV limit) balance curved
  refine ⟨coordsU limit, coordsV limit, tends, correct, ?_⟩
  have products := (((continuous_coordsU (m := Pair) (n := ZMod 97) (k := k)).matrix_mul
    (continuous_coordsV (m := Pair) (n := ZMod 97) (k := k)).matrix_conjTranspose).tendsto
      (pairCoords (coordsU limit) (coordsV limit))).comp tends
  rw [coordsU_pairCoords, coordsV_pairCoords] at products
  exact products.eventually (isOpen_setOf_answers.mem_nhds correct)

/-- **The same for a given `ε`**: for every `ε > 0` there is a `decayBound > 0`, which depends on
`Ω` and `ε`, such that for every smaller decay, every width from `98` on, all `0 ≤ β₁, β₂ < 1`,
every warmup and every box of starts inside `decay · |x i| < 1`, AdamW with a small rate converges
from almost every start of the box to a model that answers every question. As there, the wave
`ψ(a / b + c)` is given with the loss, and `decayBound` is not computed. -/
theorem Learnable.exists_decayBound_adamW_answers {Ω : Set Question} (seen : Learnable Ω)
    {eps : ℝ} (eps_pos : 0 < eps) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∀ (k : Type u) [Fintype k], 97 < Fintype.card k →
        ∀ beta1 beta2 : ℝ, 0 ≤ beta1 → beta1 < 1 → 0 ≤ beta2 → beta2 < 1 → ∀ (warmup : ℕ) (size : ℝ),
          decay * size < 1 → ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
            ∀ᵐ start : (Pair × k ⊕ ZMod 97 × k) × Bool → ℝ,
              (∀ position, |start position| ≤ size) →
                let run := fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
                  (fun _ => pairField fun X => mask Ω (X - answerKernel)) start step).params
                ∃ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
                  Tendsto run atTop (𝓝 (pairCoords U V)) ∧
                  (∀ question, Answers (U * Vᴴ) question) ∧
                  ∀ᶠ step in atTop, ∀ question,
                    Answers (coordsU (run step) * (coordsV (run step))ᴴ) question := by
  obtain ⟨threshold, threshold_pos, trained⟩ := seen.exists_adamW_answers
  refine ⟨min (threshold / eps) (threshold * eps), by positivity, fun decay decay_pos decay_lt => ?_⟩
  exact trained eps decay eps_pos decay_pos
    ((lt_div_iff₀' eps_pos).1 (decay_lt.trans_le (min_le_left _ _)))
    (decay_lt.trans_le (min_le_right _ _))

/-- Width `128`, the source's `ε`, `β₁`, `β₂` and warmup, and the questions whose answer is not `0`:
with some decay and some rate, almost every start in `[-1, 1]` ends at a model that also gives the
answer `0`, which it never saw. -/
example : ∃ decay > (0 : ℝ), ∃ rate > (0 : ℝ),
    ∀ᵐ start : (Pair × Fin 128 ⊕ ZMod 97 × Fin 128) × Bool → ℝ, (∀ position, |start position| ≤ 1) →
      let run := fun step => (adamRun ⟨rate, 10, 9 / 10, 49 / 50, 1 / 10 ^ 8, decay⟩ (fun _ =>
        pairField fun X => mask {question | answer question ≠ 0} (X - answerKernel)) start step).params
      ∀ᶠ step in atTop, ∀ question,
        Answers (coordsU (run step) * (coordsV (run step))ᴴ) question := by
  obtain ⟨decayBound, decayBound_pos, trained⟩ :=
    learnable_answer_ne_zero.exists_decayBound_adamW_answers.{0} (eps := 1 / 10 ^ 8) (by norm_num)
  obtain ⟨decay, decay_pos, decay_lt⟩ := exists_between (lt_min decayBound_pos one_pos)
  obtain ⟨rateBound, rateBound_pos, converges⟩ := trained decay decay_pos
    (decay_lt.trans_le (min_le_left _ _)) (Fin 128) (by simp) (9 / 10) (49 / 50) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) 10 1
    (by simpa using decay_lt.trans_le (min_le_right _ _))
  obtain ⟨rate, rate_pos, rate_lt⟩ := exists_between rateBound_pos
  refine ⟨decay, decay_pos, rate, rate_pos, ?_⟩
  filter_upwards [converges rate rate_pos rate_lt] with start ends below
  exact (ends below).elim fun _ limit => limit.elim fun _ facts => facts.2.2

end Transformer.Grokking.FlatSpectrum.DivisionSum
