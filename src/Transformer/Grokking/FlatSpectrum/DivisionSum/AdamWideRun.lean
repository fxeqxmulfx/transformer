module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamMeanLoss

/-!
# Runs of AdamW on the mean loss of `a / b + c`: what they are asked to answer

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step` and `_step` (a mean loss);
the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`.

`MeanRunAnswers Ω goal count ε decay k` says that full-batch AdamW on half the sum of the squared
errors over `Ω`, divided by `count`, ends for almost every start and every small rate at factors of
width `k` that answer the questions of `goal`. Two sets matter: `goal = Ω`, the questions trained on
(`AdamWideSeen`), and `goal = univ`, all of them (`AdamWideHidden`). It holds as soon as every
second-order limit answers `goal` (`meanRunAnswers_of_second_order`).

The target is the wave `ψ(a / b + c)` at one fixed frequency, one complex number for a question, and
`Answers` reads the answer off as the nearest of its `97` values. The programs have `97` free logits
and the cross-entropy. So every statement with `MeanRunAnswers` is about completing or fitting a
wave that is given with the loss, not about finding one.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

universe u

/-- **Full-batch AdamW on the mean loss ends at factors that answer the questions of `goal`.** The
loss is half the sum of the squared errors `|U Vᴴ - ψ(a / b + c)|²` over the seen questions `Ω`,
divided by `count`. For all `0 ≤ β₁, β₂ < 1`, every warmup (that of openai/grok) and every box
`|x i| ≤ size` with `decay · size < 1` there is a `rateBound > 0` such that at every constant rate
below it (after the warmup) almost every start of the box has a run that converges, its limit
answers every question of `goal`, and from some step on the model does. The bound on the rate is not
computed. The entries of the factors are complex, so the width `k` is `2 k` real numbers in a row. -/
def MeanRunAnswers (Ω goal : Set Question) (count eps decay : ℝ) (k : Type u) [Fintype k] : Prop :=
  ∀ beta1 beta2 : ℝ, 0 ≤ beta1 → beta1 < 1 → 0 ≤ beta2 → beta2 < 1 → ∀ (warmup : ℕ) (size : ℝ),
    decay * size < 1 → ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∀ᵐ start : (Pair × k ⊕ ZMod 97 × k) × Bool → ℝ, (∀ position, |start position| ≤ size) →
        let run := fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
          (fun _ => lossField (coordsLoss fun X => fitLoss Ω answerKernel X / count))
          start step).params
        ∃ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
          Tendsto run atTop (𝓝 (pairCoords U V)) ∧
          (∀ question ∈ goal, Answers (U * Vᴴ) question) ∧
          ∀ᶠ step in atTop, ∀ question ∈ goal,
            Answers (coordsU (run step) * (coordsV (run step))ᴴ) question

/-- Answering the questions of a set is an open condition on the matrix. -/
theorem isOpen_setOf_answers_of_mem (goal : Set Question) :
    IsOpen {X : Matrix Pair (ZMod 97) ℂ | ∀ question ∈ goal, Answers X question} := by
  have continuous_score (question : Question) (candidate : ZMod 97) :
      Continuous fun X : Matrix Pair (ZMod 97) ℂ =>
        score (X question.1 question.2) candidate :=
    Complex.continuous_re.comp
      (continuous_const.mul (continuous_id.matrix_elem question.1 question.2))
  simp only [Answers, Set.ofPred_forall]
  exact isOpen_iInter_of_finite fun question => isOpen_iInter_of_finite fun _ =>
    isOpen_iInter_of_finite fun candidate => isOpen_iInter_of_finite fun _ =>
      isOpen_lt (continuous_score question candidate) (continuous_score question _)

/-- **From the second-order limits to the runs**: if all factors of width `k` that satisfy the
identity of a limit of AdamW at `count · ε`, with a second-order form of at least `-margin · |d|²`,
answer the questions of `goal`, then the runs on the mean loss do (`MeanRunAnswers`). The margin may
be any positive number, because the bound on the rate is chosen after it. -/
theorem meanRunAnswers_of_second_order {Ω goal : Set Question} {count eps decay margin : ℝ}
    (count_pos : 0 < count) (eps_pos : 0 < eps) (decay_pos : 0 < decay) (margin_pos : 0 < margin)
    {k : Type u} [Fintype k]
    (answers : ∀ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
      (∀ q, decay * pairCoords U V q =
        -(pairField (fun X => mask Ω (X - answerKernel)) (pairCoords U V) q /
          (|pairField (fun X => mask Ω (X - answerKernel)) (pairCoords U V) q| + count * eps))) →
      (∀ direction, -margin * ∑ q, direction q ^ 2 ≤ penalizedCurvature
        (pairField fun X => mask Ω (X - answerKernel)) (count * eps) decay (pairCoords U V)
          direction) → ∀ question ∈ goal, Answers (U * Vᴴ) question) :
    MeanRunAnswers Ω goal count eps decay k := by
  intro beta1 beta2 beta1_nonneg beta1_lt beta2_nonneg beta2_lt warmup size size_lt
  obtain ⟨rateBound, rateBound_pos, converges⟩ := adamW_converges_to_second_order
    (analyticAt_coordsLoss (k := k) (analyticAt_fitLoss Ω answerKernel)) warmup beta1_nonneg
    beta1_lt beta2_nonneg beta2_lt (mul_pos count_pos eps_pos) decay_pos size_lt margin_pos
  rw [lossField_coordsLoss_fitLoss] at converges
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [converges rate rate_pos rate_lt] with start run_converges start_le
  obtain ⟨limit, tends, balance, curved⟩ := run_converges start_le
  rw [← pairCoords_coords limit] at tends balance curved
  have correct := answers (coordsU limit) (coordsV limit) balance curved
  simp only [lossField_coordsLoss_fitLoss_div, adamRun_div_params
    ⟨rate, warmup, beta1, beta2, eps, decay⟩ count_pos
      (fun _ => pairField fun X => mask Ω (X - answerKernel)) start]
  refine ⟨coordsU limit, coordsV limit, tends, correct, ?_⟩
  have products := (((continuous_coordsU (m := Pair) (n := ZMod 97) (k := k)).matrix_mul
    (continuous_coordsV (m := Pair) (n := ZMod 97) (k := k)).matrix_conjTranspose).tendsto
      (pairCoords (coordsU limit) (coordsV limit))).comp tends
  rw [coordsU_pairCoords, coordsV_pairCoords] at products
  exact products.eventually ((isOpen_setOf_answers_of_mem goal).mem_nhds correct)

/-- A quarter of the squares of a row of the table is `97 / 4`, of a column `2328`. -/
lemma energy_answerKernel :
    (∀ pair, (∑ summand, ‖answerKernel pair summand‖ ^ 2) / 4 ≤ (2328 : ℝ)) ∧
      ∀ summand, (∑ pair, ‖answerKernel pair summand‖ ^ 2) / 4 ≤ (2328 : ℝ) := by
  have unit (pair : Pair) (summand : ZMod 97) : ‖answerKernel pair summand‖ = 1 := by
    simp [answerKernel]
  constructor <;> intro index
  · simp only [unit, one_pow, Finset.sum_const, Finset.card_univ, ZMod.card]
    norm_num
  · simp only [unit, one_pow, Finset.sum_const, Finset.card_univ, card_pair]
    norm_num

/-- The questions whose answer is not `0` at width `128`, `count = ε = 1` and a small decay: the
hypothesis holds by `Learnable.exists_second_order_answers`. -/
example : ∃ decay > (0 : ℝ),
    MeanRunAnswers {question | answer question ≠ 0} Set.univ 1 1 decay (Fin 128) := by
  obtain ⟨threshold, threshold_pos, answers⟩ :=
    learnable_answer_ne_zero.exists_second_order_answers.{0}
  refine ⟨threshold / 2, half_pos threshold_pos, meanRunAnswers_of_second_order
    (margin := 1 * 1 * (threshold / 2) * threshold) one_pos one_pos (half_pos threshold_pos)
      (by positivity) fun U V limit curved question _ => ?_⟩
  refine answers (1 * 1) (threshold / 2) (by norm_num) (half_pos threshold_pos) (by linarith)
    (by linarith) (Fin 128) (by simp) U V limit curved question

end Transformer.Grokking.FlatSpectrum.DivisionSum
