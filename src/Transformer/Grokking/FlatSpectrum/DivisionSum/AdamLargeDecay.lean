module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamZeroStart
public import Transformer.Grokking.FlatSpectrum.DivisionSum.CrossEntropyTable
public import Transformer.Grokking.FlatSpectrum.Training.AdamRunLimit

/-!
# With a large product `ε · decay` AdamW ends at the zero model

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`; `review/flat_spectrum.md`,
items WD13 and WD20; the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`.
`Learnable.exists_adamW_answers` asks for a small `ε · decay` and gives no number. This file bounds
the number from the other side. The table has `903264` entries of modulus `1`, so its norm is
`√903264 = 950.4…`. In a limit of AdamW the decay pays `ε · decay (‖U‖² + ‖V‖²)` and the loss gains
at most `950.4… (‖U‖² + ‖V‖²)` by the product. So for `ε · decay ≥ 951` the only possible limit is
`U = V = 0` (`eq_zero_of_tendsto_adamRun_of_large_decay`), which answers nothing.

It follows that a threshold that makes `Learnable.exists_adamW_answers` true is below `952`
(`threshold_lt_of_run_answers`). Its second condition `decay < threshold · ε` then reads
`decay < 9.52 · 10⁻⁶` at the programs' `ε = 10⁻⁸`. So with half the sum of the squared errors as the
loss that theorem cannot speak of any recorded decay, `1`, `0.01` or `10⁻⁴`, whatever its threshold
is. No program has that loss: both take a mean, `count · ε` then stands for `ε`, and the bound `952`
excludes none of the three decays at the mean over `451632` questions or more
(`952 · 451632 · 10⁻⁸ = 4.29…`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol

attribute [local instance] fact97

/-- The zero factors have zero coordinates. -/
lemma pairCoords_zero {m n k : Type*} :
    pairCoords (0 : Matrix m k ℂ) (0 : Matrix n k ℂ) = 0 := by
  funext ⟨entry, part⟩
  rcases entry with _ | _ <;> cases part <;> simp [pairCoords, reIm]

/-- The zero table answers no question: all candidates have the score `0`. -/
theorem not_answers_zero (question : Question) :
    ¬ Answers (0 : Matrix Pair (ZMod 97) ℂ) question := by
  intro answers
  have strict := answers (answer question + 1) (by simp)
  simp [score] at strict

variable {k : Type*} [Fintype k]

/-- **The gain of the loss is at most `950.5 / 2` times the weights**: for the part of the table on
`Ω`, `|⟨K, A Bᴴ⟩| ≤ (950.5 / 2) (‖A‖² + ‖B‖²)`, because `‖K‖² = 903264 < 950.5²`. -/
lemma abs_pairing_mask_answerKernel_le (Ω : Set Question) (A : Matrix Pair k ℂ)
    (B : Matrix (ZMod 97) k ℂ) :
    |pairing (mask Ω answerKernel) (A * Bᴴ)| ≤ 1901 / 4 * (frobeniusSq A + frobeniusSq B) := by
  have A_nonneg := frobeniusSq_nonneg A
  have B_nonneg := frobeniusSq_nonneg B
  refine abs_pairing_le (by positivity) ?_
  have table := (frobeniusSq_mask_le Ω answerKernel).trans_eq frobeniusSq_answerKernel
  have product := frobeniusSq_mul_le A Bᴴ
  rw [frobeniusSq_conjTranspose] at product
  calc _ ≤ 903264 * (frobeniusSq A * frobeniusSq B) :=
        mul_le_mul table product (frobeniusSq_nonneg _) (by norm_num)
    _ ≤ _ := by nlinarith [sq_nonneg (frobeniusSq A - frobeniusSq B),
        sq_nonneg (frobeniusSq A + frobeniusSq B)]

/-- **For `ε · decay ≥ 951` AdamW can end at the zero factors only.** The loss is half the sum of
the squared errors over any set `Ω` of seen questions, every update sees all of `Ω`, every number is
decayed, and the constants are regular; the rate, the warmup, the width and the start are arbitrary.

Promised: if the parameters converge, their limit is `U = V = 0`. Not promised: that they converge
(`adamW_converges_on_divisionSum` gives that for small rates and starts in the box). For the mean
over `count` questions the condition is `count · ε · decay ≥ 951` (`adamRun_div_params`); at
`ε = 10⁻⁸` and all `903264` questions that is a decay above `10⁵`, so no recorded run is in this
case. -/
theorem eq_zero_of_tendsto_adamRun_of_large_decay {Ω : Set Question} {hyper : Hyper}
    (regular : hyper.Regular) (decay_pos : 0 < hyper.decay) (large : 951 ≤ hyper.eps * hyper.decay)
    {start : (Pair × k ⊕ ZMod 97 × k) × Bool → ℝ} {U : Matrix Pair k ℂ} {V : Matrix (ZMod 97) k ℂ}
    (tends : Tendsto (fun step => (adamRun hyper (fun _ => pairField fun X =>
      mask Ω (X - answerKernel)) start step).params) atTop (𝓝 (pairCoords U V))) :
    U = 0 ∧ V = 0 := by
  have paid := mul_frobeniusSq_le_of_tendsto_adamRun regular decay_pos
    (continuous_mask_sub Ω answerKernel) tends
  have U_nonneg := frobeniusSq_nonneg U
  have V_nonneg := frobeniusSq_nonneg V
  have product_nonneg := frobeniusSq_nonneg (mask Ω (U * Vᴴ))
  have split : pairing (mask Ω (U * Vᴴ - answerKernel)) (U * Vᴴ) =
      frobeniusSq (mask Ω (U * Vᴴ)) - pairing (mask Ω answerKernel) (U * Vᴴ) := by
    rw [mask_sub, pairing_sub_left, pairing_mask_left Ω (U * Vᴴ), pairing_self]
  have most := (abs_le.1 (abs_pairing_mask_answerKernel_le Ω U V)).2
  rw [split] at paid
  have sum_le : frobeniusSq U + frobeniusSq V ≤ 0 := by
    have := mul_le_mul_of_nonneg_right large (add_nonneg U_nonneg V_nonneg)
    linarith
  exact ⟨eq_zero_of_frobeniusSq_eq_zero (by linarith),
    eq_zero_of_frobeniusSq_eq_zero (by linarith)⟩

/-- **For `ε · decay ≥ 951` AdamW loses every start**: from every start in the box
`decay |x i| < 1`, for every rate below a bound that depends on the start, the factors converge to
`0`. Every `Ω`, every width, every warmup and all `0 ≤ β₁, β₂ < 1`. -/
theorem exists_rateBound_tendsto_zero (Ω : Set Question) {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay) (large : 951 ≤ eps * decay)
    (start : (Pair × k ⊕ ZMod 97 × k) × Bool → ℝ)
    (inside : ∀ position, decay * |start position| < 1) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ (fun _ =>
        pairField fun X => mask Ω (X - answerKernel)) start step).params) atTop (𝓝 0) := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ :=
    AdamConvergence.adamW_converges_on_divisionSum Ω warmup beta1_nonneg beta1_lt beta2_nonneg
      beta2_lt eps_pos decay_pos start inside
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨U, V, tends, -⟩ := converges rate rate_pos rate_lt
  obtain ⟨rfl, rfl⟩ := eq_zero_of_tendsto_adamRun_of_large_decay
    (hyper := ⟨rate, warmup, beta1, beta2, eps, decay⟩)
    ⟨rate_pos.ne', beta1_nonneg, beta1_lt, beta2_nonneg, beta2_lt, eps_pos⟩ decay_pos large tends
  rwa [pairCoords_zero] at tends

/-- **A threshold that makes `Learnable.exists_adamW_answers` true is below `952`.** Suppose that
for the width `98`, some `0 ≤ β₁, β₂ < 1` and some warmup, whenever `ε · decay < threshold` and
`decay < threshold · ε`, for every box inside `decay |x i| < 1` and every small rate, almost every
start of the box has a run that converges to factors that answer all questions. Then
`threshold < 952`. This holds for every `Ω`, learnable or not.

Not promised: that a threshold near `952` has the property. The one that the proof of
`Learnable.exists_second_order_answers` takes is at most `1 / (320 · 903264) < 3.5 · 10⁻⁹`; this
number is read off the proof and is not a theorem. -/
theorem threshold_lt_of_run_answers {Ω : Set Question} {threshold beta1 beta2 : ℝ}
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (warmup : ℕ)
    (trained : ∀ eps decay : ℝ, 0 < eps → 0 < decay → eps * decay < threshold →
      decay < threshold * eps → ∀ size, decay * size < 1 → ∃ rateBound > 0, ∀ rate, 0 < rate →
        rate < rateBound → ∀ᵐ start : (Pair × Fin 98 ⊕ ZMod 97 × Fin 98) × Bool → ℝ,
          (∀ position, |start position| ≤ size) →
            ∃ (U : Matrix Pair (Fin 98) ℂ) (V : Matrix (ZMod 97) (Fin 98) ℂ),
              Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ (fun _ =>
                pairField fun X => mask Ω (X - answerKernel)) start step).params) atTop
                (𝓝 (pairCoords U V)) ∧ ∀ question, Answers (U * Vᴴ) question) :
    threshold < 952 := by
  by_contra small
  have large : 952 ≤ threshold := not_lt.1 small
  obtain ⟨rateBound, rateBound_pos, ends⟩ := trained 1 951 one_pos (by norm_num) (by linarith)
    (by linarith) (1 / 952) (by norm_num)
  obtain ⟨rate, rate_pos, rate_lt⟩ := exists_between rateBound_pos
  obtain ⟨start, near, run⟩ := (Measure.dense_of_ae
    (ends rate rate_pos rate_lt)).inter_open_nonempty (Metric.ball 0 (1 / 952))
      Metric.isOpen_ball ⟨0, Metric.mem_ball_self (by norm_num)⟩
  obtain ⟨U, V, tends, answers⟩ := run fun position => by
    have total := mem_ball_zero_iff.1 near
    exact (norm_le_pi_norm start position).trans total.le
  obtain ⟨rfl, rfl⟩ := eq_zero_of_tendsto_adamRun_of_large_decay
    (hyper := ⟨rate, warmup, beta1, beta2, 1, 951⟩)
    ⟨rate_pos.ne', beta1_nonneg, beta1_lt, beta2_nonneg, beta2_lt, one_pos⟩ (by norm_num)
    (by norm_num) tends
  have wrong := answers ((0, 1), 0)
  rw [Matrix.zero_mul] at wrong
  exact not_answers_zero _ wrong

/-- All questions seen, width `128`, `ε = 1`, decay `951` and the start with all coordinates
`1 / 952`: at some rate the run converges, and its limit is `0`. -/
example : ∃ rate > (0 : ℝ), ∃ (U : Matrix Pair (Fin 128) ℂ) (V : Matrix (ZMod 97) (Fin 128) ℂ),
    Tendsto (fun step => (adamRun ⟨rate, 10, 9 / 10, 49 / 50, 1, 951⟩ (fun _ => pairField fun X =>
      mask Set.univ (X - answerKernel)) (fun _ => 1 / 952) step).params) atTop
      (𝓝 (pairCoords U V)) ∧ U = 0 ∧ V = 0 := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ := AdamConvergence.adamW_converges_on_divisionSum
    Set.univ (k := Fin 128) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1) (decay := 951) 10
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos (by norm_num)
    (fun _ => 1 / 952) fun _ => by norm_num
  obtain ⟨rate, rate_pos, rate_lt⟩ := exists_between rateBound_pos
  obtain ⟨U, V, tends, -⟩ := converges rate rate_pos rate_lt
  exact ⟨rate, rate_pos, U, V, tends, eq_zero_of_tendsto_adamRun_of_large_decay
    (hyper := ⟨rate, 10, 9 / 10, 49 / 50, 1, 951⟩)
    ⟨rate_pos.ne', by norm_num, by norm_num, by norm_num, by norm_num, one_pos⟩ (by norm_num)
    (by norm_num) tends⟩

/-- The start with all coordinates `1 / 952`. -/
example := exists_rateBound_tendsto_zero Set.univ (k := Fin 128) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (eps := 1) (decay := 951) 10 (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) one_pos (by norm_num) (by norm_num) (fun _ => 1 / 952) fun _ => by norm_num

/-- The threshold of the theorem for the questions whose answer is not `0`. -/
example : ∃ threshold : ℝ, 0 < threshold ∧ threshold < 952 := by
  obtain ⟨threshold, threshold_pos, trained⟩ :=
    learnable_answer_ne_zero.exists_adamW_answers.{0}
  refine ⟨threshold, threshold_pos, threshold_lt_of_run_answers
    (Ω := {question | answer question ≠ 0}) (beta1 := 9 / 10)
    (beta2 := 49 / 50) (by norm_num) (by norm_num) (by norm_num) (by norm_num) 10
    fun eps decay eps_pos decay_pos strength_lt decay_lt size size_lt => ?_⟩
  obtain ⟨rateBound, rateBound_pos, ends⟩ := trained eps decay eps_pos decay_pos strength_lt
    decay_lt (Fin 98) (by simp) (9 / 10) (49 / 50) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) 10 size size_lt
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [ends rate rate_pos rate_lt] with start run start_le
  exact (run start_le).imp fun _ found => found.imp fun _ facts => ⟨facts.1, facts.2.1⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum
