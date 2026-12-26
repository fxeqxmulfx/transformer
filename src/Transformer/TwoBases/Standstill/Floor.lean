module

public import Transformer.Landscape.Neural.Loss
public import Transformer.TwoBases.Standstill.Signal

/-!
# The loss of the standstill is the least one without `a`, `b` and `c` together

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*. The loss is the mean
cross-entropy over all 903,264 questions (`taskLoss`).

* `taskLoss_eq`: the loss is the loss against the guess of the standstill (`guessLoss`) less the
  `signal` that the scores hold. So a network feels the labels only through its signal. Without one
  it is trained as if the labels were drawn from the guess: `c` for `a = 0`, and for `a ≠ 0` any
  other number at random.
* `floor_lt_taskLoss`: scores without `a`, `b` and `c` together have a loss above
  `96 / 97 · log 96 ≈ 4.5173`. `Near` shows that this is the best bound of its kind.

The recorded runs on the full table (`experiments/capri_milli_mixed`, runs `table`), which train on
a random half of it, stand at 4.53 from about update 9,500 to 17,000. That is a measurement and no
theorem. It is `0.013` above the bound: near it, and not at it.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer card_question fact97)
open Transformer.Landscape.Neural (crossEntropy crossEntropy_pos meanCrossEntropy)

attribute [local instance] fact97

/-- The training loss on the whole table: the mean cross-entropy of all questions. -/
noncomputable def taskLoss (scores : Question → ZMod 97 → ℝ) : ℝ :=
  meanCrossEntropy univ scores answer

/-- The same loss when the labels are drawn from the guess of the standstill. -/
noncomputable def guessLoss (scores : Question → ZMod 97 → ℝ) : ℝ :=
  (∑ question, ∑ candidate, guess question candidate *
    crossEntropy (scores question) candidate) / 903264

/-- **The loss is the loss against the guess, less the signal.** -/
theorem taskLoss_eq (scores : Question → ZMod 97 → ℝ) :
    taskLoss scores = guessLoss scores - signal scores / 903264 := by
  have single (question : Question) : crossEntropy (scores question) (answer question) =
      ∑ candidate, guess question candidate * crossEntropy (scores question) candidate -
        ∑ candidate, missed question candidate * scores question candidate := by
    have read : crossEntropy (scores question) (answer question) =
        ∑ candidate, label question candidate * crossEntropy (scores question) candidate := by
      simp [label]
    have total : ∑ candidate, missed question candidate *
        Real.log (∑ other, Real.exp (scores question other)) = 0 := by
      rw [← sum_mul, sum_missed_candidate, zero_mul]
    rw [read, ← sub_eq_zero, ← total, ← sum_sub_distrib, ← sum_sub_distrib]
    refine sum_congr rfl fun candidate _ => ?_
    rw [missed, crossEntropy]
    ring
  rw [taskLoss, meanCrossEntropy, guessLoss, signal, card_univ, card_question, ← sub_div,
    ← sum_sub_distrib]
  exact congrArg₂ _ (sum_congr rfl fun question _ => single question) (by norm_num)

/-- The numbers other than one are 96. -/
lemma card_others (summand : ZMod 97) : (#(univ.erase summand) : ℝ) = 96 := by
  rw [card_erase_of_mem (mem_univ _), card_univ, ZMod.card]
  norm_num

/-- The mean cross-entropy of the 96 numbers other than `c`. -/
lemma mean_crossEntropy_eq (scores : ZMod 97 → ℝ) (summand : ZMod 97) :
    ∑ candidate, (if candidate = summand then 0 else 1 / 96) * crossEntropy scores candidate =
      Real.log (∑ other, Real.exp (scores other)) -
        (∑ candidate ∈ univ.erase summand, scores candidate) / 96 := by
  rw [← add_sum_erase univ _ (mem_univ summand), ite_eq_left rfl, zero_mul, zero_add]
  have terms : ∀ candidate ∈ univ.erase summand, (if candidate = summand then 0 else 1 / 96) *
      crossEntropy scores candidate =
        1 / 96 * Real.log (∑ other, Real.exp (scores other)) - scores candidate / 96 :=
    fun candidate member => by
      rw [ite_eq_right (ne_of_mem_erase member), crossEntropy]
      ring
  rw [sum_congr rfl terms, sum_sub_distrib, sum_const, nsmul_eq_mul, card_others, ← sum_div]
  ring

/-- Whatever the scores, the 96 numbers other than `c` have a mean cross-entropy above `log 96`. -/
lemma log_lt_mean_crossEntropy (scores : ZMod 97 → ℝ) (summand : ZMod 97) :
    Real.log 96 < ∑ candidate, (if candidate = summand then 0 else 1 / 96) *
      crossEntropy scores candidate := by
  set mean := (∑ candidate ∈ univ.erase summand, scores candidate) / 96 with mean_eq
  have above : 96 * Real.exp mean < ∑ other, Real.exp (scores other) := by
    rw [← add_sum_erase univ _ (mem_univ summand)]
    have tangent : ∑ candidate ∈ univ.erase summand, Real.exp mean *
        (scores candidate - mean + 1) ≤
          ∑ candidate ∈ univ.erase summand, Real.exp (scores candidate) := by
      refine sum_le_sum fun candidate _ => ?_
      calc _ ≤ Real.exp mean * Real.exp (scores candidate - mean) :=
            mul_le_mul_of_nonneg_left (Real.add_one_le_exp _) (Real.exp_pos _).le
        _ = _ := by rw [← Real.exp_add, add_sub_cancel]
    rw [← mul_sum, sum_add_distrib, sum_sub_distrib, sum_const, sum_const, nsmul_eq_mul,
      nsmul_eq_mul, card_others, show ∑ candidate ∈ univ.erase summand, scores candidate =
        96 * mean by rw [mean_eq, mul_div_cancel₀ _ (by norm_num)]] at tangent
    linarith [Real.exp_pos (scores summand)]
  rw [mean_crossEntropy_eq, ← mean_eq, lt_sub_iff_add_lt, ← Real.log_exp mean,
    ← Real.log_mul (by norm_num) (Real.exp_pos _).ne']
  exact Real.log_lt_log (by positivity) above

/-- **No scores have a loss against the guess at or below `96 / 97 · log 96`.** -/
theorem floor_lt_guessLoss (scores : Question → ZMod 97 → ℝ) :
    96 / 97 * Real.log 96 < guessLoss scores := by
  have single (question : Question) : (if question.1.1 = 0 then 0 else Real.log 96) <
      ∑ candidate, guess question candidate * crossEntropy (scores question) candidate := by
    by_cases zero : question.1.1 = 0
    · simpa [guess, zero] using crossEntropy_pos (scores question) question.2 (question.2 + 1)
        (by simp)
    · simpa only [guess, zero, ite_false] using
        log_lt_mean_crossEntropy (scores question) question.2
  have total : ∑ question : Question, (if question.1.1 = 0 then 0 else Real.log 96) =
      96 / 97 * Real.log 96 * 903264 := by
    rw [sum_by_numerator]
    ring
  rw [guessLoss, lt_div_iff₀ (by norm_num), ← total]
  exact sum_lt_sum_of_nonempty univ_nonempty fun question _ => single question

/-- **Scores that never use `a`, `b` and `c` together have a loss above `96 / 97 · log 96`**: any
sum of a function of `(a, b)`, one of `(a, c)` and one of `(b, c)`, each with the candidate, the
last one also with whether `a = 0`. It says nothing of the number of right answers
(`exists_ranks_half_near_floor` in `Ranking`). -/
theorem floor_lt_taskLoss {scores : Question → ZMod 97 → ℝ} (lacks : LacksJointUse scores) :
    96 / 97 * Real.log 96 < taskLoss scores := by
  rw [taskLoss_eq, signal_eq_zero lacks, zero_div, sub_zero]
  exact floor_lt_guessLoss scores

example : 96 / 97 * Real.log 96 < taskLoss guess := floor_lt_taskLoss lacksJointUse_guess

end Transformer.TwoBases.Standstill
