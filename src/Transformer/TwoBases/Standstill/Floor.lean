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
  `96 / 97 · log 96 ≈ 4.5173`.
* `taskLoss_levelScores_le`: the scores that say `level` for `c` when `a = 0`, and `-level` for `c`
  otherwise, come within `exp (-level)` of it. So this number is the greatest lower bound
  (`isGLB_taskLoss`), and no finite scores reach it.

The recorded runs on the full table stand at 4.53 for some 10,000 updates
(`experiments/capri_milli_mixed`, runs `table`). That is a measurement and no theorem.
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

/-- Whatever the scores, the 96 numbers other than `c` have a mean cross-entropy above `log 96`. -/
lemma log_lt_mean_crossEntropy (scores : ZMod 97 → ℝ) (summand : ZMod 97) :
    Real.log 96 < ∑ candidate, (if candidate = summand then 0 else 1 / 96) *
      crossEntropy scores candidate := by
  set others := univ.erase summand
  have count : (#others : ℝ) = 96 := by
    rw [card_erase_of_mem (mem_univ _), card_univ, ZMod.card]
    norm_num
  set mean := (∑ candidate ∈ others, scores candidate) / 96
  have value : ∑ candidate, (if candidate = summand then 0 else 1 / 96) *
      crossEntropy scores candidate = Real.log (∑ other, Real.exp (scores other)) - mean := by
    rw [← add_sum_erase univ _ (mem_univ summand), ite_eq_left rfl, zero_mul, zero_add]
    have terms : ∀ candidate ∈ others, (if candidate = summand then 0 else 1 / 96) *
        crossEntropy scores candidate =
          1 / 96 * Real.log (∑ other, Real.exp (scores other)) - scores candidate / 96 :=
      fun candidate member => by
        rw [ite_eq_right (ne_of_mem_erase member), crossEntropy]
        ring
    rw [sum_congr rfl terms, sum_sub_distrib, sum_const, nsmul_eq_mul, count, ← sum_div]
    ring
  have above : 96 * Real.exp mean < ∑ other, Real.exp (scores other) := by
    rw [← add_sum_erase univ _ (mem_univ summand)]
    have tangent : ∑ candidate ∈ others, Real.exp mean * (scores candidate - mean + 1) ≤
        ∑ candidate ∈ others, Real.exp (scores candidate) := by
      refine sum_le_sum fun candidate _ => ?_
      calc _ ≤ Real.exp mean * Real.exp (scores candidate - mean) :=
            mul_le_mul_of_nonneg_left (Real.add_one_le_exp _) (Real.exp_pos _).le
        _ = _ := by rw [← Real.exp_add, add_sub_cancel]
    rw [← mul_sum, sum_add_distrib, sum_sub_distrib, sum_const, sum_const, nsmul_eq_mul,
      nsmul_eq_mul, count, show ∑ candidate ∈ others, scores candidate = 96 * mean by
        rw [mul_div_cancel₀ _ (by norm_num)]] at tangent
    linarith [Real.exp_pos (scores summand)]
  rw [value, lt_sub_iff_add_lt, ← Real.log_exp mean, ← Real.log_mul (by norm_num)
    (Real.exp_pos _).ne']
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
theorem floor_lt_taskLoss {scores : Question → ZMod 97 → ℝ} (lacks : LacksQuotient scores) :
    96 / 97 * Real.log 96 < taskLoss scores := by
  rw [taskLoss_eq, signal_eq_zero lacks, zero_div, sub_zero]
  exact floor_lt_guessLoss scores

/-- The scores of the standstill: `level` for `c` when `a = 0`, and `-level` for `c` otherwise. -/
def levelScores (level : ℝ) (question : Question) (candidate : ZMod 97) : ℝ :=
  if candidate = question.2 then if question.1.1 = 0 then level else -level else 0

lemma lacksQuotient_levelScores (level : ℝ) : LacksQuotient (levelScores level) :=
  ⟨0, fun numerator summand => levelScores level ((numerator, 1), summand), 0,
    fun question candidate => by simp [levelScores]⟩

example : 96 / 97 * Real.log 96 < taskLoss (levelScores 1) :=
  floor_lt_taskLoss (lacksQuotient_levelScores 1)

/-- **The scores of the standstill come within `exp (-level)` of the floor.** -/
theorem taskLoss_levelScores_le (level : ℝ) :
    taskLoss (levelScores level) ≤ 96 / 97 * Real.log 96 + Real.exp (-level) := by
  have others (summand : ZMod 97) : (#(univ.erase summand) : ℝ) = 96 := by
    rw [card_erase_of_mem (mem_univ _), card_univ, ZMod.card]
    norm_num
  have partition (question : Question) (value : ℝ) (states : ∀ candidate,
      levelScores level question candidate = if candidate = question.2 then value else 0) :
      ∑ candidate, Real.exp (levelScores level question candidate) = Real.exp value + 96 := by
    rw [← add_sum_erase univ _ (mem_univ question.2), states, ite_eq_left rfl, sum_congr rfl
      fun candidate member => by rw [states, ite_eq_right (ne_of_mem_erase member), Real.exp_zero],
      sum_const, nsmul_eq_mul, others, mul_one]
  have single (question : Question) :
      ∑ candidate, guess question candidate * crossEntropy (levelScores level question) candidate ≤
        if question.1.1 = 0 then 96 * Real.exp (-level) else
          Real.log 96 + Real.exp (-level) / 96 := by
    by_cases zero : question.1.1 = 0
    · have total := partition question level fun candidate => by simp [levelScores, zero]
      have least := Real.log_le_sub_one_of_pos (x := 1 + 96 * Real.exp (-level)) (by positivity)
      have split : Real.exp level + 96 = Real.exp level * (1 + 96 * Real.exp (-level)) := by
        rw [mul_add, mul_one, mul_left_comm, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one]
      simp only [guess, zero, ite_true, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ,
        crossEntropy, total]
      rw [split, Real.log_mul (Real.exp_pos _).ne' (by positivity), Real.log_exp]
      simp only [levelScores, zero, ite_true]
      linarith
    · have total := partition question (-level) fun candidate => by simp [levelScores, zero]
      have least := Real.log_le_sub_one_of_pos (x := 1 + Real.exp (-level) / 96) (by positivity)
      have split : Real.exp (-level) + 96 = 96 * (1 + Real.exp (-level) / 96) := by ring
      rw [ite_eq_right zero, ← add_sum_erase univ _ (mem_univ question.2)]
      have terms : ∀ candidate ∈ univ.erase question.2, guess question candidate *
          crossEntropy (levelScores level question) candidate =
            1 / 96 * Real.log (Real.exp (-level) + 96) := fun candidate member => by
        rw [crossEntropy, total]
        simp [guess, zero, levelScores, ne_of_mem_erase member]
      rw [sum_congr rfl terms, sum_const, nsmul_eq_mul, others]
      simp only [guess, zero, ite_false, ite_true, zero_mul, zero_add]
      rw [split, Real.log_mul (by norm_num) (by positivity)]
      linarith
  have total : ∑ question : Question, (if question.1.1 = 0 then 96 * Real.exp (-level) else
      Real.log 96 + Real.exp (-level) / 96) =
        (96 / 97 * Real.log 96 + Real.exp (-level)) * 903264 := by
    rw [sum_by_numerator]
    ring
  rw [taskLoss_eq, signal_eq_zero (lacksQuotient_levelScores level), zero_div, sub_zero, guessLoss,
    div_le_iff₀ (by norm_num), ← total]
  exact sum_le_sum fun question _ => single question

/-- **`96 / 97 · log 96` is the greatest lower bound of the loss without `a`, `b` and `c`
together.** It is not reached: that takes the probability `0` for `c` when `a ≠ 0`. -/
theorem isGLB_taskLoss :
    IsGLB (taskLoss '' {scores | LacksQuotient scores}) (96 / 97 * Real.log 96) := by
  refine ⟨?_, fun bound below => ?_⟩
  · rintro _ ⟨scores, lacks, rfl⟩
    exact (floor_lt_taskLoss lacks).le
  · have limit : Filter.Tendsto (fun level : ℝ => 96 / 97 * Real.log 96 + Real.exp (-level))
        Filter.atTop (nhds (96 / 97 * Real.log 96 + 0)) :=
      (Real.tendsto_exp_neg_atTop_nhds_zero).const_add _
    rw [add_zero] at limit
    exact ge_of_tendsto' limit fun level => (below ⟨_, lacksQuotient_levelScores level, rfl⟩).trans
      (taskLoss_levelScores_le level)

end Transformer.TwoBases.Standstill
