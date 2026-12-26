module

public import Transformer.TwoBases.Standstill.Floor

/-!
# How near scores without `a`, `b` and `c` together come to the floor of the loss

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*, against the bound of
`Floor`.

* `guessLoss_le`: scores that put `c` well above the rest when `a = 0`, and well below it when
  `a ≠ 0`, with the rest nearly alike, have nearly the loss `96 / 97 · log 96` against the guess.
* `taskLoss_levelScores_le`: the scores that say `level` for `c` when `a = 0`, and `-level` for `c`
  otherwise, come within `exp (-level)` of it. So this number is the greatest lower bound
  (`isGLB_taskLoss`), and no finite scores reach it.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question fact97)
open Transformer.Landscape.Neural (crossEntropy)

attribute [local instance] fact97

/-- The scores of the standstill: `level` for `c` when `a = 0`, and `-level` for `c` otherwise. -/
def levelScores (level : ℝ) (question : Question) (candidate : ZMod 97) : ℝ :=
  if candidate = question.2 then if question.1.1 = 0 then level else -level else 0

lemma lacksJointUse_levelScores (level : ℝ) : LacksJointUse (levelScores level) :=
  ⟨0, fun numerator summand => levelScores level ((numerator, 1), summand), 0,
    fun question candidate => by simp [levelScores]⟩

/-- **How near to the floor given scores come.** When `a = 0`, let `c` lead every other candidate by
`gap`. When `a ≠ 0`, let `c` score at most `low` and the others between `least` and `most`. -/
theorem guessLoss_le {scores : Question → ZMod 97 → ℝ} {gap low least most : ℝ}
    (leads : ∀ question : Question, question.1.1 = 0 → ∀ candidate ≠ question.2,
      scores question candidate + gap ≤ scores question question.2)
    (alike : ∀ question : Question, question.1.1 ≠ 0 → scores question question.2 ≤ low ∧
      ∀ candidate ≠ question.2, least ≤ scores question candidate ∧
        scores question candidate ≤ most) :
    guessLoss scores ≤ 96 / 97 * (Real.log 96 + (most - least)) +
      (Real.exp (low - most) + 96 * Real.exp (-gap)) / 97 := by
  have single (question : Question) :
      ∑ candidate, guess question candidate * crossEntropy (scores question) candidate ≤
        if question.1.1 = 0 then 96 * Real.exp (-gap) else
          Real.log 96 + (most - least) + Real.exp (low - most) / 96 := by
    by_cases zero : question.1.1 = 0
    · simp only [guess, zero, ite_true, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ]
      have total : ∑ other, Real.exp (scores question other) ≤
          Real.exp (scores question question.2) * (1 + 96 * Real.exp (-gap)) := by
        rw [← add_sum_erase univ _ (mem_univ question.2), mul_add, mul_one]
        have each := sum_le_card_nsmul (univ.erase question.2)
          (fun other => Real.exp (scores question other))
          (Real.exp (scores question question.2) * Real.exp (-gap)) fun other member => by
            rw [← Real.exp_add]
            exact Real.exp_le_exp.2 (by
              linarith [leads question zero other (ne_of_mem_erase member)])
        rw [nsmul_eq_mul, card_others] at each
        linarith
      have grown := Real.log_le_log (sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty) total
      rw [Real.log_mul (Real.exp_pos _).ne' (by positivity), Real.log_exp] at grown
      have least := Real.log_le_sub_one_of_pos (x := 1 + 96 * Real.exp (-gap)) (by positivity)
      rw [crossEntropy]
      linarith
    · obtain ⟨lowest, between⟩ := alike question zero
      have total : ∑ other, Real.exp (scores question other) ≤
          96 * Real.exp most * (1 + Real.exp (low - most) / 96) := by
        rw [← add_sum_erase univ _ (mem_univ question.2)]
        have each := sum_le_card_nsmul (univ.erase question.2)
          (fun other => Real.exp (scores question other)) (Real.exp most) fun other member =>
            Real.exp_le_exp.2 (between other (ne_of_mem_erase member)).2
        rw [nsmul_eq_mul, card_others] at each
        have first := Real.exp_le_exp.2 lowest
        have split : Real.exp most * Real.exp (low - most) = Real.exp low := by
          rw [← Real.exp_add, add_sub_cancel]
        linarith
      have grown := Real.log_le_log (sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty) total
      rw [Real.log_mul (by positivity) (by positivity), Real.log_mul (by norm_num)
        (Real.exp_pos _).ne', Real.log_exp] at grown
      have little := Real.log_le_sub_one_of_pos (x := 1 + Real.exp (low - most) / 96)
        (by positivity)
      have mean := card_nsmul_le_sum (univ.erase question.2) (scores question) least
        fun other member => (between other (ne_of_mem_erase member)).1
      rw [nsmul_eq_mul, card_others] at mean
      simp only [guess, zero, ite_false]
      rw [mean_crossEntropy_eq]
      linarith
  have total : ∑ question : Question, (if question.1.1 = 0 then 96 * Real.exp (-gap) else
      Real.log 96 + (most - least) + Real.exp (low - most) / 96) =
        (96 / 97 * (Real.log 96 + (most - least)) +
          (Real.exp (low - most) + 96 * Real.exp (-gap)) / 97) * 903264 := by
    rw [sum_by_numerator]
    ring
  rw [guessLoss, div_le_iff₀ (by norm_num), ← total]
  exact sum_le_sum fun question _ => single question

/-- **The scores of the standstill come within `exp (-level)` of the floor.** -/
theorem taskLoss_levelScores_le (level : ℝ) :
    taskLoss (levelScores level) ≤ 96 / 97 * Real.log 96 + Real.exp (-level) := by
  have near := guessLoss_le (scores := levelScores level) (gap := level) (low := -level)
    (least := 0) (most := 0) (fun question zero candidate other => by
      simp [levelScores, zero, other])
    fun question nonzero => ⟨by simp [levelScores, nonzero], fun candidate other => by
      simp [levelScores, other]⟩
  rw [taskLoss_eq, signal_eq_zero (lacksJointUse_levelScores level), zero_div, sub_zero]
  refine near.trans (le_of_eq ?_)
  simp only [sub_zero, add_zero]
  ring

/-- **`96 / 97 · log 96` is the greatest lower bound of the loss without `a`, `b` and `c`
together.** It is not reached: that takes the probability `0` for `c` when `a ≠ 0`. -/
theorem isGLB_taskLoss :
    IsGLB (taskLoss '' {scores | LacksJointUse scores}) (96 / 97 * Real.log 96) := by
  refine ⟨?_, fun bound below => ?_⟩
  · rintro _ ⟨scores, lacks, rfl⟩
    exact (floor_lt_taskLoss lacks).le
  · have limit : Filter.Tendsto (fun level : ℝ => 96 / 97 * Real.log 96 + Real.exp (-level))
        Filter.atTop (nhds (96 / 97 * Real.log 96 + 0)) :=
      (Real.tendsto_exp_neg_atTop_nhds_zero).const_add _
    rw [add_zero] at limit
    exact ge_of_tendsto' limit fun level => (below ⟨_, lacksJointUse_levelScores level, rfl⟩).trans
      (taskLoss_levelScores_le level)

end Transformer.TwoBases.Standstill
