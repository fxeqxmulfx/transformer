module

public import Transformer.TwoBases.AdaptiveStandstill.Exponent

/-!
# A place that shrinks is left only after an exponentially long time

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. Where every
update shrinks the place by a factor below `1`, the noise has to carry it to `finish` against the
shrinking.

* `IsNoisyGrowth.left_le_of_shrinks`: the probability to have left by an update is at most the
  number of updates times `exp (-(restRate * finish ^ 2))`, times a constant.

So the time to leave is at least exponential in the square of `finish` over the mean square that the
noise keeps up. It is not said that the run never leaves: with enough updates the noise may do it.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound tail finish shrink largest start : ℝ}
  {noise growth kick place : ℕ → Ω → ℝ}

namespace IsNoisyGrowth

variable (run : IsNoisyGrowth μ past bound noise growth kick place)

include run

/-- **A place that every update shrinks is left only after an exponentially long time.** Let an
update multiply the place by at most `shrink < 1` and kick it by at most `largest`, and let the
start be at most `start < finish`. Then the probability to have left `finish` by an update is at
most the number of updates times `exp (- restRate * finish ^ 2)`, times `e` or, if that is larger,
`exp (restRate * start ^ 2)`. -/
theorem left_le_of_shrinks (tails : HasTail μ past tail noise) (tail_pos : 0 < tail)
    (shrink_nonneg : 0 ≤ shrink) (shrink_lt : shrink < 1) (largest_pos : 0 < largest)
    (start_le : ∀ ω, |place 0 ω| ≤ start) (start_lt : start < finish)
    (growth_le : ∀ time, ∀ ω ∈ stays place finish time, |growth time ω| ≤ shrink)
    (kick_le : ∀ time, ∀ ω ∈ stays place finish time, |kick time ω| ≤ largest) (time : ℕ) :
    μ.real (stays place finish time)ᶜ ≤
      time * (Real.exp (max 1 (restRate shrink largest tail * start ^ 2)) *
        Real.exp (-(restRate shrink largest tail * finish ^ 2))) := by
  have moves : 0 < largest * tail := mul_pos largest_pos tail_pos
  have rate_pos := restRate_pos shrink_nonneg shrink_lt moves
  set rate := restRate shrink largest tail with rate_eq
  set ceiling := Real.exp (max 1 (rate * start ^ 2)) with ceiling_eq
  have ceiling_ge : Real.exp 1 ≤ ceiling := Real.exp_le_exp.2 (le_max_left _ _)
  have whole : stays place finish 0 = Set.univ := Set.eq_univ_of_forall fun ω earlier before => by
    rw [Nat.le_zero.1 before]
    exact (start_le ω).trans_lt start_lt
  have finish_nonneg : 0 ≤ finish := by
    obtain ⟨ω⟩ := nonempty_of_isProbabilityMeasure μ
    exact ((abs_nonneg _).trans (start_le ω)).trans start_lt.le
  have integrable : ∀ time, IntegrableOn (fun ω => Real.exp (rate * place (time + 1) ω ^ 2))
      (stays place finish time) μ := fun time => by
    refine integrableOn_of_abs_le (Real.continuous_exp.comp_stronglyMeasurable
      ((((run.place_known (time + 1)).mono (past.le _)).pow 2).const_mul rate))
      (run.stays_measurable finish time)
      (most := Real.exp (rate * (shrink * finish + largest * bound) ^ 2)) fun ω member => ?_
    rw [Real.abs_exp, Real.exp_le_exp, ← sq_abs (place (time + 1) ω), run.step]
    refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) ?_ 2) rate_pos.le
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul]
    exact add_le_add (mul_le_mul (growth_le time ω member) (abs_lt_of_mem_stays member).le
      (abs_nonneg _) shrink_nonneg) (mul_le_mul (kick_le time ω member) (run.fresh.abs_le time ω)
        (abs_nonneg _) largest_pos.le)
  have pushed : ∀ time, ∀ ω ∈ stays place finish time \ stays place finish (time + 1),
      Real.exp (rate * finish ^ 2) ≤ Real.exp (rate * place (time + 1) ω ^ 2) :=
    fun time ω member => by
      rw [Real.exp_le_exp, ← sq_abs (place (time + 1) ω)]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ finish_nonneg (le_abs_of_mem_diff member) 2)
        rate_pos.le
  have leave := fun time => leave_step (stays_succ_subset place finish time)
    (run.stays_measurable finish time) (run.stays_measurable finish (time + 1)) (integrable time)
    (pushed time)
  -- The mean over the runs that stay is never above the ceiling.
  have mean_le : ∀ time, ∫ ω in stays place finish time, Real.exp (rate * place time ω ^ 2) ∂μ ≤
      ceiling := fun time => by
    induction time with
    | zero =>
      rw [whole, setIntegral_univ]
      refine (integral_mono_of_nonneg (.of_forall fun ω => (Real.exp_pos _).le)
        (integrable_const ceiling) (.of_forall fun ω => ?_)).trans_eq (by simp)
      refine Real.exp_le_exp.2 (le_trans ?_ (le_max_right _ _))
      rw [← sq_abs]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) (start_le ω) 2) rate_pos.le
    | succ time previous =>
      refine (setIntegral_mono_set (integrable time) (.of_forall fun ω => (Real.exp_pos _).le)
        (.of_forall (stays_succ_subset place finish time))).trans ?_
      exact run.mean_exp_next_le tails tail_pos shrink_nonneg shrink_lt largest_pos ceiling_ge
        (growth_le time) (kick_le time) previous
  have left : Real.exp (rate * finish ^ 2) * μ.real (stays place finish time)ᶜ ≤
      time * ceiling := by
    induction time with
    | zero => simp [whole]
    | succ time previous =>
      have next := run.mean_exp_next_le tails tail_pos shrink_nonneg shrink_lt largest_pos ceiling_ge
        (growth_le time) (kick_le time) (mean_le time)
      have positive : 0 ≤ ∫ ω in stays place finish (time + 1),
          Real.exp (rate * place (time + 1) ω ^ 2) ∂μ :=
        integral_nonneg fun ω => (Real.exp_pos _).le
      push_cast
      linarith [leave time]
  rw [Real.exp_neg, ← mul_assoc, ← div_eq_mul_inv, le_div_iff₀ (Real.exp_pos _), mul_comm]
  exact left

end IsNoisyGrowth

end Transformer.TwoBases.AdaptiveStandstill
