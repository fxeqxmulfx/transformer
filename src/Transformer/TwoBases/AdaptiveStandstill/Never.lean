module

public import Transformer.TwoBases.AdaptiveStandstill.NextCosine
public import Transformer.TwoBases.AdaptiveStandstill.RestSquare

/-!
# A place that shrinks is seldom carried far by the noise

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. Where every
update shrinks the place by a factor below `1`, the noise has to carry it to `finish` against the
shrinking.

`restSquare` is the mean square that the noise keeps up, by `RestSquare`, times the square
of its tail.

* `IsNoisyGrowth.left_le_of_shrinks`: the probability to have left by an update is at most the number
  of updates times `2 * exp (- (finish - start) ^ 2 / (2 * restSquare))`.

The bound is below `1` only if `(finish - start) ^ 2` is more than `2 * log (2 * time)` times
`restSquare`. Near the threshold, where the factor is hardly below `1`, `restSquare` is large and the
bound says nothing. It is not said that the run never leaves.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound limit tail finish shrink largest start slope : ℝ}
  {noise growth kick place : ℕ → Ω → ℝ} {time : ℕ}

namespace IsNoisyGrowth

variable (run : IsNoisyGrowth μ past bound noise growth kick place)
  (tails : HasTail μ past limit tail noise) (shrink_nonneg : 0 ≤ shrink) (shrink_lt : shrink < 1)
  (largest_nonneg : 0 ≤ largest) (start_le : ∀ ω, |place 0 ω| ≤ start) (start_lt : start < finish)
  (growth_le : ∀ time, ∀ ω ∈ stays place finish time, |growth time ω| ≤ shrink)
  (kick_le : ∀ time, ∀ ω ∈ stays place finish time, |kick time ω| ≤ largest)

include run tails shrink_nonneg shrink_lt largest_nonneg start_le growth_le kick_le

/-- The mean of the hyperbolic cosine never gets above that of the start times what the noise adds. -/
lemma mean_cosh_le (slope_nonneg : 0 ≤ slope) (slope_le : slope * largest ≤ limit) (time : ℕ) :
    ∫ ω in stays place finish time, Real.cosh (slope * place time ω) ∂μ ≤
        Real.exp (slope ^ 2 * restSquare shrink largest tail / 2) * Real.cosh (slope * start) ∧
      ∫ ω in stays place finish time, Real.cosh (slope * place (time + 1) ω) ∂μ ≤
        Real.exp (slope ^ 2 * restSquare shrink largest tail / 2) * Real.cosh (slope * start) := by
  have rest_pos : 0 < 1 - shrink ^ 2 := by nlinarith
  -- An update turns the bound for `slope * shrink` into the one for `slope`.
  have next : ∀ {time : ℕ} {slope : ℝ}, 0 ≤ slope → slope * largest ≤ limit →
      ∫ ω in stays place finish time, Real.cosh (slope * shrink * place time ω) ∂μ ≤
        Real.exp ((slope * shrink) ^ 2 * restSquare shrink largest tail / 2) *
          Real.cosh (slope * shrink * start) →
      ∫ ω in stays place finish time, Real.cosh (slope * place (time + 1) ω) ∂μ ≤
        Real.exp (slope ^ 2 * restSquare shrink largest tail / 2) * Real.cosh (slope * start) :=
    fun {time slope} slope_nonneg slope_le before => by
      refine (run.setIntegral_cosh_next_le tails slope_nonneg slope_le (growth_le time)
        (kick_le time)).2.trans ((mul_le_mul_of_nonneg_left before (Real.exp_pos _).le).trans ?_)
      have exponent : (slope * largest * tail) ^ 2 / 2 +
          (slope * shrink) ^ 2 * restSquare shrink largest tail / 2 =
            slope ^ 2 * restSquare shrink largest tail / 2 := by
        rw [restSquare]
        field_simp
        ring
      rw [← mul_assoc, ← Real.exp_add, exponent]
      refine mul_le_mul_of_nonneg_left (Real.cosh_le_cosh.2 ?_) (Real.exp_pos _).le
      rw [mul_right_comm, abs_mul _ shrink, abs_of_nonneg shrink_nonneg]
      exact mul_le_of_le_one_right (abs_nonneg _) shrink_lt.le
  have smaller : ∀ {slope : ℝ}, 0 ≤ slope → slope * largest ≤ limit →
      slope * shrink * largest ≤ limit := fun {slope} nonneg small => by
    refine le_trans ?_ small
    rw [mul_right_comm]
    exact mul_le_of_le_one_right (mul_nonneg nonneg largest_nonneg) shrink_lt.le
  have now : ∀ slope : ℝ, 0 ≤ slope → slope * largest ≤ limit →
      ∫ ω in stays place finish time, Real.cosh (slope * place time ω) ∂μ ≤
        Real.exp (slope ^ 2 * restSquare shrink largest tail / 2) * Real.cosh (slope * start) := by
    induction time with
    | zero =>
      intro slope _ _
      have small : ∀ ω, Real.cosh (slope * place 0 ω) ≤ Real.cosh (slope * start) := fun ω => by
        rw [Real.cosh_le_cosh, abs_mul, abs_mul]
        exact mul_le_mul_of_nonneg_left ((start_le ω).trans (le_abs_self _)) (abs_nonneg _)
      have mean : ∫ ω in stays place finish 0, Real.cosh (slope * place 0 ω) ∂μ ≤
          ∫ _ in stays place finish 0, Real.cosh (slope * start) ∂μ :=
        integral_mono_of_nonneg (.of_forall fun ω => (Real.cosh_pos _).le) (integrable_const _)
          (.of_forall small)
      rw [setIntegral_const, smul_eq_mul] at mean
      refine mean.trans (mul_le_mul_of_nonneg_right (measureReal_le_one.trans
        (Real.one_le_exp ?_)) (Real.cosh_pos _).le)
      rw [restSquare]
      positivity
    | succ time previous =>
      intro slope nonneg small
      have integrable := (run.setIntegral_cosh_next_le tails nonneg small (growth_le time)
        (kick_le time)).1
      exact (setIntegral_mono_set integrable (.of_forall fun ω => (Real.cosh_pos _).le)
        (.of_forall (stays_succ_subset place finish time))).trans (next nonneg small
          (previous _ (mul_nonneg nonneg shrink_nonneg) (smaller nonneg small)))
  exact ⟨now slope slope_nonneg slope_le, next slope_nonneg slope_le
    (now _ (mul_nonneg slope_nonneg shrink_nonneg) (smaller slope_nonneg slope_le))⟩

include start_lt

/-- **A place that every update shrinks is seldom carried far.** Let an update multiply the place by
at most `shrink < 1` and kick it by at most `largest`, and let the start be at most `start < finish`.
Then the probability to have left `finish` by an update is at most the number of updates times
`2 * exp (- (finish - start) ^ 2 / (2 * restSquare))`. The tail of the noise is needed for slopes up
to `(finish - start) * largest / restSquare` only. -/
theorem left_le_of_shrinks (moves : 0 < largest * tail)
    (limit_ge : (finish - start) / restSquare shrink largest tail * largest ≤ limit) (time : ℕ) :
    μ.real (stays place finish time)ᶜ ≤
      time * (2 * Real.exp (-((finish - start) ^ 2 / (2 * restSquare shrink largest tail)))) := by
  have rest_pos := restSquare_pos shrink_nonneg shrink_lt moves
  set rest := restSquare shrink largest tail with rest_eq
  set slope := (finish - start) / rest with slope_eq
  have way : 0 < finish - start := sub_pos.2 start_lt
  have slope_pos : 0 < slope := div_pos way rest_pos
  have start_nonneg : 0 ≤ start := by
    obtain ⟨ω⟩ := nonempty_of_isProbabilityMeasure μ
    exact (abs_nonneg _).trans (start_le ω)
  have whole : stays place finish 0 = Set.univ := Set.eq_univ_of_forall fun ω earlier before => by
    rw [Nat.le_zero.1 before]
    exact (start_le ω).trans_lt start_lt
  have left : Real.cosh (slope * finish) * μ.real (stays place finish time)ᶜ ≤
      time * (Real.exp (slope ^ 2 * rest / 2) * Real.cosh (slope * start)) := by
    induction time with
    | zero => simp [whole]
    | succ time previous =>
      have mean := (run.mean_cosh_le tails shrink_nonneg shrink_lt largest_nonneg start_le growth_le
        kick_le slope_pos.le limit_ge time).2
      have leave := leave_step (stays_succ_subset place finish time)
        (run.stays_measurable finish time) (run.stays_measurable finish (time + 1))
        (run.setIntegral_cosh_next_le tails slope_pos.le limit_ge (growth_le time)
          (kick_le time)).1 (level := Real.cosh (slope * finish)) fun ω member => by
          rw [Real.cosh_le_cosh, abs_mul, abs_mul, abs_of_pos (start_nonneg.trans_lt start_lt)]
          exact mul_le_mul_of_nonneg_left (le_abs_of_mem_diff member) (abs_nonneg _)
      have positive : 0 ≤ ∫ ω in stays place finish (time + 1),
          Real.cosh (slope * place (time + 1) ω) ∂μ := integral_nonneg fun ω => (Real.cosh_pos _).le
      push_cast
      linarith
  have start_exp : Real.cosh (slope * start) ≤ Real.exp (slope * start) := by
    rw [Real.cosh_eq]
    have order : Real.exp (-(slope * start)) ≤ Real.exp (slope * start) :=
      Real.exp_le_exp.2 (by linarith [mul_nonneg slope_pos.le start_nonneg])
    linarith
  have finish_exp : Real.exp (slope * finish) / 2 ≤ Real.cosh (slope * finish) := by
    rw [Real.cosh_eq]
    linarith [Real.exp_pos (-(slope * finish))]
  have exponent : slope ^ 2 * rest / 2 + slope * start - slope * finish =
      -((finish - start) ^ 2 / (2 * rest)) := by
    rw [slope_eq]
    field_simp
    ring
  rw [← exponent, Real.exp_sub, Real.exp_add]
  have scaled := (mul_le_mul_of_nonneg_right finish_exp measureReal_nonneg).trans (left.trans
    (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left start_exp (Real.exp_pos _).le)
      (Nat.cast_nonneg _)))
  rw [← mul_div_assoc, ← mul_div_assoc, le_div_iff₀ (Real.exp_pos _)]
  linarith

end IsNoisyGrowth

end Transformer.TwoBases.AdaptiveStandstill
