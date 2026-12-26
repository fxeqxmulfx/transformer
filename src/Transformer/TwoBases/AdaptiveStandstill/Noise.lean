module

public import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
public import Mathlib.Probability.Process.Filtration

/-!
# Noise of which the past says nothing

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. The noise
of the batch of an update: given all that went before, it has the mean `0` and the mean square `1`,
and it is never larger than `bound` (`IsFreshNoise`). The draws need not be independent.

* `IsFreshNoise.setIntegral_mul`, `IsFreshNoise.setIntegral_mul_sq`: a number that the past has
  fixed, times such a noise, has the mean `0`, and times its square the mean of the number.
* `HasFlatness`: given the past, the mean of the fourth power of the noise is at most `flatness`. For a
  normal draw it is `3`, and for a noise of at most `bound` at most `bound ^ 2`
  (`IsFreshNoise.hasFlatness`). `Batch` has a better one for the mean of many windows.

All are for means over an event that the past has decided.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω}

/-- The noise of the updates: known after its update, at most `bound`, and given the past with the
mean `0` and the mean square `1`. -/
structure IsFreshNoise (μ : Measure Ω) (past : Filtration ℕ space) (bound : ℝ)
    (noise : ℕ → Ω → ℝ) : Prop where
  known : ∀ time, StronglyMeasurable[past (time + 1)] (noise time)
  abs_le : ∀ time ω, |noise time ω| ≤ bound
  mean : ∀ time, μ[noise time | past time] =ᵐ[μ] 0
  square : ∀ time, μ[fun ω => noise time ω ^ 2 | past time] =ᵐ[μ] 1

/-- Given the past, the mean of the fourth power of the noise is at most `flatness`. -/
def HasFlatness (μ : Measure Ω) (past : Filtration ℕ space) (flatness : ℝ) (noise : ℕ → Ω → ℝ) :
    Prop :=
  ∀ (time : ℕ) (event : Set Ω) (factor : Ω → ℝ) (most : ℝ), MeasurableSet[past time] event →
    StronglyMeasurable[past time] factor → (∀ ω, 0 ≤ factor ω) → (∀ ω ∈ event, |factor ω| ≤ most) →
      ∫ ω in event, factor ω * noise time ω ^ 4 ∂μ ≤ flatness * ∫ ω in event, factor ω ∂μ

variable {μ : Measure Ω} {past : Filtration ℕ space} {bound : ℝ}
  {noise : ℕ → Ω → ℝ} {time : ℕ} {event : Set Ω} {factor : Ω → ℝ} {most : ℝ}

/-- A function that is bounded on an event is integrable there. -/
lemma integrableOn_of_abs_le [IsFiniteMeasure μ] (measurable : StronglyMeasurable factor)
    (decided : MeasurableSet event) (small : ∀ ω ∈ event, |factor ω| ≤ most) :
    IntegrableOn factor event μ :=
  Measure.integrableOn_of_bounded (measure_ne_top μ event) measurable.aestronglyMeasurable
    ((ae_restrict_iff' decided).2 (.of_forall small))

/-- If a draw has the mean `value` given the past, a number that the past has fixed, times the draw,
has the mean of `value` times the number. -/
lemma setIntegral_mul_of_condExp [IsFiniteMeasure μ] {draw : Ω → ℝ} {value largest : ℝ}
    (measurable : StronglyMeasurable draw) (limited : ∀ ω, |draw ω| ≤ largest)
    (given : μ[draw | past time] =ᵐ[μ] fun _ => value) (decided : MeasurableSet[past time] event)
    (fixed : StronglyMeasurable[past time] factor) (small : ∀ ω ∈ event, |factor ω| ≤ most) :
    ∫ ω in event, factor ω * draw ω ∂μ = ∫ ω in event, factor ω * value ∂μ := by
  have within := past.le time
  have wide := within _ decided
  have cut : StronglyMeasurable[past time] (event.indicator factor) := fixed.indicator decided
  have cut_le : ∀ᵐ ω ∂μ, ‖event.indicator factor ω‖ ≤ max most 0 := .of_forall fun ω => by
    by_cases member : ω ∈ event
    · simpa [Set.indicator_of_mem member] using Or.inl (small ω member)
    · simp [Set.indicator_of_notMem member]
  have integrable : Integrable draw μ :=
    Integrable.of_bound measurable.aestronglyMeasurable largest (.of_forall limited)
  have pulled := condExp_stronglyMeasurable_mul_of_bound within cut integrable (max most 0) cut_le
  have whole : ∀ other : Ω → ℝ, ∫ ω in event, factor ω * other ω ∂μ =
      ∫ ω, (event.indicator factor * other) ω ∂μ := fun other => by
    rw [← integral_indicator wide]
    refine integral_congr_ae (.of_forall fun ω => ?_)
    by_cases member : ω ∈ event <;> simp [member]
  rw [whole draw, whole fun _ => value, ← integral_condExp within, integral_congr_ae pulled]
  refine integral_congr_ae ?_
  filter_upwards [given] with ω equal
  simp only [Pi.mul_apply, equal]

namespace IsFreshNoise

variable (fresh : IsFreshNoise μ past bound noise)

include fresh

lemma measurable (time : ℕ) : StronglyMeasurable (noise time) :=
  (fresh.known time).mono (past.le _)

lemma sq_le (time : ℕ) (ω : Ω) : noise time ω ^ 2 ≤ bound ^ 2 :=
  sq_le_sq.2 ((fresh.abs_le time ω).trans (le_abs_self _))

variable [IsProbabilityMeasure μ]

/-- **The noise has no mean, whatever the past has fixed.** -/
lemma setIntegral_mul (decided : MeasurableSet[past time] event)
    (fixed : StronglyMeasurable[past time] factor) (small : ∀ ω ∈ event, |factor ω| ≤ most) :
    ∫ ω in event, factor ω * noise time ω ∂μ = 0 := by
  rw [setIntegral_mul_of_condExp (value := 0) (fresh.measurable time) (fresh.abs_le time)
    (fresh.mean time) decided fixed small]
  simp

/-- **Its square has the mean `1`, whatever the past has fixed.** -/
lemma setIntegral_mul_sq (decided : MeasurableSet[past time] event)
    (fixed : StronglyMeasurable[past time] factor) (small : ∀ ω ∈ event, |factor ω| ≤ most) :
    ∫ ω in event, factor ω * noise time ω ^ 2 ∂μ = ∫ ω in event, factor ω ∂μ := by
  have equal := setIntegral_mul_of_condExp (value := 1) (draw := fun ω => noise time ω ^ 2)
    ((fresh.measurable time).pow 2) (largest := bound ^ 2)
    (fun ω => by rw [abs_of_nonneg (sq_nonneg _)]; exact fresh.sq_le time ω)
    (fresh.square time) decided fixed small
  simpa using equal

/-- A noise of the mean square `1` is not smaller than `1` throughout. -/
lemma one_le_bound : 1 ≤ bound := by
  have whole : ∫ ω, noise 0 ω ^ 2 ∂μ = 1 := by
    simpa using fresh.setIntegral_mul_sq (time := 0) (factor := fun _ => 1) (most := 1)
      MeasurableSet.univ stronglyMeasurable_const (by simp)
  have at_most : ∫ ω, noise 0 ω ^ 2 ∂μ ≤ ∫ _, bound ^ 2 ∂μ :=
    integral_mono_of_nonneg (.of_forall fun _ => sq_nonneg _) (integrable_const _)
      (.of_forall fun ω => fresh.sq_le 0 ω)
  rw [whole, integral_const, probReal_univ, one_smul] at at_most
  obtain ⟨ω⟩ := nonempty_of_isProbabilityMeasure μ
  exact le_of_sq_le_sq (by simpa using at_most) ((abs_nonneg _).trans (fresh.abs_le 0 ω))

/-- **A bounded noise has a flatness.** -/
theorem hasFlatness : HasFlatness μ past (bound ^ 2) noise :=
  fun time event factor most decided fixed nonneg small => by
    have within := past.le time
    have wide := within _ decided
    have square := integrableOn_of_abs_le (μ := μ)
      ((fixed.mono within).mul ((fresh.measurable time).pow 2)) wide (most := most * bound ^ 2)
        fun ω member => by
          rw [Pi.mul_apply, Pi.pow_apply, abs_mul, abs_of_nonneg (sq_nonneg (noise time ω))]
          exact mul_le_mul (small ω member) (fresh.sq_le time ω) (sq_nonneg _)
            ((abs_nonneg _).trans (small ω member))
    rw [← fresh.setIntegral_mul_sq decided fixed small, ← integral_const_mul]
    refine integral_mono_of_nonneg (.of_forall fun ω => mul_nonneg (nonneg ω) (by positivity))
      (square.const_mul _) (.of_forall fun ω => ?_)
    have limited := mul_le_mul_of_nonneg_left (fresh.sq_le time ω)
      (mul_nonneg (nonneg ω) (sq_nonneg (noise time ω)))
    linear_combination limited

end IsFreshNoise

end Transformer.TwoBases.AdaptiveStandstill
