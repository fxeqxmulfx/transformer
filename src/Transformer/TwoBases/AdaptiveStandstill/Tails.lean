module

public import Transformer.TwoBases.AdaptiveStandstill.Noise
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series

/-!
# How seldom the noise is large

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. Two numbers
say how far the noise of a batch goes beyond its mean square `1`, given the past:

* `HasFlatness`: the mean of its fourth power is at most `flatness`. For a normal draw it is `3`.
* `HasTail`: the mean of `exp (slope * draw)` is at most `exp ((slope * tail) ^ 2 / 2)`. For a normal
  draw `tail` is `1`.

* `IsFreshNoise.hasFlatness`, `IsFreshNoise.hasTail`: a noise of at most `bound` has the flatness
  `bound ^ 2` and the tail `bound` (Hoeffding's lemma). `Batch` has better ones for the mean of many
  windows.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω}

/-- Given the past, the mean of the fourth power of the noise is at most `flatness`. -/
def HasFlatness (μ : Measure Ω) (past : Filtration ℕ space) (flatness : ℝ) (noise : ℕ → Ω → ℝ) :
    Prop :=
  ∀ (time : ℕ) (event : Set Ω) (factor : Ω → ℝ) (most : ℝ), MeasurableSet[past time] event →
    StronglyMeasurable[past time] factor → (∀ ω, 0 ≤ factor ω) → (∀ ω ∈ event, |factor ω| ≤ most) →
      ∫ ω in event, factor ω * noise time ω ^ 4 ∂μ ≤ flatness * ∫ ω in event, factor ω ∂μ

/-- Given the past, the mean of an exponential of the noise is at most that of a normal draw of the
standard deviation `tail`. The slope may be chosen by the past. -/
def HasTail (μ : Measure Ω) (past : Filtration ℕ space) (tail : ℝ) (noise : ℕ → Ω → ℝ) : Prop :=
  ∀ (time : ℕ) (event : Set Ω) (factor slope : Ω → ℝ) (most steepest : ℝ),
    MeasurableSet[past time] event → StronglyMeasurable[past time] factor → (∀ ω, 0 ≤ factor ω) →
      (∀ ω ∈ event, |factor ω| ≤ most) → StronglyMeasurable[past time] slope →
        (∀ ω ∈ event, |slope ω| ≤ steepest) →
          ∫ ω in event, factor ω * Real.exp (slope ω * noise time ω) ∂μ ≤
            ∫ ω in event, factor ω * Real.exp ((slope ω * tail) ^ 2 / 2) ∂μ

variable {μ : Measure Ω} {past : Filtration ℕ space} {bound : ℝ} {noise : ℕ → Ω → ℝ} {time : ℕ}
  {event : Set Ω} {factor : Ω → ℝ} {most : ℝ}

/-- The chord of the exponential over an interval around `0` lies above it. -/
lemma exp_mul_le_chord {slope draw : ℝ} (wide : 0 < bound) (small : |draw| ≤ bound) :
    Real.exp (slope * draw) ≤
      Real.cosh (slope * bound) + draw * (Real.sinh (slope * bound) / bound) := by
  obtain ⟨low, high⟩ := abs_le.1 small
  have above : 0 ≤ (bound + draw) / (2 * bound) := div_nonneg (by linarith) (by linarith)
  have below : 0 ≤ (bound - draw) / (2 * bound) := div_nonneg (by linarith) (by linarith)
  have convex := convexOn_exp.2 (Set.mem_univ (slope * bound)) (Set.mem_univ (-(slope * bound)))
    above below (by field_simp; ring)
  simp only [smul_eq_mul] at convex
  have place : (bound + draw) / (2 * bound) * (slope * bound) +
      (bound - draw) / (2 * bound) * -(slope * bound) = slope * draw := by field_simp; ring
  rw [place] at convex
  refine convex.trans_eq ?_
  rw [Real.cosh_eq, Real.sinh_eq]
  field_simp
  ring

namespace IsFreshNoise

variable [IsProbabilityMeasure μ] (fresh : IsFreshNoise μ past bound noise)

include fresh

/-- **The noise in an exponential** adds to it at most what Hoeffding's lemma allows. -/
lemma setIntegral_mul_exp_le {slope : Ω → ℝ} {steepest : ℝ}
    (decided : MeasurableSet[past time] event) (fixed : StronglyMeasurable[past time] factor)
    (small : ∀ ω ∈ event, |factor ω| ≤ most) (nonneg : ∀ ω, 0 ≤ factor ω)
    (slope_fixed : StronglyMeasurable[past time] slope)
    (slope_small : ∀ ω ∈ event, |slope ω| ≤ steepest) :
    ∫ ω in event, factor ω * Real.exp (slope ω * noise time ω) ∂μ ≤
      ∫ ω in event, factor ω * Real.exp ((slope ω * bound) ^ 2 / 2) ∂μ := by
  have positive : 0 < bound := one_pos.trans_le fresh.one_le_bound
  have within := past.le time
  have wide := within _ decided
  have grows : ∀ ω ∈ event, ∀ draw, |draw| ≤ bound → |slope ω * draw| ≤ steepest * bound :=
    fun ω member draw limited => by
      rw [abs_mul]
      exact mul_le_mul (slope_small ω member) limited (abs_nonneg _)
        ((abs_nonneg _).trans (slope_small ω member))
  have own : |bound| ≤ bound := (abs_of_pos positive).le
  -- The three functions that are integrated, each bounded on the event.
  have fixed_wide := fixed.mono within
  have slope_wide := slope_fixed.mono within
  have cosine : StronglyMeasurable[past time] fun ω => factor ω * Real.cosh (slope ω * bound) :=
    fixed.mul (Real.continuous_cosh.comp_stronglyMeasurable (slope_fixed.mul_const bound))
  have sine : StronglyMeasurable[past time]
      fun ω => factor ω * (Real.sinh (slope ω * bound) / bound) :=
    fixed.mul ((Real.continuous_sinh.div_const bound).comp_stronglyMeasurable
      (slope_fixed.mul_const bound))
  have cosine_le : ∀ ω ∈ event, |factor ω * Real.cosh (slope ω * bound)| ≤
      most * Real.cosh (steepest * bound) := fun ω member => by
    rw [abs_mul, abs_of_pos (Real.cosh_pos _)]
    exact mul_le_mul (small ω member) (Real.cosh_le_cosh.2 ((grows ω member bound own).trans
      (le_abs_self _))) (Real.cosh_pos _).le ((abs_nonneg _).trans (small ω member))
  have sine_le : ∀ ω ∈ event, |factor ω * (Real.sinh (slope ω * bound) / bound)| ≤
      most * (Real.cosh (steepest * bound) / bound) := fun ω member => by
    rw [abs_mul, abs_div, abs_of_pos positive, Real.abs_sinh]
    refine mul_le_mul (small ω member) (div_le_div_of_nonneg_right
      ((Real.sinh_lt_cosh _).le.trans (Real.cosh_le_cosh.2 ?_)) positive.le)
      (div_nonneg (Real.sinh_nonneg_iff.2 (abs_nonneg _)) positive.le)
      ((abs_nonneg _).trans (small ω member))
    rw [abs_abs]
    exact (grows ω member bound own).trans (le_abs_self _)
  have cosine_integrable := integrableOn_of_abs_le (μ := μ) (cosine.mono within) wide cosine_le
  have sine_integrable : IntegrableOn
      (fun ω => factor ω * (Real.sinh (slope ω * bound) / bound) * noise time ω) event μ :=
    integrableOn_of_abs_le ((sine.mono within).mul (fresh.measurable time)) wide
      (most := most * (Real.cosh (steepest * bound) / bound) * bound) fun ω member => by
        rw [abs_mul]
        exact mul_le_mul (sine_le ω member) (fresh.abs_le time ω) (abs_nonneg _)
          ((abs_nonneg _).trans (sine_le ω member))
  calc ∫ ω in event, factor ω * Real.exp (slope ω * noise time ω) ∂μ
      ≤ ∫ ω in event, (factor ω * Real.cosh (slope ω * bound) +
          factor ω * (Real.sinh (slope ω * bound) / bound) * noise time ω) ∂μ := by
        refine integral_mono_of_nonneg (.of_forall fun ω => mul_nonneg (nonneg ω)
          (Real.exp_pos _).le) (cosine_integrable.add sine_integrable) (.of_forall fun ω => ?_)
        refine (mul_le_mul_of_nonneg_left (exp_mul_le_chord positive (fresh.abs_le time ω))
          (nonneg ω)).trans_eq ?_
        ring
    _ = ∫ ω in event, factor ω * Real.cosh (slope ω * bound) ∂μ := by
        rw [integral_add cosine_integrable sine_integrable,
          fresh.setIntegral_mul decided sine sine_le, add_zero]
    _ ≤ ∫ ω in event, factor ω * Real.exp ((slope ω * bound) ^ 2 / 2) ∂μ := by
        refine setIntegral_mono_on cosine_integrable (integrableOn_of_abs_le
          (fixed_wide.mul ((Real.continuous_exp.comp ((continuous_pow 2).div_const 2)
            ).comp_stronglyMeasurable (slope_wide.mul_const bound))) wide
          (most := most * Real.exp ((steepest * bound) ^ 2 / 2)) fun ω member => ?_) wide
          fun ω _ => mul_le_mul_of_nonneg_left (Real.cosh_le_exp_half_sq _) (nonneg ω)
        rw [abs_mul, Real.abs_exp]
        refine mul_le_mul (small ω member) (Real.exp_le_exp.2 ?_) (Real.exp_pos _).le
          ((abs_nonneg _).trans (small ω member))
        have squares := sq_le_sq.2 ((grows ω member bound own).trans (le_abs_self _))
        linarith

/-- **A bounded noise has a tail**: Hoeffding's lemma. -/
theorem hasTail : HasTail μ past bound noise :=
  fun _ _ _ _ _ _ decided fixed nonneg small slope_fixed slope_small =>
    fresh.setIntegral_mul_exp_le decided fixed small nonneg slope_fixed slope_small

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
