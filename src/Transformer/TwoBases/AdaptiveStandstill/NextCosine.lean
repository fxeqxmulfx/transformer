module

public import Transformer.TwoBases.AdaptiveStandstill.Defs
public import Transformer.TwoBases.AdaptiveStandstill.Tails

/-!
# The mean of a hyperbolic cosine of a noisy place

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. `Never` reads
how seldom the noise carries a place far from the mean of `cosh (slope * place)`.

* `IsNoisyGrowth.setIntegral_cosh_next_le`: an update by a factor of at most `shrink` and a kick of at
  most `largest` turns `slope` into `slope * shrink`, and adds the factor
  `exp ((slope * largest * tail) ^ 2 / 2)`.

The tail of the noise is asked for only for slopes of at most `slope * largest`.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound limit tail finish shrink largest slope : ℝ}
  {noise growth kick place : ℕ → Ω → ℝ} {time : ℕ}

namespace IsNoisyGrowth

variable (run : IsNoisyGrowth μ past bound noise growth kick place)

include run

/-- The mean of the hyperbolic cosine of the place after an update, over the runs that have stayed. -/
lemma setIntegral_cosh_next_le (tails : HasTail μ past limit tail noise) (slope_nonneg : 0 ≤ slope)
    (slope_le : slope * largest ≤ limit)
    (growth_le : ∀ ω ∈ stays place finish time, |growth time ω| ≤ shrink)
    (kick_le : ∀ ω ∈ stays place finish time, |kick time ω| ≤ largest) :
    IntegrableOn (fun ω => Real.cosh (slope * place (time + 1) ω)) (stays place finish time) μ ∧
    ∫ ω in stays place finish time, Real.cosh (slope * place (time + 1) ω) ∂μ ≤
      Real.exp ((slope * largest * tail) ^ 2 / 2) *
        ∫ ω in stays place finish time, Real.cosh (slope * shrink * place time ω) ∂μ := by
  have wide := run.stays_measurable finish time
  have within := past.le time
  have moved_known := (run.growth_known time).mul (run.place_known time)
  have moved : ∀ ω ∈ stays place finish time, |growth time ω * place time ω| ≤ shrink * finish :=
    fun ω member => by
      rw [abs_mul]
      exact mul_le_mul (growth_le ω member) (abs_lt_of_mem_stays member).le (abs_nonneg _)
        ((abs_nonneg _).trans (growth_le ω member))
  have reached : ∀ ω ∈ stays place finish time,
      |place (time + 1) ω| ≤ shrink * finish + largest * bound := fun ω member => by
    rw [run.step]
    refine (abs_add_le _ _).trans (add_le_add (moved ω member) ?_)
    rw [abs_mul]
    exact mul_le_mul (kick_le ω member) (run.fresh.abs_le time ω) (abs_nonneg _)
      ((abs_nonneg _).trans (kick_le ω member))
  -- An exponential of a bounded function is integrable.
  have integrable : ∀ {function : Ω → ℝ} {most : ℝ}, StronglyMeasurable function →
      (∀ ω ∈ stays place finish time, |function ω| ≤ most) →
        IntegrableOn (fun ω => Real.exp (function ω)) (stays place finish time) μ :=
    fun {function most} measurable small => integrableOn_of_abs_le (most := Real.exp most)
      (Real.continuous_exp.comp_stronglyMeasurable measurable) wide fun ω member => by
        rw [Real.abs_exp, Real.exp_le_exp]
        exact (le_abs_self _).trans (small ω member)
  -- The bound for one of the two exponentials.
  have side : ∀ sign : ℝ, |sign| = 1 →
      IntegrableOn (fun ω => Real.exp (sign * slope * place (time + 1) ω))
        (stays place finish time) μ ∧
      IntegrableOn (fun ω => Real.exp (sign * slope * (growth time ω * place time ω)))
        (stays place finish time) μ ∧
      ∫ ω in stays place finish time, Real.exp (sign * slope * place (time + 1) ω) ∂μ ≤
        Real.exp ((slope * largest * tail) ^ 2 / 2) * ∫ ω in stays place finish time,
          Real.exp (sign * slope * (growth time ω * place time ω)) ∂μ := fun sign unit => by
    have scaled : ∀ value : ℝ, |sign * slope * value| = slope * |value| := fun value => by
      rw [abs_mul, abs_mul, unit, one_mul, abs_of_nonneg slope_nonneg]
    have after := integrable (most := slope * (shrink * finish + largest * bound))
      (((run.place_known (time + 1)).mono (past.le _)).const_mul (sign * slope)) fun ω member => by
        rw [scaled]
        exact mul_le_mul_of_nonneg_left (reached ω member) slope_nonneg
    have small : ∀ ω ∈ stays place finish time,
        |sign * slope * (growth time ω * place time ω)| ≤ slope * (shrink * finish) :=
      fun ω member => by
        rw [scaled]
        exact mul_le_mul_of_nonneg_left (moved ω member) slope_nonneg
    have before := integrable ((moved_known.mono within).const_mul (sign * slope)) small
    refine ⟨after, before, ?_⟩
    have kicked : ∀ ω ∈ stays place finish time, |sign * slope * kick time ω| ≤ slope * largest :=
      fun ω member => by
        rw [scaled]
        exact mul_le_mul_of_nonneg_left (kick_le ω member) slope_nonneg
    have mean := tails time (stays place finish time)
      (fun ω => Real.exp (sign * slope * (growth time ω * place time ω)))
      (fun ω => sign * slope * kick time ω) (Real.exp (slope * (shrink * finish)))
      (run.stays_known finish time)
      (Real.continuous_exp.comp_stronglyMeasurable (moved_known.const_mul (sign * slope)))
      (fun ω => (Real.exp_pos _).le)
      (fun ω member => by
        rw [Real.abs_exp, Real.exp_le_exp]
        exact (le_abs_self _).trans (small ω member))
      ((run.kick_known time).const_mul (sign * slope))
      fun ω member => (kicked ω member).trans slope_le
    have form : ∀ ω, Real.exp (sign * slope * place (time + 1) ω) =
        Real.exp (sign * slope * (growth time ω * place time ω)) *
          Real.exp (sign * slope * kick time ω * noise time ω) := fun ω => by
      rw [run.step, ← Real.exp_add]
      congr 1
      ring
    simp only [form]
    refine mean.trans ?_
    rw [← integral_const_mul]
    refine integral_mono_of_nonneg (.of_forall fun ω => by positivity) (before.const_mul _)
      ((ae_restrict_iff' wide).2 (.of_forall fun ω member => ?_))
    dsimp only
    rw [mul_comm]
    refine mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 ?_) (Real.exp_pos _).le
    have squares := pow_le_pow_left₀ (abs_nonneg _) (kicked ω member) 2
    rw [sq_abs] at squares
    rw [mul_pow (_ * _) tail, mul_pow (_ * largest) tail]
    linarith [mul_le_mul_of_nonneg_right squares (sq_nonneg tail)]
  obtain ⟨up_after, up_before, up⟩ := side 1 (by norm_num)
  obtain ⟨down_after, down_before, down⟩ := side (-1) (by norm_num)
  have halves : ∀ value : ℝ, Real.cosh (slope * value) =
      (Real.exp (1 * slope * value) + Real.exp (-1 * slope * value)) / 2 := fun value => by
    rw [Real.cosh_eq]
    ring_nf
  have shrunk : ∀ ω ∈ stays place finish time, Real.cosh (slope * (growth time ω * place time ω)) ≤
      Real.cosh (slope * shrink * place time ω) := fun ω member => by
    have limited := growth_le ω member
    rw [Real.cosh_le_cosh, mul_assoc, abs_mul slope, abs_mul slope, abs_mul, abs_mul shrink]
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (limited.trans (le_abs_self _))
      (abs_nonneg _)) (abs_nonneg _)
  have still : IntegrableOn (fun ω => Real.cosh (slope * shrink * place time ω))
      (stays place finish time) μ :=
    integrableOn_of_abs_le (most := Real.cosh (slope * shrink * finish))
      (Real.continuous_cosh.comp_stronglyMeasurable
        (((run.place_known time).mono within).const_mul _)) wide fun ω member => by
        rw [abs_of_pos (Real.cosh_pos _), Real.cosh_le_cosh, abs_mul, abs_mul (slope * shrink)]
        exact mul_le_mul_of_nonneg_left ((abs_lt_of_mem_stays member).le.trans (le_abs_self _))
          (abs_nonneg _)
  have after : IntegrableOn (fun ω => Real.cosh (slope * place (time + 1) ω))
      (stays place finish time) μ := by
    simp only [halves]
    exact (up_after.add down_after).div_const 2
  refine ⟨after, ?_⟩
  calc ∫ ω in stays place finish time, Real.cosh (slope * place (time + 1) ω) ∂μ
      ≤ Real.exp ((slope * largest * tail) ^ 2 / 2) * ∫ ω in stays place finish time,
          Real.cosh (slope * (growth time ω * place time ω)) ∂μ := by
        simp only [halves, integral_div]
        rw [integral_add up_after down_after, integral_add up_before down_before]
        linarith
    _ ≤ _ := mul_le_mul_of_nonneg_left (integral_mono_of_nonneg
        (.of_forall fun ω => (Real.cosh_pos _).le) still
          ((ae_restrict_iff' wide).2 (.of_forall shrunk))) (Real.exp_pos _).le

end IsNoisyGrowth

end Transformer.TwoBases.AdaptiveStandstill
