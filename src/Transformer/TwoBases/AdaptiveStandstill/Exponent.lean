module

public import Transformer.TwoBases.AdaptiveStandstill.RestRate

/-!
# The mean of an exponential of the square, while the place shrinks

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. Where every
update shrinks the place by a factor below `1`, the noise alone can carry it away. How seldom it
gets far is read from the mean of `exp (restRate * place ^ 2)`.

* `IsNoisyGrowth.mean_exp_next_le`: over the runs that stay, that mean never passes a ceiling that is
  at least `e`.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory ProbabilityTheory
open scoped ENNReal

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound tail finish shrink largest start : ℝ}
  {noise growth kick place : ℕ → Ω → ℝ}

namespace IsNoisyGrowth

variable (run : IsNoisyGrowth μ past bound noise growth kick place)

include run

/-- **The mean of the exponential of the square stays below the ceiling** for ever. -/
lemma mean_exp_next_le (tails : HasTail μ past tail noise) {ceiling : ℝ} (tail_pos : 0 < tail)
    (shrink_nonneg : 0 ≤ shrink) (shrink_lt : shrink < 1) (largest_pos : 0 < largest)
    (ceiling_ge : Real.exp 1 ≤ ceiling) {time : ℕ}
    (growth_le : ∀ ω ∈ stays place finish time, |growth time ω| ≤ shrink)
    (kick_le : ∀ ω ∈ stays place finish time, |kick time ω| ≤ largest)
    (before : ∫ ω in stays place finish time,
      Real.exp (restRate shrink largest tail * place time ω ^ 2) ∂μ ≤ ceiling) :
    ∫ ω in stays place finish time,
      Real.exp (restRate shrink largest tail * place (time + 1) ω ^ 2) ∂μ ≤ ceiling := by
  have moves : 0 < largest * tail := mul_pos largest_pos tail_pos
  have rate_pos := restRate_pos shrink_nonneg shrink_lt moves
  have wide := run.stays_measurable finish time
  have within := past.le time
  have unit : restRate shrink largest tail * (largest * tail) ^ 2 = (1 - shrink ^ 2) / 4 := by
    rw [restRate]
    generalize largest * tail = reach at moves
    field_simp
  set rate := restRate shrink largest tail with rate_eq
  have bend_le : ∀ ω ∈ stays place finish time,
      rate * (kick time ω * tail) ^ 2 ≤ (1 - shrink ^ 2) / 4 := fun ω member => by
    rw [← unit, ← sq_abs (kick time ω * tail), abs_mul, abs_of_pos tail_pos]
    have small := kick_le ω member
    gcongr
  have place_measurable : Measurable (place (time + 1)) :=
    ((run.place_known (time + 1)).mono (past.le _)).measurable
  have old_measurable := ((run.place_known time).mono within).measurable
  have growth_measurable := ((run.growth_known time).mono within).measurable
  have kick_measurable := ((run.kick_known time).mono within).measurable
  have old : IntegrableOn (fun ω => Real.exp (rate * place time ω ^ 2))
      (stays place finish time) μ :=
    integrableOn_of_abs_le (Real.continuous_exp.comp_stronglyMeasurable
      ((((run.place_known time).mono within).pow 2).const_mul rate)) wide
      (most := Real.exp (rate * finish ^ 2)) fun ω member => by
        rw [Real.abs_exp, Real.exp_le_exp, ← sq_abs]
        have small := (abs_lt_of_mem_stays member).le
        gcongr
  have mixed : IntegrableOn (fun ω => (1 + shrink ^ 2) / 2 * Real.exp (rate * place time ω ^ 2) +
      (1 - shrink ^ 2) / 2 * Real.exp 1) (stays place finish time) μ :=
    (old.const_mul _).add (integrable_const _)
  have shrink_sq : shrink ^ 2 ≤ 1 := by nlinarith
  have mixed_nonneg : ∀ ω, 0 ≤ (1 + shrink ^ 2) / 2 * Real.exp (rate * place time ω ^ 2) +
      (1 - shrink ^ 2) / 2 * Real.exp 1 := fun ω => by
    have part : 0 ≤ 1 - shrink ^ 2 := by linarith
    positivity
  -- The square is a mean over a normal draw, and for each draw the noise has a tail.
  have step : ∫⁻ ω in stays place finish time,
        ENNReal.ofReal (Real.exp (rate * place (time + 1) ω ^ 2)) ∂μ ≤
      ENNReal.ofReal (∫ ω in stays place finish time, ((1 + shrink ^ 2) / 2 *
        Real.exp (rate * place time ω ^ 2) + (1 - shrink ^ 2) / 2 * Real.exp 1) ∂μ) := by
    calc ∫⁻ ω in stays place finish time,
          ENNReal.ofReal (Real.exp (rate * place (time + 1) ω ^ 2)) ∂μ
        = ∫⁻ ω in stays place finish time, ∫⁻ draw, ENNReal.ofReal
            (Real.exp (√(2 * rate) * place (time + 1) ω * draw)) ∂gaussianReal 0 1 ∂μ :=
          lintegral_congr fun ω => ofReal_exp_sq rate_pos.le _
      _ = ∫⁻ draw, ∫⁻ ω in stays place finish time, ENNReal.ofReal
            (Real.exp (√(2 * rate) * place (time + 1) ω * draw)) ∂μ ∂gaussianReal 0 1 :=
          lintegral_lintegral_swap (by fun_prop)
      _ ≤ ∫⁻ draw, ∫⁻ ω in stays place finish time, ENNReal.ofReal (Real.exp (√(2 * rate) *
            (growth time ω * place time ω) * draw + rate * (kick time ω * tail) ^ 2 * draw ^ 2))
              ∂μ ∂gaussianReal 0 1 :=
          lintegral_mono fun draw =>
            run.lintegral_exp_next_le tails rate_pos.le draw growth_le kick_le
      _ = ∫⁻ ω in stays place finish time, ∫⁻ draw, ENNReal.ofReal (Real.exp (√(2 * rate) *
            (growth time ω * place time ω) * draw + rate * (kick time ω * tail) ^ 2 * draw ^ 2))
              ∂gaussianReal 0 1 ∂μ :=
          lintegral_lintegral_swap (by fun_prop)
      _ ≤ ∫⁻ ω in stays place finish time, ENNReal.ofReal ((1 + shrink ^ 2) / 2 *
            Real.exp (rate * place time ω ^ 2) + (1 - shrink ^ 2) / 2 * Real.exp 1) ∂μ := by
          refine setLIntegral_mono' wide fun ω member => ?_
          rw [lintegral_exp_quadratic _ (by nlinarith [bend_le ω member, sq_nonneg shrink])]
          exact ENNReal.ofReal_le_ofReal (exp_next_le shrink_nonneg shrink_lt rate_pos.le
            (growth_le ω member) (bend_le ω member))
      _ = _ := (ofReal_integral_eq_lintegral_ofReal mixed (.of_forall mixed_nonneg)).symm
  have ceiling_pos : 0 < ceiling := (Real.exp_pos 1).trans_le ceiling_ge
  have mean : ∫ ω in stays place finish time, ((1 + shrink ^ 2) / 2 *
      Real.exp (rate * place time ω ^ 2) + (1 - shrink ^ 2) / 2 * Real.exp 1) ∂μ ≤ ceiling := by
    rw [integral_add (old.const_mul _) (integrable_const _), integral_const_mul,
      setIntegral_const, smul_eq_mul]
    have part : 0 ≤ (1 - shrink ^ 2) / 2 := by linarith
    have share := mul_le_of_le_one_left (mul_nonneg part (Real.exp_pos 1).le)
      (measureReal_le_one (μ := μ) (s := stays place finish time))
    have first := mul_le_mul_of_nonneg_left before (by positivity : 0 ≤ (1 + shrink ^ 2) / 2)
    have second := mul_le_mul_of_nonneg_left ceiling_ge part
    linarith
  rw [integral_eq_lintegral_of_nonneg_ae (.of_forall fun ω => (Real.exp_pos _).le)
    (by fun_prop)]
  exact (ENNReal.toReal_mono ENNReal.ofReal_ne_top step).trans
    ((ENNReal.toReal_ofReal (integral_nonneg mixed_nonneg)).le.trans mean)

end IsNoisyGrowth

end Transformer.TwoBases.AdaptiveStandstill
