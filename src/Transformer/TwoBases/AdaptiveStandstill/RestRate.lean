module

public import Transformer.TwoBases.AdaptiveStandstill.Defs
public import Transformer.TwoBases.AdaptiveStandstill.GaussianSquare
public import Transformer.TwoBases.AdaptiveStandstill.Tails

/-!
# What a long way costs in the exponent

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. For a place
that every update shrinks and the noise moves.

* `restRate`: `(1 - shrink ^ 2) / (4 (kick · tail)²)`. Here `kick ^ 2 / (1 - shrink ^ 2)` is the mean
  square of the place at rest, so for a noise with the tail of a normal draw this is a quarter of its
  inverse.
* `IsNoisyGrowth.lintegral_exp_next_le`, `exp_next_le`: an update of the mean of
  `exp (restRate * place ^ 2)`, for one normal draw (`GaussianSquare`) and for the mean over it.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory ProbabilityTheory
open scoped ENNReal

/-- What a unit of the square of the place costs in the exponent, for a place that every update
shrinks by `shrink` and moves by at most `kick` times a noise of the tail `tail`. -/
noncomputable def restRate (shrink kick tail : ℝ) : ℝ := (1 - shrink ^ 2) / (4 * (kick * tail) ^ 2)

lemma restRate_pos {shrink kick tail : ℝ} (shrink_nonneg : 0 ≤ shrink) (shrink_lt : shrink < 1)
    (moves : 0 < kick * tail) : 0 < restRate shrink kick tail :=
  div_pos (by nlinarith) (by positivity)

/-- The mean over a normal draw of the exponential after an update is at most a mean of the
exponential before the update and of `e`. -/
lemma exp_next_le {shrink rate bend growth place : ℝ} (shrink_nonneg : 0 ≤ shrink)
    (shrink_lt : shrink < 1) (rate_nonneg : 0 ≤ rate) (growth_le : |growth| ≤ shrink)
    (bend_le : bend ≤ (1 - shrink ^ 2) / 4) :
    (√(1 - 2 * bend))⁻¹ *
        Real.exp ((√(2 * rate) * (growth * place)) ^ 2 / (2 * (1 - 2 * bend))) ≤
      (1 + shrink ^ 2) / 2 * Real.exp (rate * place ^ 2) + (1 - shrink ^ 2) / 2 * Real.exp 1 := by
  have shrink_sq : shrink ^ 2 < 1 := by nlinarith
  set weight := (1 + shrink ^ 2) / 2 with weight_eq
  have weight_ge : 1 / 2 ≤ weight := by nlinarith [sq_nonneg shrink]
  have weight_lt : weight < 1 := by linarith
  have rest_ge : weight ≤ 1 - 2 * bend := by linarith
  have rest_pos : 0 < 1 - 2 * bend := by linarith
  have first : (√(1 - 2 * bend))⁻¹ ≤ Real.exp (1 - weight) := by
    rw [← Real.sqrt_inv, Real.sqrt_le_left (Real.exp_pos _).le, ← Real.exp_natCast_mul]
    have line := Real.add_one_le_exp ((2 : ℕ) * (1 - weight))
    refine le_trans ?_ line
    rw [inv_le_iff_one_le_mul₀ rest_pos]
    push_cast
    nlinarith [mul_nonneg (by linarith : 0 ≤ 2 * weight - 1) (by linarith : 0 ≤ 1 - weight)]
  have second : (√(2 * rate) * (growth * place)) ^ 2 / (2 * (1 - 2 * bend)) ≤
      weight * (rate * place ^ 2) := by
    have growth_sq : growth ^ 2 ≤ shrink ^ 2 := by
      rw [← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) growth_le 2
    rw [mul_pow, Real.sq_sqrt (by positivity), div_le_iff₀ (by positivity)]
    have height : 0 ≤ rate * place ^ 2 := by positivity
    have factor : growth ^ 2 ≤ weight * (1 - 2 * bend) := by
      nlinarith [sq_nonneg (1 - shrink ^ 2)]
    nlinarith [mul_le_mul_of_nonneg_right factor height]
  calc (√(1 - 2 * bend))⁻¹ *
        Real.exp ((√(2 * rate) * (growth * place)) ^ 2 / (2 * (1 - 2 * bend)))
      ≤ Real.exp (1 - weight) * Real.exp (weight * (rate * place ^ 2)) :=
        mul_le_mul first (Real.exp_le_exp.2 second) (Real.exp_pos _).le (Real.exp_pos _).le
    _ = Real.exp (weight * (rate * place ^ 2) + (1 - weight) * 1) := by
        rw [← Real.exp_add]
        congr 1
        ring
    _ ≤ weight * Real.exp (rate * place ^ 2) + (1 - weight) * Real.exp 1 :=
        convexOn_exp.2 (Set.mem_univ _) (Set.mem_univ _) (by linarith) (by linarith) (by ring)
    _ = _ := by
        rw [weight_eq]
        ring

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound tail finish shrink largest start : ℝ}
  {noise growth kick place : ℕ → Ω → ℝ}

namespace IsNoisyGrowth

variable (run : IsNoisyGrowth μ past bound noise growth kick place)

include run

/-- For one normal draw: the mean over the noise of an exponential of the place after an update. -/
lemma lintegral_exp_next_le (tails : HasTail μ past tail noise) {time : ℕ} {rate : ℝ}
    (rate_nonneg : 0 ≤ rate) (draw : ℝ)
    (growth_le : ∀ ω ∈ stays place finish time, |growth time ω| ≤ shrink)
    (kick_le : ∀ ω ∈ stays place finish time, |kick time ω| ≤ largest) :
    ∫⁻ ω in stays place finish time,
        ENNReal.ofReal (Real.exp (√(2 * rate) * place (time + 1) ω * draw)) ∂μ ≤
      ∫⁻ ω in stays place finish time, ENNReal.ofReal (Real.exp (√(2 * rate) *
        (growth time ω * place time ω) * draw + rate * (kick time ω * tail) ^ 2 * draw ^ 2)) ∂μ := by
  have decided := run.stays_known finish time
  have wide := run.stays_measurable finish time
  have within := past.le time
  have moved_known := (run.growth_known time).mul (run.place_known time)
  have factor_known : StronglyMeasurable[past time]
      fun ω => Real.exp (√(2 * rate) * (growth time ω * place time ω) * draw) :=
    Real.continuous_exp.comp_stronglyMeasurable ((moved_known.const_mul _).mul_const draw)
  have slope_known : StronglyMeasurable[past time] fun ω => √(2 * rate) * kick time ω * draw :=
    ((run.kick_known time).const_mul _).mul_const draw
  have factor_le : ∀ ω ∈ stays place finish time,
      |Real.exp (√(2 * rate) * (growth time ω * place time ω) * draw)| ≤
        Real.exp (√(2 * rate) * (shrink * finish) * |draw|) := fun ω member => by
    rw [Real.abs_exp, Real.exp_le_exp]
    refine (le_abs_self _).trans ?_
    rw [abs_mul, abs_mul, abs_of_nonneg (Real.sqrt_nonneg _), abs_mul]
    have small := growth_le ω member
    have near := (abs_lt_of_mem_stays member).le
    have shrink_nonneg := (abs_nonneg _).trans small
    gcongr
  have slope_le : ∀ ω ∈ stays place finish time, |√(2 * rate) * kick time ω * draw| ≤
      √(2 * rate) * largest * |draw| := fun ω member => by
    rw [abs_mul, abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
    have small := kick_le ω member
    gcongr
  have bounded_exp : ∀ {slope : Ω → ℝ} {most : ℝ}, StronglyMeasurable slope →
      (∀ ω ∈ stays place finish time, |slope ω| ≤ most) →
      IntegrableOn (fun ω => Real.exp (√(2 * rate) * (growth time ω * place time ω) * draw) *
        Real.exp (slope ω)) (stays place finish time) μ := fun {slope most} measurable small =>
    integrableOn_of_abs_le ((factor_known.mono within).mul
      (Real.continuous_exp.comp_stronglyMeasurable measurable)) wide
        (most := Real.exp (√(2 * rate) * (shrink * finish) * |draw|) * Real.exp most)
          fun ω member => by
            rw [abs_mul]
            refine mul_le_mul (factor_le ω member) ?_ (abs_nonneg _) (Real.exp_pos _).le
            rw [Real.abs_exp, Real.exp_le_exp]
            exact (le_abs_self _).trans (small ω member)
  have noisy := bounded_exp (slope := fun ω => √(2 * rate) * kick time ω * draw * noise time ω)
    ((slope_known.mono within).mul (run.fresh.measurable time))
    (most := √(2 * rate) * largest * |draw| * bound) fun ω member => by
      rw [abs_mul]
      exact mul_le_mul (slope_le ω member) (run.fresh.abs_le time ω) (abs_nonneg _)
        ((abs_nonneg _).trans (slope_le ω member))
  have still := bounded_exp
    (slope := fun ω => (√(2 * rate) * kick time ω * draw * tail) ^ 2 / 2)
    (((continuous_pow 2).div_const 2).comp_stronglyMeasurable
      ((slope_known.mono within).mul_const tail))
    (most := (√(2 * rate) * largest * |draw| * |tail|) ^ 2 / 2) fun ω member => by
      rw [abs_div, abs_two, abs_pow, abs_mul]
      have small := slope_le ω member
      gcongr
  have mean := tails time _ _ _ _ _ decided factor_known (fun ω => (Real.exp_pos _).le) factor_le
    slope_known slope_le
  calc ∫⁻ ω in stays place finish time,
        ENNReal.ofReal (Real.exp (√(2 * rate) * place (time + 1) ω * draw)) ∂μ
      = ∫⁻ ω in stays place finish time,
          ENNReal.ofReal (Real.exp (√(2 * rate) * (growth time ω * place time ω) * draw) *
            Real.exp (√(2 * rate) * kick time ω * draw * noise time ω)) ∂μ := by
        refine lintegral_congr fun ω => ?_
        rw [run.step, ← Real.exp_add]
        congr 2
        ring
    _ ≤ ∫⁻ ω in stays place finish time,
          ENNReal.ofReal (Real.exp (√(2 * rate) * (growth time ω * place time ω) * draw) *
            Real.exp ((√(2 * rate) * kick time ω * draw * tail) ^ 2 / 2)) ∂μ := by
        rw [← ofReal_integral_eq_lintegral_ofReal noisy (.of_forall fun ω => by positivity),
          ← ofReal_integral_eq_lintegral_ofReal still (.of_forall fun ω => by positivity)]
        exact ENNReal.ofReal_le_ofReal mean
    _ = _ := by
        refine lintegral_congr fun ω => ?_
        rw [← Real.exp_add, mul_pow, mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
        congr 2
        ring

end IsNoisyGrowth

end Transformer.TwoBases.AdaptiveStandstill
