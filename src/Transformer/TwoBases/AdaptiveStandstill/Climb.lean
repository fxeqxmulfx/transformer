module

public import Transformer.TwoBases.AdaptiveStandstill.Continuous
public import Transformer.TwoBases.AdaptiveStandstill.Defs
public import Transformer.TwoBases.AdaptiveStandstill.Rise
public import Transformer.TwoBases.AdaptiveStandstill.Tails

/-!
# The mean of the potential climbs

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. A place whose
square grows by at least `excess` of itself an update, and that is kicked by noise, has a potential
(`Potential`) whose mean rises at a steady rate.

* `IsNoisyGrowth.rise_of_stays`: over the runs that stay, an update raises the mean of the potential
  by `7 / 8 * excess` for each of them.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound flatness finish largest excess : ℝ}
  {noise growth kick place : ℕ → Ω → ℝ} {time : ℕ}

namespace IsNoisyGrowth

variable (run : IsNoisyGrowth μ past bound noise growth kick place)

include run

/-- **One update raises the mean of the potential** of the runs that have stayed by `7 / 8` of the
excess for each of them. -/
lemma rise_of_stays (excess_pos : 0 < excess) (largest_pos : 0 < largest)
    (flat : HasFlatness μ past flatness noise)
    (flatness_nonneg : 0 ≤ flatness) (calm : excess * flatness ≤ 1 / 200)
    (excess_le : ∀ ω ∈ stays place finish time, excess ≤ growth time ω ^ 2 - 1)
    (growth_le : ∀ ω ∈ stays place finish time, growth time ω ^ 2 - 1 ≤ 1 / 200)
    (kick_le : ∀ ω ∈ stays place finish time, kick time ω ^ 2 ≤ largest ^ 2)
    (le_kick : ∀ ω ∈ stays place finish time, largest ^ 2 ≤ 2 * kick time ω ^ 2) :
    IntegrableOn (fun ω => potential (5 * largest ^ 2 / excess) (place time ω))
      (stays place finish time) μ ∧
    IntegrableOn (fun ω => potential (5 * largest ^ 2 / excess) (place (time + 1) ω))
      (stays place finish time) μ ∧
    ∫ ω in stays place finish time, potential (5 * largest ^ 2 / excess) (place time ω) ∂μ +
        7 / 8 * excess * μ.real (stays place finish time) ≤
      ∫ ω in stays place finish time, potential (5 * largest ^ 2 / excess) (place (time + 1) ω) ∂μ := by
  have seed_pos : 0 < 5 * largest ^ 2 / excess := by positivity
  set seed := 5 * largest ^ 2 / excess with seed_eq
  have decided := run.stays_known finish time
  have wide := run.stays_measurable finish time
  have within := past.le time
  -- The three numbers of an update are in a box.
  have growth_abs : ∀ ω ∈ stays place finish time, |growth time ω| ≤ 2 := fun ω member =>
    abs_le_of_sq_le_sq (by linarith [growth_le ω member]) zero_le_two
  have kick_abs : ∀ ω ∈ stays place finish time, |kick time ω| ≤ largest := fun ω member =>
    abs_le_of_sq_le_sq (kick_le ω member) largest_pos.le
  have three_known : StronglyMeasurable[past time]
      fun ω => (place time ω, growth time ω, kick time ω) :=
    (run.place_known time).prodMk ((run.growth_known time).prodMk (run.kick_known time))
  set radius := max finish (max 2 largest) with radius_eq
  have bounded : ∀ {function : ℝ × ℝ × ℝ → ℝ}, Continuous function → ∃ most,
      ∀ ω ∈ stays place finish time,
        |function (place time ω, growth time ω, kick time ω)| ≤ most := fun continuous => by
    obtain ⟨most, small⟩ := exists_abs_le_of_continuous continuous radius
    exact ⟨most, fun ω member => small _ _ _
      ((abs_lt_of_mem_stays member).le.trans (le_max_left _ _))
      ((growth_abs ω member).trans ((le_max_left _ _).trans (le_max_right _ _)))
      ((kick_abs ω member).trans ((le_max_right _ _).trans (le_max_right _ _)))⟩
  obtain ⟨most_still, still_le⟩ := bounded (continuous_stillPart seed_pos)
  obtain ⟨most_draw, draw_le⟩ := bounded (continuous_drawPart seed_pos)
  obtain ⟨most_square, square_le⟩ := bounded (continuous_squarePart seed_pos)
  obtain ⟨most_fourth, fourth_le⟩ := bounded (continuous_fourthPart seed_pos)
  obtain ⟨most_old, old_le⟩ := bounded ((continuous_potential seed_pos).comp continuous_fst)
  have still_known := (continuous_stillPart seed_pos).comp_stronglyMeasurable three_known
  have draw_known := (continuous_drawPart seed_pos).comp_stronglyMeasurable three_known
  have square_known := (continuous_squarePart seed_pos).comp_stronglyMeasurable
    three_known
  have fourth_known := (continuous_fourthPart seed_pos).comp_stronglyMeasurable three_known
  have old := integrableOn_of_abs_le (μ := μ) ((continuous_potential seed_pos).comp_stronglyMeasurable
    ((run.place_known time).mono within)) wide old_le
  have still := integrableOn_of_abs_le (μ := μ) (still_known.mono within) wide still_le
  have square := integrableOn_of_abs_le (μ := μ) (square_known.mono within) wide square_le
  have noise_measurable := run.fresh.measurable time
  have draw_noise : IntegrableOn (fun ω => drawPart seed (growth time ω) (kick time ω)
      (place time ω) * noise time ω) (stays place finish time) μ :=
    integrableOn_of_abs_le ((draw_known.mono within).mul noise_measurable) wide
      (most := most_draw * bound) fun ω member => by
        rw [abs_mul]
        exact mul_le_mul (draw_le ω member) (run.fresh.abs_le time ω) (abs_nonneg _)
          ((abs_nonneg _).trans (draw_le ω member))
  have square_noise : IntegrableOn (fun ω => squarePart seed (growth time ω) (kick time ω)
      (place time ω) * noise time ω ^ 2) (stays place finish time) μ :=
    integrableOn_of_abs_le ((square_known.mono within).mul (noise_measurable.pow 2)) wide
      (most := most_square * bound ^ 2) fun ω member => by
        rw [abs_mul, abs_of_nonneg (sq_nonneg (noise time ω))]
        exact mul_le_mul (square_le ω member) (run.fresh.sq_le time ω) (sq_nonneg _)
          ((abs_nonneg _).trans (square_le ω member))
  have fourth := integrableOn_of_abs_le (μ := μ) (fourth_known.mono within) wide fourth_le
  have fourth_noise : IntegrableOn (fun ω => fourthPart seed (growth time ω) (kick time ω)
      (place time ω) * noise time ω ^ 4) (stays place finish time) μ :=
    integrableOn_of_abs_le ((fourth_known.mono within).mul (noise_measurable.pow 4)) wide
      (most := most_fourth * bound ^ 4) fun ω member => by
        rw [abs_mul, abs_pow]
        exact mul_le_mul (fourth_le ω member) (pow_le_pow_left₀ (abs_nonneg _)
          (run.fresh.abs_le time ω) 4) (by positivity) ((abs_nonneg _).trans (fourth_le ω member))
  have new : IntegrableOn (fun ω => potential seed (place (time + 1) ω))
      (stays place finish time) μ := by
    obtain ⟨most, small⟩ := exists_abs_le_of_continuous
      ((continuous_potential seed_pos).comp continuous_fst) (2 * finish + largest * bound)
    refine integrableOn_of_abs_le ((continuous_potential seed_pos).comp_stronglyMeasurable
      ((run.place_known (time + 1)).mono (past.le _))) wide (most := most) fun ω member => ?_
    have moved : |place (time + 1) ω| ≤ 2 * finish + largest * bound := by
      rw [run.step]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_mul]
      exact add_le_add (mul_le_mul (growth_abs ω member) (abs_lt_of_mem_stays member).le
        (abs_nonneg _) zero_le_two) (mul_le_mul (kick_abs ω member) (run.fresh.abs_le time ω)
          (abs_nonneg _) largest_pos.le)
    exact small _ _ _ moved moved moved
  have sum₁ := old.add still
  have sum₂ := sum₁.add draw_noise
  refine ⟨old, new, ?_⟩
  calc ∫ ω in stays place finish time, potential seed (place time ω) ∂μ +
        7 / 8 * excess * μ.real (stays place finish time)
      = ∫ ω in stays place finish time, (potential seed (place time ω) + 7 / 8 * excess) ∂μ := by
        rw [integral_add old (integrable_const _), setIntegral_const, smul_eq_mul,
          mul_comm (μ.real _)]
    _ ≤ ∫ ω in stays place finish time, (potential seed (place time ω) +
          stillPart seed (growth time ω) (place time ω) +
            squarePart seed (growth time ω) (kick time ω) (place time ω) -
              flatness * fourthPart seed (growth time ω) (kick time ω) (place time ω)) ∂μ := by
        refine setIntegral_mono_on (old.add (integrable_const _))
          ((sum₁.add square).sub (fourth.const_mul flatness)) wide fun ω member => ?_
        have rise := rise_ge excess_pos largest_pos flatness_nonneg (excess_le ω member)
          (growth_le ω member) (kick_le ω member) (le_kick ω member) calm (place := place time ω)
        rw [← seed_eq] at rise
        linarith
    _ ≤ ∫ ω in stays place finish time, (potential seed (place time ω) +
          stillPart seed (growth time ω) (place time ω) +
            drawPart seed (growth time ω) (kick time ω) (place time ω) * noise time ω +
              squarePart seed (growth time ω) (kick time ω) (place time ω) * noise time ω ^ 2 -
                fourthPart seed (growth time ω) (kick time ω) (place time ω) *
                  noise time ω ^ 4) ∂μ := by
        have mean := run.fresh.setIntegral_mul decided draw_known draw_le
        have mean_square := run.fresh.setIntegral_mul_sq decided square_known square_le
        have mean_fourth := flat time _ _ _ decided fourth_known
          (fun ω => fourthPart_nonneg seed_pos _ _ _) fourth_le
        have left := integral_sub (sum₁.add square) (fourth.const_mul flatness)
        have right := integral_sub (sum₂.add square_noise) fourth_noise
        have left_sum := integral_add sum₁ square
        have right_sum := integral_add sum₂ square_noise
        have middle := integral_add sum₁ draw_noise
        simp only [Pi.add_apply] at left right left_sum right_sum middle
        rw [left, right, left_sum, right_sum, middle, integral_const_mul]
        simp only at mean mean_square mean_fourth
        rw [mean, mean_square, add_zero]
        linarith
    _ ≤ ∫ ω in stays place finish time, potential seed (place (time + 1) ω) ∂μ := by
        refine setIntegral_mono_on ((sum₂.add square_noise).sub fourth_noise) new wide
          fun ω member => ?_
        rw [run.step]
        exact potential_next_ge seed_pos (by linarith [excess_le ω member])

end IsNoisyGrowth

end Transformer.TwoBases.AdaptiveStandstill
