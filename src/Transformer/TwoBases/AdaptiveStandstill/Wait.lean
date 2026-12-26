module

public import Transformer.TwoBases.AdaptiveStandstill.Defs
public import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# The least time to leave

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. A place that
grows by at most a factor an update and is kicked by noise needs a time that goes as the logarithm
of the way.

* `IsNoisyGrowth.left_le`: the probability to have left by an update is at most the factor to that
  power, times the mean square at the start over the square of `finish`, both with `seed` added.
  `seed` is what the noise alone gives.
* `IsNoisyGrowth.left_le_of_early`: so up to a logarithm it is at most `chance`.

The factor bounds the growth of the *square*. The bounds are asked for only while the run stays.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound finish gain seed : ℝ}
  {noise growth kick place : ℕ → Ω → ℝ}

namespace IsNoisyGrowth

variable (run : IsNoisyGrowth μ past bound noise growth kick place)

include run

/-- The mean of the square over the runs that stay, and the square of `finish` for each that has
left, grow by `gain` an update at most. -/
lemma mean_add_left_le (finish_pos : 0 < finish) (gain_ge : 1 ≤ gain) (seed_nonneg : 0 ≤ seed)
    (start_square : Integrable (fun ω => place 0 ω ^ 2) μ)
    (growth_le : ∀ time, ∀ ω ∈ stays place finish time, growth time ω ^ 2 ≤ gain)
    (kick_le : ∀ time, ∀ ω ∈ stays place finish time, kick time ω ^ 2 ≤ (gain - 1) * seed)
    (time : ℕ) :
    ∫ ω in stays place finish time, (place time ω ^ 2 + seed) ∂μ +
        (finish ^ 2 + seed) * μ.real (stays place finish time)ᶜ ≤
      gain ^ time * (∫ ω, place 0 ω ^ 2 ∂μ + seed) := by
  have constant : ∀ event, IntegrableOn (fun _ : Ω => seed) event μ :=
    fun event => integrable_const seed
  induction time with
  | zero =>
    have first := leave_step (μ := μ) (level := finish ^ 2 + seed)
      (value := fun ω => place 0 ω ^ 2 + seed) (Set.subset_univ (stays place finish 0))
      MeasurableSet.univ (run.stays_measurable finish 0)
      (start_square.add (integrable_const seed)).integrableOn fun ω member => by
        have large : finish ≤ |place 0 ω| := by
          by_contra! small
          exact member.2 fun earlier before => by rwa [Nat.le_zero.1 before]
        rw [← sq_abs (place 0 ω)]
        gcongr
    rw [setIntegral_univ, integral_add start_square (integrable_const _)] at first
    simpa using first
  | succ time previous =>
    have wide := run.stays_measurable finish time
    have small : ∀ ω ∈ stays place finish time, place time ω ^ 2 ≤ finish ^ 2 := fun ω member => by
      rw [← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) (abs_lt_of_mem_stays member).le 2
    obtain ⟨mean, integrable, moved⟩ := run.setIntegral_next_sq
      (fun ω member => Real.abs_le_sqrt (growth_le time ω member))
      (fun ω member => Real.abs_le_sqrt (kick_le time ω member))
    have before : IntegrableOn (fun ω => place time ω ^ 2) (stays place finish time) μ :=
      integrableOn_of_abs_le (factor := fun ω => place time ω ^ 2)
        (((run.place_known time).mono (past.le time)).pow 2) wide fun ω member => by
          rw [abs_of_nonneg (sq_nonneg _)]
          exact small ω member
    have leave := leave_step (level := finish ^ 2 + seed)
      (value := fun ω => place (time + 1) ω ^ 2 + seed) (stays_succ_subset place finish time) wide
      (run.stays_measurable finish (time + 1)) (integrable.add (constant _)) fun ω member => by
        have large := le_abs_of_mem_diff member
        rw [← sq_abs (place (time + 1) ω)]
        gcongr
    have grown : ∫ ω in stays place finish time, (place (time + 1) ω ^ 2 + seed) ∂μ ≤
        gain * ∫ ω in stays place finish time, (place time ω ^ 2 + seed) ∂μ := by
      rw [integral_add integrable (constant _), mean, ← integral_add moved (constant _),
        ← integral_const_mul]
      refine setIntegral_mono_on (moved.add (constant _)) ((before.add (constant _)).const_mul gain)
        wide fun ω member => ?_
      have factor := mul_le_mul_of_nonneg_right (growth_le time ω member) (sq_nonneg (place time ω))
      have kicked := kick_le time ω member
      linear_combination factor + kicked
    have left_nonneg : 0 ≤ (finish ^ 2 + seed) * μ.real (stays place finish time)ᶜ := by positivity
    calc _ ≤ _ := leave
      _ ≤ gain * (∫ ω in stays place finish time, (place time ω ^ 2 + seed) ∂μ +
          (finish ^ 2 + seed) * μ.real (stays place finish time)ᶜ) := by nlinarith
      _ ≤ gain * (gain ^ time * (∫ ω, place 0 ω ^ 2 ∂μ + seed)) :=
        mul_le_mul_of_nonneg_left previous (zero_le_one.trans gain_ge)
      _ = _ := by ring

/-- **The run leaves no sooner than a factor allows.** Let the square of the place grow by at most
`gain` an update, and the squares of the kicks be at most `(gain - 1) * seed`. Then the probability
that the run has left `finish` by an update is at most `gain ^ time` times
`(the mean square at the start + seed) / (finish ^ 2 + seed)`. -/
theorem left_le (finish_pos : 0 < finish) (gain_ge : 1 ≤ gain) (seed_nonneg : 0 ≤ seed)
    (start_square : Integrable (fun ω => place 0 ω ^ 2) μ)
    (growth_le : ∀ time, ∀ ω ∈ stays place finish time, growth time ω ^ 2 ≤ gain)
    (kick_le : ∀ time, ∀ ω ∈ stays place finish time, kick time ω ^ 2 ≤ (gain - 1) * seed)
    (time : ℕ) :
    μ.real (stays place finish time)ᶜ ≤
      gain ^ time * ((∫ ω, place 0 ω ^ 2 ∂μ + seed) / (finish ^ 2 + seed)) := by
  have all := run.mean_add_left_le finish_pos gain_ge seed_nonneg start_square growth_le kick_le time
  have nonneg : 0 ≤ ∫ ω in stays place finish time, (place time ω ^ 2 + seed) ∂μ :=
    integral_nonneg fun ω => add_nonneg (sq_nonneg _) seed_nonneg
  rw [← mul_div_assoc, le_div_iff₀ (by positivity)]
  linarith

/-- **So up to a logarithm the run has hardly left.** Before the time
`log (chance * (finish ^ 2 + seed) / (the mean square at the start + seed)) / log gain` the
probability to have left is at most `chance`. -/
theorem left_le_of_early {chance : ℝ} (finish_pos : 0 < finish) (gain_gt : 1 < gain)
    (seed_pos : 0 < seed) (chance_pos : 0 < chance)
    (start_square : Integrable (fun ω => place 0 ω ^ 2) μ)
    (growth_le : ∀ time, ∀ ω ∈ stays place finish time, growth time ω ^ 2 ≤ gain)
    (kick_le : ∀ time, ∀ ω ∈ stays place finish time, kick time ω ^ 2 ≤ (gain - 1) * seed)
    {time : ℕ} (early : time ≤ Real.log (chance * (finish ^ 2 + seed) /
      (∫ ω, place 0 ω ^ 2 ∂μ + seed)) / Real.log gain) :
    μ.real (stays place finish time)ᶜ ≤ chance := by
  have start_pos : 0 < ∫ ω, place 0 ω ^ 2 ∂μ + seed :=
    add_pos_of_nonneg_of_pos (integral_nonneg fun _ => sq_nonneg _) seed_pos
  have finish_sq : 0 < finish ^ 2 + seed := by positivity
  refine (run.left_le finish_pos gain_gt.le seed_pos.le start_square growth_le kick_le time).trans ?_
  have power : gain ^ time ≤ chance * (finish ^ 2 + seed) / (∫ ω, place 0 ω ^ 2 ∂μ + seed) := by
    rw [← Real.log_le_log_iff (by positivity) (by positivity), Real.log_pow]
    exact (le_div_iff₀ (Real.log_pos gain_gt)).1 early
  calc gain ^ time * ((∫ ω, place 0 ω ^ 2 ∂μ + seed) / (finish ^ 2 + seed))
      ≤ chance * (finish ^ 2 + seed) / (∫ ω, place 0 ω ^ 2 ∂μ + seed) *
          ((∫ ω, place 0 ω ^ 2 ∂μ + seed) / (finish ^ 2 + seed)) :=
        mul_le_mul_of_nonneg_right power (by positivity)
    _ = chance := by field_simp

end IsNoisyGrowth

end Transformer.TwoBases.AdaptiveStandstill
