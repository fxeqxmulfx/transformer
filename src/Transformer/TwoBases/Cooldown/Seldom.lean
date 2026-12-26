module

public import Transformer.TwoBases.Cooldown.Bowl

/-!
# How seldom AdamW near a minimum is far from it

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The chance of a wrong answer*. A
triple with the margin `margin` at the minimum is answered wrong only if the weights are as far away as
`margin`, along the direction in which its margin changes.

* `mean_cosh_le_of_growth`: the mean of `cosh (slope * place)` is at most that of a normal draw whose
  variance is `meanSquare`, for the weakest pull and the largest kick times the tail of the noise.
* `IsBowlRun.far_le`: so the chance to be `margin` away is at most
  `2 * exp (- margin ^ 2 / (2 * meanSquare))`, with a `meanSquare` that begins at the
  square of the farthest start.

This is a bound from above, and for noise whose tail is no heavier than that of a normal draw. The
margins of a recorded network, taken together, have a heavier tail than that (the source). `Normal` has
the chance itself, from both sides, for normal draws.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open MeasureTheory AdaptiveStandstill

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound start limit tail : ℝ} {noise growth kick place : ℕ → Ω → ℝ}

/-- **The mean of a hyperbolic cosine** of a noisy place, for factors between `0` and
`1 - rate * lowPull` and kicks of at most `rate * highKick`. The tail of the noise is asked for only for
the slopes that occur. -/
theorem mean_cosh_le_of_growth (run : IsNoisyGrowth μ past bound noise growth kick place)
    (tails : HasTail μ past limit tail noise) (start_le : ∀ ω, |place 0 ω| ≤ start) {rate : ℕ → ℝ}
    {lowPull highKick : ℝ} (rate_nonneg : ∀ time, 0 ≤ rate time) (lowPull_nonneg : 0 ≤ lowPull)
    (highKick_nonneg : 0 ≤ highKick)
    (growth_le : ∀ time ω, |growth time ω| ≤ 1 - rate time * lowPull)
    (kick_le : ∀ time ω, |kick time ω| ≤ rate time * highKick) (time : ℕ) {slope : ℝ}
    (slope_nonneg : 0 ≤ slope) (slope_le : ∀ time, slope * (rate time * highKick) ≤ limit) :
    ∫ ω, Real.cosh (slope * place time ω) ∂μ ≤
      Real.exp (slope ^ 2 * meanSquare rate lowPull (highKick * tail) (start ^ 2) time / 2) := by
  induction time generalizing slope with
  | zero =>
    have each : ∀ ω, Real.cosh (slope * place 0 ω) ≤ Real.exp (slope ^ 2 * start ^ 2 / 2) := fun ω => by
      refine (Real.cosh_le_exp_half_sq _).trans (Real.exp_le_exp.2 ?_)
      have := pow_le_pow_left₀ (abs_nonneg _) (start_le ω) 2
      rw [sq_abs] at this
      rw [mul_pow]
      gcongr
    refine (integral_mono_of_nonneg (.of_forall fun ω => (Real.cosh_pos _).le) (integrable_const _)
      (.of_forall each)).trans_eq ?_
    rw [integral_const, probReal_univ, one_smul]
    rfl
  | succ time before =>
    obtain ⟨most, whole⟩ := exists_bound run start_le growth_le kick_le time
    have next := (run.setIntegral_cosh_next_le (finish := most) (time := time) tails slope_nonneg
      (slope_le time) (fun ω _ => growth_le time ω) fun ω _ => kick_le time ω).2
    rw [whole, setIntegral_univ, setIntegral_univ] at next
    obtain ⟨ω⟩ := nonempty_of_isProbabilityMeasure μ
    have shrink_nonneg : 0 ≤ 1 - rate time * lowPull := (abs_nonneg _).trans (growth_le time ω)
    have shrink_le : 1 - rate time * lowPull ≤ 1 :=
      sub_le_self _ (mul_nonneg (rate_nonneg time) lowPull_nonneg)
    have smaller := before (slope := slope * (1 - rate time * lowPull))
      (mul_nonneg slope_nonneg shrink_nonneg) fun other => (mul_le_mul_of_nonneg_right
        (mul_le_of_le_one_right slope_nonneg shrink_le)
        (mul_nonneg (rate_nonneg other) highKick_nonneg)).trans (slope_le other)
    refine (next.trans (mul_le_mul_of_nonneg_left smaller (Real.exp_pos _).le)).trans_eq ?_
    rw [← Real.exp_add, meanSquare]
    congr 1
    ring

/-- From the mean of a hyperbolic cosine to the chance to be far away. -/
lemma measure_far_le {spot : Ω → ℝ} {spread margin : ℝ}
    (spread_pos : 0 < spread) (margin_nonneg : 0 ≤ margin)
    (integrable : Integrable (fun ω => Real.cosh (margin / spread * spot ω)) μ)
    (mean : ∫ ω, Real.cosh (margin / spread * spot ω) ∂μ ≤
      Real.exp ((margin / spread) ^ 2 * spread / 2)) :
    μ.real {ω | margin ≤ |spot ω|} ≤ 2 * Real.exp (-margin ^ 2 / (2 * spread)) := by
  have level_pos := Real.exp_pos (margin / spread * margin)
  have inside : ∀ ω ∈ {ω | margin ≤ |spot ω|},
      Real.exp (margin / spread * margin) / 2 ≤ Real.cosh (margin / spread * spot ω) := fun ω far => by
    have product : margin / spread * margin ≤ |margin / spread * spot ω| := by
      rw [abs_mul, abs_of_nonneg (by positivity)]
      exact mul_le_mul_of_nonneg_left far (by positivity)
    rw [← Real.cosh_abs, Real.cosh_eq]
    linarith [Real.exp_le_exp.2 product, Real.exp_pos (-|margin / spread * spot ω|)]
  have markov := mul_meas_ge_le_integral_of_nonneg (μ := μ)
    (.of_forall fun ω => (Real.cosh_pos (margin / spread * spot ω)).le) integrable
    (Real.exp (margin / spread * margin) / 2)
  have subset : μ.real {ω | margin ≤ |spot ω|} ≤
      μ.real {ω | Real.exp (margin / spread * margin) / 2 ≤ Real.cosh (margin / spread * spot ω)} :=
    measureReal_mono inside (measure_ne_top _ _)
  have bounded := (mul_le_mul_of_nonneg_left subset (by positivity)).trans (markov.trans mean)
  have form : 2 * Real.exp (-margin ^ 2 / (2 * spread)) * (Real.exp (margin / spread * margin) / 2) =
      Real.exp ((margin / spread) ^ 2 * spread / 2) := by
    rw [mul_right_comm, mul_div_cancel₀ _ two_ne_zero, ← Real.exp_add]
    congr 1
    field_simp
    ring
  rw [← form, mul_comm (Real.exp _ / 2)] at bounded
  exact le_of_mul_le_mul_right bounded (by positivity)

namespace IsBowlRun

variable {rate : ℕ → ℝ} {decay spread : ℝ} {batch : ℕ} {bend root : ℕ → Ω → ℝ}
  (run : IsBowlRun μ past bound noise rate decay spread batch bend root place)

include run

/-- **AdamW near a minimum is seldom far from it.** `lowPull` is a pull that `decay + bend / root` has
at least, `highKick` a kick that `spread / √batch / root` has at most, and `meanSquare` the number of
`Spread` for both, with the tail of the noise. It begins at `start ^ 2`, where `start` is a distance that no
start exceeds, and not at the mean square of the start; `Start` says how much of that is left. As the
rate falls this number falls with it, and the bound goes down as its inverse in the exponent. The last
hypothesis is needed only for a `limit` of the tail that is finite: `IsFreshNoise.hasTail` has none. -/
theorem far_le (tails : HasTail μ past limit tail noise) {lowPull highPull highKick margin : ℝ}
    (start_le : ∀ ω, |place 0 ω| ≤ start) (rate_nonneg : ∀ time, 0 ≤ rate time)
    (no_overshoot : ∀ time, rate time * highPull ≤ 1) (lowPull_nonneg : 0 ≤ lowPull)
    (pull_mem : ∀ time ω, lowPull ≤ decay + bend time ω / root time ω ∧
      decay + bend time ω / root time ω ≤ highPull)
    (kick_le : ∀ time ω, |spread / √batch / root time ω| ≤ highKick) (margin_nonneg : 0 ≤ margin)
    (time : ℕ) (positive : 0 < meanSquare rate lowPull (highKick * tail) (start ^ 2) time)
    (gentle : ∀ other, margin / meanSquare rate lowPull (highKick * tail) (start ^ 2) time *
      (rate other * highKick) ≤ limit) :
    μ.real {ω | margin ≤ |place time ω|} ≤
      2 * Real.exp (-margin ^ 2 / (2 * meanSquare rate lowPull (highKick * tail) (start ^ 2) time)) := by
  have grown := run.isNoisyGrowth
  have growth_le : ∀ time ω, |1 - rate time * (decay + bend time ω / root time ω)| ≤
      1 - rate time * lowPull := fun time ω => by
    have low := mul_le_mul_of_nonneg_left (pull_mem time ω).1 (rate_nonneg time)
    have high := mul_le_mul_of_nonneg_left (pull_mem time ω).2 (rate_nonneg time)
    rw [abs_of_nonneg (by linarith [no_overshoot time])]
    linarith
  have pushed : ∀ time ω, |-(rate time * (spread / √batch / root time ω))| ≤ rate time * highKick :=
    fun time ω => by
      rw [abs_neg, abs_mul, abs_of_nonneg (rate_nonneg time)]
      exact mul_le_mul_of_nonneg_left (kick_le time ω) (rate_nonneg time)
  obtain ⟨ω⟩ := nonempty_of_isProbabilityMeasure μ
  have highKick_nonneg : 0 ≤ highKick := (abs_nonneg _).trans (kick_le 0 ω)
  have known := ((grown.place_known time).mono (past.le time))
  obtain ⟨most, whole⟩ := exists_bound grown start_le growth_le pushed time
  refine measure_far_le positive margin_nonneg ?_
    (mean_cosh_le_of_growth grown tails start_le rate_nonneg lowPull_nonneg highKick_nonneg growth_le
      pushed time (by positivity) gentle)
  set slope := margin / meanSquare rate lowPull (highKick * tail) (start ^ 2) time
  refine Integrable.of_bound (Real.continuous_cosh.comp_stronglyMeasurable
    (known.const_mul slope)).aestronglyMeasurable (Real.cosh (slope * most)) (.of_forall fun ω => ?_)
  have small := abs_lt_of_mem_stays (whole ▸ Set.mem_univ ω : ω ∈ stays place most time)
  rw [Real.norm_eq_abs, abs_of_pos (Real.cosh_pos _), Real.cosh_le_cosh, abs_mul, abs_mul slope]
  exact mul_le_mul_of_nonneg_left (small.le.trans (le_abs_self _)) (abs_nonneg _)

end IsBowlRun

end Transformer.TwoBases.Cooldown
