module

public import Transformer.TwoBases.AdaptiveStandstill.NextCosine
public import Transformer.TwoBases.Cooldown.Spread

/-!
# AdamW near a minimum, with the noise of the batches

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The model*. `place` is the distance
from the minimum along one direction. The batch of an update gives there the slope
`bend * place + spread / √batch * noise`. AdamW divides it by `root`, the root of its second moment,
and adds the decay (`IsBowlRun`).

* The loss is a bowl that need not be a parabola: `bend` is its slope over the distance, and may be
  any number of the past.
* The noise is any that is fresh and bounded (`AdaptiveStandstill.IsFreshNoise`), and `root` may swing
  as the past decides.

**What is put in by hand**: the minimum does not move, though with a decay the place where the pulls
balance moves with the root. The root is fixed before the batch is drawn, where that of AdamW holds the
slope of the update itself with the share `1 - β₂`. There is no momentum.

* `IsBowlRun.mean_sq_mem`: **the mean square of the distance is between two numbers of `Spread`**, that
  for the strongest pull and the smallest kick, and that for the weakest pull and the largest kick.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open MeasureTheory AdaptiveStandstill

variable {Ω : Type*} {space : MeasurableSpace Ω}

/-- AdamW along one direction near a minimum: `bend * place` is the slope of the loss, `root` what
AdamW divides by. Both are fixed by the past. The update `time + 1` has the rate `rate time`. -/
structure IsBowlRun (μ : Measure Ω) (past : Filtration ℕ space) (bound : ℝ) (noise : ℕ → Ω → ℝ)
    (rate : ℕ → ℝ) (decay spread : ℝ) (batch : ℕ) (bend root place : ℕ → Ω → ℝ) : Prop where
  fresh : IsFreshNoise μ past bound noise
  start_known : StronglyMeasurable[past 0] (place 0)
  bend_known : ∀ time, StronglyMeasurable[past time] (bend time)
  root_known : ∀ time, StronglyMeasurable[past time] (root time)
  step : ∀ time ω, place (time + 1) ω = place time ω - rate time * (decay * place time ω +
    (bend time ω * place time ω + spread / √batch * noise time ω) / root time ω)

variable {μ : Measure Ω} {past : Filtration ℕ space} {bound start : ℝ}
  {noise growth kick place : ℕ → Ω → ℝ}

/-- Factors and kicks that are bounded carry a bounded start to bounded places. -/
lemma exists_bound (run : IsNoisyGrowth μ past bound noise growth kick place)
    (start_le : ∀ ω, |place 0 ω| ≤ start) {steepest largest : ℕ → ℝ}
    (growth_le : ∀ time ω, |growth time ω| ≤ steepest time)
    (kick_le : ∀ time ω, |kick time ω| ≤ largest time) (time : ℕ) :
    ∃ most, stays place most time = Set.univ := by
  suffices bounded : ∃ most, ∀ ω, ∀ earlier ≤ time, |place earlier ω| < most from
    bounded.imp fun _ small => Set.eq_univ_of_forall small
  induction time with
  | zero =>
    refine ⟨start + 1, fun ω earlier before => ?_⟩
    rw [Nat.le_zero.1 before]
    linarith [start_le ω]
  | succ time previous =>
    obtain ⟨most, small⟩ := previous
    refine ⟨max most (steepest time * most + largest time * bound + 1), fun ω earlier before => ?_⟩
    rcases Nat.le_succ_iff.1 before with old | rfl
    · exact (small ω earlier old).trans_le (le_max_left _ _)
    · refine lt_of_le_of_lt ?_ ((lt_add_one _).trans_le (le_max_right _ _))
      rw [run.step]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_mul]
      exact add_le_add (mul_le_mul (growth_le time ω) (small ω time le_rfl).le (abs_nonneg _)
        ((abs_nonneg _).trans (growth_le time ω))) (mul_le_mul (kick_le time ω)
          (run.fresh.abs_le time ω) (abs_nonneg _) ((abs_nonneg _).trans (kick_le time ω)))

variable [IsProbabilityMeasure μ]

/-- **The mean square of a noisy place, from both sides**, for factors and kicks that stay between
those of two numbers of `Spread`. -/
theorem mean_sq_mem_of_growth (run : IsNoisyGrowth μ past bound noise growth kick place)
    (start_le : ∀ ω, |place 0 ω| ≤ start) {rate : ℕ → ℝ} {lowPull highPull lowKick highKick : ℝ}
    (rate_nonneg : ∀ time, 0 ≤ rate time) (no_overshoot : ∀ time, rate time * highPull ≤ 1)
    (lowKick_nonneg : 0 ≤ lowKick)
    (growth_mem : ∀ time ω, 1 - rate time * highPull ≤ growth time ω ∧
      growth time ω ≤ 1 - rate time * lowPull)
    (kick_mem : ∀ time ω, rate time * lowKick ≤ |kick time ω| ∧
      |kick time ω| ≤ rate time * highKick) (time : ℕ) :
    meanSquare rate highPull lowKick (∫ ω, place 0 ω ^ 2 ∂μ) time ≤ ∫ ω, place time ω ^ 2 ∂μ ∧
      ∫ ω, place time ω ^ 2 ∂μ ≤
        meanSquare rate lowPull highKick (∫ ω, place 0 ω ^ 2 ∂μ) time := by
  have growth_le : ∀ time ω, |growth time ω| ≤ 1 - rate time * lowPull := fun time ω => by
    obtain ⟨low, high⟩ := growth_mem time ω
    rwa [abs_of_nonneg (by linarith [no_overshoot time])]
  induction time with
  | zero => exact ⟨le_rfl, le_rfl⟩
  | succ time before =>
    obtain ⟨most, whole⟩ := exists_bound run start_le growth_le (fun time ω => (kick_mem time ω).2)
      time
    have small : ∀ ω, |place time ω| < most := fun ω =>
      abs_lt_of_mem_stays (whole ▸ Set.mem_univ ω : ω ∈ stays place most time)
    obtain ⟨mean, -, after⟩ := run.setIntegral_next_sq (finish := most) (time := time)
      (fun ω _ => growth_le time ω) fun ω _ => (kick_mem time ω).2
    rw [whole, setIntegral_univ, setIntegral_univ] at mean
    rw [whole, integrableOn_univ] at after
    have square : Integrable (fun ω => place time ω ^ 2) μ := Integrable.of_bound
      (((run.place_known time).mono (past.le time)).pow 2).aestronglyMeasurable (most ^ 2)
        (.of_forall fun ω => by
          rw [norm_pow]
          exact pow_le_pow_left₀ (norm_nonneg _) (small ω).le 2)
    -- What an update with one factor and one kick makes of the mean square.
    have steady : ∀ factor push : ℝ, ∫ ω, (factor ^ 2 * place time ω ^ 2 + push ^ 2) ∂μ =
        factor ^ 2 * ∫ ω, place time ω ^ 2 ∂μ + push ^ 2 := fun factor push => by
      rw [integral_add (square.const_mul _) (integrable_const _), integral_const_mul,
        integral_const, probReal_univ, one_smul]
    have integrable : ∀ factor push : ℝ,
        Integrable (fun ω => factor ^ 2 * place time ω ^ 2 + push ^ 2) μ :=
      fun factor push => (square.const_mul _).add (integrable_const _)
    rw [mean, meanSquare, meanSquare]
    constructor
    · refine le_trans (add_le_add_left (mul_le_mul_of_nonneg_left before.1 (sq_nonneg _)) _)
        ((steady _ _).symm.trans_le (integral_mono (integrable _ _) after fun ω => ?_))
      dsimp only
      rw [mul_pow (growth time ω), ← sq_abs (kick time ω)]
      exact add_le_add (mul_le_mul_of_nonneg_right (pow_le_pow_left₀
        (by linarith [no_overshoot time]) (growth_mem time ω).1 2) (sq_nonneg _))
        (pow_le_pow_left₀ (mul_nonneg (rate_nonneg time) lowKick_nonneg) (kick_mem time ω).1 2)
    · refine le_trans ((integral_mono after (integrable (1 - rate time * lowPull)
        (rate time * highKick)) fun ω => ?_).trans_eq (steady _ _))
        (add_le_add_left (mul_le_mul_of_nonneg_left before.2 (sq_nonneg _)) _)
      dsimp only
      rw [mul_pow (growth time ω), ← sq_abs (kick time ω), ← sq_abs (growth time ω)]
      exact add_le_add (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _)
        (growth_le time ω) 2) (sq_nonneg _)) (pow_le_pow_left₀ (abs_nonneg _)
          (kick_mem time ω).2 2)

namespace IsBowlRun

variable {rate : ℕ → ℝ} {decay spread : ℝ} {batch : ℕ} {bend root : ℕ → Ω → ℝ}
  (run : IsBowlRun μ past bound noise rate decay spread batch bend root place)

include run

omit [IsProbabilityMeasure μ] in
/-- A run near a minimum is a place that an update multiplies by a factor and kicks. -/
theorem isNoisyGrowth : IsNoisyGrowth μ past bound noise
    (fun time ω => 1 - rate time * (decay + bend time ω / root time ω))
    (fun time ω => -(rate time * (spread / √batch / root time ω))) place where
  fresh := run.fresh
  start_known := run.start_known
  growth_known time := ((((run.bend_known time).measurable.div
    (run.root_known time).measurable).const_add decay).const_mul (rate time)).const_sub 1
      |>.stronglyMeasurable
  kick_known time := (((measurable_const.div
    (run.root_known time).measurable).const_mul (rate time)).neg).stronglyMeasurable
  step time ω := by
    rw [run.step]
    ring

/-- **The mean square of the distance from the minimum, from both sides.** The pull of the slope and
of the decay is `decay + bend / root`, and the kick of the noise `spread / √batch / root`. The noise
need not be normal, and its draws need not be independent. The start is any bounded one. -/
theorem mean_sq_mem {lowPull highPull lowKick highKick : ℝ} (start_le : ∀ ω, |place 0 ω| ≤ start)
    (rate_nonneg : ∀ time, 0 ≤ rate time) (no_overshoot : ∀ time, rate time * highPull ≤ 1)
    (lowKick_nonneg : 0 ≤ lowKick)
    (pull_mem : ∀ time ω, lowPull ≤ decay + bend time ω / root time ω ∧
      decay + bend time ω / root time ω ≤ highPull)
    (kick_mem : ∀ time ω, lowKick ≤ spread / √batch / root time ω ∧
      spread / √batch / root time ω ≤ highKick) (time : ℕ) :
    meanSquare rate highPull lowKick (∫ ω, place 0 ω ^ 2 ∂μ) time ≤ ∫ ω, place time ω ^ 2 ∂μ ∧
      ∫ ω, place time ω ^ 2 ∂μ ≤
        meanSquare rate lowPull highKick (∫ ω, place 0 ω ^ 2 ∂μ) time := by
  refine mean_sq_mem_of_growth run.isNoisyGrowth start_le rate_nonneg no_overshoot lowKick_nonneg
    (fun time ω => ?_) (fun time ω => ?_) time
  · have low := mul_le_mul_of_nonneg_left (pull_mem time ω).1 (rate_nonneg time)
    have high := mul_le_mul_of_nonneg_left (pull_mem time ω).2 (rate_nonneg time)
    constructor <;> linarith
  · rw [abs_neg, abs_of_nonneg (mul_nonneg (rate_nonneg time)
      (lowKick_nonneg.trans (kick_mem time ω).1))]
    exact ⟨mul_le_mul_of_nonneg_left (kick_mem time ω).1 (rate_nonneg time),
      mul_le_mul_of_nonneg_left (kick_mem time ω).2 (rate_nonneg time)⟩

end IsBowlRun

end Transformer.TwoBases.Cooldown
