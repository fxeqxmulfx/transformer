module

public import Transformer.TwoBases.AdaptiveStandstill.Noise

/-!
# A place that grows by a factor and is kicked by noise

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. At every
update the place is multiplied by `growth` and moved by `kick` times the noise of the batch
(`IsNoisyGrowth`). Both numbers may change from update to update and may hang on all that went
before, but not on the noise of the update itself. `stays place finish time` is the event that the
size of the place has been below `finish` up to `time`.

* `IsNoisyGrowth.setIntegral_next_sq`: the mean square after an update.
* `leave_step`: what the runs that leave at an update take out of a mean.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω}

/-- An update multiplies the place by `growth` and adds `kick` times the noise. Both are fixed by
the past. -/
structure IsNoisyGrowth (μ : Measure Ω) (past : Filtration ℕ space) (bound : ℝ)
    (noise growth kick place : ℕ → Ω → ℝ) : Prop where
  fresh : IsFreshNoise μ past bound noise
  start_known : StronglyMeasurable[past 0] (place 0)
  growth_known : ∀ time, StronglyMeasurable[past time] (growth time)
  kick_known : ∀ time, StronglyMeasurable[past time] (kick time)
  step : ∀ time ω, place (time + 1) ω = growth time ω * place time ω + kick time ω * noise time ω

/-- The runs whose place has been smaller than `finish` up to `time`. -/
def stays (place : ℕ → Ω → ℝ) (finish : ℝ) (time : ℕ) : Set Ω :=
  {ω | ∀ earlier ≤ time, |place earlier ω| < finish}

omit space in
lemma stays_succ_subset (place : ℕ → Ω → ℝ) (finish : ℝ) (time : ℕ) :
    stays place finish (time + 1) ⊆ stays place finish time :=
  fun _ member earlier before => member earlier (before.trans time.le_succ)

omit space in
lemma abs_lt_of_mem_stays {place : ℕ → Ω → ℝ} {finish : ℝ} {time : ℕ} {ω : Ω}
    (member : ω ∈ stays place finish time) : |place time ω| < finish := member time le_rfl

omit space in
/-- A run that leaves at an update has a place of the size `finish` at least after it. -/
lemma le_abs_of_mem_diff {place : ℕ → Ω → ℝ} {finish : ℝ} {time : ℕ} {ω : Ω}
    (member : ω ∈ stays place finish time \ stays place finish (time + 1)) :
    finish ≤ |place (time + 1) ω| := by
  by_contra! small
  refine member.2 fun earlier before => ?_
  rcases Nat.le_succ_iff.1 before with old | rfl
  exacts [member.1 earlier old, small]

variable {μ : Measure Ω} {past : Filtration ℕ space} {bound finish : ℝ}
  {noise growth kick place : ℕ → Ω → ℝ} {time : ℕ}

/-- **What leaves at an update**: if a function is at least `level` on the runs that leave, its mean
over those that stay, and `level` for each that has left, do not grow by the leaving. -/
lemma leave_step [IsProbabilityMeasure μ] {event later : Set Ω} (subset : later ⊆ event)
    (event_measurable : MeasurableSet event) (later_measurable : MeasurableSet later)
    {value : Ω → ℝ} {level : ℝ} (integrable : IntegrableOn value event μ)
    (above : ∀ ω ∈ event \ later, level ≤ value ω) :
    ∫ ω in later, value ω ∂μ + level * μ.real laterᶜ ≤
      ∫ ω in event, value ω ∂μ + level * μ.real eventᶜ := by
  have split := setIntegral_sdiff later_measurable integrable subset
  have least : level * μ.real (event \ later) ≤ ∫ ω in event \ later, value ω ∂μ := by
    have constant := setIntegral_mono_on (μ := μ) (f := fun _ => level)
      (integrable_const level) (integrable.mono_set Set.sdiff_subset)
      (event_measurable.diff later_measurable) above
    rwa [setIntegral_const, smul_eq_mul, mul_comm] at constant
  have part := measureReal_sdiff_add_inter (μ := μ) (s := event) later_measurable
  rw [Set.inter_eq_self_of_subset_right subset] at part
  rw [probReal_compl_eq_one_sub later_measurable, probReal_compl_eq_one_sub event_measurable]
  linear_combination least + split - level * part

namespace IsNoisyGrowth

variable (run : IsNoisyGrowth μ past bound noise growth kick place)

include run

lemma place_known (time : ℕ) : StronglyMeasurable[past time] (place time) := by
  induction time with
  | zero => exact run.start_known
  | succ time known =>
    rw [funext (run.step time)]
    exact (((run.growth_known time).mul known).mono (past.mono time.le_succ)).add
      (((run.kick_known time).mono (past.mono time.le_succ)).mul (run.fresh.known time))

lemma stays_known (finish : ℝ) (time : ℕ) : MeasurableSet[past time] (stays place finish time) := by
  have form : stays place finish time =
      ⋂ earlier, ⋂ _ : earlier ≤ time, {ω | |place earlier ω| < finish} := by
    ext ω
    simp [stays]
  rw [form]
  refine MeasurableSet.iInter fun earlier => MeasurableSet.iInter fun before => ?_
  exact past.mono before _ ((run.place_known earlier).norm.measurable measurableSet_Iio)

lemma stays_measurable (finish : ℝ) (time : ℕ) : MeasurableSet (stays place finish time) :=
  past.le time _ (run.stays_known finish time)

variable [IsProbabilityMeasure μ] {steepest largest : ℝ}

/-- **The mean square after an update** of the runs that have stayed. -/
lemma setIntegral_next_sq (growth_le : ∀ ω ∈ stays place finish time, |growth time ω| ≤ steepest)
    (kick_le : ∀ ω ∈ stays place finish time, |kick time ω| ≤ largest) :
    ∫ ω in stays place finish time, place (time + 1) ω ^ 2 ∂μ =
      ∫ ω in stays place finish time, ((growth time ω * place time ω) ^ 2 + kick time ω ^ 2) ∂μ ∧
    IntegrableOn (fun ω => place (time + 1) ω ^ 2) (stays place finish time) μ ∧
    IntegrableOn (fun ω => (growth time ω * place time ω) ^ 2 + kick time ω ^ 2)
      (stays place finish time) μ := by
  have decided := run.stays_known finish time
  have wide := run.stays_measurable finish time
  have within := past.le time
  have moved : ∀ ω ∈ stays place finish time, |growth time ω * place time ω| ≤ steepest * finish :=
    fun ω member => by
      rw [abs_mul]
      exact mul_le_mul (growth_le ω member) (abs_lt_of_mem_stays member).le (abs_nonneg _)
        ((abs_nonneg _).trans (growth_le ω member))
  have known := (run.growth_known time).mul (run.place_known time)
  have cross : StronglyMeasurable[past time]
      fun ω => 2 * (growth time ω * place time ω) * kick time ω :=
    (known.const_mul 2).mul (run.kick_known time)
  have cross_le : ∀ ω ∈ stays place finish time,
      |2 * (growth time ω * place time ω) * kick time ω| ≤ 2 * (steepest * finish) * largest :=
    fun ω member => by
      rw [abs_mul, abs_mul, abs_two]
      exact mul_le_mul (mul_le_mul_of_nonneg_left (moved ω member) zero_le_two) (kick_le ω member)
        (abs_nonneg _) (mul_nonneg zero_le_two ((abs_nonneg _).trans (moved ω member)))
  have squares : ∀ {value most : ℝ}, |value| ≤ most → |value ^ 2| ≤ most ^ 2 := fun small => by
    rw [abs_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) small 2
  have noise_measurable := run.fresh.measurable time
  have first : IntegrableOn (fun ω => (growth time ω * place time ω) ^ 2)
      (stays place finish time) μ :=
    integrableOn_of_abs_le ((known.mono within).pow 2) wide fun ω member => squares (moved ω member)
  have second : IntegrableOn (fun ω => 2 * (growth time ω * place time ω) * kick time ω *
      noise time ω) (stays place finish time) μ :=
    integrableOn_of_abs_le ((cross.mono within).mul noise_measurable) wide
      (most := 2 * (steepest * finish) * largest * bound) fun ω member => by
        rw [abs_mul]
        exact mul_le_mul (cross_le ω member) (run.fresh.abs_le time ω) (abs_nonneg _)
          ((abs_nonneg _).trans (cross_le ω member))
  have kick_sq : StronglyMeasurable[past time] fun ω => kick time ω ^ 2 :=
    (run.kick_known time).pow 2
  have third : IntegrableOn (fun ω => kick time ω ^ 2 * noise time ω ^ 2)
      (stays place finish time) μ :=
    integrableOn_of_abs_le ((kick_sq.mono within).mul (noise_measurable.pow 2)) wide
      (most := largest ^ 2 * bound ^ 2) fun ω member => by
        rw [abs_mul]
        exact mul_le_mul (squares (kick_le ω member)) (squares (run.fresh.abs_le time ω))
          (abs_nonneg _) (sq_nonneg _)
  have fourth : IntegrableOn (fun ω => kick time ω ^ 2) (stays place finish time) μ :=
    integrableOn_of_abs_le (kick_sq.mono within) wide fun ω member => squares (kick_le ω member)
  have form : (fun ω => place (time + 1) ω ^ 2) = fun ω => (growth time ω * place time ω) ^ 2 +
      2 * (growth time ω * place time ω) * kick time ω * noise time ω +
        kick time ω ^ 2 * noise time ω ^ 2 := funext fun ω => by
    rw [run.step]
    ring
  have both : IntegrableOn (fun ω => (growth time ω * place time ω) ^ 2 +
      2 * (growth time ω * place time ω) * kick time ω * noise time ω)
      (stays place finish time) μ := first.add second
  rw [form]
  refine ⟨?_, both.add third, first.add fourth⟩
  rw [integral_add both third, integral_add first second,
    run.fresh.setIntegral_mul decided cross cross_le,
    run.fresh.setIntegral_mul_sq decided kick_sq fun ω member => squares (kick_le ω member),
    integral_add first fourth, add_zero]

end IsNoisyGrowth

end Transformer.TwoBases.AdaptiveStandstill
