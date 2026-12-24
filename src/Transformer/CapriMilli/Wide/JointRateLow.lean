module

public import Transformer.CapriMilli.Wide.JointAnswers
public import Transformer.CapriMilli.Wide.JointRateBegin
public import Transformer.CapriMilli.Wide.JointRateRun
public import Transformer.CapriMilli.Wide.JointRateStartLaw

/-!
# A much wider Capri-Milli, all weights trained together: a low loss from most starts

`exists_goodStarts`: with enough channels and then enough units in the feed-forward layer there is a
set of starts, of a probability of at least `1 - chance`, from which gradient descent on all weights
brings the loss of all weights below `threshold` in a bounded time. All weights may move at the same
rate from the first step on, and the rate may change from step to step. At these starts the offsets
and the gains are at most `1` in size and the loss is at most a number that `exists_goodStarts`
gives before the number of units.

It joins `exists_time_low_loss` (from every good start), `exists_rateStart` (most starts are good)
and `exists_channels_margin` (the numbers of channels). The head of `JointRateAnswers.lean` says
what is chosen by hand. The conclusions on right answers are drawn there and, for a falling rate, in
`JointFallAnswers.lean`.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw undecayedStart)

namespace Transformer.CapriMilli.Wide

/-- What the training needs of a set of starts: their loss is at most `highest`, their offsets and
gains are at most `1` in size, and once the time has reached `time` the loss is below `threshold`,
for all rates below `rateBound` and all schedules in which `Down` moves at the full rate. Time is
the sum of the rates of the steps, times the number of units. -/
structure GoodStarts {heads bands units : ℕ+}
    (activationBound decay highest threshold time rateBound : ℝ)
    (good : Set (Weights (divisionShape (widened heads bands units)))) : Prop where
  loss_le : ∀ start ∈ good, jointLoss (shape := widened heads bands units) activationBound decay
    (WithLp.toLp 2 start) ≤ highest
  undecayed : ∀ start ∈ good, ∀ coordinate, ¬ decays coordinate → |start coordinate| ≤ 1
  falls : ∀ rates : ℕ → ℝ, (∀ step, 0 < rates step ∧ rates step < rateBound) →
    ∀ last : ℕ, time ≤ (units : ℕ) * elapsed rates last →
    (units : ℕ) * elapsed rates last ≤ time + 1 → ∀ start ∈ good,
    ∀ pace : ℕ → Coordinate (divisionShape (widened heads bands units)) → ℝ,
    (∀ step < last, ∀ entry, pace step (lastEntry _ entry) = 1) →
    (∀ step coordinate, 0 ≤ pace step coordinate ∧ pace step coordinate ≤ 1) →
    jointLoss (shape := widened heads bands units) activationBound decay (ratedRun (jointLoss
      (shape := widened heads bands units) activationBound decay) rates pace (WithLp.toLp 2 start)
        last) < threshold

/-- **Most starts lead to a low loss in a bounded time**, all weights trained together. -/
theorem exists_goodStarts {chance threshold level : ℝ} (chance_pos : 0 < chance)
    (threshold_pos : 0 < threshold) (level_pos : 0 < level) (level_le : level ≤ 1 / 10 ^ 16) :
    ∃ channelBound : ℕ, ∀ heads bands : ℕ+, channelBound ≤ channelsOf heads bands →
      ∀ {activationBound : ℝ}, 0 < activationBound →
      ∀ table attention out up : NNReal, (table : ℝ) = level * rowEps → 0 < attention → 0 < out →
      0 < up → (channelsOf heads bands : ℝ) ^ 4 * (attention * out) ≤
        level * rowEps * chance ^ 2 / 5000 →
      ∃ unitBound : ℕ, ∃ downBound > 0, ∃ highest : ℝ, ∃ time > (0 : ℝ),
      ∀ units : ℕ+, unitBound ≤ units →
      ∀ down : NNReal, ((units : ℕ) : ℝ) ^ 2 * down ≤ downBound →
      ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∃ rateBound > 0, ∃ good : Set (Weights (divisionShape (widened heads bands units))),
        GoodStarts activationBound decay highest threshold time rateBound good ∧
          initialLaw decays (startVariance table attention out up down)
            (undecayedStart (divisionShape (widened heads bands units))) goodᶜ ≤
              ENNReal.ofReal chance := by
  have eps_pos := rowEps_pos
  obtain ⟨marginBound, margins⟩ :=
    exists_channels_margin level_pos level_le (half_pos threshold_pos)
  obtain ⟨startBound, starts⟩ := exists_rateStart chance_pos
  refine ⟨max marginBound startBound, fun heads bands wide activationBound bound_pos table attention
    out up table_eq attention_pos out_pos up_pos little => ?_⟩
  obtain ⟨below, above⟩ := margins _ ((le_max_left _ _).trans wide)
  have channels := channelsOf_pos heads bands
  set size := rowSize level (channelsOf heads bands) with size_eq
  have size_pos : 0 < size := by
    rw [size_eq, rowSize]
    positivity
  have level_start : startLoss level (channelsOf heads bands) = 6 * size + 7 := rfl
  set spread := 4 * rowEps / (25 * size * activationBound ^ 2) with spread_eq
  have spread_pos : 0 < spread := by positivity
  obtain ⟨share, share_pos, radius, radius_pos, downBound, downBound_pos, likely⟩ :=
    starts heads bands ((le_max_right _ _).trans wide) bound_pos level_pos
      (level_le.trans (by norm_num)) table attention out up table_eq attention_pos out_pos up_pos
        little spread spread_pos
  obtain ⟨unitBound, time, time_pos, falls⟩ := exists_time_low_loss (heads := heads)
    (bands := bands) (level := startLoss level (channelsOf heads bands)) bound_pos
    size_pos share_pos radius_pos spread_pos.le (by rw [level_start]; positivity)
      (half_pos threshold_pos) above below
  refine ⟨max unitBound groupSize, downBound, downBound_pos, startLoss level
    (channelsOf heads bands), time, time_pos, fun units enough down down_le => ?_⟩
  obtain ⟨total, total_nonneg, most⟩ := likely units ((le_max_right _ _).trans enough) down down_le
  obtain ⟨decayBound, decayBound_pos, rates⟩ := falls units ((le_max_left _ _).trans enough) total
    total_nonneg
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt => ?_⟩
  obtain ⟨begins, rateBound, rateBound_pos, runs⟩ := rates decay decay_pos decay_lt
  have low {start : Weights (divisionShape (widened heads bands units))}
      (good : RateStart activationBound size share radius spread start) :
      meanLoss (shape := widened heads bands units) activationBound Finset.univ
        (WithLp.toLp 2 start) + 1 ≤ startLoss level (channelsOf heads bands) := by
    have even := (good.near start fun coordinate => by
      rw [sub_self, abs_zero]
      exact radius_pos.le).1
    have := meanLoss_start_le (shape := widened heads bands units) rfl bound_pos size_pos
      (parameters := WithLp.toLp 2 start) even (by
        have := mul_le_mul_of_nonneg_left good.small
          (by positivity : 0 ≤ 25 * size * activationBound ^ 2)
        rw [spread_eq, mul_div_cancel₀ _ (by positivity)] at this
        refine le_trans (le_of_eq ?_) this
        rw [← mul_assoc]
        rfl)
    rw [level_start]
    linarith
  refine ⟨rateBound, rateBound_pos, {start | RateStart activationBound size share radius spread
    start ∧ decayedSquares start ≤ total}, ⟨fun start good => begins _ good.2 (low good.1),
      fun start good => good.1.undecayed, fun steps steps_mem last late soon start good pace own
        pace_mem => ?_⟩, most⟩
  have reached := runs steps steps_mem last late soon _ good.1 good.2 (low good.1) pace own pace_mem
  rwa [mul_div_cancel₀ _ two_ne_zero] at reached

/-! `JointRateAnswers.lean` and `JointFallAnswers.lean` apply the theorem, and `JointRateOne.lean`
and `JointFallOne.lean` apply theirs to numbers. -/

end Transformer.CapriMilli.Wide
