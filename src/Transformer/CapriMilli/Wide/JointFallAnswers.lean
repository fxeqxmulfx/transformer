module

public import Transformer.CapriMilli.Wide.JointFallRates
public import Transformer.CapriMilli.Wide.JointRateLow

/-!
# A much wider Capri-Milli, all weights trained together: right answers for good

**`falling_rate_training_answers`.** Capri-Milli v3 with one block and one pass, trained on all
`903264` questions `q = (a / b + c) mod 97` by gradient descent on all weights together: the table,
all matrices, the offsets of LeRoPE and the gains of SSMax, at every step at the same rate for all.
There is a ceiling for the rate, a positive number for each time, that serves all starts. Along
every sequence of rates below it whose sum grows without a bound, with probability at least
`1 - chance` over the start, every question is answered right with a loss below `tolerance` at every
step from some step on. Nothing is held and there is no way out, unlike in `JointRateOne.lean`.

The ceiling falls with the time, because the weight decay does not act on the offsets and the gains.
It is positive at all times, so a rate can stay the same for as long as one likes, if it is small
enough for that: `one_rate_training_answers_until` in `JointFallOne.lean` has one rate and any time
chosen beforehand.
The right answers are reached in a time that does not depend on the rates, nor on that choice.

What is chosen by hand and is not the recorded training is said at the head of
`JointRateAnswers.lean`: a very small start of the table and of `Down`, more than `10¹⁶` channels,
one block and one pass, plain gradient descent on the full table in real arithmetic. The program has
one rate with a warmup and a cooldown to `0`. The ceiling, the bounds and the step from which on the
answers are right are not computed, and nothing is said about questions held out of the training.
-/

@[expose] public section

open Filter MeasureTheory
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw undecayedStart)
open Transformer.Landscape.SaddleAvoidance (gradientStep)

namespace Transformer.CapriMilli.Wide

/-- Gradient descent on all weights, with the rate `rates step` at the step `step`. -/
noncomputable def descentRun {index : Type*} [Fintype index] (loss : EuclideanSpace ℝ index → ℝ)
    (rates : ℕ → ℝ) (start : EuclideanSpace ℝ index) : ℕ → EuclideanSpace ℝ index
  | 0 => start
  | step + 1 => gradientStep loss (rates step) (descentRun loss rates start step)

theorem descentRun_eq {index : Type*} [Fintype index] (loss : EuclideanSpace ℝ index → ℝ)
    (rates : ℕ → ℝ) (start : EuclideanSpace ℝ index) :
    descentRun loss rates start = ratedRun loss rates (fun _ => 1) start := by
  funext step
  induction step with
  | zero => rfl
  | succ step previous => rw [descentRun, ratedRun, previous, pacedStep_one]

/-- As long as the rates are all the same the run is plain gradient descent. -/
theorem descentRun_of_const {index : Type*} [Fintype index] (loss : EuclideanSpace ℝ index → ℝ)
    {rates : ℕ → ℝ} {rate : ℝ} (start : EuclideanSpace ℝ index) {step : ℕ}
    (same : ∀ past < step, rates past = rate) :
    descentRun loss rates start step = (gradientStep loss rate)^[step] start := by
  induction step with
  | zero => rfl
  | succ step previous =>
    rw [descentRun, previous fun past before => same past (by omega), same step (by omega),
      Function.iterate_succ_apply']

/-- **Gradient descent on all weights answers every question right for good**, with probability as
close to `1` as one likes, if the layer is wide enough and the rate falls slowly enough. The head of
the file says what is chosen by hand. -/
theorem falling_rate_training_answers {chance tolerance level : ℝ} (chance_pos : 0 < chance)
    (tolerance_pos : 0 < tolerance) (level_pos : 0 < level) (level_le : level ≤ 1 / 10 ^ 16) :
    ∃ channelBound : ℕ, ∀ heads bands : ℕ+, channelBound ≤ channelsOf heads bands →
      ∀ {activationBound : ℝ}, 0 < activationBound →
      ∀ table attention out up : NNReal, (table : ℝ) = level * rowEps → 0 < attention → 0 < out →
      0 < up → (channelsOf heads bands : ℝ) ^ 4 * (attention * out) ≤
        level * rowEps * chance ^ 2 / 5000 →
      ∃ unitBound : ℕ, ∃ downBound > 0, ∀ units : ℕ+, unitBound ≤ units →
      ∀ down : NNReal, ((units : ℕ) : ℝ) ^ 2 * down ≤ downBound →
      ∃ decayBound > 0, ∃ reach : ℝ, ∀ decay, 0 < decay → decay < decayBound →
      ∃ ceiling : ℝ → ℝ, (∀ time, 0 < ceiling time) ∧ Antitone ceiling ∧
      ∀ rates : ℕ → ℝ, (∀ step, 0 < rates step ∧ rates step ≤ ceiling (elapsed rates step)) →
      Tendsto (elapsed rates) atTop atTop → ∃ first : ℕ, elapsed rates first ≤ reach ∧
      initialLaw decays (startVariance table attention out up down)
        (undecayedStart (divisionShape (widened heads bands units))) {start |
          ∀ step ≥ first, AllRight (shape := widened heads bands units) activationBound tolerance
            (descentRun (jointLoss (shape := widened heads bands units) activationBound decay)
              rates (WithLp.toLp 2 start) step)}ᶜ ≤ ENNReal.ofReal chance := by
  have threshold_pos : 0 < min tolerance (Real.log 2) / 903264 :=
    div_pos (lt_min tolerance_pos (Real.log_pos one_lt_two)) (by norm_num)
  obtain ⟨channelBound, starts⟩ := exists_goodStarts chance_pos threshold_pos level_pos level_le
  refine ⟨channelBound, fun heads bands wide activationBound bound_pos table attention out up
    table_eq attention_pos out_pos up_pos little => ?_⟩
  obtain ⟨unitBound, downBound, downBound_pos, highest, time, time_pos, wide_starts⟩ :=
    starts heads bands wide bound_pos table attention out up table_eq attention_pos out_pos up_pos
      little
  refine ⟨unitBound, downBound, downBound_pos, fun units enough down down_le => ?_⟩
  have count_pos : (0 : ℝ) < (units : ℕ) := by exact_mod_cast units.pos
  obtain ⟨decayBound, decayBound_pos, decays_well⟩ := wide_starts units enough down down_le
  refine ⟨decayBound, decayBound_pos, (time + 1) / (units : ℕ), fun decay decay_pos decay_lt => ?_⟩
  obtain ⟨rateBound, rateBound_pos, good, runs, most⟩ := decays_well decay decay_pos decay_lt
  have nonneg := jointLoss_nonneg (shape := widened heads bands units) activationBound decay_pos.le
  obtain ⟨highCeiling, below⟩ := exists_ceiling (decayed := decays)
    (contDiff_jointLoss (shape := widened heads bands units) activationBound decay) nonneg
    (half_pos decay_pos) (decay_mul_sq_le_jointLoss activationBound decay_pos.le) 1 highest
  have top_pos : 0 < min (rateBound / 2) (1 / (units : ℕ)) := by positivity
  replace below := below.min top_pos
  refine ⟨_, below.positive, below.antitone, fun rates rates_mem endless => ?_⟩
  have rate_le (step : ℕ) : rates step ≤ min (rateBound / 2) (1 / (units : ℕ)) :=
    (rates_mem step).2.trans (min_le_right _ _)
  obtain ⟨first, late, soon⟩ := exists_elapsed_between (rates := rates) count_pos time_pos
    (fun step => by
      have := (rate_le step).trans (min_le_right _ _)
      rwa [le_div_iff₀ count_pos, mul_comm] at this) endless
  refine ⟨first, by rwa [le_div_iff₀' count_pos],
    (measure_mono fun start => mt fun begins step after => ?_).trans most⟩
  have reached := runs.falls rates (fun step => ⟨(rates_mem step).1,
    ((rate_le step).trans (min_le_left _ _)).trans_lt (half_lt_self rateBound_pos)⟩) first late soon
      start begins (fun _ => 1) (fun _ _ _ => rfl) fun _ _ => ⟨zero_le_one, le_rfl⟩
  have lower := below.antitone_loss nonneg rates_mem (pace := fun _ => 1)
    (fun _ _ => ⟨zero_le_one, le_rfl⟩) (runs.loss_le start begins) (runs.undecayed start begins)
      after
  rw [descentRun_eq]
  exact allRight_of_jointLoss_lt decay_pos.le (lower.trans_lt reached)

/-! The witness is in `JointFallOne.lean`: a network, a law of the start, a decay and rates that
satisfy every condition. -/

example := descentRun_of_const (fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2)
  (rates := fun _ => 1 / 4) (rate := 1 / 4) 0 (step := 3) fun _ _ => rfl

end Transformer.CapriMilli.Wide
