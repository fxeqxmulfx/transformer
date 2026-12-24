module

public import Transformer.CapriMilli.Wide.JointAnswers
public import Transformer.CapriMilli.Wide.JointRateBegin
public import Transformer.CapriMilli.Wide.JointRateRun
public import Transformer.CapriMilli.Wide.JointRateStartLaw

/-!
# A much wider Capri-Milli, all weights trained together at one learning rate: right answers

**`wide_joint_training_answers`.** Capri-Milli v3 with one block and one pass, trained on all
`903264` questions `q = (a / b + c) mod 97` by gradient descent on all weights together, from one
random start and without stages. The matrix `Down` moves at `rate` and every other weight at any
pace between `0` and `1` times `rate`, by any schedule; so all weights may move at one rate from the
first step on (`JointRateOne.lean`). With enough channels and then enough units in the feed-forward
layer, with probability at least `1 - chance` over the start, every question is answered right with
a loss below `tolerance` at every step from `first` on, along every such schedule. The one way out:
an offset or a gain passes `bound`, which can be chosen at will before the rate. The weight decay
does not act on them.

What is chosen by hand and is not the recorded training (`experiments/capri_milli_v3`):

* the start: the table has the variance `level · eps` for a level of at most `10⁻¹⁶`, with `eps`
  that of RMSNorm; the queries, keys, values and `Out` are small together; the variance of `Down` is
  at most some number over the square of the number of units. The program has `1 / 128` for all;
* the widths. The proof asks for more than `10¹⁶` channels, and for a number of units that depends
  on the number of channels and is not computed. The recorded network has `128` of each;
* one block and one pass; the recorded networks have four blocks and one to ten passes;
* the step is plain gradient descent on all questions, with the weight decay in the loss, in real
  arithmetic; the program runs AdamW on drawn batches of its training half.

The bounds of the decay and of the rate and the step `first` exist and are not computed. Nothing is
said about questions held out of the training: the loss reads all of them.

This is the regime of a very wide layer. In the time in which `Down` brings the loss down no other
weight moves far, so the features are nearly those of the start: they are not learned. That the
recorded training, which does learn its features, ends at right answers does not follow.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw undecayedStart)

namespace Transformer.CapriMilli.Wide

/-- **All weights trained together answer every question right, with probability as close to `1` as
one likes, if the layer is wide enough.** The head of the file says what is chosen by hand. -/
theorem wide_joint_training_answers {chance tolerance level : ℝ} (chance_pos : 0 < chance)
    (tolerance_pos : 0 < tolerance) (level_pos : 0 < level) (level_le : level ≤ 1 / 10 ^ 16) :
    ∃ channelBound : ℕ, ∀ heads bands : ℕ+, channelBound ≤ channelsOf heads bands →
      ∀ {activationBound : ℝ}, 0 < activationBound →
      ∀ table attention out up : NNReal, (table : ℝ) = level * rowEps → 0 < attention → 0 < out →
      0 < up → (channelsOf heads bands : ℝ) ^ 4 * (attention * out) ≤
        level * rowEps * chance ^ 2 / 5000 →
      ∃ unitBound : ℕ, ∃ downBound > 0, ∀ units : ℕ+, unitBound ≤ units →
      ∀ down : NNReal, ((units : ℕ) : ℝ) ^ 2 * down ≤ downBound →
      ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ bound : ℝ,
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∃ first : ℕ,
      initialLaw decays (startVariance table attention out up down)
        (undecayedStart (divisionShape (widened heads bands units))) {start |
          ∀ pace : ℕ → Coordinate (divisionShape (widened heads bands units)) → ℝ,
          (∀ step < first, ∀ entry, pace step (lastEntry _ entry) = 1) →
          (∀ step coordinate, 0 ≤ pace step coordinate ∧ pace step coordinate ≤ 1) →
          let run := pacedRun (jointLoss (shape := widened heads bands units) activationBound decay)
            rate pace (WithLp.toLp 2 start)
          ∀ step ≥ first,
            AllRight (shape := widened heads bands units) activationBound tolerance (run step) ∨
              ∃ past, first ≤ past ∧ past ≤ step ∧ ∃ coordinate, ¬ decays coordinate ∧
                bound < |run past coordinate|}ᶜ ≤ ENNReal.ofReal chance := by
  set threshold := min tolerance (Real.log 2) / 903264 with threshold_eq
  have threshold_pos : 0 < threshold :=
    div_pos (lt_min tolerance_pos (Real.log_pos one_lt_two)) (by norm_num)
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
  obtain ⟨unitBound, falls⟩ := exists_unitBound_low_loss (heads := heads) (bands := bands) bound_pos
    size_pos share_pos radius_pos spread_pos.le (by rw [level_start]; positivity)
      (half_pos threshold_pos) above below
  refine ⟨max unitBound groupSize, downBound, downBound_pos, fun units enough down down_le => ?_⟩
  obtain ⟨total, total_nonneg, most⟩ := likely units ((le_max_right _ _).trans enough) down down_le
  obtain ⟨decayBound, decayBound_pos, rates⟩ := falls units ((le_max_left _ _).trans enough) total
    total_nonneg
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt bound => ?_⟩
  obtain ⟨firstRate, firstRate_pos, runs⟩ := rates decay decay_pos decay_lt
  obtain ⟨secondRate, secondRate_pos, keeps⟩ := exists_rate_pacedRun_le_or_escapes
    (decayed := decays) (contDiff_jointLoss (shape := widened heads bands units) activationBound
      decay) (jointLoss_nonneg activationBound decay_pos.le) (half_pos decay_pos)
    (decay_mul_sq_le_jointLoss activationBound decay_pos.le) threshold bound
  refine ⟨min firstRate secondRate, lt_min firstRate_pos secondRate_pos, fun rate rate_pos
    rate_lt => ?_⟩
  obtain ⟨first, reaches⟩ := runs rate rate_pos (rate_lt.trans_le (min_le_left _ _))
  refine ⟨first, (measure_mono fun start => mt fun good pace own pace_mem => ?_).trans most⟩
  obtain ⟨begins, bounded⟩ := good
  intro run step late
  have even := (begins.near start fun coordinate => by
    rw [sub_self, abs_zero]
    exact radius_pos.le).1
  have low := meanLoss_start_le (shape := widened heads bands units) rfl bound_pos size_pos
    (parameters := WithLp.toLp 2 start) even (by
      have := mul_le_mul_of_nonneg_left begins.small
        (by positivity : 0 ≤ 25 * size * activationBound ^ 2)
      rw [spread_eq, mul_div_cancel₀ _ (by positivity)] at this
      refine le_trans (le_of_eq ?_) this
      rw [← mul_assoc]
      rfl)
  have reached := reaches (WithLp.toLp 2 start) begins bounded (by rw [level_start]; linarith) pace
    own pace_mem
  rw [mul_div_cancel₀ _ two_ne_zero] at reached
  obtain ⟨more, rfl⟩ := Nat.exists_eq_add_of_le late
  rcases keeps rate rate_pos.le (rate_lt.trans_le (min_le_right _ _))
    (fun later => pace (first + later)) (fun later => pace_mem (first + later)) (run first)
      reached.le more with ⟨past, before, coordinate, undecayed, far⟩ | lower
  · rw [← pacedRun_add] at far
    exact .inr ⟨first + past, Nat.le_add_right _ _, by omega, coordinate, undecayed, far⟩
  · rw [← pacedRun_add] at lower
    exact .inl (allRight_of_jointLoss_lt decay_pos.le (lower.trans_lt reached))

/-! `JointRateOne.lean` has a network, a start, a decay and a rate that satisfy every condition. -/

end Transformer.CapriMilli.Wide
