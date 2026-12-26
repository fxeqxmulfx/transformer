module

public import Transformer.CapriMilli.Wide.JointRateLow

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
does not act on them. `JointFallAnswers.lean` closes it with a rate that falls slowly enough.

What is chosen by hand and is not the recorded training (`experiments/capri_milli_v3`):

* the start: the table has the variance `level · eps` for a level of at most `10⁻¹⁶`, with `eps`
  that of RMSNorm; the queries, keys, values and `Out` are small together; the variance of `Down` is
  at most some number over the square of the number of units. The program has `1 / 128` for all;
* the widths. The proof asks for more than `10¹⁶` channels, and for a number of units that depends
  on the number of channels and is not computed. The recorded network has `128` of each;
* one block and one pass; the recorded network of this task has four blocks and one pass;
* the step is plain gradient descent on all questions, with the weight decay in the loss, in real
  arithmetic; the program runs AdamW on drawn batches of its training half.

The bounds of the decay and of the rate and the step `first` exist and are not computed. Nothing is
said about questions held out of the training: the loss reads all of them.

This is the regime of a very wide layer. In the time in which `Down` brings the loss down no other
weight moves far, so the features are nearly those of the start: they are not learned. That the
recorded training, which does learn its features, ends at right answers does not follow.
-/

@[expose] public section

open Filter MeasureTheory
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw undecayedStart)

namespace Transformer.CapriMilli.Wide

/-- **All weights trained together answer every question right until an offset or a gain passes
`bound`, with probability as close to `1` as one likes, if the layer is wide enough.** That none
ever passes it is not proved. The head of the file says what is chosen by hand. -/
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
  obtain ⟨channelBound, starts⟩ := exists_goodStarts chance_pos threshold_pos level_pos level_le
  refine ⟨channelBound, fun heads bands wide activationBound bound_pos table attention out up
    table_eq attention_pos out_pos up_pos little => ?_⟩
  obtain ⟨unitBound, downBound, downBound_pos, highest, time, time_pos, wide_starts⟩ :=
    starts heads bands wide bound_pos table attention out up table_eq attention_pos out_pos up_pos
      little
  refine ⟨unitBound, downBound, downBound_pos, fun units enough down down_le => ?_⟩
  have count_pos : (0 : ℝ) < (units : ℕ) := by exact_mod_cast units.pos
  obtain ⟨decayBound, decayBound_pos, rates⟩ := wide_starts units enough down down_le
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt bound => ?_⟩
  obtain ⟨firstRate, firstRate_pos, good, runs, most⟩ := rates decay decay_pos decay_lt
  obtain ⟨secondRate, secondRate_pos, keeps⟩ := exists_rate_pacedRun_le_or_escapes
    (decayed := decays) (contDiff_jointLoss (shape := widened heads bands units) activationBound
      decay) (jointLoss_nonneg activationBound decay_pos.le) (half_pos decay_pos)
    (decay_mul_sq_le_jointLoss activationBound decay_pos.le) threshold bound
  refine ⟨min (min firstRate secondRate) (1 / (units : ℕ)),
    lt_min (lt_min firstRate_pos secondRate_pos) (by positivity), fun rate rate_pos rate_lt => ?_⟩
  have short : (units : ℕ) * rate ≤ 1 := by
    have := (rate_lt.trans_le (min_le_right _ _)).le
    rwa [le_div_iff₀ count_pos, mul_comm] at this
  replace rate_lt := rate_lt.trans_le (min_le_left _ _)
  obtain ⟨first, late, soon⟩ := exists_elapsed_between (rates := fun _ => rate) count_pos
    time_pos (fun _ => short) (by
      simp only [funext (elapsed_const rate)]
      exact tendsto_natCast_atTop_atTop.atTop_mul_const rate_pos)
  refine ⟨first, (measure_mono fun start => mt fun begins pace own pace_mem => ?_).trans most⟩
  intro run step after
  have reached := runs.falls (fun _ => rate)
    (fun _ => ⟨rate_pos, rate_lt.trans_le (min_le_left _ _)⟩) first late soon start begins pace own
      pace_mem
  rw [ratedRun_const] at reached
  obtain ⟨more, rfl⟩ := Nat.exists_eq_add_of_le after
  rcases keeps rate rate_pos.le (rate_lt.trans_le (min_le_right _ _))
    (fun later => pace (first + later)) (fun later => pace_mem (first + later)) (run first)
      reached.le more with ⟨past, before, coordinate, undecayed, far⟩ | lower
  · rw [← pacedRun_add] at far
    exact .inr ⟨first + past, Nat.le_add_right _ _, by omega, coordinate, undecayed, far⟩
  · rw [← pacedRun_add] at lower
    exact .inl (allRight_of_jointLoss_lt decay_pos.le (lower.trans_lt reached))

/-! The witness for the conditions before the network. `JointRateOne.lean` has a network, a start, a
decay and a rate that satisfy the conditions inside the statement. -/

example := wide_joint_training_answers (chance := 1 / 100) (tolerance := 1 / 100)
  (level := 1 / 10 ^ 16) (by norm_num) (by norm_num) (by norm_num) le_rfl

end Transformer.CapriMilli.Wide
