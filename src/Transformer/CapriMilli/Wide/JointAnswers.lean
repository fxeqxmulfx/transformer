module

public import Transformer.CapriMilli.Wide.JointDescent
public import Transformer.CapriMilli.Wide.JointLowLoss
public import Transformer.CapriMilli.V3.SpreadLoss

/-!
# A much wider Capri-Milli, all weights trained together: training that ends at right answers

**`joint_training_answers`.** One block and one pass of Capri-Milli v3, at least one unit of the
feed-forward layer for each of the `903264` questions `q = (a / b + c) mod 97`, and enough channels.
All weights train together, from one random start, in one run without stages: every step is a step
of gradient descent on the mean cross-entropy over all questions plus weight decay on the table and
the matrices. At the first `last` steps the last matrix `Down` moves at `rate` and every other
weight at no more than `paceBound` times `rate`; after that all weights may move at `rate`. Then,
with probability at least `1 - chance` over the start, every question is answered right with a loss
below `tolerance` at every step from `first` on. The one way out: after `last`, an offset or a gain
passes `bound`. If the offsets and the gains are held at their start there is no way out
(`joint_training_answers_held`).

What is chosen by hand and is not the recorded training (`experiments/capri_milli_v3`):

* **at first the other weights move more slowly than `Down`**, by a factor that is not computed. The
  program has one rate for all weights. `JointRateOne.lean` has one rate from the first step on, for
  a much smaller table at the start and a much wider network;
* the start: the table and the matrix `Out` start much smaller than in the program
  (`JointPaceStart.lean` has the variances). For a table of the usual size one block is not enough
  (`last_block_not_enough`);
* one block in place of four, `903264` units or more in place of `128`, and more channels than some
  number that depends on `chance` and `tolerance`;
* the step is plain gradient descent on all questions, with the weight decay in the loss, in real
  arithmetic; the program runs AdamW on drawn batches of its training half.

The bounds of the decay, of the rate and of the paces and the step `first` exist and are not
computed. Nothing is said about questions held out of the training: the loss reads all of them.

The proof. With the paces `0` outside of `Down` the features are fixed and independent, and gradient
descent on `Down` ends with nearly the best write for every question (T9b), which answers all of
them with a small loss. A fixed number of steps is continuous in the paces, so small paces reach the
same (`exists_low_loss`). From there on the loss of all weights does not rise, whatever the paces.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question card_question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- Every question is answered right, with a loss below `tolerance`: the right class has the
largest logit and a probability above `exp (-tolerance)`. -/
def AllRight (activationBound tolerance : ℝ)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) : Prop :=
  ∀ question, LargestLogit activationBound (WithLp.ofLp parameters) question ∧
    questionLoss activationBound (WithLp.ofLp parameters) question < tolerance

/-- A small loss of all weights answers every question right. -/
theorem allRight_of_jointLoss_lt {activationBound decay tolerance : ℝ} (decay_nonneg : 0 ≤ decay)
    {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (small : jointLoss (shape := shape) activationBound decay parameters <
      min tolerance (Real.log 2) / 903264) : AllRight activationBound tolerance parameters := by
  have count : ((Finset.univ : Finset Question).card : ℝ) = 903264 := by
    rw [Finset.card_univ, card_question]
    norm_num
  have mean : meanLoss (shape := shape) activationBound Finset.univ parameters <
      min tolerance (Real.log 2) / 903264 := by
    refine lt_of_le_of_lt (le_add_of_nonneg_right (mul_nonneg (by positivity)
      (Finset.sum_nonneg fun coordinate _ => ?_))) small
    split_ifs
    exacts [sq_nonneg _, le_rfl]
  refine fun question => ⟨largestLogit_of_meanLoss_lt (seen := Finset.univ) ?_ question (by simp),
    (questionLoss_le_card_mul_meanLoss (seen := Finset.univ) (by simp)).trans_lt ?_⟩
  · rw [count]
    exact mean.trans_le (by gcongr; exact min_le_right _ _)
  · rw [count]
    linarith [min_le_left tolerance (Real.log 2)]

/-- **All weights trained together answer every question right until, after the step `last`, an
offset or a gain passes `bound`, with probability as close to `1` as one likes.** That none ever
passes it is not proved. The head of the file says what is chosen by hand. -/
theorem joint_training_answers {chance tolerance : ℝ} (chance_pos : 0 < chance)
    (tolerance_pos : 0 < tolerance) :
    ∃ channelBound : ℕ, ∀ shape : Shape, shape.layers = 1 → shape.passes = 1 →
      channelBound ≤ shape.width → Fintype.card Question ≤ shape.projectedWidth →
      ∀ {activationBound : ℝ}, 0 < activationBound →
      ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      (∀ token channel, (variance (.table token channel) : ℝ) = rowEps / 24) →
      valueVariance variance (lastBlock _) * outVariance variance (lastBlock _) ≤
        rowEps * chance ^ 2 / 40000 →
      ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ bound : ℝ,
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∃ first : ℕ, ∀ last ≥ first, ∃ paceBound > 0,
      initialLaw decays variance (undecayedStart (divisionShape shape)) {start |
        ∀ pace, SlowAtFirst paceBound last pace →
        let run := pacedRun (jointLoss (shape := shape) activationBound decay) rate pace
          (WithLp.toLp 2 start)
        ∀ step ≥ first, AllRight activationBound tolerance (run step) ∨
          (last < step ∧ ∃ past ≤ step, ∃ coordinate, ¬ decays coordinate ∧
            bound < |run past coordinate|)}ᶜ ≤ ENNReal.ofReal chance := by
  have threshold_pos : 0 < min tolerance (Real.log 2) / 903264 :=
    div_pos (lt_min tolerance_pos (Real.log_pos one_lt_two)) (by norm_num)
  obtain ⟨channelBound, reaches⟩ := exists_low_loss chance_pos threshold_pos
  refine ⟨channelBound, fun shape one_block one_pass wide units activationBound bound_pos variance
    variance_pos table little => ?_⟩
  obtain ⟨firstRate, firstRate_pos, decayBound, decayBound_pos, falls⟩ := reaches shape one_block
    one_pass wide units bound_pos variance variance_pos table little
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt bound => ?_⟩
  obtain ⟨secondRate, secondRate_pos, keeps⟩ := exists_rate_pacedRun_le_or_escapes
    (decayed := decays) (contDiff_jointLoss (shape := shape) activationBound decay)
    (jointLoss_nonneg activationBound decay_pos.le) (half_pos decay_pos)
    (decay_mul_sq_le_jointLoss activationBound decay_pos.le)
    (min tolerance (Real.log 2) / 903264) bound
  refine ⟨min firstRate secondRate, lt_min firstRate_pos secondRate_pos, fun rate rate_pos
    rate_lt => ?_⟩
  obtain ⟨first, slow⟩ := falls decay decay_pos decay_lt rate rate_pos
    (rate_lt.trans_le (min_le_left _ _))
  refine ⟨first, fun last after => ?_⟩
  obtain ⟨paceBound, paceBound_pos, paceBound_le, most⟩ := slow last after
  refine ⟨paceBound, paceBound_pos, (measure_mono fun start => mt fun low pace schedule => ?_).trans
    most⟩
  intro run step late
  have small := low pace schedule
  rcases le_or_gt step last with early | beyond
  · exact .inl (allRight_of_jointLoss_lt decay_pos.le (small step late early))
  · obtain ⟨more, rfl⟩ := Nat.exists_eq_add_of_lt beyond
    have pace_mem (past : ℕ) (coordinate : Coordinate (divisionShape shape)) :
        0 ≤ pace (last + past) coordinate ∧ pace (last + past) coordinate ≤ 1 :=
      schedule.rest _ (Nat.le_add_right _ _) coordinate
    have start_low := small last after le_rfl
    rw [add_assoc] at beyond ⊢
    rcases keeps rate rate_pos.le (rate_lt.trans_le (min_le_right _ _))
      (fun past => pace (last + past)) pace_mem (run last) start_low.le (more + 1) with
        ⟨past, before, coordinate, undecayed, far⟩ | lower
    · rw [← pacedRun_add] at far
      exact .inr ⟨beyond, last + past, by omega, coordinate, undecayed, far⟩
    · rw [← pacedRun_add] at lower
      exact .inl (allRight_of_jointLoss_lt decay_pos.le (lower.trans_lt start_low))

/-! The witness: every shape with one block, one pass, enough channels and one unit for each
question, with the variances of `exists_quiet_variance`. All weights but `Down` have the pace
`paceBound` for `first + 1000` steps, and after that all weights have the pace `1`. -/

example : ∃ channelBound : ℕ, ∀ shape : Shape, shape.layers = 1 → shape.passes = 1 →
    channelBound ≤ shape.width → Fintype.card Question ≤ shape.projectedWidth →
    ∃ variance, ∃ decay > 0, ∃ rate > 0, ∃ first : ℕ, ∃ paceBound > 0,
      initialLaw decays variance (undecayedStart (divisionShape shape)) {start |
        ∀ pace, SlowAtFirst paceBound (first + 1000) pace →
        let run := pacedRun (jointLoss (shape := shape) 6 decay) rate pace (WithLp.toLp 2 start)
        ∀ step ≥ first, AllRight 6 (1 / 100) (run step) ∨
          (first + 1000 < step ∧ ∃ past ≤ step, ∃ coordinate, ¬ decays coordinate ∧
            100 < |run past coordinate|)}ᶜ ≤ ENNReal.ofReal (1 / 100) := by
  obtain ⟨channelBound, answers⟩ := joint_training_answers (chance := 1 / 100)
    (tolerance := 1 / 100) (by norm_num) (by norm_num)
  refine ⟨channelBound, fun shape one_block one_pass wide units => ?_⟩
  obtain ⟨variance, positive, table, little⟩ := exists_quiet_variance shape
    (limit := rowEps * (1 / 100) ^ 2 / 40000) (by have := rowEps_pos; positivity)
  obtain ⟨decayBound, decayBound_pos, rates⟩ := answers shape one_block one_pass wide units
    (activationBound := 6) (by norm_num) variance (fun _ _ => positive _) table little
  obtain ⟨rateBound, rateBound_pos, runs⟩ := rates _ (half_pos decayBound_pos)
    (half_lt_self decayBound_pos) 100
  obtain ⟨first, most⟩ := runs _ (half_pos rateBound_pos) (half_lt_self rateBound_pos)
  exact ⟨variance, _, half_pos decayBound_pos, _, half_pos rateBound_pos, first,
    most (first + 1000) (Nat.le_add_right _ _)⟩

end Transformer.CapriMilli.Wide
