module

public import Transformer.CapriMilli.Wide.JointBlocksLowWidths
public import Transformer.CapriMilli.Wide.JointBlocksRegion
public import Transformer.CapriMilli.Wide.JointFallAnswers

/-!
# A much wider Capri-Milli, all weights trained together: many blocks, right answers for good

**`blocks_training_answers_for_good`.** Capri-Milli v3 with one pass, enough blocks, more than `97`
channels and at least one unit of the feed-forward layer for each of the `903264` questions
`q = (a / b + c) mod 97`; the table starts with the variance `1 / width` of the program. No weight
has to be frozen: every step of the training is a step of gradient descent on the loss of all
weights over all questions, in which every weight may move. The training has two parts.

* One stage for each block (`releasedRun`). `Down` of this block moves at the full rate, every
  other weight at any pace between `0` and `paceBound` times the rate, by any schedule.
* After the stages one rate for all weights (`descentRun`), with any small weight decay `last`. The
  rate has to stay below a ceiling, a positive number for each time that only falls, for the reason
  given in `JointFallRates.lean`: nothing keeps the offsets and the gains bounded.

With a probability as near to `1` as one likes over the draw of all numbers, every question is
answered right, with a loss below `tolerance`, at every step of the second part, for ever, and this
for all such schedules at once. One number of blocks serves all widths.

What is chosen by hand and is not the recorded training (`experiments/capri_milli_v3`): `Out` of the
blocks after the first and all `Down` are `0` at the beginning, and `Down` of a block takes its
drawn value at the beginning of its stage; the stages and the slow paces in them; the weight decay
of each stage; `903264` units or more in place of `128`, and many blocks in place of `4`; plain
gradient descent on all questions in real arithmetic in place of AdamW on drawn batches of a part of
them. The bounds, the ceiling and the numbers of blocks and steps exist and are not computed.

The first part does the learning, and in it the weights other than one matrix are slow. The theorem
does not say that one common rate for all weights from the first step on would learn the table at
this start. `JointFallAnswers.lean` proves that for another start and far more channels.
-/

@[expose] public section

open Filter MeasureTheory
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- **From a region of a low loss gradient descent on all weights never leaves the right answers**,
if the weight decay is small for the region and the rate stays below a ceiling. The ceiling serves
the whole region. -/
theorem exists_ceiling_lowRegion {activationBound tolerance size decay : ℝ}
    (decay_pos : 0 < decay)
    (light : decay / 2 * size ≤ min tolerance (Real.log 2) / 903264 / 2) :
    ∃ ceiling : ℝ → ℝ, (∀ time, 0 < ceiling time) ∧ Antitone ceiling ∧
      ∀ weights ∈ lowRegion (shape := shape) activationBound
        (min tolerance (Real.log 2) / 903264 / 2) size,
      ∀ rates : ℕ → ℝ, (∀ step, 0 < rates step ∧ rates step ≤ ceiling (elapsed rates step)) →
      ∀ step, AllRight (shape := shape) activationBound tolerance (descentRun
        (jointLoss (shape := shape) activationBound decay) rates (WithLp.toLp 2 weights) step) := by
  set level := min tolerance (Real.log 2) / 903264 with level_eq
  have nonneg := jointLoss_nonneg (shape := shape) activationBound decay_pos.le
  obtain ⟨ceiling, below⟩ := exists_ceiling (decayed := decays)
    (contDiff_jointLoss (shape := shape) activationBound decay) nonneg (half_pos decay_pos)
      (decay_mul_sq_le_jointLoss activationBound decay_pos.le) 2 level
  refine ⟨ceiling, below.positive, below.antitone, fun weights inside rates rates_mem step => ?_⟩
  have start : jointLoss (shape := shape) activationBound decay (WithLp.toLp 2 weights) <
      level := by
    have squares := mul_le_mul_of_nonneg_left inside.2.1.le (half_pos decay_pos).le
    have mean := inside.1
    change _ + decay / 2 * decayedSquares weights < level
    linarith
  have lower := below.antitone_loss nonneg rates_mem (pace := fun _ => 1)
    (fun _ _ => ⟨zero_le_one, le_rfl⟩) start.le (fun coordinate undecayed =>
      (inside.2.2 coordinate undecayed).le) (Nat.zero_le step)
  rw [descentRun_eq]
  exact allRight_of_jointLoss_lt decay_pos.le (lower.trans_lt start)

/-- **Many blocks, all weights may train at every step: right answers for good.** The head of the
file says what is chosen by hand and what is not claimed. -/
theorem blocks_training_answers_for_good {chance : ENNReal} (chance_pos : 0 < chance)
    {tolerance : ℝ} (tolerance_pos : 0 < tolerance) :
    ∃ least : ℕ, ∀ shape : Shape, shape.passes = 1 → least ≤ shape.layers → 97 < shape.width →
      903264 ≤ shape.projectedWidth → ∀ activationBound > (0 : ℝ), ∃ rateBound > (0 : ℝ),
      ∀ rate, 0 < rate → rate < rateBound → ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      (∀ token channel, variance (.table token channel) = 1 / shape.width) →
      ∃ decay : ℕ → ℝ, (∀ stage, 0 < decay stage) ∧ ∃ steps : ℕ → ℕ, ∃ paceBound > (0 : ℝ),
      ∃ decayBound > (0 : ℝ), ∀ last, 0 < last → last < decayBound →
      ∃ ceiling : ℝ → ℝ, (∀ time, 0 < ceiling time) ∧ Antitone ceiling ∧
      initialLaw decays variance (undecayedStart (divisionShape shape)) {draw |
          ∀ pace, SlowOthers paceBound pace →
          ∀ rates : ℕ → ℝ, (∀ step, 0 < rates step ∧ rates step ≤ ceiling (elapsed rates step)) →
          ∀ step, AllRight (shape := shape) activationBound tolerance
            (descentRun (jointLoss (shape := shape) activationBound last) rates (WithLp.toLp 2
              (releasedRun activationBound ⟨rate, decay, steps⟩ pace draw shape.layers)) step)}ᶜ ≤
        chance := by
  have threshold_pos : 0 < min tolerance (Real.log 2) / 903264 / 2 :=
    half_pos (div_pos (lt_min tolerance_pos (Real.log_pos one_lt_two)) (by norm_num))
  have half_pos := ENNReal.half_pos chance_pos.ne'
  obtain ⟨least, low⟩ := exists_blocks_low_everyWidth half_pos.ne' threshold_pos
  refine ⟨least, fun shape one_pass many room units activationBound bound_pos => ?_⟩
  obtain ⟨rateBound, rateBound_pos, rates⟩ :=
    exists_lowRegion one_pass room units bound_pos threshold_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt variance variance_pos table => ?_⟩
  obtain ⟨decay, decay_pos, steps, size, paceBound, paceBound_pos, most⟩ :=
    rates rate rate_pos rate_lt variance variance_pos _ half_pos
  refine ⟨decay, decay_pos, steps, paceBound, paceBound_pos,
    min tolerance (Real.log 2) / 903264 / 2 / (|size| + 1), by positivity,
      fun last last_pos last_lt => ?_⟩
  obtain ⟨ceiling, positive, antitone, keeps⟩ := exists_ceiling_lowRegion (shape := shape)
    (activationBound := activationBound) (tolerance := tolerance) (size := size) last_pos (by
      have := (lt_div_iff₀ (by positivity)).1 last_lt
      nlinarith [le_abs_self size, abs_nonneg size])
  refine ⟨ceiling, positive, antitone, ((measure_mono fun draw => mt fun ends pace slow rates
    rates_mem step => keeps _ (ends pace slow) rates rates_mem step).trans most).trans ?_⟩
  exact (add_le_add_left (low shape room.le one_pass many variance _ table) _).trans
    (ENNReal.add_halves chance).le

/-! The witnesses: the region of the size `0`, and `4` heads of `16` bands with one unit for each
question, the bound `6` of the activation, the variances of the program and as many blocks as it
takes. The other weights have the pace `paceBound` in all stages. The rates after the stages fall,
and their sum grows without a bound. -/

example := exists_ceiling_lowRegion (shape := trainedShape) (activationBound := 6)
  (tolerance := 1 / 100) (size := 0) (decay := 1) one_pos (by
    have := Real.log_pos one_lt_two
    rw [mul_zero]
    positivity)

/-- One pass, `4` heads of `16` bands, one unit for each question, any number of blocks. -/
private abbrev withBlocks (blocks : ℕ+) : Shape := ⟨⟨97, 4, 16, blocks, 3, some 903264⟩, 1⟩

example : ∃ blocks : ℕ+, ∃ weights, ∃ decay > 0, ∃ rates : ℕ → ℝ, Tendsto (elapsed rates) atTop
    atTop ∧ ∀ step, AllRight (shape := withBlocks blocks) 6 (1 / 100)
      (descentRun (jointLoss (shape := withBlocks blocks) 6 decay) rates weights step) := by
  obtain ⟨least, answers⟩ := blocks_training_answers_for_good (chance := 1 / 100) (by simp)
    (tolerance := 1 / 100) (by norm_num)
  have units : 0 < (withBlocks least.succPNat).projectedWidth := show 0 < 903264 by norm_num
  obtain ⟨rateBound, rateBound_pos, runs⟩ := answers (withBlocks least.succPNat) rfl
    (Nat.le_succ least) (show 97 < 128 by norm_num) (show 903264 ≤ 903264 from le_rfl) 6
      (by norm_num)
  obtain ⟨decay, -, steps, paceBound, paceBound_pos, decayBound, decayBound_pos, lasts⟩ :=
    runs _ (half_pos rateBound_pos) (half_lt_self rateBound_pos) (programVariance _)
      (fun coordinate _ => programVariance_pos units coordinate) fun _ _ => rfl
  obtain ⟨ceiling, positive, antitone, most⟩ := lasts _ (half_pos decayBound_pos)
    (half_lt_self decayBound_pos)
  have := isProbabilityMeasure_initialLaw decays
    (programVariance (divisionShape (withBlocks least.succPNat))) (undecayedStart _)
  obtain ⟨draw, good⟩ := exists_of_measure_compl_lt_one
    (most.trans_lt (ENNReal.div_lt_of_lt_mul (by norm_num)))
  obtain ⟨rates, rates_mem, -, endless, -⟩ := exists_rates_below positive antitone one_pos
  exact ⟨_, _, _, half_pos decayBound_pos, rates, endless,
    good _ (slowOthers_even paceBound_pos) rates rates_mem⟩

end Transformer.CapriMilli.Wide
