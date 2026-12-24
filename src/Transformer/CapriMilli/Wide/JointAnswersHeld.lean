module

public import Transformer.CapriMilli.Wide.JointAnswers
public import Transformer.CapriMilli.Wide.Features

/-!
# A much wider Capri-Milli, the table and all matrices trained together: right answers for good

`joint_training_answers` leaves one way out: after a number of steps chosen beforehand an offset or
a gain may pass a bound, because the weight decay does not act on them. Here the offsets of the
bands and the gains of the heads stay at their start, `0` and `1`, and the table and all matrices
train together. Then there is no way out (`joint_training_answers_held`): with probability at least
`1 - chance` over the start, every question is answered right, with a loss below `tolerance`, at
every step from some step on.

The program of `experiments/capri_milli_v3` trains the offsets and the gains too. All the choices
that the head of `JointAnswers.lean` names are made here as well.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw undecayedStart)

namespace Transformer.CapriMilli.Wide

/-- The offsets and the gains start at `0` and `1`. -/
theorem abs_undecayedStart_le_one {shape : Shape} (coordinate : Coordinate shape) :
    |undecayedStart shape coordinate| ≤ 1 := by
  cases coordinate <;> simp [undecayedStart]

/-- **The table and all matrices trained together answer every question right from some step on**,
with probability as close to `1` as one likes, if the offsets and the gains stay at their start.
The head of `JointAnswers.lean` says what is chosen by hand. -/
theorem joint_training_answers_held {chance tolerance : ℝ} (chance_pos : 0 < chance)
    (tolerance_pos : 0 < tolerance) :
    ∃ channelBound : ℕ, ∀ shape : Shape, shape.layers = 1 → shape.passes = 1 →
      channelBound ≤ shape.width → Fintype.card Question ≤ shape.projectedWidth →
      ∀ {activationBound : ℝ}, 0 < activationBound →
      ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      (∀ token channel, (variance (.table token channel) : ℝ) = rowEps / 24) →
      valueVariance variance (lastBlock _) * outVariance variance (lastBlock _) ≤
        rowEps * chance ^ 2 / 40000 →
      ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∃ first : ℕ, ∀ last ≥ first, ∃ paceBound > 0,
      initialLaw decays variance (undecayedStart (divisionShape shape)) {start |
        ∀ pace, SlowAtFirst paceBound last pace →
        (∀ step coordinate, ¬ decays coordinate → pace step coordinate = 0) →
        ∀ step ≥ first, AllRight activationBound tolerance
          (pacedRun (jointLoss (shape := shape) activationBound decay) rate pace
            (WithLp.toLp 2 start) step)}ᶜ ≤ ENNReal.ofReal chance := by
  obtain ⟨channelBound, answers⟩ := joint_training_answers chance_pos tolerance_pos
  refine ⟨channelBound, fun shape one_block one_pass wide units activationBound bound_pos variance
    variance_pos table little => ?_⟩
  obtain ⟨decayBound, decayBound_pos, rates⟩ := answers shape one_block one_pass wide units
    bound_pos variance variance_pos table little
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt => ?_⟩
  obtain ⟨rateBound, rateBound_pos, runs⟩ := rates decay decay_pos decay_lt 1
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨first, most⟩ := runs rate rate_pos rate_lt
  refine ⟨first, fun last after => ?_⟩
  obtain ⟨paceBound, paceBound_pos, right⟩ := most last after
  refine ⟨paceBound, paceBound_pos, (measure_mono_ae ?_).trans right⟩
  filter_upwards [ae_agrees decays variance (undecayedStart (divisionShape shape))] with start same
  refine mt fun ends pace schedule held step late => ?_
  refine (ends pace schedule step late).resolve_right ?_
  rintro ⟨-, past, -, coordinate, undecayed, far⟩
  rw [pacedRun_of_held _ _ _ fun step => held step coordinate undecayed] at far
  change 1 < |start coordinate| at far
  rw [same coordinate undecayed] at far
  exact far.not_ge (abs_undecayedStart_le_one coordinate)

/-! The witness: every shape with one block, one pass, enough channels and one unit for each
question, with the variances of `exists_quiet_variance`. -/

example : ∃ channelBound : ℕ, ∀ shape : Shape, shape.layers = 1 → shape.passes = 1 →
    channelBound ≤ shape.width → Fintype.card Question ≤ shape.projectedWidth →
    ∃ variance, ∃ decay > 0, ∃ rate > 0, ∃ first : ℕ, ∃ paceBound > 0,
      initialLaw decays variance (undecayedStart (divisionShape shape)) {start |
        ∀ pace, SlowAtFirst paceBound first pace →
        (∀ step coordinate, ¬ decays coordinate → pace step coordinate = 0) →
        ∀ step ≥ first, AllRight 6 (1 / 100) (pacedRun (jointLoss (shape := shape) 6 decay) rate
          pace (WithLp.toLp 2 start) step)}ᶜ ≤ ENNReal.ofReal (1 / 100) := by
  obtain ⟨channelBound, answers⟩ := joint_training_answers_held (chance := 1 / 100)
    (tolerance := 1 / 100) (by norm_num) (by norm_num)
  refine ⟨channelBound, fun shape one_block one_pass wide units => ?_⟩
  obtain ⟨variance, positive, table, little⟩ := exists_quiet_variance shape
    (limit := rowEps * (1 / 100) ^ 2 / 40000) (by have := rowEps_pos; positivity)
  obtain ⟨decayBound, decayBound_pos, rates⟩ := answers shape one_block one_pass wide units
    (activationBound := 6) (by norm_num) variance (fun _ _ => positive _) table little
  obtain ⟨rateBound, rateBound_pos, runs⟩ := rates _ (half_pos decayBound_pos)
    (half_lt_self decayBound_pos)
  obtain ⟨first, most⟩ := runs _ (half_pos rateBound_pos) (half_lt_self rateBound_pos)
  exact ⟨variance, _, half_pos decayBound_pos, _, half_pos rateBound_pos, first,
    most first le_rfl⟩

end Transformer.CapriMilli.Wide
