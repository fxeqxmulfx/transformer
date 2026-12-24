module

public import Transformer.CapriMilli.Wide.JointRateAnswers

/-!
# A much wider Capri-Milli, all weights trained together at one learning rate: two readings

Two cases of `wide_joint_training_answers`, whose file says what is chosen by hand.

* **One rate for all weights** (`one_rate_training_answers`): plain gradient descent, the same rate
  for the table, all matrices, the offsets and the gains, from the first step to the last. Every
  question is answered right from some step on, until an offset or a gain passes a bound.
* **Right answers for good** (`one_rate_training_answers_held`): the table and all matrices move at
  one rate, and the offsets of the bands and the gains of the heads stay at their start, `0` and
  `1`. Then nothing can escape, because the weight decay bounds all weights that move.

Together with `JointTrap.lean` the start decides: from starts near the zero weights, which have a
positive probability for every width, the same training ends at no answers at all. The probability
of those starts is below `chance` here.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw undecayedStart)
open Transformer.Landscape.SaddleAvoidance (gradientStep)

namespace Transformer.CapriMilli.Wide

/-- **Gradient descent on all weights at one rate answers every question right**, with probability
as close to `1` as one likes, for a wide enough layer. -/
theorem one_rate_training_answers {chance tolerance level : ℝ} (chance_pos : 0 < chance)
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
          let run : ℕ → EuclideanSpace ℝ (Coordinate (divisionShape (widened heads bands units))) :=
            fun step => (gradientStep (jointLoss (shape := widened heads bands units)
              activationBound decay) rate)^[step] (WithLp.toLp 2 start)
          ∀ step ≥ first,
            AllRight (shape := widened heads bands units) activationBound tolerance (run step) ∨
              ∃ past, first ≤ past ∧ past ≤ step ∧ ∃ coordinate, ¬ decays coordinate ∧
                bound < |run past coordinate|}ᶜ ≤ ENNReal.ofReal chance := by
  obtain ⟨channelBound, answers⟩ :=
    wide_joint_training_answers chance_pos tolerance_pos level_pos level_le
  refine ⟨channelBound, fun heads bands wide activationBound bound_pos table attention out up
    table_eq attention_pos out_pos up_pos little => ?_⟩
  obtain ⟨unitBound, downBound, downBound_pos, units_answer⟩ := answers heads bands wide bound_pos
    table attention out up table_eq attention_pos out_pos up_pos little
  refine ⟨unitBound, downBound, downBound_pos, fun units enough down down_le => ?_⟩
  obtain ⟨decayBound, decayBound_pos, rates⟩ := units_answer units enough down down_le
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt bound => ?_⟩
  obtain ⟨rateBound, rateBound_pos, runs⟩ := rates decay decay_pos decay_lt bound
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨first, most⟩ := runs rate rate_pos rate_lt
  refine ⟨first, (measure_mono fun start => mt fun ends => ?_).trans most⟩
  have plain := ends (fun _ => 1) (fun _ _ _ => rfl) fun _ _ => ⟨zero_le_one, le_rfl⟩
  simp only [pacedRun_const, pacedStep_one] at plain
  exact plain

/-- **Right answers for good**: the table and all matrices train at one rate, and the offsets and
the gains stay at their start. -/
theorem one_rate_training_answers_held {chance tolerance level : ℝ} (chance_pos : 0 < chance)
    (tolerance_pos : 0 < tolerance) (level_pos : 0 < level) (level_le : level ≤ 1 / 10 ^ 16) :
    ∃ channelBound : ℕ, ∀ heads bands : ℕ+, channelBound ≤ channelsOf heads bands →
      ∀ {activationBound : ℝ}, 0 < activationBound →
      ∀ table attention out up : NNReal, (table : ℝ) = level * rowEps → 0 < attention → 0 < out →
      0 < up → (channelsOf heads bands : ℝ) ^ 4 * (attention * out) ≤
        level * rowEps * chance ^ 2 / 5000 →
      ∃ unitBound : ℕ, ∃ downBound > 0, ∀ units : ℕ+, unitBound ≤ units →
      ∀ down : NNReal, ((units : ℕ) : ℝ) ^ 2 * down ≤ downBound →
      ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∃ first : ℕ,
      initialLaw decays (startVariance table attention out up down)
        (undecayedStart (divisionShape (widened heads bands units))) {start |
          ∀ step ≥ first, AllRight (shape := widened heads bands units) activationBound tolerance
            ((pacedStep (jointLoss (shape := widened heads bands units) activationBound decay) rate
              fun coordinate => if decays coordinate then 1 else 0)^[step]
                (WithLp.toLp 2 start))}ᶜ ≤ ENNReal.ofReal chance := by
  obtain ⟨channelBound, answers⟩ :=
    wide_joint_training_answers chance_pos tolerance_pos level_pos level_le
  refine ⟨channelBound, fun heads bands wide activationBound bound_pos table attention out up
    table_eq attention_pos out_pos up_pos little => ?_⟩
  obtain ⟨unitBound, downBound, downBound_pos, units_answer⟩ := answers heads bands wide bound_pos
    table attention out up table_eq attention_pos out_pos up_pos little
  refine ⟨unitBound, downBound, downBound_pos, fun units enough down down_le => ?_⟩
  obtain ⟨decayBound, decayBound_pos, rates⟩ := units_answer units enough down down_le
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt => ?_⟩
  obtain ⟨rateBound, rateBound_pos, runs⟩ := rates decay decay_pos decay_lt 1
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨first, most⟩ := runs rate rate_pos rate_lt
  refine ⟨first, (measure_mono_ae ?_).trans most⟩
  filter_upwards [ae_agrees decays (startVariance table attention out up down)
    (undecayedStart (divisionShape (widened heads bands units)))] with start same
  refine mt fun ends step late => ?_
  have held := ends (fun _ coordinate => if decays coordinate then 1 else 0)
    (fun _ _ entry => ite_eq_left rfl)
    (fun _ coordinate => by split_ifs <;> norm_num) step late
  rw [pacedRun_const] at held
  refine held.resolve_right ?_
  rintro ⟨past, -, -, coordinate, undecayed, far⟩
  have stays := pacedRun_of_held (jointLoss (shape := widened heads bands units) activationBound
    decay) rate (pace := fun _ coordinate => if decays coordinate then 1 else 0)
    (WithLp.toLp 2 start) (coordinate := coordinate) (fun _ => ite_eq_right undecayed) past
  rw [stays] at far
  change 1 < |start coordinate| at far
  rw [same coordinate undecayed] at far
  exact far.not_ge (abs_undecayedStart_le_one coordinate)

end Transformer.CapriMilli.Wide
