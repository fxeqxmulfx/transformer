module

public import Transformer.CapriMilli.Wide.JointRateAnswers

/-!
# A much wider Capri-Milli, all weights trained together at one learning rate: two readings

Two cases of `wide_joint_training_answers`, whose file says what is chosen by hand.

* **One rate for all weights** (`one_rate_training_answers`): plain gradient descent, the same rate
  for the table, all matrices, the offsets and the gains, from the first step to the last. Every
  question is answered right from some step on, until an offset or a gain passes a bound.
  Without this exception it holds for a rate that falls slowly enough (`JointFallAnswers.lean`), and
  at one rate up to any time chosen beforehand (`JointFallOne.lean`).
* **Right answers for good** (`one_rate_training_answers_held`): the table and all matrices move at
  one rate, and the offsets of the bands and the gains of the heads stay at their start, `0` and
  `1`. Then nothing can escape, because the weight decay bounds all weights that move.

The start decides. `JointTrap.lean`: from every start close enough to weights whose table and
matrices are `0`, gradient descent at one rate ends at no answers at all, for every width. So no
statement of this kind holds for all starts.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw undecayedStart)
open Transformer.Landscape.SaddleAvoidance (gradientStep)

namespace Transformer.CapriMilli.Wide

/-- **Gradient descent on all weights at one rate answers every question right until an offset or a
gain passes `bound`**, with probability as close to `1` as one likes, for a wide enough layer. The
bound is free and is chosen before the rate. That no offset or gain ever passes it is not proved. -/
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

/-! The witnesses. The first is for the conditions before the network. The second has a network, a
law of the start with a positive variance for every matrix, a decay and a rate for which gradient
descent at one rate answers all questions with a loss below `1 / 100`, except with a probability of
at most `1 / 100`; they satisfy the conditions inside both statements, which are the same. -/

example := one_rate_training_answers (chance := 1 / 100) (tolerance := 1 / 100)
  (level := 1 / 10 ^ 16) (by norm_num) (by norm_num) (by norm_num) le_rfl

example : ∃ heads bands units : ℕ+, ∃ table attention out up down : NNReal,
    (0 < table ∧ 0 < attention ∧ 0 < out ∧ 0 < up ∧ 0 < down) ∧
    ∃ decay > 0, ∃ rate > 0, ∃ first : ℕ,
      initialLaw decays (startVariance table attention out up down)
        (undecayedStart (divisionShape (widened heads bands units))) {start |
          ∀ step ≥ first, AllRight (shape := widened heads bands units) 6 (1 / 100)
            ((pacedStep (jointLoss (shape := widened heads bands units) 6 decay) rate
              fun coordinate => if decays coordinate then 1 else 0)^[step]
                (WithLp.toLp 2 start))}ᶜ ≤ ENNReal.ofReal (1 / 100) := by
  have eps_pos := rowEps_pos
  obtain ⟨channelBound, answers⟩ := one_rate_training_answers_held (chance := 1 / 100)
    (tolerance := 1 / 100) (level := 1 / 10 ^ 16) (by norm_num) (by norm_num) (by norm_num) le_rfl
  set heads : ℕ+ := ⟨channelBound + 1, Nat.succ_pos _⟩ with heads_eq
  have wide : channelBound ≤ channelsOf heads 1 := by
    change _ ≤ (channelBound + 1) * (2 * 1)
    omega
  have channels := channelsOf_pos heads 1
  set limit : ℝ := 1 / 10 ^ 16 * rowEps * (1 / 100) ^ 2 / 5000 / (channelsOf heads 1 : ℝ) ^ 4
  have limit_pos : 0 < limit := by positivity
  have table_pos : 0 < 1 / 10 ^ 16 * rowEps := by positivity
  obtain ⟨unitBound, downBound, downBound_pos, units_answer⟩ := answers heads 1 wide
    (activationBound := 6) (by norm_num) ⟨_, table_pos.le⟩ 1 ⟨limit, limit_pos.le⟩ 1 rfl one_pos
      limit_pos one_pos (le_of_eq (by
        change (channelsOf heads 1 : ℝ) ^ 4 * (1 * limit) = _
        rw [one_mul]
        exact mul_div_cancel₀ _ (by positivity)))
  set units : ℕ+ := ⟨unitBound + 1, Nat.succ_pos _⟩ with units_eq
  have count_pos : (0 : ℝ) < (units : ℕ) := by exact_mod_cast units.pos
  have down_pos : 0 < downBound / ((units : ℕ) : ℝ) ^ 2 := by positivity
  obtain ⟨decayBound, decayBound_pos, rates⟩ := units_answer units (Nat.le_succ _)
    ⟨_, down_pos.le⟩ (le_of_eq (mul_div_cancel₀ _ (by positivity)))
  obtain ⟨rateBound, rateBound_pos, runs⟩ := rates _ (half_pos decayBound_pos)
    (half_lt_self decayBound_pos)
  obtain ⟨first, most⟩ := runs _ (half_pos rateBound_pos) (half_lt_self rateBound_pos)
  exact ⟨heads, 1, units, _, _, _, _, _, ⟨table_pos, one_pos, limit_pos, one_pos, down_pos⟩, _,
    half_pos decayBound_pos, _, half_pos rateBound_pos, first, most⟩

end Transformer.CapriMilli.Wide
