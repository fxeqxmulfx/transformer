module

public import Transformer.CapriMilli.Wide.JointFallAnswers

/-!
# A much wider Capri-Milli, all weights trained together: one rate up to any time

**`one_rate_training_answers_until`.** In the setting of `JointFallAnswers.lean` all weights, the
offsets and the gains too, train by plain gradient descent at one constant rate. For every time
chosen beforehand there is a bound of the rate: below it, with probability at least `1 - chance`
over the start, every question is answered right at every step from some step on up to this time.
Time is the number of steps times the rate. The step from which on the answers are right comes at a
time of at most `reach`, whatever the rate and the chosen time are.

`one_rate_training_answers` in `JointRateOne.lean` follows the run beyond every time, but there an
offset or a gain may pass a bound. Here the time is short enough for the rate that none can.

The witnesses are for both theorems: a network and a law of the start, with a positive variance for
the table and every matrix. What is chosen by hand is said at the head of `JointRateAnswers.lean`.
-/

@[expose] public section

open Filter MeasureTheory
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw undecayedStart)
open Transformer.Landscape.SaddleAvoidance (gradientStep)

namespace Transformer.CapriMilli.Wide

/-- If the rates stay at `rate` up to the time `horizon`, they are `rate` at every step that is made
before this time. -/
theorem rates_eq_of_le {rates : ℕ → ℝ} {rate horizon : ℝ} (rate_nonneg : 0 ≤ rate)
    (stays : ∀ step, elapsed rates step ≤ horizon → rates step = rate) {step : ℕ}
    (early : step * rate ≤ horizon) : ∀ past < step, rates past = rate := by
  have known (past : ℕ) (before : past ≤ step) : elapsed rates past = past * rate := by
    induction past with
    | zero => simp
    | succ past previous =>
      have earlier := previous (by omega)
      have : (past : ℝ) ≤ step := by exact_mod_cast (by omega : past ≤ step)
      rw [elapsed_succ, stays past (by rw [earlier]; nlinarith), earlier]
      push_cast
      ring
  intro past before
  have : (past : ℝ) ≤ step := by exact_mod_cast before.le
  exact stays past (by rw [known past before.le]; nlinarith)

/-- **Gradient descent on all weights at one constant rate answers every question right up to any
time chosen beforehand**, with probability as close to `1` as one likes, for a wide enough layer. -/
theorem one_rate_training_answers_until {chance tolerance level : ℝ} (chance_pos : 0 < chance)
    (tolerance_pos : 0 < tolerance) (level_pos : 0 < level) (level_le : level ≤ 1 / 10 ^ 16) :
    ∃ channelBound : ℕ, ∀ heads bands : ℕ+, channelBound ≤ channelsOf heads bands →
      ∀ {activationBound : ℝ}, 0 < activationBound →
      ∀ table attention out up : NNReal, (table : ℝ) = level * rowEps → 0 < attention → 0 < out →
      0 < up → (channelsOf heads bands : ℝ) ^ 4 * (attention * out) ≤
        level * rowEps * chance ^ 2 / 5000 →
      ∃ unitBound : ℕ, ∃ downBound > 0, ∀ units : ℕ+, unitBound ≤ units →
      ∀ down : NNReal, ((units : ℕ) : ℝ) ^ 2 * down ≤ downBound →
      ∃ decayBound > 0, ∃ reach : ℝ, ∀ decay, 0 < decay → decay < decayBound → ∀ horizon : ℝ,
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∃ first : ℕ, first * rate ≤ reach ∧
      initialLaw decays (startVariance table attention out up down)
        (undecayedStart (divisionShape (widened heads bands units))) {start |
          ∀ step ≥ first, step * rate ≤ horizon →
            AllRight (shape := widened heads bands units) activationBound tolerance
              ((gradientStep (jointLoss (shape := widened heads bands units) activationBound decay)
                rate)^[step] (WithLp.toLp 2 start))}ᶜ ≤ ENNReal.ofReal chance := by
  obtain ⟨channelBound, answers⟩ :=
    falling_rate_training_answers chance_pos tolerance_pos level_pos level_le
  refine ⟨channelBound, fun heads bands wide activationBound bound_pos table attention out up
    table_eq attention_pos out_pos up_pos little => ?_⟩
  obtain ⟨unitBound, downBound, downBound_pos, units_answer⟩ := answers heads bands wide bound_pos
    table attention out up table_eq attention_pos out_pos up_pos little
  refine ⟨unitBound, downBound, downBound_pos, fun units enough down down_le => ?_⟩
  obtain ⟨decayBound, decayBound_pos, reach, ceilings⟩ := units_answer units enough down down_le
  refine ⟨decayBound, decayBound_pos, reach, fun decay decay_pos decay_lt horizon => ?_⟩
  obtain ⟨ceiling, positive, antitone, runs⟩ := ceilings decay decay_pos decay_lt
  refine ⟨ceiling (max horizon reach), positive _, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨rates, rates_mem, -, endless, stays⟩ := exists_rates_below positive antitone rate_pos
  replace stays (step : ℕ) (early : elapsed rates step ≤ max horizon reach) : rates step = rate :=
    stays step (rate_lt.le.trans (antitone early))
  obtain ⟨first, soon, most⟩ := runs rates rates_mem endless
  have constant (past : ℕ) (before : past < first) : rates past = rate :=
    stays past ((elapsed_mono (fun step => (rates_mem step).1.le) before.le).trans
      (soon.trans (le_max_right _ _)))
  refine ⟨first, ?_, (measure_mono fun start => mt fun ends step late early => ?_).trans most⟩
  · refine le_trans (le_of_eq ?_) soon
    rw [elapsed, Finset.sum_congr rfl fun past before => constant past (Finset.mem_range.1 before)]
    simp
  · have right := ends step late
    rwa [descentRun_of_const _ _ (rates_eq_of_le rate_pos.le stays
      (early.trans (le_max_left _ _)))] at right

/-! The witnesses. -/

example := rates_eq_of_le (rates := fun _ => 1) (rate := 1) (horizon := 5) zero_le_one
  (fun _ _ => rfl) (step := 3) (by norm_num)

/-- A network and a law of its start that meet every condition of the two theorems. -/
private theorem exists_network (channelBound : ℕ) : ∃ heads bands : ℕ+,
    channelBound ≤ channelsOf heads bands ∧ ∃ table attention out up : NNReal,
      (table : ℝ) = 1 / 10 ^ 16 * rowEps ∧ 0 < table ∧ 0 < attention ∧ 0 < out ∧ 0 < up ∧
      (channelsOf heads bands : ℝ) ^ 4 * (attention * out) ≤
        1 / 10 ^ 16 * rowEps * (1 / 100) ^ 2 / 5000 := by
  have eps_pos := rowEps_pos
  set heads : ℕ+ := ⟨channelBound + 1, Nat.succ_pos _⟩ with heads_eq
  have channels := channelsOf_pos heads 1
  set limit : ℝ := 1 / 10 ^ 16 * rowEps * (1 / 100) ^ 2 / 5000 / (channelsOf heads 1 : ℝ) ^ 4
  have limit_pos : 0 < limit := by positivity
  have table_pos : 0 < 1 / 10 ^ 16 * rowEps := by positivity
  refine ⟨heads, 1, ?_, ⟨_, table_pos.le⟩, 1, ⟨limit, limit_pos.le⟩, 1, rfl, table_pos, one_pos,
    limit_pos, one_pos, le_of_eq ?_⟩
  · change _ ≤ (channelBound + 1) * (2 * 1)
    omega
  · change (channelsOf heads 1 : ℝ) ^ 4 * (1 * limit) = _
    rw [one_mul]
    exact mul_div_cancel₀ _ (by positivity)

example : ∃ heads bands units : ℕ+, ∃ table attention out up down : NNReal,
    (0 < table ∧ 0 < attention ∧ 0 < out ∧ 0 < up ∧ 0 < down) ∧
    ∃ decay > 0, ∃ rates : ℕ → ℝ, (∀ step, 0 < rates step) ∧ Antitone rates ∧
      Tendsto (elapsed rates) atTop atTop ∧ ∃ first : ℕ,
      initialLaw decays (startVariance table attention out up down)
        (undecayedStart (divisionShape (widened heads bands units))) {start |
          ∀ step ≥ first, AllRight (shape := widened heads bands units) 6 (1 / 100)
            (descentRun (jointLoss (shape := widened heads bands units) 6 decay) rates
              (WithLp.toLp 2 start) step)}ᶜ ≤ ENNReal.ofReal (1 / 100) := by
  obtain ⟨channelBound, answers⟩ := falling_rate_training_answers (chance := 1 / 100)
    (tolerance := 1 / 100) (level := 1 / 10 ^ 16) (by norm_num) (by norm_num) (by norm_num) le_rfl
  obtain ⟨heads, bands, wide, table, attention, out, up, table_eq, table_pos, attention_pos,
    out_pos, up_pos, little⟩ := exists_network channelBound
  obtain ⟨unitBound, downBound, downBound_pos, units_answer⟩ := answers heads bands wide
    (activationBound := 6) (by norm_num) table attention out up table_eq attention_pos out_pos
      up_pos little
  set units : ℕ+ := ⟨unitBound + 1, Nat.succ_pos _⟩ with units_eq
  have count_pos : (0 : ℝ) < (units : ℕ) := by exact_mod_cast units.pos
  have down_pos : 0 < downBound / ((units : ℕ) : ℝ) ^ 2 := by positivity
  obtain ⟨decayBound, decayBound_pos, reach, ceilings⟩ := units_answer units (Nat.le_succ _)
    ⟨_, down_pos.le⟩ (le_of_eq (mul_div_cancel₀ _ (by positivity)))
  obtain ⟨ceiling, positive, antitone, runs⟩ := ceilings _ (half_pos decayBound_pos)
    (half_lt_self decayBound_pos)
  obtain ⟨rates, rates_mem, falls, endless, -⟩ := exists_rates_below positive antitone one_pos
  obtain ⟨first, -, most⟩ := runs rates rates_mem endless
  exact ⟨heads, bands, units, _, _, _, _, _, ⟨table_pos, attention_pos, out_pos, up_pos, down_pos⟩,
    _, half_pos decayBound_pos, rates, fun step => (rates_mem step).1, falls, endless, first, most⟩

example : ∃ heads bands units : ℕ+, ∃ table attention out up down : NNReal,
    (0 < table ∧ 0 < attention ∧ 0 < out ∧ 0 < up ∧ 0 < down) ∧
    ∃ decay > 0, ∃ rate > 0, ∃ first : ℕ, ∃ last ≥ first + 1000,
      initialLaw decays (startVariance table attention out up down)
        (undecayedStart (divisionShape (widened heads bands units))) {start |
          ∀ step ≥ first, step ≤ last →
            AllRight (shape := widened heads bands units) 6 (1 / 100)
              ((gradientStep (jointLoss (shape := widened heads bands units) 6 decay) rate)^[step]
                (WithLp.toLp 2 start))}ᶜ ≤ ENNReal.ofReal (1 / 100) := by
  obtain ⟨channelBound, answers⟩ := one_rate_training_answers_until (chance := 1 / 100)
    (tolerance := 1 / 100) (level := 1 / 10 ^ 16) (by norm_num) (by norm_num) (by norm_num) le_rfl
  obtain ⟨heads, bands, wide, table, attention, out, up, table_eq, table_pos, attention_pos,
    out_pos, up_pos, little⟩ := exists_network channelBound
  obtain ⟨unitBound, downBound, downBound_pos, units_answer⟩ := answers heads bands wide
    (activationBound := 6) (by norm_num) table attention out up table_eq attention_pos out_pos
      up_pos little
  set units : ℕ+ := ⟨unitBound + 1, Nat.succ_pos _⟩ with units_eq
  have count_pos : (0 : ℝ) < (units : ℕ) := by exact_mod_cast units.pos
  have down_pos : 0 < downBound / ((units : ℕ) : ℝ) ^ 2 := by positivity
  obtain ⟨decayBound, decayBound_pos, reach, horizons⟩ := units_answer units (Nat.le_succ _)
    ⟨_, down_pos.le⟩ (le_of_eq (mul_div_cancel₀ _ (by positivity)))
  obtain ⟨rateBound, rateBound_pos, runs⟩ := horizons _ (half_pos decayBound_pos)
    (half_lt_self decayBound_pos) (reach + 1000)
  have rate_pos : 0 < min (rateBound / 2) 1 := by positivity
  obtain ⟨first, soon, most⟩ := runs _ rate_pos
    ((min_le_left _ _).trans_lt (half_lt_self rateBound_pos))
  refine ⟨heads, bands, units, _, _, _, _, _, ⟨table_pos, attention_pos, out_pos, up_pos, down_pos⟩,
    _, half_pos decayBound_pos, _, rate_pos, first, first + 1000, le_rfl,
      (measure_mono fun start => mt fun ends step late early => ends step late ?_).trans most⟩
  have : (step : ℝ) ≤ first + 1000 := by exact_mod_cast early
  nlinarith [min_le_right (rateBound / 2) 1]

end Transformer.CapriMilli.Wide
