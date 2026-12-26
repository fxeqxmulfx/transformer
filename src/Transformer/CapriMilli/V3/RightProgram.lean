module

public import Transformer.CapriMilli.V3.RightSchedule
public import Transformer.CapriMilli.V3.StaysLimit
public import Transformer.CapriMilli.V3.StaysSchedule

/-!
# Capri-Milli v3 trained from right weights with the program's own schedule

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd`, `adamw`, `finish_backward` and
`initial`, which `experiments/capri_milli_v3/capri_milli_v3.cu` shares. The theorems are not in the
source.

`exists_trained_starts_endsRight_or_escapesRight` (`RightAnswers`) and
`exists_rateBound_endsRightOrEscapes` (`ExistsTraining`) are about the full-batch run with the
warmup `(t - 1) / warmup` of openai/grok. Here are the same statements for the program:

* `exists_trained_starts_program_right`: at the trained shape, for small decays, `ε` and rates, from
  an open set of starts of positive probability, training on the whole table with the warmup
  `t / warmup` ends at right answers; with the program's whole schedule, the cooldown included, the
  answers are right after each of its updates, however many they are; or in either case an offset or
  a gain reaches `bound` after right answers up to then.
* `exists_rateBound_program_endsRightOrEscapes`: for any set of `N` seen triples and a start with an
  energy below `log 2 / N`, all seen triples are right after every update and at the limit, or an
  offset or a gain reaches `bound`.

The rest is as before: the starts already answer everything right, the probability is only positive,
the bounds are not computed, every update sees all seen triples, and the arithmetic is real.

An escape is no rare case for a small `bound`. In ten runs of the recipe with SiLU some gain is
above `2` at the update `5000` and some offset above `2.2` at the update `20000`; later the gains
reach `100` and the offsets `13`. And the recorded networks with SiLU have no energy below
`log 2 / N` at the recorded `ε` and decay (`ActivationTraining`), so the second theorem does not
reach them.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol.AdamConvergence

/-- **At the trained shape training with the program's schedule keeps right answers with positive
probability, or lets an offset or a gain escape.** The decay, `ε` and the rate are small, each below
a bound that depends on those before it. The first conclusion is for the program's run without its
cooldown, which goes on for ever and has a limit; the second for its whole schedule with any number
of updates. The recorded runs with SiLU pass the `bound = 2` of the example early, so for bounds of
this size the second case is the one that they show. -/
theorem exists_trained_starts_program_right {activationBound beta1 beta2 bound : ℝ}
    (activation_pos : 0 < activationBound) (bound_gt : 1 < bound)
    {variance : Coordinate trainedShape → NNReal}
    (variance_pos : ∀ i, decays i → 0 < variance i) (beta1_nonneg : 0 ≤ beta1)
    (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∃ epsBound > 0,
      ∀ eps, 0 < eps → eps < epsBound → ∃ starts : Set (Weights trainedShape), IsOpen starts ∧
        0 < initialLaw decays variance (undecayedStart trainedShape) starts ∧
        ∃ rateBound > 0, ∀ rate, 0 < rate → rate ≤ rateBound → ∀ start ∈ starts,
          (∀ warmup : ℕ,
            let path : ℕ → Weights trainedShape := fun step =>
              (programRun (shape := trainedShape) ⟨rate, warmup, beta1, beta2, eps, decay⟩
                activationBound Finset.univ start step).params
            EndsRight (shape := trainedShape) activationBound path ∨
              EscapesRight (shape := trainedShape) activationBound bound path) ∧
          ∀ updates : ℕ,
            let path : ℕ → Weights trainedShape := fun step =>
              (scheduledAdamRun
                (scheduleRate rate (programWarmup updates) (programCooldown updates) updates)
                (coordinateDecay decay decays) beta1 beta2 eps
                (fun _ => programField (shape := trainedShape) activationBound Finset.univ) start
                  step).params
            (∀ step question,
              AnswersRight (shape := trainedShape) activationBound (path step) question) ∨
                EscapesRight (shape := trainedShape) activationBound bound path := by
  obtain ⟨weights, offsets, gains, decayBound, decayBound_pos, low⟩ :=
    exists_trained_low_energy activation_pos
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt => ?_⟩
  obtain ⟨inside, epsBound, epsBound_pos, low⟩ := low decay decay_pos decay_lt
  refine ⟨epsBound, epsBound_pos, fun eps eps_pos eps_lt => ?_⟩
  obtain ⟨starts, starts_open, -, positive, rateBound, rateBound_pos, runs⟩ :=
    exists_starts_schedule_right_or_escapesRight_of_energy_lt (shape := trainedShape)
      (activationBound := activationBound) beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos
      decay_pos bound_gt variance_pos (fun i _ => inside i) offsets gains (low eps eps_pos eps_lt)
  refine ⟨starts, starts_open, positive, rateBound, rateBound_pos,
    fun rate rate_pos rate_le start member => ⟨fun warmup => ?_, fun updates => ?_⟩⟩
  · refine (runs (programRate rate warmup) (fun update =>
      ⟨(programRate_mem rate_pos.le warmup update).1,
        (programRate_mem rate_pos.le warmup update).2.trans rate_le⟩) _
      (isMinibatchPath_programRun (shape := trainedShape)
        (hyper := ⟨rate, warmup, beta1, beta2, eps, decay⟩) beta2_nonneg beta2_lt.le activationBound
          Finset.univ start) member).imp_left fun ends => ends.2 rate rate_pos ?_
    exact (eventually_ge_atTop warmup).mono fun _ late => (ite_eq_right late.not_gt).ge
  · have rates_mem (update : ℕ) := scheduleRate_mem rate_pos.le (programWarmup updates)
      (programCooldown updates) updates update
    exact (runs _ (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans rate_le⟩) _
      (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ _) member).imp_left And.left

variable {shape : Shape} {beta1 beta2 eps decay startRadius : ℝ}

/-- **From an energy below `log 2 / N` the program's training ends at right answers, or an offset or
a gain escapes**: `exists_rateBound_endsRightOrEscapes` for the warmup `t / warmup` of the program,
for every start in the box with such an energy and one bound of the rate for all of them. At the
recorded `ε` and decay the recorded networks with SiLU do not have such an energy. -/
theorem exists_rateBound_program_endsRightOrEscapes (activationBound : ℝ) {seen : Finset Question}
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate ≤ rateBound → ∀ (warmup : ℕ)
      (start : Weights (divisionShape shape)),
      (∀ coordinate, decays coordinate → |start coordinate| ≤ startRadius) →
      energy (meanLoss activationBound seen) decays eps decay (WithLp.toLp 2 start) <
        Real.log 2 / seen.card →
      EndsRightOrEscapes activationBound seen bound fun step =>
        (programRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ activationBound seen start
          step).params := by
  have analytic := analyticAt_meanLoss (shape := shape) activationBound seen
  obtain ⟨first, first_pos, keeps⟩ := exists_rateBound_right (shape := shape) activationBound seen
    beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos startRadius_lt bound one_pos
  obtain ⟨second, second_pos, converges⟩ := scheduledAdamW_converges analytic
    (fun _ => offsetDamping_pos _) (fun _ => offsetDamping_le_one _)
    (fun _ _ => offsetDamping_of_decays _) (locallyLipschitz_meanLoss_damping activationBound seen)
    beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos startRadius_lt bound
  refine ⟨min first second, lt_min first_pos second_pos,
    fun rate rate_pos rate_le warmup start near low => or_iff_not_imp_left.2 fun free => ?_⟩
  push Not at free
  have rates_mem (update : ℕ) := programRate_mem rate_pos.le warmup update
  have run := isMinibatchPath_programRun (hyper := ⟨rate, warmup, beta1, beta2, eps, decay⟩)
    beta2_nonneg beta2_lt.le activationBound seen start
  obtain ⟨limit, tends, -⟩ := (converges (programRate rate warmup) (fun update =>
    ⟨(rates_mem update).1, (rates_mem update).2.trans (rate_le.trans (min_le_right _ _))⟩) rate
      rate_pos ((eventually_ge_atTop warmup).mono fun _ late => (ite_eq_right late.not_gt).ge) _
        run near).resolve_left fun ⟨step, coordinate, undecayed, reached⟩ =>
          (free step coordinate undecayed).not_ge reached
  have history := keeps (programRate rate warmup) (fun update =>
    ⟨(rates_mem update).1, (rates_mem update).2.trans (rate_le.trans (min_le_left _ _))⟩) _ run near
      0 (by
        beta_reduce
        rw [Finset.range_zero, Finset.sum_empty, zero_pow two_ne_zero, mul_zero, add_zero]
        exact low)
  have stays (step : ℕ) := (history step (Nat.zero_le _)).resolve_left
    fun ⟨past, _, coordinate, undecayed, passed⟩ =>
      (free past coordinate undecayed).not_ge passed.le
  refine ⟨fun step => (stays step).1, limit, tends, ?_⟩
  refine largestLogit_of_tendsto tends low (first := 0) fun later _ => ?_
  refine ((stays later).2.1.trans (stays later).2.2).trans_eq ?_
  beta_reduce
  rw [Finset.range_zero, Finset.sum_empty, zero_pow two_ne_zero, mul_zero, add_zero]
  rfl

/-! The witnesses: the recorded `β₁` and `β₂`, the variance `1`, and for the condition on the energy
the checkpoint `summandRow` with its one seen triple. -/

example := exists_trained_starts_program_right (activationBound := 6) (by norm_num) (bound := 2)
  (by norm_num) (variance := 1) (fun _ _ => one_pos) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num)

example : ∃ rateBound > 0, ∀ rate, 0 < rate → rate ≤ rateBound →
    EndsRightOrEscapes (shape := trainedShape) 6 {((0, 1), 5)} 2 fun step =>
      (programRun (shape := trainedShape) (trainedHyper rate) 6 {((0, 1), 5)}
        (summandRow ((0, 1), 5)) step).params := by
  obtain ⟨rateBound, rateBound_pos, ends⟩ := exists_rateBound_program_endsRightOrEscapes
    (shape := trainedShape) (seen := {((0, 1), 5)}) (beta1 := 9 / 10) (beta2 := 49 / 50)
    (eps := 1 / 10 ^ 8) (decay := 1 / 100) (startRadius := 1) 6 (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) 2
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_le =>
    ends rate rate_pos rate_le 1000 _ (fun coordinate _ => abs_summandRow_le _ coordinate) ?_⟩
  rw [Finset.card_singleton, Nat.cast_one, div_one]
  exact energy_summandRow_lt 6 (question := ((0, 1), 5)) rfl

end Transformer.CapriMilli.V3
