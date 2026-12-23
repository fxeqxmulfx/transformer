module

public import Transformer.CapriMilli.V3.StaysRuns

/-!
# Training keeps the right answers: the whole schedule of the recorded division runs

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd`, which v3 reuses;
`experiments/capri_milli_v3/README.md` for the constants of the division runs. The program raises
its rate over the first hundredth of the updates, holds it, and lets it fall to `0` as a cosine over
the last tenth (`scheduleRate`). All these rates are in `[0, rate]` (`scheduleRate_mem`), and that
is all the energy asks for. So for the shape and the constants of the runs, once the energy is below
`log 2 / N` all `N` seen triples stay right to the end of the training, the cooldown included, for
as long as no offset and no gain passes the bound (`exists_rateBound_right_schedule`).

The run here is on the full batch and in real arithmetic. The recorded runs see 2048 triples at an
update and compute in FP32 and BF16, so they are not covered.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol.AdamConvergence

/-- **`wsd` times the peak rate**: `step / warmup` of it, then all of it, and after the update
`cooldown` the share `(1 + cos (π (step - cooldown) / (updates - cooldown))) / 2`. -/
noncomputable def scheduleRate (rate : ℝ) (warmup cooldown updates step : ℕ) : ℝ :=
  if cooldown < step then
    (1 + Real.cos (Real.pi * ((step : ℝ) - cooldown) / (updates - cooldown))) / 2 * rate
  else programRate rate warmup step

theorem scheduleRate_mem {rate : ℝ} (rate_nonneg : 0 ≤ rate) (warmup cooldown updates update : ℕ) :
    0 ≤ scheduleRate rate warmup cooldown updates update ∧
      scheduleRate rate warmup cooldown updates update ≤ rate := by
  unfold scheduleRate
  split_ifs
  · have least := Real.neg_one_le_cos
      (Real.pi * ((update : ℝ) - cooldown) / (updates - cooldown))
    have largest := Real.cos_le_one (Real.pi * ((update : ℝ) - cooldown) / (updates - cooldown))
    exact ⟨mul_nonneg (by linarith) rate_nonneg, mul_le_of_le_one_left rate_nonneg (by linarith)⟩
  · exact programRate_mem rate_nonneg warmup update

/-- The last update of the schedule has the rate `0`. -/
theorem scheduleRate_last (rate : ℝ) (warmup : ℕ) {cooldown updates : ℕ}
    (later : cooldown < updates) : scheduleRate rate warmup cooldown updates updates = 0 := by
  have length : (updates : ℝ) - cooldown ≠ 0 := sub_ne_zero.2 (by exact_mod_cast later.ne')
  rw [scheduleRate, ite_eq_left later, mul_div_cancel_right₀ _ length, Real.cos_pi]
  norm_num

/-- **The recorded division runs, on the full batch: training keeps the right answers.** The shape
is `trainedShape` (`405664` numbers), `β₁ = 0.9`, `β₂ = 0.98`, `ε = 10⁻⁸`, decay `0.01`, and the
schedule of the 100000 updates is the program's: 1000 of warmup, a constant rate, and a cosine
cooldown after 90000. For every small peak rate and every start whose table and matrices are at
most `startRadius < 100`: if the energy is below `log 2 / N` after the update `first`, then after
every later update an offset or a gain has passed `bound`, or all `N` seen triples have their
strictly largest logit at `a / b + c`.

That such an update `first` occurs is a hypothesis, the size of `rateBound` is not known, so the
rate `0.003` is not covered, and nothing is said about triples outside `seen`. -/
theorem exists_rateBound_right_schedule (activationBound : ℝ) (seen : Finset Question)
    {startRadius weight : ℝ} (startRadius_lt : startRadius < 100) (bound : ℝ)
    (weight_pos : 0 < weight) :
    ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound → ∀ start : Weights trainedShape,
      (∀ coordinate, decays coordinate → |start coordinate| ≤ startRadius) →
      let path : ℕ → Weights trainedShape := fun step =>
        (scheduledAdamRun (scheduleRate rate 1000 90000 100000) (coordinateDecay (1 / 100) decays)
          (9 / 10) (49 / 50) (1 / 10 ^ 8)
          (fun _ => programField (shape := trainedShape) activationBound seen) start step).params
      let point : ℕ → EuclideanSpace ℝ (Coordinate trainedShape) := fun step =>
        WithLp.toLp 2 (path step)
      let energy : ℕ → ℝ := fun step =>
        meanLoss (shape := trainedShape) activationBound seen (point step) +
        1 / 10 ^ 8 * (∑ coordinate, if decays coordinate then -|path step coordinate| -
          Real.log (1 - 1 / 100 * |path step coordinate|) / (1 / 100) else 0) +
        weight * (∑ past ∈ Finset.range step,
          max (9 / 10) √(49 / 50) ^ (step - past) * dist (point (past + 1)) (point past)) ^ 2
      ∀ first, energy first < Real.log 2 / seen.card → ∀ later ≥ first,
        (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧ bound < |path past coordinate|) ∨
          (∀ question ∈ seen,
            LargestLogit (shape := trainedShape) activationBound (path later) question) := by
  obtain ⟨rateBound, rateBound_pos, keeps⟩ := exists_rateBound_right (shape := trainedShape)
    (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100)
    (startRadius := startRadius) activationBound seen (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num)
    (by linarith) bound weight_pos
  refine ⟨rateBound, rateBound_pos, ?_⟩
  intro rate rate_nonneg rate_le start near path point energy first small later after
  have rates_mem (update : ℕ) := scheduleRate_mem rate_nonneg 1000 90000 100000 update
  exact (keeps (scheduleRate rate 1000 90000 100000)
    (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans rate_le⟩) path
    (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ _) near first small later
      after).imp_right And.left

/-! The witnesses: the schedule of 100000 updates at the rate `0.003`, and the checkpoint
`summandRow` with the one seen question `(0, 1, 5)`, whose energy is below `log 2` before the first
update. -/

example := scheduleRate_mem (rate := 3 / 1000) (by norm_num) 1000 90000 100000 95000

example := scheduleRate_last (3 / 1000) 1000 (cooldown := 90000) (updates := 100000) (by norm_num)

example : ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound →
    let run := scheduledAdamRun (scheduleRate rate 1000 90000 100000)
      (coordinateDecay (1 / 100) decays) (9 / 10) (49 / 50) (1 / 10 ^ 8)
      (fun _ => programField (shape := trainedShape) 6 {((0, 1), 5)}) (summandRow ((0, 1), 5))
    (∃ past ≤ 100000, ∃ coordinate, ¬ decays coordinate ∧ 2 < |(run past).params coordinate|) ∨
      LargestLogit (shape := trainedShape) 6 (run 100000).params ((0, 1), 5) := by
  obtain ⟨rateBound, rateBound_pos, keeps⟩ := exists_rateBound_right_schedule 6 {((0, 1), 5)}
    (startRadius := 1) (weight := 1) (by norm_num) 2 one_pos
  refine ⟨rateBound, rateBound_pos, ?_⟩
  intro rate rate_nonneg rate_le run
  refine (keeps rate rate_nonneg rate_le (summandRow ((0, 1), 5))
    (fun coordinate _ => abs_summandRow_le _ coordinate) 0 ?_ 100000 (Nat.zero_le _)).imp_right
      fun right => right _ (Finset.mem_singleton_self _)
  rw [Finset.card_singleton, Nat.cast_one, div_one]
  refine (add_eq_left.2 ?_).trans_lt (energy_summandRow_lt 6 (question := ((0, 1), 5)) rfl)
  rw [Finset.range_zero, Finset.sum_empty, zero_pow two_ne_zero, mul_zero]

end Transformer.CapriMilli.V3
