module

public import Transformer.CapriMilli.V3.StaysRight

/-!
# Training keeps the right answers: the runs of Capri-Milli v3

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd`, `adamw` and `finish_backward`, which
v3 reuses. The theorem of `StaysRight` is about any sequence of parameters that AdamW produces on
the full batch with rates in `[0, rateBound]`. Two of the runs it applies to:

* `partialAdamRun`, the run of target T7, whose update `t` has the rate `(t - 1) / warmup · rate`
  up to the end of the warmup (`isMinibatchPath_partialAdamRun`);
* `programRun`, with the program's warmup `t / warmup` and no cooldown
  (`isMinibatchPath_programRun`, `programRate_mem`).

Both keep the moments in a state. By induction the state holds the averages of the gradients
seen so far, and `√v / √(1 - β₂ᵗ) = √(v / (1 - β₂ᵗ))`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol (Hyper)
open Grokking.Protocol.AdamConvergence

/-- **The run of target T7 is a run of AdamW with a schedule of rates.** -/
theorem isMinibatchPath_partialAdamRun {ι : Type*} {hyper : Hyper} (beta2_nonneg : 0 ≤ hyper.beta2)
    (beta2_le : hyper.beta2 ≤ 1) (decays : ι → Bool) (field : (ι → ℝ) → ι → ℝ) (start : ι → ℝ) :
    IsMinibatchPath hyper.rateAt (coordinateDecay hyper.decay decays) hyper.beta1 hyper.beta2
      hyper.eps (fun _ => field)
      fun step => (partialAdamRun hyper decays field start step).params := by
  intro step coordinate
  have moments (count : ℕ) : (partialAdamRun hyper decays field start count).first coordinate =
        Grokking.AdamW.firstMomentAt hyper.beta1 (seenGradient (fun _ => field)
          (fun past => (partialAdamRun hyper decays field start past).params) coordinate) count ∧
      (partialAdamRun hyper decays field start count).second coordinate =
        Grokking.AdamW.secondMomentAt hyper.beta2 (seenGradient (fun _ => field)
          (fun past => (partialAdamRun hyper decays field start past).params) coordinate)
            count := by
    induction count with
    | zero => exact ⟨rfl, rfl⟩
    | succ count previous =>
      exact ⟨congrArg (fun moment => hyper.beta1 * moment + _) previous.1,
        congrArg (fun moment => hyper.beta2 * moment + _) previous.2⟩
  have moved := partialAdamPath_succ_apply hyper decays field start step coordinate
  rw [partialAdamDirection, (moments (step + 1)).1, (moments (step + 1)).2,
    ← Real.sqrt_div' _ (sub_nonneg.2 (pow_le_one₀ beta2_nonneg beta2_le))] at moved
  exact moved

variable {shape : Shape}

/-- **The program's run without its cooldown is a run of AdamW with a schedule of rates.** -/
theorem isMinibatchPath_programRun {hyper : Hyper} (beta2_nonneg : 0 ≤ hyper.beta2)
    (beta2_le : hyper.beta2 ≤ 1) (activationBound : ℝ) (seen : Finset Question)
    (start : Weights (divisionShape shape)) :
    IsMinibatchPath (programRate hyper.rate hyper.warmup) (coordinateDecay hyper.decay decays)
      hyper.beta1 hyper.beta2 hyper.eps (fun _ => programField activationBound seen)
      fun step => (programRun hyper activationBound seen start step).params := by
  set run := programRun hyper activationBound seen start with run_def
  intro step coordinate
  have moments (count : ℕ) : (run count).first coordinate =
        Grokking.AdamW.firstMomentAt hyper.beta1 (seenGradient
          (fun _ => programField activationBound seen) (fun past => (run past).params) coordinate)
            count ∧
      (run count).second coordinate = Grokking.AdamW.secondMomentAt hyper.beta2 (seenGradient
          (fun _ => programField activationBound seen) (fun past => (run past).params) coordinate)
            count := by
    induction count with
    | zero => exact ⟨rfl, rfl⟩
    | succ count previous =>
      refine ⟨Eq.trans ?_ (congrArg (fun moment => hyper.beta1 * moment + (1 - hyper.beta1) *
        programField activationBound seen (run count).params coordinate) previous.1),
        congrArg (fun moment => hyper.beta2 * moment + _) previous.2⟩
      change (run count).first coordinate + (1 - hyper.beta1) *
        (programField activationBound seen (run count).params coordinate -
          (run count).first coordinate) = _
      ring
  have moved : (run (step + 1)).params coordinate = (if decays coordinate then
      (run step).params coordinate * (1 - programRate hyper.rate hyper.warmup (step + 1) *
        hyper.decay) else (run step).params coordinate) -
      programRate hyper.rate hyper.warmup (step + 1) / (1 - hyper.beta1 ^ (step + 1)) *
        (run (step + 1)).first coordinate / (√((run (step + 1)).second coordinate) /
          √(1 - hyper.beta2 ^ (step + 1)) + hyper.eps) := rfl
  rw [(moments (step + 1)).1, (moments (step + 1)).2,
    ← Real.sqrt_div' _ (sub_nonneg.2 (pow_le_one₀ beta2_nonneg beta2_le))] at moved
  beta_reduce
  rw [moved, Grokking.AdamW.historyDirection, coordinateDecay]
  split_ifs <;> ring

/-- The rates of the warmup are in `[0, rate]`. -/
theorem programRate_mem {rate : ℝ} (rate_nonneg : 0 ≤ rate) (warmup update : ℕ) :
    0 ≤ programRate rate warmup update ∧ programRate rate warmup update ≤ rate := by
  unfold programRate
  split_ifs with early
  · refine ⟨by positivity, mul_le_of_le_one_left rate_nonneg (div_le_one_of_le₀ ?_ (by positivity))⟩
    exact_mod_cast early.le
  · exact ⟨rate_nonneg, le_rfl⟩

/-! The witnesses: the recorded constants at the rate `0.003`. The last example is the theorem of
`StaysRight` for the program's own warmup, from the checkpoint `summandRow`. -/

example (seen : Finset Question) (start : Weights trainedShape) := isMinibatchPath_partialAdamRun
  (hyper := trainedHyper (3 / 1000)) (by norm_num [trainedHyper]) (by norm_num [trainedHyper])
  decays (programField (shape := trainedShape) 6 seen) start

example (seen : Finset Question) (start : Weights trainedShape) := isMinibatchPath_programRun
  (shape := trainedShape) (hyper := trainedHyper (3 / 1000)) (by norm_num [trainedHyper])
  (by norm_num [trainedHyper]) 6 seen start

example : programRate (3 / 1000) 1000 500 ≤ 3 / 1000 := (programRate_mem (by norm_num) 1000 500).2

example : ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound →
    let run := programRun (shape := trainedShape) (trainedHyper rate) 6 {((0, 1), 5)}
      (summandRow ((0, 1), 5))
    ∀ later, (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
        2 < |(run past).params coordinate|) ∨
      LargestLogit (shape := trainedShape) 6 (run later).params ((0, 1), 5) := by
  obtain ⟨rateBound, rateBound_pos, keeps⟩ := exists_rateBound_right (shape := trainedShape)
    (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100) (startRadius := 1)
    (weight := 1) 6 {((0, 1), 5)} (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) 2 one_pos
  refine ⟨rateBound, rateBound_pos, ?_⟩
  intro rate rate_nonneg rate_le run later
  refine (keeps (programRate rate 1000) (fun update =>
    ⟨(programRate_mem rate_nonneg 1000 update).1,
      (programRate_mem rate_nonneg 1000 update).2.trans rate_le⟩) _
    (isMinibatchPath_programRun (hyper := trainedHyper rate) (by norm_num [trainedHyper])
      (by norm_num [trainedHyper]) 6 _ _) (fun coordinate _ => abs_summandRow_le _ coordinate) 0 ?_
        later (Nat.zero_le _)).imp_right fun right => right.1 _ (Finset.mem_singleton_self _)
  rw [Finset.card_singleton, Nat.cast_one, div_one]
  refine (add_eq_left.2 ?_).trans_lt (energy_summandRow_lt 6 (question := ((0, 1), 5)) rfl)
  rw [Finset.range_zero, Finset.sum_empty, zero_pow two_ne_zero, mul_zero]

end Transformer.CapriMilli.V3
