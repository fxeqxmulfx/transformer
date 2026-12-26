module

public import Transformer.TwoBases.SelfFound.JointCostExcess
public import Transformer.TwoBases.SelfFound.JointRate

/-!
# A certificate for a run that is watched

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

Somebody watches a run and sees a loss. What follows for the rest of the run, whatever happened
before?

* `stays_right_from_start_rate`: once the loss is below `rightLevel decay`, all `903264` answers are
  right at every later step, if the later rates are at most `largestRate` of the loss seen.
* `stays_right`: the same with the rate `lateRate decay excess`, where the loss seen is at most
  `lossFloor decay + excess`. It grows as the excess gets smaller. No loss is below `lossFloor`.
* `few_wrong_from_start_rate`: at any loss, at most four times the loss seen many answers are wrong
  at every later step. This says something below the loss `225816`.

The first two are for a weight decay of at most `2 / 3`. At each of these some network is below
`rightLevel` if both layers have at least `97` units, and none otherwise (`exists_lt_rightLevel`,
`rightLevel_le_of_few_units`).

**How the rates compare**, at the weight decay `1 / 100`. There `lossFloor` is about `13.347` and
`rightLevel` about `13.594`. At `rightLevel` the rate `largestRate` is below `10 ^ (-13)`, and
`lateRate` about `3 * 10 ^ (-8)`. `JointWatchRate` says how it goes on.

**What none of this says**: that a run gets below `rightLevel`. Runs with all answers right at
losses above it are usual.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- A bound of how much the loss can bend where it is at most `lossFloor decay + excess`. -/
noncomputable def lateBend (decay excess : ℝ) : ℝ :=
  bendOf ((√(2 * excess / decay) + √(6 * cheapestSquare)) ^ 2 / 6)
    ((√(2 * excess) + decay) ^ 2 / 2) decay

/-- The largest rate that this bound allows where the loss is at most `lossFloor decay + excess`. -/
noncomputable def lateRate (decay excess : ℝ) : ℝ := 2 / lateBend decay excess

lemma rightLevel_le {decay : ℝ} (decay_nonneg : 0 ≤ decay) (decay_le : decay ≤ 2 / 3) :
    rightLevel decay ≤ 1164 := by
  unfold rightLevel
  nlinarith [cheapestSquare_mem.2, cheapestSquare_pos]

lemma lateBend_pos {decay : ℝ} (decay_pos : 0 < decay) (excess : ℝ) :
    0 < lateBend decay excess := by
  unfold lateBend bendOf
  positivity

/-- **Close to its floor the loss bends little**: at most by `lateBend` where it is at most
`lossFloor decay + excess`. -/
theorem bendsAtMost_lateBend {decay excess : ℝ} (decay_pos : 0 < decay) (decay_le : decay ≤ 3 / 4)
    (excess_pos : 0 < excess) (low : lossFloor decay + excess ≤ 1164) :
    BendsAtMost (jointLoss decay : AllWeights k l → ℝ) (lossFloor decay + excess)
      (lateBend decay excess) := by
  classical
  refine bendsAtMost_jointLoss fun weights below => ?_
  have small : jointError weights ≤ 1164 := by
    have : 0 ≤ decay / 2 * ‖weights‖ ^ 2 := by positivity
    have below' : jointError weights + decay / 2 * ‖weights‖ ^ 2 ≤ _ := below
    linarith
  refine ⟨?_, inferInstance, inferInstance,
    meanStretch_le_of_excess decay_pos decay_le excess_pos small below⟩
  have h := pow_le_pow_left₀ (Real.sqrt_nonneg _)
    (error_le_of_excess decay_pos.le decay_le small below) 2
  rw [Real.sq_sqrt (by linarith [jointError_nonneg weights])] at h
  linarith

/-- At the weight decay `1 / 100`, for all networks with a loss below `100`. -/
example := bendsAtMost_lateBend (k := Fin 97) (l := Fin 97) (decay := 1 / 100) (excess := 86)
  (by norm_num) (by norm_num) (by norm_num) (by
    unfold lossFloor
    linarith [cheapestSquare_mem.2])

section Later

variable {decay level bend : ℝ} {rates : ℕ → ℝ} {run : ℕ → AllWeights k l} {moment : ℕ}

/-- From a moment on the loss is never above its value there. -/
lemma le_of_later (bends : BendsAtMost (jointLoss decay : AllWeights k l → ℝ) level bend)
    (bend_pos : 0 < bend) (low : jointLoss decay (run moment) ≤ level)
    (rates_mem : ∀ step ≥ moment, 0 ≤ rates step ∧ rates step ≤ 2 / bend)
    (steps : ∀ step ≥ moment, run (step + 1) =
      gradientStep (jointLoss decay) (rates step) (run step))
    {step : ℕ} (later : moment ≤ step) :
    jointLoss decay (run step) ≤ jointLoss decay (run moment) := by
  have h := run_antitone_of_level (analyticOnNhd_jointLoss decay).contDiff bends
    (rates := fun step => rates (moment + step)) (run := fun step => run (moment + step))
    (fun step => (rates_mem _ (Nat.le_add_right _ _)).1)
    (fun step => (le_div_iff₀ bend_pos).mp (rates_mem _ (Nat.le_add_right _ _)).2) low
    (fun step => steps _ (Nat.le_add_right _ _))
  have := h (Nat.zero_le (step - moment))
  simpa only [Nat.add_sub_cancel' later, add_zero] using this

/-- **At most four times the loss seen many answers are wrong from then on**, with the rate of this
loss. This says something only below the loss `225816`. -/
theorem few_wrong_from_start_rate (decay_pos : 0 < decay)
    (rates_mem : ∀ step ≥ moment, 0 ≤ rates step ∧
      rates step ≤ largestRate decay (jointLoss decay (run moment)))
    (steps : ∀ step ≥ moment, run (step + 1) =
      gradientStep (jointLoss decay) (rates step) (run step))
    {step : ℕ} (later : moment ≤ step) :
    ({question | ¬ PicksFirst (run step) question (answer question)}.ncard : ℝ) ≤
      4 * jointLoss decay (run moment) :=
  (ncard_wrong_le decay_pos.le _).trans (mul_le_mul_of_nonneg_left
    (le_of_later (bendsAtMost_startBend decay_pos _)
      (startBend_pos decay_pos (jointLoss_nonneg decay_pos.le _)) le_rfl rates_mem steps later)
    (by norm_num))

/-- **Once the loss is below `rightLevel`, all answers stay right**, with the rate of the loss seen.
-/
theorem stays_right_from_start_rate (decay_pos : 0 < decay) (decay_le : decay ≤ 2 / 3)
    (low : jointLoss decay (run moment) < rightLevel decay)
    (rates_mem : ∀ step ≥ moment, 0 ≤ rates step ∧
      rates step ≤ largestRate decay (jointLoss decay (run moment)))
    (steps : ∀ step ≥ moment, run (step + 1) =
      gradientStep (jointLoss decay) (rates step) (run step))
    {step : ℕ} (later : moment ≤ step) (question : Question) :
    PicksFirst (run step) question (answer question) :=
  picksFirst_of_lt_rightLevel decay_pos.le decay_le
    ((le_of_later (bendsAtMost_startBend decay_pos _)
      (startBend_pos decay_pos (jointLoss_nonneg decay_pos.le _)) le_rfl rates_mem steps
        later).trans_lt low) question

/-- **The certificate of a watched run.** The run may have done anything before the step `moment`.
If its loss is there at most `lossFloor decay + excess`, if this is below `rightLevel decay`, and if
no later rate is above `lateRate decay excess`, then at every later step the loss is not above its
value at `moment` and all `903264` questions are answered right.

**What it does not say**: that a run gets there. -/
theorem stays_right {excess : ℝ} (decay_pos : 0 < decay) (decay_le : decay ≤ 2 / 3)
    (excess_pos : 0 < excess) (below : lossFloor decay + excess < rightLevel decay)
    (low : jointLoss decay (run moment) ≤ lossFloor decay + excess)
    (rates_mem : ∀ step ≥ moment, 0 ≤ rates step ∧ rates step ≤ lateRate decay excess)
    (steps : ∀ step ≥ moment, run (step + 1) =
      gradientStep (jointLoss decay) (rates step) (run step))
    {step : ℕ} (later : moment ≤ step) :
    jointLoss decay (run step) ≤ jointLoss decay (run moment) ∧
      ∀ question, PicksFirst (run step) question (answer question) := by
  have falls := le_of_later (bendsAtMost_lateBend decay_pos (by linarith)
    excess_pos (below.le.trans (rightLevel_le decay_pos.le decay_le)))
    (lateBend_pos decay_pos _) low rates_mem steps later
  exact ⟨falls, picksFirst_of_lt_rightLevel decay_pos.le decay_le
    ((falls.trans low).trans_lt below)⟩

end Later

end Transformer.TwoBases.SelfFound
