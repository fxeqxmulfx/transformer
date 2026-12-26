module

public import Transformer.Landscape.SaddleAvoidance.RiseStep
public import Transformer.TwoBases.SelfFound.JointStepError
public import Transformer.TwoBases.SelfFound.JointWatchStep

/-!
# What a step of any kind costs at most

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

`IsSafeStep` is a condition under which a change of the weights does not raise the loss. The steps
of an optimizer with batches or with moments need not meet it. Here is what any change can do.

* `stepCost decay weights change`: the speed of the loss in the direction of the change, and half
  of a bound of the bend on its way (`wayBend`) times the squared length. It is computed from the
  loss, the gradient on all questions, six numbers of the tables and the change.
* `jointLoss_add_le`: no change raises the loss by more than its `stepCost`. Nothing is asked of it.
* `paid_run_stays_right`: along a run the loss is at most its value at some step and the costs of
  the steps since. While this is below `rightLevel decay`, all `903264` answers are right.

The weight decay of the loss is here a free number above `0`. It need not be that of the optimizer.

**What this does not say.** How large the costs of a real optimizer are. For runs of AdamW they are
measured in `experiments/capri_milli_convergence/tracks/optimizer-steps.md`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Set
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l]

/-- A bound of the bend of the loss on the whole way of a change that is at most `length` long, up
or down. -/
noncomputable def wayBend (decay : ℝ) (weights : AllWeights k l) (length : ℝ) : ℝ :=
  bendOf ((seenSize weights + length) ^ 2 / 6)
    ((√(2 * jointError weights) +
      √(6 * ((seenSize weights + length) ^ 2 / 6) ^ 5) * length) ^ 2 / 2) decay

/-- What a change of the weights costs at most. It is negative if the loss falls fast enough in the
direction of the change. -/
noncomputable def stepCost (decay : ℝ) (weights change : AllWeights k l) : ℝ :=
  inner ℝ (gradient (jointLoss decay) weights) change +
    wayBend decay weights ‖change‖ / 2 * ‖change‖ ^ 2

lemma wayBend_pos {decay : ℝ} (decay_pos : 0 < decay) (weights : AllWeights k l) (length : ℝ) :
    0 < wayBend decay weights length := by
  unfold wayBend bendOf
  positivity

/-- Short changes cost little. -/
lemma continuous_stepCost (decay : ℝ) (weights : AllWeights k l) :
    Continuous (stepCost decay weights) := by
  unfold stepCost wayBend bendOf
  fun_prop

/-- The bend at every point that is at most `length` away. -/
lemma bend_le_wayBend (decay : ℝ) (weights : AllWeights k l) {change : AllWeights k l} {length : ℝ}
    (near : ‖change‖ ≤ length) (direction : AllWeights k l) :
    deriv (deriv fun time : ℝ => jointLoss decay (weights + change + time • direction)) 0 ≤
      wayBend decay weights length * ‖direction‖ ^ 2 := by
  have length_nonneg := (norm_nonneg change).trans near
  have seen_nonneg := seenSize_nonneg weights
  have seen : seenSize (weights + change) ≤ seenSize weights + length :=
    (seenSize_add_le weights change).trans (by linarith)
  refine (bend_le_seen decay (weights + change) direction).trans (mul_le_mul_of_nonneg_right
    (bendOf_mono (by positivity) ?_ ?_) (sq_nonneg _))
  · have := pow_le_pow_left₀ (seenSize_nonneg _) seen 2
    linarith
  · have grown := sqrt_error_add_le weights change
    have more : √(6 * ((seenSize weights + ‖change‖) ^ 2 / 6) ^ 5) * ‖change‖ ≤
        √(6 * ((seenSize weights + length) ^ 2 / 6) ^ 5) * length := by gcongr
    have square := pow_le_pow_left₀ (Real.sqrt_nonneg _) (grown.trans (add_le_add le_rfl more)) 2
    rw [Real.sq_sqrt (by linarith [jointError_nonneg (weights + change)])] at square
    linarith

/-- **No change of the weights raises the loss by more than its cost.** -/
theorem jointLoss_add_le {decay : ℝ} (decay_pos : 0 < decay) (weights change : AllWeights k l) :
    jointLoss decay (weights + change) ≤
      jointLoss decay weights + stepCost decay weights change := by
  have h := add_le_of_ray (loss := jointLoss decay) (point := weights) (change := change)
    (level := max (jointLoss decay weights) (jointLoss decay weights +
      inner ℝ (gradient (jointLoss decay) weights) change +
        wayBend decay weights ‖change‖ / 2 * ‖change‖ ^ 2))
    (analyticOnNhd_jointLoss decay).contDiff (wayBend_pos decay_pos weights ‖change‖)
    (le_max_left _ _) (le_max_right _ _) fun time inside _ => bend_le_wayBend decay weights (by
      rw [norm_smul, Real.norm_of_nonneg inside.1]
      exact mul_le_of_le_one_left (norm_nonneg _) inside.2) change
  rwa [add_assoc] at h

/-- **The certificate of a run that may rise.** From the step `moment` on add up what the steps cost
at most. At every later step the loss is at most its value at `moment` and this sum. If that is
below `rightLevel decay`, for a weight decay of at most `2 / 3`, all `903264` answers are right. In
any case at most four times that number of answers are wrong.

**What it does not say**: that the costs of a run add up to little. A step may cost less than
nothing, and then it pays for others. -/
theorem paid_run_stays_right {decay : ℝ} (decay_pos : 0 < decay) (run : ℕ → AllWeights k l)
    (moment steps : ℕ) :
    let level := jointLoss decay (run moment) + ∑ past ∈ Finset.range steps,
      stepCost decay (run (moment + past)) (run (moment + past + 1) - run (moment + past))
    jointLoss decay (run (moment + steps)) ≤ level ∧
      (decay ≤ 2 / 3 → level < rightLevel decay →
        ∀ question, PicksFirst (run (moment + steps)) question (answer question)) ∧
      ({question | ¬ PicksFirst (run (moment + steps)) question (answer question)}.ncard : ℝ) ≤
        4 * level := by
  intro level
  have low : jointLoss decay (run (moment + steps)) ≤ level := by
    simp only [level]
    induction steps with
    | zero => simp
    | succ steps previous =>
      have h := jointLoss_add_le decay_pos (run (moment + steps))
        (run (moment + steps + 1) - run (moment + steps))
      rw [add_sub_cancel] at h
      rw [sum_range_succ, ← add_assoc moment steps 1]
      linarith
  exact ⟨low, fun decay_le below => picksFirst_of_lt_rightLevel decay_pos.le decay_le
    (low.trans_lt below), (ncard_wrong_le decay_pos.le _).trans (by linarith)⟩

/-- A step up the slope of the loss, from all weights equal to `1`: every score is far above its
label there. -/
example := jointLoss_add_le (k := Fin 97) (l := Fin 97) (decay := 1 / 100) (by norm_num)
  (WithLp.toLp 2 fun _ => 1) (WithLp.toLp 2 fun _ => 1 / 10)

/-- In every direction some step costs as little as wanted. -/
lemma exists_cheap_step (decay : ℝ) (weights direction : AllWeights k l) {budget : ℝ}
    (budget_pos : 0 < budget) : ∃ rate > (0 : ℝ),
      stepCost decay weights (rate • direction) < budget := by
  have move : Continuous fun rate : ℝ => rate • direction := continuous_id.smul continuous_const
  have cost : Filter.Tendsto (fun rate : ℝ => stepCost decay weights (rate • direction))
      (nhds 0) (nhds 0) := by
    refine (((continuous_stepCost decay weights).comp move).tendsto 0).trans_eq ?_
    rw [Function.comp_apply, zero_smul, stepCost, inner_zero_right, norm_zero]
    simp
  obtain ⟨rate, cheap, rate_pos⟩ := (((cost.eventually_lt_const budget_pos).filter_mono
    (nhdsWithin_le_nhds (s := Set.Ioi 0))).and self_mem_nhdsWithin).exists
  exact ⟨rate, rate_pos, cheap⟩

/-- The hypotheses hold together: from a network close to `lossFloor` a step in any one direction,
up or down, leaves all answers right if it is so short that its cost is small. -/
example : ∃ start : AllWeights (Fin 97) (Fin 97), ∀ direction : AllWeights (Fin 97) (Fin 97),
    ∃ rate > (0 : ℝ), ∀ question,
      PicksFirst (start + rate • direction) question (answer question) := by
  obtain ⟨start, low⟩ := exists_low_start
  refine ⟨start, fun direction => ?_⟩
  obtain ⟨rate, rate_pos, cheap⟩ := exists_cheap_step (1 / 100) start direction
    (sub_pos.mpr (low.trans_lt below_rightLevel))
  refine ⟨rate, rate_pos, fun question => ?_⟩
  have h := (paid_run_stays_right (decay := 1 / 100) (by norm_num)
    (fun step => if step = 0 then start else start + rate • direction) 0 1).2.1 (by norm_num) (by
      simp only [sum_range_one, zero_add, ite_true, one_ne_zero, ite_false, add_sub_cancel_left]
      linarith) question
  simpa using h

end Transformer.TwoBases.SelfFound
