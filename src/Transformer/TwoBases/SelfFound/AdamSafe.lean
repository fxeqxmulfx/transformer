module

public import Transformer.TwoBases.SelfFound.AdamStep

/-!
# When a step of AdamW does not raise the loss

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`; `adamw` of
`experiments/capri_milli_v2/capri_milli_v2.cu` for the update.

An update of AdamW goes against `adamDirection`, which does not contain its rate. So its moments and
its weight decay choose where it goes, and the rate how far.

* `isSafeStep_of_speed`: a step against any direction is safe when the rate times a bound of the
  bend times the squared length of the direction is at most twice the speed at which the loss falls.
* `HasFreshMoments`: the first moment, with the pull of the weight decay, is not further from the
  gradient of the loss on all questions than `0` is. Both are measured like AdamW does it, with the
  squares divided by the roots of the second moment. `hasFreshMoments_iff`: this is the same as a
  lower bound of the speed at which the loss falls.
* `isSafeStep_adam`: with fresh moments the step is safe when the rate times the bend is at most a
  mean of what AdamW divides by. `slow_of_each`: it is enough if every number that moves allows it.
* `adam_run_stays_right`: the certificate of a run of AdamW, with any batches.

**What this does not say.** That the moments of a run are fresh, or its rates small enough: the
theorems compare numbers of one step. The condition on the rate is a strong one, for the bound of
the bend is above `6 * mean ^ 5`, where `mean` is about the mean squared stretch of the tables.
`experiments/capri_milli_convergence/tracks/optimizer-steps.md` counts how often both hold in runs.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.AdamW
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- The gradient of the loss times a list of numbers. -/
lemma inner_wholeSlope (decay : ℝ) (parts direction : Part k l → ℝ) :
    inner ℝ (gradient (jointLoss decay) (fromParts parts)) (fromParts direction) =
      ∑ part, wholeSlope decay parts part * direction part := by
  rw [← inner_fromParts, wholeSlope, fromParts_toParts]

/-- **A step against a direction is safe** when its rate is small beside the bend and the speed at
which the loss falls. No step is longer than `length`, on which the bound of the bend depends. -/
theorem isSafeStep_of_speed [DecidableEq k] [DecidableEq l] {decay rate length : ℝ}
    (rate_nonneg : 0 ≤ rate) {parts direction : Part k l → ℝ}
    (short : rate * ‖fromParts direction‖ ≤ length)
    (slow : rate * bendOf ((seenSize (fromParts parts) + length) ^ 2 / 6)
      (jointLoss decay (fromParts parts)) decay * ∑ part, direction part ^ 2 ≤
        2 * ∑ part, wholeSlope decay parts part * direction part) :
    IsSafeStep decay (fromParts parts) (-(rate • fromParts direction)) := by
  have size : ‖-(rate • fromParts direction)‖ = rate * ‖fromParts direction‖ := by
    rw [norm_neg, norm_smul, Real.norm_of_nonneg rate_nonneg]
  have less : changeBend decay (fromParts parts) (-(rate • fromParts direction)) ≤
      bendOf ((seenSize (fromParts parts) + length) ^ 2 / 6)
        (jointLoss decay (fromParts parts)) decay := by
    refine bendOf_mono (by positivity) ?_ le_rfl
    have := seenSize_nonneg (fromParts parts)
    rw [size]
    gcongr
  rw [IsSafeStep, inner_neg_right, real_inner_smul_right, inner_wholeSlope, size, mul_pow,
    norm_sq_fromParts]
  calc _ ≤ bendOf ((seenSize (fromParts parts) + length) ^ 2 / 6)
        (jointLoss decay (fromParts parts)) decay * (rate ^ 2 * ∑ part, direction part ^ 2) :=
        mul_le_mul_of_nonneg_right less (mul_nonneg (sq_nonneg _)
          (sum_nonneg fun _ _ => sq_nonneg _))
    _ = rate * (rate * bendOf ((seenSize (fromParts parts) + length) ^ 2 / 6)
        (jointLoss decay (fromParts parts)) decay * ∑ part, direction part ^ 2) := by ring
    _ ≤ rate * (2 * ∑ part, wholeSlope decay parts part * direction part) := by gcongr
    _ = _ := by ring

/-- What AdamW divides a number of the first moment by: the root of the corrected second moment
plus `eps`. -/
noncomputable def adamSpread (beta2 eps : ℝ) (fields : ℕ → (Part k l → ℝ) → Part k l → ℝ)
    (path : ℕ → Part k l → ℝ) (step : ℕ) (part : Part k l) : ℝ :=
  √(secondMomentAt beta2 (seenGradient fields path part) (step + 1) / (1 - beta2 ^ (step + 1))) +
    eps

/-- **The moments of an update are fresh**: what the update takes for the slope is the corrected
first moment and the pull of the weight decay `wear`, times `adamSpread`. It is not further from the
gradient of the loss on all questions than `0` is, with the squares divided by `adamSpread`. -/
def HasFreshMoments (decay wear beta1 beta2 eps : ℝ)
    (fields : ℕ → (Part k l → ℝ) → Part k l → ℝ) (path : ℕ → Part k l → ℝ) (step : ℕ) : Prop :=
  ∑ part, (adamSpread beta2 eps fields path step part *
      adamDirection wear beta1 beta2 eps fields path step part -
        wholeSlope decay (path step) part) ^ 2 / adamSpread beta2 eps fields path step part ≤
    ∑ part, wholeSlope decay (path step) part ^ 2 / adamSpread beta2 eps fields path step part

omit [Fintype k] [Fintype l] in
lemma adamSpread_pos {beta2 eps : ℝ} (eps_pos : 0 < eps)
    (fields : ℕ → (Part k l → ℝ) → Part k l → ℝ) (path : ℕ → Part k l → ℝ) (step : ℕ)
    (part : Part k l) : 0 < adamSpread beta2 eps fields path step part := by
  unfold adamSpread
  positivity

/-- **What fresh moments are worth**: the loss falls in the direction of the update to first order,
and at least so fast. -/
lemma hasFreshMoments_iff {decay wear beta1 beta2 eps : ℝ} (eps_pos : 0 < eps)
    {fields : ℕ → (Part k l → ℝ) → Part k l → ℝ} {path : ℕ → Part k l → ℝ} {step : ℕ} :
    HasFreshMoments decay wear beta1 beta2 eps fields path step ↔
      ∑ part, adamSpread beta2 eps fields path step part *
          adamDirection wear beta1 beta2 eps fields path step part ^ 2 ≤
        2 * ∑ part, wholeSlope decay (path step) part *
          adamDirection wear beta1 beta2 eps fields path step part := by
  have same : 2 * ∑ part, wholeSlope decay (path step) part *
        adamDirection wear beta1 beta2 eps fields path step part =
      ∑ part, adamSpread beta2 eps fields path step part *
        adamDirection wear beta1 beta2 eps fields path step part ^ 2 +
      (∑ part, wholeSlope decay (path step) part ^ 2 / adamSpread beta2 eps fields path step part -
        ∑ part, (adamSpread beta2 eps fields path step part *
          adamDirection wear beta1 beta2 eps fields path step part -
            wholeSlope decay (path step) part) ^ 2 /
              adamSpread beta2 eps fields path step part) := by
    rw [← sum_sub_distrib, ← sum_add_distrib, mul_sum]
    refine sum_congr rfl fun part _ => ?_
    have := (adamSpread_pos (beta2 := beta2) eps_pos fields path step part).ne'
    field_simp
    ring
  unfold HasFreshMoments
  constructor <;> intro fresh <;> linarith

/-- A rate that is small enough for every number that moves is so in the mean. -/
lemma slow_of_each {speed : ℝ} {spread direction : Part k l → ℝ}
    (each : ∀ part, direction part ≠ 0 → speed ≤ spread part) :
    speed * ∑ part, direction part ^ 2 ≤ ∑ part, spread part * direction part ^ 2 := by
  rw [mul_sum]
  refine sum_le_sum fun part _ => ?_
  by_cases still : direction part = 0
  · simp [still]
  · exact mul_le_mul_of_nonneg_right (each part still) (sq_nonneg _)

variable [DecidableEq k] [DecidableEq l]

/-- **A step of AdamW with fresh moments is safe** when its rate is small: the rate times the bend
is at most the mean of `adamSpread`, where every number counts with the square of its direction.

**What it does not say**: that the moments are fresh. By `hasFreshMoments_iff` this is a lower bound
of the speed, so all that is new beside `isSafeStep_of_speed` is that AdamW has these numbers. -/
theorem isSafeStep_adam {decay wear beta1 beta2 eps length : ℝ}
    (eps_pos : 0 < eps) {rates : ℕ → ℝ} {fields : ℕ → (Part k l → ℝ) → Part k l → ℝ}
    {path : ℕ → Part k l → ℝ}
    (updates : IsMinibatchPath rates (fun _ => wear) beta1 beta2 eps fields path) {step : ℕ}
    (rate_nonneg : 0 ≤ rates (step + 1))
    (fresh : HasFreshMoments decay wear beta1 beta2 eps fields path step)
    (short : rates (step + 1) *
      ‖fromParts (adamDirection wear beta1 beta2 eps fields path step)‖ ≤ length)
    (slow : rates (step + 1) * bendOf ((seenSize (fromParts (path step)) + length) ^ 2 / 6)
      (jointLoss decay (fromParts (path step))) decay *
        ∑ part, adamDirection wear beta1 beta2 eps fields path step part ^ 2 ≤
          ∑ part, adamSpread beta2 eps fields path step part *
            adamDirection wear beta1 beta2 eps fields path step part ^ 2) :
    IsSafeStep decay (fromParts (path step))
      (fromParts (path (step + 1)) - fromParts (path step)) := by
  rw [path_step updates]
  exact isSafeStep_of_speed rate_nonneg short (slow.trans ((hasFreshMoments_iff eps_pos).mp fresh))

/-- **The certificate of a run of AdamW**, with batches or without. From the step `moment` until
`last` let the moments be fresh and the rates small, as in `isSafeStep_adam`. Then the loss does not
rise above its value at `moment`. If that is below `rightLevel decay`, for a weight decay of the
loss of at most `2 / 3`, all `903264` answers are right at all these steps.

**What it does not say**: that a run of a usual rate meets this. The cases that are given here are
runs on all questions with small rates (`AdamLongRun`, `AdamFirst`), none with batches. -/
theorem adam_run_stays_right {decay wear beta1 beta2 eps : ℝ} (decay_pos : 0 < decay)
    (eps_pos : 0 < eps) {rates : ℕ → ℝ} {fields : ℕ → (Part k l → ℝ) → Part k l → ℝ}
    {path : ℕ → Part k l → ℝ}
    (updates : IsMinibatchPath rates (fun _ => wear) beta1 beta2 eps fields path)
    (rates_nonneg : ∀ step, 0 ≤ rates step) {moment last : ℕ} (length : ℕ → ℝ)
    (fresh : ∀ step, moment ≤ step → step < last →
      HasFreshMoments decay wear beta1 beta2 eps fields path step)
    (short : ∀ step, moment ≤ step → step < last → rates (step + 1) *
      ‖fromParts (adamDirection wear beta1 beta2 eps fields path step)‖ ≤ length step)
    (slow : ∀ step, moment ≤ step → step < last → rates (step + 1) *
      bendOf ((seenSize (fromParts (path step)) + length step) ^ 2 / 6)
        (jointLoss decay (fromParts (path step))) decay *
          ∑ part, adamDirection wear beta1 beta2 eps fields path step part ^ 2 ≤
            ∑ part, adamSpread beta2 eps fields path step part *
              adamDirection wear beta1 beta2 eps fields path step part ^ 2)
    {step : ℕ} (later : moment ≤ step) (early : step ≤ last) :
    jointLoss decay (fromParts (path step)) ≤ jointLoss decay (fromParts (path moment)) ∧
      (decay ≤ 2 / 3 → jointLoss decay (fromParts (path moment)) < rightLevel decay →
        ∀ question, PicksFirst (fromParts (path step)) question (answer question)) := by
  have falls : jointLoss decay (fromParts (path step)) ≤
      jointLoss decay (fromParts (path moment)) := by
    induction step, later using Nat.le_induction with
    | base => exact le_rfl
    | succ step later previous =>
      have h := le_of_isSafeStep decay_pos (isSafeStep_adam eps_pos updates
        (rates_nonneg _) (fresh step later early) (short step later early) (slow step later early))
      rw [add_sub_cancel] at h
      exact h.trans (previous (Nat.le_of_succ_le early))
  exact ⟨falls, fun decay_le low =>
    picksFirst_of_lt_rightLevel decay_pos.le decay_le (falls.trans_lt low)⟩

end Transformer.TwoBases.SelfFound
