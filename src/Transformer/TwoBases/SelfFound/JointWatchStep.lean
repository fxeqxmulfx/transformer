module

public import Transformer.TwoBases.SelfFound.JointRateProbe
public import Transformer.TwoBases.SelfFound.JointRateSeen
public import Transformer.TwoBases.SelfFound.JointWatch

/-!
# A certificate for steps of any kind

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

The other theorems on rates are about steps against the gradient of the loss on all questions. A
step of momentum, of AdamW or of a batch goes elsewhere. What counts is only how fast the loss falls
in its direction, beside how long it is and how much the loss can bend there.

* `IsSafeStep decay weights change`: an inequality between numbers that are computed from the
  weights, the gradient of the loss on all questions and the change.
* `falls_at_safe_step`: such a change does not raise the loss, and an upper bound of the loss
  after it.
* `safe_run_stays_right`: when from some step on all steps are safe, the loss never rises above its
  value there, and once it is below `rightLevel decay` all `903264` answers are right for ever.
* `exists_isSafeStep`: in every direction in which the loss falls, all short enough steps are safe.
* `norm_le_of_isSafeStep`: a bound of the length of a safe step, whatever its direction.

**What this does not say.** That the steps of an optimizer other than gradient descent are safe. A
step that raises the loss on all questions never is, and AdamW has such steps, even without batches
(`second_update_raises` in `AdamStale`). `AdamSafe` has a condition on its moments and its rate, and
`BatchStaysAny` what holds for batches. And a safe step is short: its length times the bend is at
most twice the size of the gradient. In the notes
`experiments/capri_milli_convergence/tracks/joint-certificate.md` this is set beside the first step
of AdamW, which is far longer at usual rates. Whoever checks a step needs the gradient on all
questions, not only that of a batch.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Set
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l]

/-- How much the loss can bend between the weights and the weights after the change. -/
noncomputable def changeBend (decay : ℝ) (weights change : AllWeights k l) : ℝ :=
  bendOf ((seenSize weights + ‖change‖) ^ 2 / 6) (jointLoss decay weights) decay

/-- **A change of the weights along which the loss falls fast enough** for its length: twice the
speed of the fall is at least the bend times the squared length. -/
def IsSafeStep (decay : ℝ) (weights change : AllWeights k l) : Prop :=
  changeBend decay weights change * ‖change‖ ^ 2 ≤
    -2 * inner ℝ (gradient (jointLoss decay) weights) change

lemma changeBend_pos {decay : ℝ} (decay_pos : 0 < decay) (weights change : AllWeights k l) :
    0 < changeBend decay weights change := by
  unfold changeBend bendOf
  positivity

/-- The bend on the way of a change. -/
lemma bend_le_changeBend {decay : ℝ} (decay_nonneg : 0 ≤ decay) (weights change : AllWeights k l)
    {time : ℝ} (inside : time ∈ Icc (0 : ℝ) 1)
    (low : jointLoss decay (weights + time • change) ≤ jointLoss decay weights) :
    deriv (deriv fun later : ℝ => jointLoss decay (weights + time • change + later • change)) 0 ≤
      changeBend decay weights change * ‖change‖ ^ 2 := by
  refine (bend_le_seen decay (weights + time • change) change).trans
    (mul_le_mul_of_nonneg_right (bendOf_mono (by positivity) ?_ ?_) (sq_nonneg _))
  · have near : seenSize (weights + time • change) ≤ seenSize weights + ‖change‖ := by
      refine (seenSize_add_le _ _).trans (add_le_add le_rfl ?_)
      rw [norm_smul, Real.norm_of_nonneg inside.1]
      exact mul_le_of_le_one_left (norm_nonneg _) inside.2
    have := pow_le_pow_left₀ (seenSize_nonneg _) near 2
    linarith
  · have : 0 ≤ decay / 2 * ‖weights + time • change‖ ^ 2 := by positivity
    have low' : jointError (weights + time • change) + _ ≤ _ := low
    linarith

/-- **A safe step lowers the loss**, by at least the speed of the fall minus half the bend times
the squared length. The direction is free: it need not be against the gradient. -/
theorem falls_at_safe_step {decay : ℝ} (decay_pos : 0 < decay) {weights change : AllWeights k l}
    (safe : IsSafeStep decay weights change) :
    jointLoss decay (weights + change) ≤ jointLoss decay weights +
      inner ℝ (gradient (jointLoss decay) weights) change +
        changeBend decay weights change / 2 * ‖change‖ ^ 2 := by
  rcases eq_or_ne change 0 with rfl | moves
  · simp
  have bend_pos := changeBend_pos decay_pos weights change
  have down : inner ℝ (gradient (jointLoss decay) weights) change < 0 := by
    have : 0 < changeBend decay weights change * ‖change‖ ^ 2 := by positivity
    have := this.trans_le safe
    linarith
  have h := step_le_of_ray (analyticOnNhd_jointLoss decay).contDiff zero_le_one down
    (by rw [one_mul]; exact safe) le_rfl fun time inside low =>
      bend_le_changeBend decay_pos.le weights change inside low
  rw [one_smul] at h
  linarith

lemma le_of_isSafeStep {decay : ℝ} (decay_pos : 0 < decay) {weights change : AllWeights k l}
    (safe : IsSafeStep decay weights change) :
    jointLoss decay (weights + change) ≤ jointLoss decay weights := by
  have h := falls_at_safe_step decay_pos safe
  unfold IsSafeStep at safe
  linarith

/-- **The certificate of a run with steps of any kind.** From the step `moment` on, let every step
be safe. Then the loss is at every later step at most its value at `moment`. If this is below
`rightLevel decay`, for a weight decay of at most `2 / 3`, all `903264` answers are right at every
later step. At any loss, at most four times its value at `moment` many are wrong.

**What it does not say**: that a run gets below `rightLevel`, or that the steps of some optimizer
are safe. -/
theorem safe_run_stays_right {decay : ℝ} {run : ℕ → AllWeights k l} {moment : ℕ}
    (decay_pos : 0 < decay)
    (steps : ∀ step ≥ moment, IsSafeStep decay (run step) (run (step + 1) - run step))
    {step : ℕ} (later : moment ≤ step) :
    jointLoss decay (run step) ≤ jointLoss decay (run moment) ∧
      (decay ≤ 2 / 3 → jointLoss decay (run moment) < rightLevel decay →
        ∀ question, PicksFirst (run step) question (answer question)) ∧
      ({question | ¬ PicksFirst (run step) question (answer question)}.ncard : ℝ) ≤
        4 * jointLoss decay (run moment) := by
  have falls : jointLoss decay (run step) ≤ jointLoss decay (run moment) := by
    induction step, later using Nat.le_induction with
    | base => exact le_rfl
    | succ step later previous =>
      have h := le_of_isSafeStep decay_pos (steps step later)
      rw [add_sub_cancel] at h
      exact h.trans previous
  exact ⟨falls, fun decay_le low => picksFirst_of_lt_rightLevel decay_pos.le decay_le
    (falls.trans_lt low), by linarith [ncard_wrong_le decay_pos.le (run step)]⟩

/-- **In every direction in which the loss falls all short enough steps are safe.** -/
theorem exists_isSafeStep {decay : ℝ} (decay_pos : 0 < decay) {weights direction : AllWeights k l}
    (down : inner ℝ (gradient (jointLoss decay) weights) direction < 0) :
    ∃ largest > (0 : ℝ), ∀ rate, 0 ≤ rate → rate ≤ largest →
      IsSafeStep decay weights (rate • direction) := by
  set bend := bendOf ((seenSize weights + ‖direction‖) ^ 2 / 6) (jointLoss decay weights) decay
  have bend_pos : 0 < bend := changeBend_pos decay_pos weights direction
  have size_pos : 0 < ‖direction‖ := norm_pos_iff.mpr fun zero => by simp [zero] at down
  refine ⟨min 1 (-2 * inner ℝ (gradient (jointLoss decay) weights) direction /
    (bend * ‖direction‖ ^ 2)), lt_min one_pos (div_pos (by linarith) (by positivity)),
    fun rate rate_nonneg rate_le => ?_⟩
  have short := (le_div_iff₀ (by positivity)).mp (rate_le.trans (min_le_right _ _))
  have size : ‖rate • direction‖ = rate * ‖direction‖ := by
    rw [norm_smul, Real.norm_of_nonneg rate_nonneg]
  have less : changeBend decay weights (rate • direction) ≤ bend := by
    refine bendOf_mono (by positivity) ?_ le_rfl
    have := seenSize_nonneg weights
    rw [size]
    gcongr
    exact mul_le_of_le_one_left size_pos.le (rate_le.trans (min_le_left _ _))
  rw [IsSafeStep, real_inner_smul_right, size]
  calc _ ≤ bend * (rate * ‖direction‖) ^ 2 := by gcongr
    _ = rate * (rate * (bend * ‖direction‖ ^ 2)) := by ring
    _ ≤ rate * (-2 * inner ℝ (gradient (jointLoss decay) weights) direction) := by gcongr
    _ = _ := by ring

/-- **A safe step is short**, whatever its direction: its length times the bend is at most twice the
size of the gradient. -/
theorem norm_le_of_isSafeStep {decay : ℝ} {weights change : AllWeights k l}
    (safe : IsSafeStep decay weights change) :
    changeBend decay weights change * ‖change‖ ≤ 2 * ‖gradient (jointLoss decay) weights‖ := by
  rcases eq_or_ne change 0 with rfl | moves
  · simp
  have size_pos : 0 < ‖change‖ := norm_pos_iff.mpr moves
  refine le_of_mul_le_mul_right ?_ size_pos
  have most := abs_real_inner_le_norm (gradient (jointLoss decay) weights) change
  have := neg_abs_le (inner ℝ (gradient (jointLoss decay) weights) change)
  unfold IsSafeStep at safe
  linarith

/-- Two of the networks of `JointRateProbe`, multiplied. -/
lemma inner_probe (first : k) (second : l) (top height other_top other_height : ℝ) :
    inner ℝ (probe first second top height) (probe first second other_top other_height) =
      top * other_top + 5 * height * other_height := by
  rw [real_inner_eq_norm_add_mul_self_sub_norm_mul_self_sub_norm_mul_self_div_two]
  have sum := probe_add first second top height other_top other_height 1
  rw [one_smul, one_mul, one_mul] at sum
  simp only [sum, ← sq, norm_sq_probe]
  ring

/-- Safe steps that do not go against the gradient: from five weights `2` and a sixth that is zero
only this one is moved. The gradient has the weight decay of the five others besides. -/
example : ∃ rate > (0 : ℝ), IsSafeStep (1 / 100) (probe (0 : Fin 97) (0 : Fin 97) 0 2)
    (rate • probe (0 : Fin 97) (0 : Fin 97) 1 0) := by
  obtain ⟨largest, largest_pos, safe⟩ := exists_isSafeStep (decay := 1 / 100) (by norm_num)
    (weights := probe (0 : Fin 97) (0 : Fin 97) 0 2)
    (direction := probe (0 : Fin 97) (0 : Fin 97) 1 0) (by
      rw [gradient_probe, inner_probe]
      norm_num)
  exact ⟨largest, largest_pos, safe largest largest_pos.le le_rfl⟩

end Transformer.TwoBases.SelfFound
