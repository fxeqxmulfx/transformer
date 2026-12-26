module

public import Transformer.TwoBases.SelfFound.JointWatchStep

/-!
# A certificate for a run whose weights are seen

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

`JointWatch` asks for the loss of a run only, and pays for it with small rates. Here the watcher
computes at every step, besides the loss, the size of the gradient and six numbers of the six tables
(`seenSize`). These give the rate `seenRate decay weights`:

* `isSafeStep_of_le_seenRate`: up to this rate a step against the gradient is safe.
* `falls_at_seenRate`: it lowers the loss, by at least half of the rate times the squared gradient
  if the rate is at most half of `seenRate`.
* `seen_run_stays_right`: if every later rate is at most `seenRate` of the weights at its step, the
  loss never rises above its value now. Once it is below `rightLevel decay`, for a weight decay of
  at most `2 / 3`, all `903264` answers are right at every later step.

**How large it is.** In the runs of
`experiments/capri_milli_convergence/tracks/joint-certificate.md` it is about `10 ^ (-4)` at the
start and `3 * 10 ^ (-5)` at the end. The formula `largestRate` in the loss alone is there below
`10 ^ (-36)` and below `10 ^ (-13)`. The largest constant rate that is stable is about `0.3` at the
start and `1.7 * 10 ^ (-4)` at the end. While the loss falls most, `seenRate` is between
`10 ^ (-6)` and `4 * 10 ^ (-5)`, and a run that takes it alone is very slow there. These are
measurements.

**What this does not say.** Steps are taken with exact numbers here, and with the gradient of the
loss on all questions. Nothing is said about rounding. `JointWatchStep` has a condition for steps in
other directions, and `JointWatchConverge` says that such runs converge. And the watcher has to look
at every step.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l]

/-- How much the loss can bend on the way of one step that changes the weights by at most `1 / 20`.
The number `1 / 20` is a choice: a larger one allows longer steps where the gradient is large, and
smaller rates elsewhere. -/
noncomputable def seenBend (decay : ℝ) (weights : AllWeights k l) : ℝ :=
  bendOf ((seenSize weights + 1 / 20) ^ 2 / 6) (jointLoss decay weights) decay

/-- The largest rate for one step from weights that are seen. The first number keeps the step
shorter than `1 / 20`. -/
noncomputable def seenRate (decay : ℝ) (weights : AllWeights k l) : ℝ :=
  min (1 / (1 + 20 * ‖gradient (jointLoss decay) weights‖)) (2 / seenBend decay weights)

section Rate

variable {decay rate : ℝ} (decay_pos : 0 < decay) (weights : AllWeights k l)

include decay_pos in
lemma seenBend_pos : 0 < seenBend decay weights := by
  unfold seenBend bendOf
  positivity

include decay_pos in
lemma seenRate_pos : 0 < seenRate decay weights :=
  lt_min (by positivity) (div_pos two_pos (seenBend_pos decay_pos weights))

variable (rate_nonneg : 0 ≤ rate) (rate_le : rate ≤ seenRate decay weights)
include rate_nonneg rate_le

/-- The bend on the way of a step with a rate that the weights allow. -/
lemma changeBend_le_seenBend : changeBend decay weights
    (-(rate • gradient (jointLoss decay) weights)) ≤ seenBend decay weights := by
  refine bendOf_mono (by positivity) ?_ le_rfl
  have short := rate_le.trans (min_le_left _ _)
  rw [le_div_iff₀ (by positivity)] at short
  have size : ‖-(rate • gradient (jointLoss decay) weights)‖ ≤ 1 / 20 := by
    rw [norm_neg, norm_smul, Real.norm_of_nonneg rate_nonneg]
    linarith
  have := seenSize_nonneg weights
  gcongr

include decay_pos in
/-- **A step against the gradient is safe up to the rate `seenRate`.** -/
theorem isSafeStep_of_le_seenRate :
    IsSafeStep decay weights (-(rate • gradient (jointLoss decay) weights)) := by
  have bend_le := changeBend_le_seenBend weights rate_nonneg rate_le
  have short := (le_div_iff₀ (seenBend_pos decay_pos weights)).mp (rate_le.trans (min_le_right _ _))
  rw [IsSafeStep, inner_neg_right, real_inner_smul_right, real_inner_self_eq_norm_sq, norm_neg,
    norm_smul, Real.norm_of_nonneg rate_nonneg]
  calc _ ≤ seenBend decay weights * (rate * ‖gradient (jointLoss decay) weights‖) ^ 2 := by gcongr
    _ = rate * seenBend decay weights * (rate * ‖gradient (jointLoss decay) weights‖ ^ 2) := by ring
    _ ≤ 2 * (rate * ‖gradient (jointLoss decay) weights‖ ^ 2) := by gcongr
    _ = _ := by ring

include decay_pos in
/-- **One step with a rate that the weights allow lowers the loss.** -/
theorem falls_at_seenRate :
    jointLoss decay (gradientStep (jointLoss decay) rate weights) ≤ jointLoss decay weights -
      rate * (1 - rate * seenBend decay weights / 2) *
        ‖gradient (jointLoss decay) weights‖ ^ 2 := by
  have h := falls_at_safe_step decay_pos
    (isSafeStep_of_le_seenRate decay_pos weights rate_nonneg rate_le)
  rw [← sub_eq_add_neg, inner_neg_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
    norm_neg, norm_smul, Real.norm_of_nonneg rate_nonneg] at h
  have := mul_le_mul_of_nonneg_right (changeBend_le_seenBend weights rate_nonneg rate_le)
    (sq_nonneg (rate * ‖gradient (jointLoss decay) weights‖))
  rw [gradientStep]
  linarith

end Rate

/-- **The certificate of a run whose weights are seen.** From the step `moment` on, let every rate
be at most `seenRate` of the weights at its step. Then the loss is at every later step at most its
value at `moment`. If this is below `rightLevel decay`, for a weight decay of at most `2 / 3`, all
`903264` answers are right at every later step. At any loss, at most four times its value at
`moment` many are wrong.

**What it does not say**: that a run gets below `rightLevel`. -/
theorem seen_run_stays_right {decay : ℝ} {rates : ℕ → ℝ} {run : ℕ → AllWeights k l} {moment : ℕ}
    (decay_pos : 0 < decay)
    (rates_mem : ∀ step ≥ moment, 0 ≤ rates step ∧ rates step ≤ seenRate decay (run step))
    (steps : ∀ step ≥ moment, run (step + 1) =
      gradientStep (jointLoss decay) (rates step) (run step)) {step : ℕ} (later : moment ≤ step) :
    jointLoss decay (run step) ≤ jointLoss decay (run moment) ∧
      (decay ≤ 2 / 3 → jointLoss decay (run moment) < rightLevel decay →
        ∀ question, PicksFirst (run step) question (answer question)) ∧
      ({question | ¬ PicksFirst (run step) question (answer question)}.ncard : ℝ) ≤
        4 * jointLoss decay (run moment) :=
  safe_run_stays_right decay_pos (fun step later => by
    rw [steps step later, gradientStep, sub_sub_cancel_left]
    exact isSafeStep_of_le_seenRate decay_pos (run step) (rates_mem step later).1
      (rates_mem step later).2) later

/-- A run that takes at every step the rate that its weights allow, from a network with a loss close
to `lossFloor`. All its answers are right for ever. -/
example : ∃ start : AllWeights (Fin 97) (Fin 97), ∀ step question,
    PicksFirst ((fun weights => gradientStep (jointLoss (1 / 100)) (seenRate (1 / 100) weights)
      weights)^[step] start) question (answer question) := by
  obtain ⟨start, low⟩ := exists_low_start
  let run : ℕ → AllWeights (Fin 97) (Fin 97) := fun step => (fun weights =>
    gradientStep (jointLoss (1 / 100)) (seenRate (1 / 100) weights) weights)^[step] start
  exact ⟨start, fun step => (seen_run_stays_right (moment := 0) (run := run)
    (rates := fun step => seenRate (1 / 100) (run step)) (by norm_num)
    (fun step _ => ⟨(seenRate_pos (by norm_num) (run step)).le, le_rfl⟩)
    (fun _ _ => Function.iterate_succ_apply' _ _ _) (Nat.zero_le step)).2.1 (by norm_num)
      (low.trans_lt below_rightLevel)⟩

/-- One step from the network whose weights are all `1`. -/
example := falls_at_seenRate (k := Fin 97) (l := Fin 97) (decay := 1 / 100) (by norm_num)
  (WithLp.toLp 2 fun _ => 1) (seenRate_pos (by norm_num) _).le le_rfl

end Transformer.TwoBases.SelfFound
