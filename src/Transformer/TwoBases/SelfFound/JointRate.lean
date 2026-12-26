module

public import Transformer.Landscape.SaddleAvoidance.LevelRun
public import Transformer.TwoBases.SelfFound.JointLevel
public import Transformer.TwoBases.SelfFound.JointRateBend

/-!
# A rate for both layers at once, from the loss at the start and the weight decay

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. There the bound on the rate exists
and has no formula. Here it has one.

* `startBend decay level`: the number `6 * m ^ 5 + 5 * √(2 * level) * m ^ 2 + decay`, where
  `m = level / (3 * decay)` is the largest mean of the squares of the six tables that the weight
  decay leaves at the loss `level`.
* `largestRate decay level = 2 / startBend decay level`.
* `loss_never_rises`: with rates of at most `largestRate decay` of the loss at the start, which may
  change from step to step, the loss never rises. No other thing about the start is asked.
* `joint_descent_converges_at_rate`: with one rate below it the run converges to a critical point.

**How large it is.** Far too small to train with. For the weight decay `1 / 100` and the loss
`451632` of the network without weights it is below `10 ^ (-36)` (`largestRate_lt`). The runs of
`experiments/capri_milli_convergence/tracks/joint-certificate.md` with this weight decay take rates
between `9 * 10 ^ (-6)` and `5 * 10 ^ (-2)`. A formula in the loss and the weight decay alone cannot
do much better: at every loss from `451632` on `JointRateSharpest` has a start, for a weight decay
of at most `1` and at least `97` and `98` units, whose loss a rate `4` times larger raises.
`JointWatchSeen` has a larger rate, from six more numbers that are read off the weights at every
step.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter Topology
open Transformer.Landscape.SaddleAvoidance

variable {k l : Type*} [Fintype k] [Fintype l]

/-- How much the loss can bend where it is at most `level`. -/
noncomputable def startBend (decay level : ℝ) : ℝ := bendOf (level / (3 * decay)) level decay

/-- The largest rate for a run that starts at the loss `level`. -/
noncomputable def largestRate (decay level : ℝ) : ℝ := 2 / startBend decay level

lemma jointLoss_nonneg {decay : ℝ} (decay_nonneg : 0 ≤ decay) (weights : AllWeights k l) :
    0 ≤ jointLoss decay weights := by
  unfold jointLoss jointError
  positivity

lemma startBend_pos {decay level : ℝ} (decay_pos : 0 < decay) (level_nonneg : 0 ≤ level) :
    0 < startBend decay level := by
  unfold startBend bendOf
  positivity

/-- **Where the loss is at most `level` it bends at most by `startBend decay level`.** -/
theorem bendsAtMost_startBend {decay : ℝ} (decay_pos : 0 < decay) (level : ℝ) :
    BendsAtMost (jointLoss decay : AllWeights k l → ℝ) level (startBend decay level) := by
  classical
  refine bendsAtMost_jointLoss fun weights low => ?_
  have error_nonneg : 0 ≤ jointError weights := by
    unfold jointError
    positivity
  have squares_nonneg := mul_nonneg decay_pos.le (sq_nonneg ‖weights‖)
  have low' : jointError weights + decay / 2 * ‖weights‖ ^ 2 ≤ level := low
  refine ⟨by linarith, inferInstance, inferInstance, ?_⟩
  have stretches := sum_stretches_sq_le weights
  rw [meanStretch, div_le_div_iff₀ (by norm_num) (by positivity)]
  nlinarith

/-- **The loss of both layers never rises along a run whose rates are at most `largestRate`** of the
weight decay and of the loss at the start. The rates may change from step to step.

**What it does not say**: how far the loss falls. With rates this small a run of any real length
hardly moves. -/
theorem loss_never_rises {decay : ℝ} (decay_pos : 0 < decay) {rates : ℕ → ℝ}
    {run : ℕ → AllWeights k l} (rates_nonneg : ∀ step, 0 ≤ rates step)
    (rates_le : ∀ step, rates step ≤ largestRate decay (jointLoss decay (run 0)))
    (steps : ∀ step, run (step + 1) = gradientStep (jointLoss decay) (rates step) (run step)) :
    Antitone fun step => jointLoss decay (run step) :=
  run_antitone_of_level (analyticOnNhd_jointLoss decay).contDiff
    (bendsAtMost_startBend decay_pos (jointLoss decay (run 0))) rates_nonneg
    (fun step => (le_div_iff₀ (startBend_pos decay_pos (jointLoss_nonneg decay_pos.le _))).mp
      (rates_le step)) le_rfl steps

/-- **With one rate below `largestRate` the run converges** to a critical point of the loss that is
not above its start. Which point that is, is not said. -/
theorem joint_descent_converges_at_rate {decay rate : ℝ} (decay_pos : 0 < decay)
    {start : AllWeights k l} (rate_pos : 0 < rate)
    (rate_lt : rate < largestRate decay (jointLoss decay start)) :
    ∃ limit, gradient (jointLoss decay) limit = 0 ∧
      jointLoss decay limit ≤ jointLoss decay start ∧
      Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop (𝓝 limit) :=
  tendsto_critical_of_level (analyticOnNhd_jointLoss decay)
    (isCompact_jointLoss_le decay_pos _) (bendsAtMost_startBend decay_pos _) rate_pos
    ((lt_div_iff₀ (startBend_pos decay_pos (jointLoss_nonneg decay_pos.le _))).mp rate_lt) le_rfl

/-- **How small the rate is** at the loss of the network without weights, `451632`, and the weight
decay `1 / 100` of the runs in `tracks/joint-certificate.md`. -/
theorem largestRate_lt : largestRate (1 / 100) 451632 < 1 / 10 ^ 36 := by
  have square : 0 ≤ 5 * √(2 * 451632) * (451632 / (3 * (1 / 100 : ℝ))) ^ 2 := by positivity
  unfold largestRate startBend bendOf
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  have : (2 : ℝ) * 10 ^ 36 < 6 * (451632 / (3 * (1 / 100))) ^ 5 := by norm_num
  linarith

example := bendsAtMost_startBend (k := Fin 97) (l := Fin 97) (decay := 1 / 100) (by norm_num) 451640

/-- A run from a network with weights, with the largest rate at every step. -/
example := loss_never_rises (k := Fin 97) (l := Fin 97) (decay := 1 / 100) (by norm_num)
  (rates := fun _ => largestRate (1 / 100) (jointLoss (1 / 100) (WithLp.toLp 2 fun _ => 1)))
  (run := fun step => (gradientStep (jointLoss (1 / 100)) (largestRate (1 / 100)
    (jointLoss (1 / 100) (WithLp.toLp 2 fun _ => 1))))^[step] (WithLp.toLp 2 fun _ => 1))
  (fun _ => (div_pos two_pos (startBend_pos (by norm_num) (jointLoss_nonneg (by norm_num) _))).le)
  (fun _ => le_rfl) fun _ => Function.iterate_succ_apply' _ _ _

/-- Half of the largest rate from the same start. -/
example := joint_descent_converges_at_rate (k := Fin 97) (l := Fin 97) (decay := 1 / 100)
  (rate := largestRate (1 / 100) (jointLoss (1 / 100) (WithLp.toLp 2 fun _ => 1)) / 2)
  (start := WithLp.toLp 2 fun _ => 1) (by norm_num)
  (half_pos (div_pos two_pos (startBend_pos (by norm_num) (jointLoss_nonneg (by norm_num) _))))
  (half_lt_self (div_pos two_pos (startBend_pos (by norm_num) (jointLoss_nonneg (by norm_num) _))))

end Transformer.TwoBases.SelfFound
