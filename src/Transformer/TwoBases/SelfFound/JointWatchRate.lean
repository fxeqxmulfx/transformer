module

public import Transformer.TwoBases.SelfFound.JointWatch

/-!
# How large the rate of the certificate is, and the end of a watched run

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `tendsto_lateRate`: the formula `lateRate decay` goes to
  `2 / (6 * cheapestSquare ^ 5 + 5 * decay * cheapestSquare ^ 2 + decay)` as the excess over
  `lossFloor` goes to `0`. For the weight decay `1 / 100` this is about `1.64 * 10 ^ (-4)`.
* `lateRate_ge_cheapest`: at the weight decay `1 / 100` and the loss of the cheapest network with
  exact scores, which has the excess `decay² / 8` (`exists_near_lossFloor`), it is at least
  `1.49 * 10 ^ (-4)`.
* `lateRate_ge`: at the weight decay `1 / 100` and the excess `1 / 100` it is at least `10 ^ (-5)`.
* `converges_right`: with one rate below `lateRate` the run converges to a critical point, and all
  answers of the limit are right.

**Beside the rates in use.** At the end the runs of
`experiments/capri_milli_convergence/tracks/joint-certificate.md`, with the weight decay `1 / 100`,
have a largest bend for which a constant rate is stable up to about `1.7 * 10 ^ (-4)`, and their
program, which looks for the rate at every step, takes `6 * 10 ^ (-5)` to `7 * 10 ^ (-4)`. So very
near the floor `lateRate` is of the right size. But these runs did not come that near. The lowest
loss of one of them has the excess `0.48`, and `lateRate` is there about `4 * 10 ^ (-9)`. The next
ones end at excesses of `1.19` to `1.25`, where it is below `2 * 10 ^ (-10)`. These are
measurements.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter Topology
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **The limit of the formula `lateRate` as the excess goes to `0`.** This is no statement about
networks: that their losses come as close as wanted to `lossFloor` is not said. -/
theorem tendsto_lateRate {decay : ℝ} (decay_pos : 0 < decay) :
    Tendsto (lateRate decay) (𝓝 0)
      (𝓝 (2 / (6 * cheapestSquare ^ 5 + 5 * decay * cheapestSquare ^ 2 + decay))) := by
  have value : lateBend decay 0 =
      6 * cheapestSquare ^ 5 + 5 * decay * cheapestSquare ^ 2 + decay := by
    have whole : 2 * ((√(2 * 0) + decay) ^ 2 / 2) = decay ^ 2 := by
      rw [mul_zero, Real.sqrt_zero]
      ring
    have mean : (√(2 * 0 / decay) + √(6 * cheapestSquare)) ^ 2 / 6 = cheapestSquare := by
      rw [mul_zero, zero_div, Real.sqrt_zero, zero_add,
        Real.sq_sqrt (mul_nonneg (by norm_num) cheapestSquare_pos.le)]
      ring
    rw [lateBend, bendOf, mean, whole, Real.sqrt_sq decay_pos.le]
  have continuous : Continuous (lateBend decay) := by
    unfold lateBend bendOf
    fun_prop
  rw [← value]
  exact tendsto_const_nhds.div (continuous.tendsto 0) (lateBend_pos decay_pos 0).ne'

example := tendsto_lateRate (decay := 1 / 100) (by norm_num)

/-- **A rate of a hundred-thousandth is allowed** where the loss is at most `1 / 100` above
`lossFloor`, at the weight decay `1 / 100`. -/
theorem lateRate_ge : 1 / 100000 ≤ lateRate (1 / 100) (1 / 100) := by
  have one : √(2 * (1 / 100) / (1 / 100)) ≤ 1415 / 1000 :=
    Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
  have two : √(6 * cheapestSquare) ≤ 5247 / 1000 :=
    Real.sqrt_le_iff.mpr ⟨by norm_num, by linarith [cheapestSquare_mem.2]⟩
  have three : √(2 * (1 / 100)) ≤ 142 / 1000 := Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
  have mean : (√(2 * (1 / 100) / (1 / 100)) + √(6 * cheapestSquare)) ^ 2 / 6 ≤ 74 / 10 := by
    calc _ ≤ (1415 / 1000 + 5247 / 1000 : ℝ) ^ 2 / 6 := by gcongr
      _ ≤ 74 / 10 := by norm_num
  have error : (√(2 * (1 / 100)) + 1 / 100) ^ 2 / 2 ≤ 2 / 100 := by
    calc _ ≤ (142 / 1000 + 1 / 100 : ℝ) ^ 2 / 2 := by gcongr
      _ ≤ 2 / 100 := by norm_num
  have small : √(2 * (2 / 100) : ℝ) = 2 / 10 := by
    rw [show (2 * (2 / 100) : ℝ) = (2 / 10) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have bend : lateBend (1 / 100) (1 / 100) ≤ bendOf (74 / 10) (2 / 100) (1 / 100) :=
    bendOf_mono (by positivity) mean error
  rw [lateRate, div_le_div_iff₀ (by norm_num) (lateBend_pos (by norm_num) _), one_mul]
  refine bend.trans ?_
  rw [bendOf, small]
  norm_num

/-- **At the loss of the cheapest network with exact scores** the rate is nearly the one of the
limit, at the weight decay `1 / 100`. -/
theorem lateRate_ge_cheapest : 149 / 10 ^ 6 ≤ lateRate (1 / 100) ((1 / 100) ^ 2 / 8) := by
  have one : √(2 * ((1 / 100) ^ 2 / 8) / (1 / 100) : ℝ) = 1 / 20 := by
    rw [show (2 * ((1 / 100) ^ 2 / 8) / (1 / 100) : ℝ) = (1 / 20) ^ 2 by norm_num,
      Real.sqrt_sq (by norm_num)]
  have two : √(6 * cheapestSquare) ≤ 52462 / 10000 :=
    Real.sqrt_le_iff.mpr ⟨by norm_num, by linarith [cheapestSquare_mem.2]⟩
  have three : √(2 * ((1 / 100) ^ 2 / 8) : ℝ) = 1 / 200 := by
    rw [show (2 * ((1 / 100) ^ 2 / 8) : ℝ) = (1 / 200) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have whole : √(2 * ((1 / 200 + 1 / 100) ^ 2 / 2) : ℝ) = 3 / 200 := by
    rw [show (2 * ((1 / 200 + 1 / 100) ^ 2 / 2) : ℝ) = (3 / 200) ^ 2 by norm_num,
      Real.sqrt_sq (by norm_num)]
  have mean : (1 / 20 + √(6 * cheapestSquare)) ^ 2 / 6 ≤ 4675 / 1000 := by
    calc _ ≤ (1 / 20 + 52462 / 10000 : ℝ) ^ 2 / 6 := by gcongr
      _ ≤ 4675 / 1000 := by norm_num
  have bend := bendOf_mono (decay := 1 / 100) (by positivity) mean
    (le_refl ((1 / 200 + 1 / 100) ^ 2 / 2 : ℝ))
  rw [lateRate, div_le_div_iff₀ (by norm_num) (lateBend_pos (by norm_num) _), lateBend, one, three]
  refine (mul_le_mul_of_nonneg_left bend (by norm_num)).trans ?_
  rw [bendOf, whole]
  norm_num

/-- **With one rate below `lateRate` the run converges, and the answers of its end are right.** The
start is here any step of a run at which the loss is at most `lossFloor decay + excess`.

**What it does not say**: which of the critical points below this loss the end is. -/
theorem converges_right {decay excess rate : ℝ} (decay_pos : 0 < decay) (decay_le : decay ≤ 2 / 3)
    (excess_pos : 0 < excess) (below : lossFloor decay + excess < rightLevel decay)
    {start : AllWeights k l} (low : jointLoss decay start ≤ lossFloor decay + excess)
    (rate_pos : 0 < rate) (rate_lt : rate < lateRate decay excess) :
    ∃ limit, gradient (jointLoss decay) limit = 0 ∧
      Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop (𝓝 limit) ∧
      ∀ question, PicksFirst limit question (answer question) := by
  obtain ⟨limit, critical, falls, tends⟩ := tendsto_critical_of_level
    (analyticOnNhd_jointLoss decay) (isCompact_jointLoss_le decay_pos _)
    (bendsAtMost_lateBend decay_pos (by linarith) excess_pos
      (below.le.trans (rightLevel_le decay_pos.le decay_le)))
    rate_pos ((lt_div_iff₀ (lateBend_pos decay_pos _)).mp rate_lt) low
  exact ⟨limit, critical, tends, picksFirst_of_lt_rightLevel decay_pos.le decay_le
    ((falls.trans low).trans_lt below)⟩

/-- The hypotheses of `stays_right` hold together: a run from such a network with the rate
`1 / 100000`. -/
example : ∃ start : AllWeights (Fin 97) (Fin 97), ∀ step question,
    PicksFirst ((gradientStep (jointLoss (1 / 100)) (1 / 100000))^[step] start) question
      (answer question) := by
  obtain ⟨start, low⟩ := exists_low_start
  exact ⟨start, fun step => (stays_right (moment := 0) (rates := fun _ => 1 / 100000)
    (run := fun step => (gradientStep (jointLoss (1 / 100)) (1 / 100000))^[step] start)
    (by norm_num) (by norm_num) (by norm_num) below_rightLevel low
    (fun _ _ => ⟨by norm_num, lateRate_ge⟩)
    (fun _ _ => Function.iterate_succ_apply' _ _ _) (Nat.zero_le step)).2⟩

/-- Those of `converges_right` as well, with half of this rate. -/
example : ∃ start : AllWeights (Fin 97) (Fin 97), ∃ limit,
    gradient (jointLoss (1 / 100)) limit = 0 ∧
    Tendsto (fun step => (gradientStep (jointLoss (1 / 100)) (1 / 200000))^[step] start) atTop
      (𝓝 limit) ∧ ∀ question, PicksFirst limit question (answer question) := by
  obtain ⟨start, low⟩ := exists_low_start
  exact ⟨start, converges_right (by norm_num) (by norm_num) (by norm_num) below_rightLevel low
    (by norm_num) (lt_of_lt_of_le (by norm_num) lateRate_ge)⟩

/-- And those of `stays_right_from_start_rate` and `few_wrong_from_start_rate`, with the largest
rate that they allow. -/
example : ∃ start : AllWeights (Fin 97) (Fin 97), ∀ step,
    let later := (gradientStep (jointLoss (1 / 100)) (largestRate (1 / 100)
      (jointLoss (1 / 100) start)))^[step] start
    (∀ question, PicksFirst later question (answer question)) ∧
      ({question | ¬ PicksFirst later question (answer question)}.ncard : ℝ) ≤
        4 * jointLoss (1 / 100) start := by
  obtain ⟨start, low⟩ := exists_low_start
  have rate_pos : 0 < largestRate (1 / 100) (jointLoss (1 / 100) start) :=
    div_pos two_pos (startBend_pos (by norm_num) (jointLoss_nonneg (by norm_num) _))
  let rates : ℕ → ℝ := fun _ => largestRate (1 / 100) (jointLoss (1 / 100) start)
  let run : ℕ → AllWeights (Fin 97) (Fin 97) := fun step =>
    (gradientStep (jointLoss (1 / 100)) (largestRate (1 / 100)
      (jointLoss (1 / 100) start)))^[step] start
  have steps : ∀ step ≥ 0, run (step + 1) =
      gradientStep (jointLoss (1 / 100)) (rates step) (run step) :=
    fun _ _ => Function.iterate_succ_apply' _ _ _
  exact ⟨start, fun step => ⟨stays_right_from_start_rate (moment := 0) (run := run)
    (by norm_num) (by norm_num) (low.trans_lt below_rightLevel) (fun _ _ => ⟨rate_pos.le, le_rfl⟩)
    steps (Nat.zero_le step), few_wrong_from_start_rate (moment := 0) (run := run) (by norm_num)
    (fun _ _ => ⟨rate_pos.le, le_rfl⟩) steps (Nat.zero_le step)⟩⟩

end Transformer.TwoBases.SelfFound
