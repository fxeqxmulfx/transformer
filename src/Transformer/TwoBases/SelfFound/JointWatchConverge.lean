module

public import Transformer.Grokking.Protocol.AdamConvergence.LojasiewiczPieces
public import Transformer.Grokking.Protocol.AdamConvergence.PerturbedDescent
public import Transformer.TwoBases.SelfFound.JointWatchSeen

/-!
# Runs whose rates follow the weights converge

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

`joint_descent_converges_at_rate` and `converges_right` are about one constant rate. A run that
computes `seenRate` at every step changes its rate all the time.

* `safe_run_converges`: a run converges to a critical point of the loss if its steps are safe with a
  margin, in any directions, and not too short beside the gradient.
* `seen_run_converges`: so a run converges if each of its rates is between two shares of `seenRate`
  of the weights at its step, one above `0` and one below `1`. If it starts below `rightLevel`, all
  answers of the limit are right.

The convergence is that of `tendsto_of_perturbed_descent`, by the Łojasiewicz inequality of an
analytic function.

**What this does not say**: which critical point the limit is, how fast the run comes there, or that
a run gets below `rightLevel`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter Topology
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum
open Transformer.Grokking.Protocol.AdamConvergence

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l]
  {decay most : ℝ} {run : ℕ → AllWeights k l}

lemma decay_le_changeBend (decay : ℝ) (weights change : AllWeights k l) :
    decay ≤ changeBend decay weights change := by
  unfold changeBend bendOf
  exact le_add_of_nonneg_left (by positivity)

/-- **A run of steps that are safe with a margin converges**, in whatever directions they go. The
margin is `most < 1`: only this share of what `IsSafeStep` allows is used. And no step is shorter
than a fixed share of the size of the gradient. -/
theorem safe_run_converges {factor : ℝ} (decay_pos : 0 < decay) (most_nonneg : 0 ≤ most)
    (most_lt : most < 1)
    (safe : ∀ step, changeBend decay (run step) (run (step + 1) - run step) *
      ‖run (step + 1) - run step‖ ^ 2 ≤ most *
        (-2 * inner ℝ (gradient (jointLoss decay) (run step)) (run (step + 1) - run step)))
    (long : ∀ step, ‖gradient (jointLoss decay) (run step)‖ ≤
      factor * ‖run (step + 1) - run step‖) :
    ∃ limit, gradient (jointLoss decay) limit = 0 ∧
      jointLoss decay limit ≤ jointLoss decay (run 0) ∧ Tendsto run atTop (𝓝 limit) := by
  have analytic := analyticOnNhd_jointLoss (k := k) (l := l) decay
  have smooth : ContDiff ℝ 2 (jointLoss decay : AllWeights k l → ℝ) := analytic.contDiff
  have falls (step : ℕ) : jointLoss decay (run (step + 1)) ≤ jointLoss decay (run step) -
      (1 - most) * decay / 2 * ‖run (step + 1) - run step‖ ^ 2 := by
    have here := safe step
    set change := run (step + 1) - run step with change_eq
    have next : run (step + 1) = run step + change := by rw [change_eq, add_sub_cancel]
    have least := mul_le_mul_of_nonneg_right (decay_le_changeBend decay (run step) change)
      (sq_nonneg ‖change‖)
    have size_nonneg : 0 ≤ decay * ‖change‖ ^ 2 := by positivity
    have down : 0 ≤ -2 * inner ℝ (gradient (jointLoss decay) (run step)) change := by
      by_contra up
      have nothing := mul_nonpos_of_nonneg_of_nonpos most_nonneg (not_le.mp up).le
      have still : change = 0 := by
        by_contra moves
        have : 0 < decay * ‖change‖ ^ 2 := by positivity
        linarith
      exact up (by simp [still])
    have h := falls_at_safe_step decay_pos (weights := run step) (change := change)
      (here.trans (mul_le_of_le_one_left down most_lt.le))
    rw [next]
    nlinarith [mul_le_mul_of_nonneg_left (least.trans here) (sub_nonneg.mpr most_lt.le),
      mul_le_mul_of_nonneg_right most_lt.le down]
  have below (step : ℕ) : jointLoss decay (run step) ≤ jointLoss decay (run 0) := by
    induction step with
    | zero => exact le_rfl
    | succ step previous =>
      refine (falls step).trans (le_trans (sub_le_self _ ?_) previous)
      have := sub_pos.mpr most_lt
      positivity
  obtain ⟨limit, inside, tends, still⟩ := tendsto_of_perturbed_descent
    (isCompact_jointLoss_le decay_pos (jointLoss decay (run 0)))
    (slope := fun weights => ‖gradient (jointLoss decay) weights‖) (path := run)
    (memory := fun _ => 0) (ratio := 0) (perturbation := 0) (factor := factor)
    (decrease := (1 - most) * decay / 2) smooth.continuous.continuousOn
    (contDiff_gradient smooth).continuous.norm.continuousOn (fun _ _ => norm_nonneg _)
    (fun point _ => by
      obtain ⟨exponent, constant, half, less, -, near⟩ :=
        exists_gradient_inequality_of_analyticAt (analytic point (Set.mem_univ _))
      exact ⟨exponent, half, less, constant, near.filter_mono nhdsWithin_le_nhds⟩)
    below le_rfl one_pos (fun _ => le_rfl) (fun _ => by simp) le_rfl (by
      have := sub_pos.mpr most_lt
      positivity)
    (fun step => by simpa [dist_eq_norm] using falls step)
    (fun step => by simpa [dist_eq_norm] using long step)
  exact ⟨limit, norm_eq_zero.mp still, inside, tends⟩

/-- Where the loss is at most `level`, the rate `seenRate` has a lower bound above `0`. -/
lemma exists_le_seenRate (decay_pos : 0 < decay) (level : ℝ) :
    ∃ least > (0 : ℝ), ∀ weights : AllWeights k l, jointLoss decay weights ≤ level →
      least ≤ seenRate decay weights := by
  have smooth : ContDiff ℝ 2 (jointLoss decay : AllWeights k l → ℝ) :=
    (analyticOnNhd_jointLoss decay).contDiff
  have compact := isCompact_jointLoss_le (k := k) (l := l) decay_pos level
  obtain ⟨steep, steep_le⟩ := compact.exists_bound_of_continuousOn
    (contDiff_gradient smooth).continuous.continuousOn
  obtain ⟨wide, wide_le⟩ := compact.exists_bound_of_continuousOn continuousOn_id
  set large := bendOf ((seenSize (0 : AllWeights k l) + |wide| + 1 / 20) ^ 2 / 6) level decay
  have large_pos : 0 < large := by
    simp only [large, bendOf]
    positivity
  refine ⟨min (1 / (1 + 20 * |steep|)) (2 / large), lt_min (by positivity) (by positivity),
    fun weights low => min_le_min ?_ ?_⟩
  · have := (steep_le weights low).trans (le_abs_self steep)
    gcongr
  · have bend : seenBend decay weights ≤ large := by
      refine bendOf_mono (by positivity) ?_ low
      have size := seenSize_add_le 0 weights
      have := (wide_le weights low).trans (le_abs_self wide)
      have := seenSize_nonneg weights
      rw [zero_add] at size
      simp only [id_eq] at *
      gcongr
      linarith
    have := seenBend_pos decay_pos weights
    gcongr

/-- **A run whose rates follow the weights converges.** Every rate is between the shares `little`
and `most` of `seenRate` of the weights at its step, with `0 < little` and `most < 1`. Then the run
goes to a critical point of the loss that is not above its start. If the loss at the start is below
`rightLevel decay`, for a weight decay of at most `2 / 3`, all `903264` answers of the limit are
right. The start may be any step of a longer run.

**What it does not say**: which critical point it is, or that a run gets below `rightLevel`. -/
theorem seen_run_converges {little : ℝ} {rates : ℕ → ℝ} (decay_pos : 0 < decay)
    (little_pos : 0 < little) (most_lt : most < 1)
    (rates_ge : ∀ step, little * seenRate decay (run step) ≤ rates step)
    (rates_le : ∀ step, rates step ≤ most * seenRate decay (run step))
    (steps : ∀ step, run (step + 1) = gradientStep (jointLoss decay) (rates step) (run step)) :
    ∃ limit, gradient (jointLoss decay) limit = 0 ∧
      jointLoss decay limit ≤ jointLoss decay (run 0) ∧ Tendsto run atTop (𝓝 limit) ∧
      (decay ≤ 2 / 3 → jointLoss decay (run 0) < rightLevel decay →
        ∀ question, PicksFirst limit question (answer question)) := by
  have seen_pos (step : ℕ) := seenRate_pos decay_pos (run step)
  have rates_pos (step : ℕ) : 0 < rates step :=
    (mul_pos little_pos (seen_pos step)).trans_le (rates_ge step)
  have rates_seen (step : ℕ) : rates step ≤ seenRate decay (run step) :=
    (rates_le step).trans (mul_le_of_le_one_left (seen_pos step).le most_lt.le)
  have most_pos : 0 < most :=
    pos_of_mul_pos_left ((rates_pos 0).trans_le (rates_le 0)) (seen_pos 0).le
  have moved (step : ℕ) : run (step + 1) - run step =
      -(rates step • gradient (jointLoss decay) (run step)) := by
    rw [steps, gradientStep, sub_sub_cancel_left]
  have size (step : ℕ) : ‖run (step + 1) - run step‖ =
      rates step * ‖gradient (jointLoss decay) (run step)‖ := by
    rw [moved, norm_neg, norm_smul, Real.norm_of_nonneg (rates_pos step).le]
  obtain ⟨least, least_pos, bound⟩ := exists_le_seenRate (k := k) (l := l) decay_pos
    (jointLoss decay (run 0))
  obtain ⟨limit, critical, low, tends⟩ := safe_run_converges (run := run)
    (factor := (little * least)⁻¹) decay_pos most_pos.le most_lt (fun step => by
      have bend := changeBend_le_seenBend (run step) (rates_pos step).le (rates_seen step)
      have short : rates step * seenBend decay (run step) ≤ 2 * most := by
        have bend_pos := seenBend_pos decay_pos (run step)
        have h := (rates_le step).trans (mul_le_mul_of_nonneg_left (min_le_right _ _) most_pos.le)
        rw [mul_div_assoc', le_div_iff₀ bend_pos] at h
        linarith
      rw [size, moved, inner_neg_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
      have positive := rates_pos step
      calc _ ≤ seenBend decay (run step) *
            (rates step * ‖gradient (jointLoss decay) (run step)‖) ^ 2 := by gcongr
        _ = rates step * seenBend decay (run step) *
            (rates step * ‖gradient (jointLoss decay) (run step)‖ ^ 2) := by ring
        _ ≤ 2 * most * (rates step * ‖gradient (jointLoss decay) (run step)‖ ^ 2) := by gcongr
        _ = _ := by ring) fun step => by
      have low : jointLoss decay (run step) ≤ jointLoss decay (run 0) :=
        (seen_run_stays_right decay_pos (fun step _ => ⟨(rates_pos step).le, rates_seen step⟩)
          (fun step _ => steps step) (Nat.zero_le step)).1
      rw [size, inv_mul_eq_div, le_div_iff₀ (by positivity), mul_comm]
      exact mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_left (bound _ low)
        little_pos.le).trans (rates_ge step)) (norm_nonneg _)
  exact ⟨limit, critical, low, tends, fun decay_le below =>
    picksFirst_of_lt_rightLevel decay_pos.le decay_le (low.trans_lt below)⟩

/-- A run that takes at every step half of the rate that its weights allow, from a network with a
loss below `rightLevel`. -/
example : ∃ start : AllWeights (Fin 97) (Fin 97), ∃ limit,
    Tendsto (fun step => (fun weights => gradientStep (jointLoss (1 / 100))
      (1 / 2 * seenRate (1 / 100) weights) weights)^[step] start) atTop (𝓝 limit) ∧
    ∀ question, PicksFirst limit question (answer question) := by
  obtain ⟨start, low⟩ := exists_low_start
  obtain ⟨limit, -, -, tends, right⟩ := seen_run_converges (decay := 1 / 100) (little := 1 / 2)
    (most := 1 / 2) (run := fun step => (fun weights => gradientStep (jointLoss (1 / 100))
      (1 / 2 * seenRate (1 / 100) weights) weights)^[step] start) (by norm_num) (by norm_num)
    (by norm_num) (fun _ => le_rfl) (fun _ => le_rfl) fun _ => Function.iterate_succ_apply' _ _ _
  exact ⟨start, limit, tends, right (by norm_num) (low.trans_lt below_rightLevel)⟩

end Transformer.TwoBases.SelfFound
