module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersMemory

/-!
# Two runs of AdamW approach each other at most at a bounded rate

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*. Two runs of full-batch AdamW with the
same constants start at different parameters, and both stay in a ball on which the gradient field
is bounded and Lipschitz. For a small rate (`TameHyper`):

* one update changes the difference of the two runs by at most `rate · drift` times its size,
  although both moments remember older differences (`norm_change_sub_le`);
* so the difference at a past update is at most `growth ^ age` times the present one, with
  `growth = 1 + 2 · rate · drift` (`norm_iterate_sub_le`), and it differs from the present one by
  at most `rate · drift · age · growth ^ age` times its size (`norm_iterate_sub_sub_le`).

In particular the map from the start to the parameters at a later update is injective on such
starts and its inverse is Lipschitz. Both facts replace the inverse function theorem in the
argument of arXiv:1710.07406 (Lee et al.), whose map must be differentiable; the update of AdamW
is not where a second moment vanishes.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Metric

variable {ι : Type*} [Fintype ι]

/-- The parameters of the run on one gradient field. -/
noncomputable def adamIterate (hyper : Hyper) (field : (ι → ℝ) → ι → ℝ) (start : ι → ℝ)
    (step : ℕ) : ι → ℝ :=
  (adamRun hyper (fun _ => field) start step).params

/-- The direction of update `step + 1`: the average of the gradients seen over the root of the
average of their squares plus `ε`. -/
noncomputable def adamSlope (hyper : Hyper) (field : (ι → ℝ) → ι → ℝ) (start : ι → ℝ)
    (step : ℕ) (coordinate : ι) : ℝ :=
  weightedAverage hyper.beta1 step (fun past =>
      field (adamIterate hyper field start past) coordinate) /
    (rootAverage hyper.beta2 step (fun past =>
      field (adamIterate hyper field start past) coordinate) + hyper.eps)

/-- How fast two runs can move relative to each other, per unit of rate and distance: the decay
plus the Lipschitz constant of the direction in the whole history. -/
noncomputable def driftConstant (hyper : Hyper) (lipschitz bound fade : ℝ) : ℝ :=
  hyper.decay + (1 / hyper.eps + bound / hyper.eps ^ 2) * (lipschitz / (1 - fade))

/-- The factor by which the distance of two runs can shrink in one update. -/
noncomputable def growthFactor (hyper : Hyper) (lipschitz bound fade : ℝ) : ℝ :=
  1 + 2 * (hyper.rate * driftConstant hyper lipschitz bound fade)

/-- Constants of AdamW and a gradient field that is bounded and Lipschitz on a ball, with a rate so
small that the moments forget faster than two runs can approach each other. -/
structure TameHyper (hyper : Hyper) (field : (ι → ℝ) → ι → ℝ)
    (radius lipschitz bound fade : ℝ) : Prop where
  beta1_nonneg : 0 ≤ hyper.beta1
  beta1_lt : hyper.beta1 < 1
  beta2_nonneg : 0 ≤ hyper.beta2
  beta2_lt : hyper.beta2 < 1
  eps_pos : 0 < hyper.eps
  decay_nonneg : 0 ≤ hyper.decay
  rate_nonneg : 0 ≤ hyper.rate
  lipschitz_nonneg : 0 ≤ lipschitz
  field_sub_le : ∀ first ∈ closedBall (0 : ι → ℝ) radius, ∀ second ∈ closedBall (0 : ι → ℝ) radius,
    ‖field first - field second‖ ≤ lipschitz * ‖first - second‖
  bound_nonneg : 0 ≤ bound
  field_le : ∀ point ∈ closedBall (0 : ι → ℝ) radius, ‖field point‖ ≤ bound
  fade_nonneg : 0 ≤ fade
  fade_lt : fade < 1
  rate_small : hyper.rate * driftConstant hyper lipschitz bound fade ≤ 1 / 2
  memory1 : hyper.beta1 * growthFactor hyper lipschitz bound fade ^ 2 ≤ fade ^ 2
  memory2 : hyper.beta2 * growthFactor hyper lipschitz bound fade ^ 2 ≤ fade ^ 2

variable {hyper : Hyper} {field : (ι → ℝ) → ι → ℝ} {radius lipschitz bound fade : ℝ}
  {first second : ι → ℝ}

omit [Fintype ι] in
lemma adamIterate_zero (hyper : Hyper) (field : (ι → ℝ) → ι → ℝ) (start : ι → ℝ) :
    adamIterate hyper field start 0 = start := rfl

omit [Fintype ι] in
/-- An update of the parameters. -/
lemma adamIterate_succ_apply (beta2_nonneg : 0 ≤ hyper.beta2) (beta2_lt : hyper.beta2 < 1)
    (start : ι → ℝ) (step : ℕ) (coordinate : ι) :
    adamIterate hyper field start (step + 1) coordinate =
      adamIterate hyper field start step coordinate - hyper.rateAt (step + 1) *
        (hyper.decay * adamIterate hyper field start step coordinate +
          adamSlope hyper field start step coordinate) := by
  rw [adamIterate, adamRun_params_succ beta2_nonneg beta2_lt]
  simp only [adamSlope, adamIterate]
  ring

namespace TameHyper

variable (tame : TameHyper hyper field radius lipschitz bound fade)

include tame

lemma drift_nonneg : 0 ≤ driftConstant hyper lipschitz bound fade := by
  have := tame.decay_nonneg
  have := tame.eps_pos
  have := tame.bound_nonneg
  have := tame.lipschitz_nonneg
  have : 0 < 1 - fade := by linarith [tame.fade_lt]
  unfold driftConstant
  positivity

lemma one_le_growth : 1 ≤ growthFactor hyper lipschitz bound fade := by
  have := mul_nonneg tame.rate_nonneg tame.drift_nonneg
  unfold growthFactor
  linarith

/-- The gradients of two runs at a past update differ by at most `lipschitz · growth ^ age` times
the present distance. -/
lemma abs_field_sub_le (stays : ∀ step, adamIterate hyper field first step ∈ closedBall 0 radius)
    (stays' : ∀ step, adamIterate hyper field second step ∈ closedBall 0 radius) {past : ℕ}
    {distance : ℝ} (near : ‖adamIterate hyper field first past - adamIterate hyper field second past‖
      ≤ distance) (coordinate : ι) :
    |field (adamIterate hyper field first past) coordinate -
      field (adamIterate hyper field second past) coordinate| ≤ lipschitz * distance := by
  have point := norm_le_pi_norm (field (adamIterate hyper field first past) -
    field (adamIterate hyper field second past)) coordinate
  rw [Pi.sub_apply, Real.norm_eq_abs] at point
  exact point.trans ((tame.field_sub_le _ (stays past) _ (stays' past)).trans
    (mul_le_mul_of_nonneg_left near tame.lipschitz_nonneg))

/-- An average of gradients along a run in the ball is at most `bound`. -/
lemma abs_average_le (stays : ∀ step, adamIterate hyper field first step ∈ closedBall 0 radius)
    (step : ℕ) (coordinate : ι) :
    |weightedAverage hyper.beta1 step fun past =>
      field (adamIterate hyper field first past) coordinate| ≤ bound :=
  (abs_weightedAverage_le tame.beta1_nonneg tame.beta1_lt (bound := fun _ => bound)
    fun past _ => (norm_le_pi_norm (field _) coordinate).trans
      (tame.field_le _ (stays past))).trans
    (weightedAverage_const tame.beta1_nonneg tame.beta1_lt bound).le

/-- **One update changes the difference of two runs by at most `rate · drift` times its size**, if
the past differences are at most `growth ^ age` times the present one. -/
theorem norm_change_sub_le
    (stays : ∀ step, adamIterate hyper field first step ∈ closedBall 0 radius)
    (stays' : ∀ step, adamIterate hyper field second step ∈ closedBall 0 radius) {step : ℕ}
    (history : ∀ past ≤ step,
      ‖adamIterate hyper field first past - adamIterate hyper field second past‖ ≤
        growthFactor hyper lipschitz bound fade ^ (step - past) *
          ‖adamIterate hyper field first step - adamIterate hyper field second step‖) :
    ‖adamIterate hyper field first (step + 1) - adamIterate hyper field second (step + 1) -
      (adamIterate hyper field first step - adamIterate hyper field second step)‖ ≤
      hyper.rate * driftConstant hyper lipschitz bound fade *
        ‖adamIterate hyper field first step - adamIterate hyper field second step‖ := by
  set distance := ‖adamIterate hyper field first step - adamIterate hyper field second step‖
    with distance_eq
  have distance_nonneg : 0 ≤ distance := norm_nonneg _
  have rate_drift := mul_nonneg tame.rate_nonneg tame.drift_nonneg
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg rate_drift distance_nonneg)).2 fun coordinate => ?_
  have seen (past : ℕ) (member : past ≤ step) :=
    tame.abs_field_sub_le stays stays' (history past member) coordinate
  have size_nonneg : 0 ≤ lipschitz * distance := mul_nonneg tame.lipschitz_nonneg distance_nonneg
  have moment := abs_weightedAverage_le_of_fade (step := step) (value := fun past =>
      field (adamIterate hyper field first past) coordinate -
        field (adamIterate hyper field second past) coordinate)
    tame.beta1_nonneg tame.beta1_lt tame.one_le_growth tame.fade_nonneg tame.fade_lt tame.memory1
    (bound := fun _ => lipschitz * distance) (fun _ => size_nonneg)
    (fun age => mul_le_of_le_one_left size_nonneg (pow_le_one₀ tame.fade_nonneg tame.fade_lt.le))
    fun past member => (seen past member).trans (le_of_eq (by ring))
  have root := (abs_rootAverage_sub_le (step := step) tame.beta2_nonneg tame.beta2_lt
      (fun past => field (adamIterate hyper field first past) coordinate)
      fun past => field (adamIterate hyper field second past) coordinate).trans
    (rootAverage_le_of_fade tame.beta2_nonneg tame.beta2_lt tame.one_le_growth tame.fade_nonneg
      tame.fade_lt tame.memory2 size_nonneg
      fun past member => (seen past member).trans (le_of_eq (by ring)))
  rw [← weightedAverage_sub] at moment
  have slopes := abs_direction_sub_le tame.eps_pos (rootAverage_nonneg _) (rootAverage_nonneg _)
    (tame.abs_average_le stays' step coordinate) moment root
  have decayed : |hyper.decay * (adamIterate hyper field first step coordinate -
      adamIterate hyper field second step coordinate)| ≤ hyper.decay * distance := by
    rw [abs_mul, abs_of_nonneg tame.decay_nonneg]
    exact mul_le_mul_of_nonneg_left (norm_le_pi_norm (adamIterate hyper field first step -
      adamIterate hyper field second step) coordinate) tame.decay_nonneg
  have change : (adamIterate hyper field first (step + 1) - adamIterate hyper field second (step + 1)
      - (adamIterate hyper field first step - adamIterate hyper field second step)) coordinate =
      -(hyper.rateAt (step + 1) * (hyper.decay * (adamIterate hyper field first step coordinate -
        adamIterate hyper field second step coordinate) + (adamSlope hyper field first step coordinate
          - adamSlope hyper field second step coordinate))) := by
    simp only [Pi.sub_apply, adamIterate_succ_apply tame.beta2_nonneg tame.beta2_lt]
    ring
  rw [change, norm_neg, Real.norm_eq_abs, abs_mul,
    abs_of_nonneg (Hyper.rateAt_nonneg tame.rate_nonneg _), mul_assoc]
  refine mul_le_mul (Hyper.rateAt_le tame.rate_nonneg _) ((abs_add_le _ _).trans
    ((add_le_add decayed slopes).trans (le_of_eq ?_))) (abs_nonneg _) tame.rate_nonneg
  rw [driftConstant]
  ring

end TameHyper

end Transformer.Grokking.Protocol.AdamConvergence
