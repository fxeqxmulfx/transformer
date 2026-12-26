module

public import Transformer.TwoBases.SelfFound.AdamSafe

/-!
# Up or down: what a small rate can and cannot do for AdamW

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`; `adamw` of
`experiments/capri_milli_v2/capri_milli_v2.cu` for the update.

The moments and the weight decay of an update choose its direction before the rate comes in. So a
small rate cannot repair a direction in which the loss rises.

* `exists_rises`: if the loss rises to first order in a direction, it does so at every small enough
  rate.
* `not_isSafeStep`: a change along which the loss does not fall to first order is not safe, also
  where it stands still to first order. So no change is safe at a point without a slope.
* `adam_step_falls`: if the loss falls to first order against `adamDirection`, the update is safe at
  every small enough rate.
* `adam_step_rises`: if it rises, the update raises the loss at every small enough rate, and it is
  safe at none.

`AdamStale` has a run whose second update raises the loss at every small rate.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open Transformer.Grokking.AdamW
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **If the loss rises to first order in a direction, it rises at every small enough rate.** -/
lemma exists_rises (decay : ℝ) {weights direction : AllWeights k l}
    (up : 0 < inner ℝ (gradient (jointLoss decay) weights) direction) :
    ∃ largest > (0 : ℝ), ∀ rate, 0 < rate → rate ≤ largest →
      jointLoss decay weights < jointLoss decay (weights + rate • direction) := by
  have differentiable : DifferentiableAt ℝ (jointLoss decay) weights :=
    ((analyticOnNhd_jointLoss decay) _ (Set.mem_univ _)).differentiableAt
  have move : HasDerivAt (fun time : ℝ => weights + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add weights
  have line : HasDerivAt (fun time : ℝ => jointLoss decay (weights + time • direction))
      (inner ℝ (gradient (jointLoss decay) weights) direction) 0 :=
    HasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) differentiable.hasGradientAt.hasFDerivAt move
      (by simp)
  have slopes := (hasDerivAt_iff_tendsto_slope_zero.mp line).eventually_const_lt up
  obtain ⟨radius, radius_pos, inside⟩ := Metric.mem_nhdsWithin_iff.mp slopes
  refine ⟨radius / 2, half_pos radius_pos, fun rate rate_pos rate_le => ?_⟩
  have h : 0 < rate⁻¹ • (jointLoss decay (weights + (0 + rate) • direction) -
      jointLoss decay (weights + (0 : ℝ) • direction)) := inside ⟨by
    rw [Metric.mem_ball, dist_zero_right, Real.norm_of_nonneg rate_pos.le]
    linarith, rate_pos.ne'⟩
  rw [zero_add, zero_smul, add_zero, smul_eq_mul] at h
  exact sub_pos.mp (pos_of_mul_pos_right h (inv_pos.mpr rate_pos).le)

/-- **A change along which the loss does not fall to first order is not safe.** -/
lemma not_isSafeStep [DecidableEq k] [DecidableEq l] {decay : ℝ} (decay_pos : 0 < decay)
    {weights change : AllWeights k l} (moves : change ≠ 0)
    (up : 0 ≤ inner ℝ (gradient (jointLoss decay) weights) change) :
    ¬ IsSafeStep decay weights change := by
  intro safe
  have length_pos := norm_pos_iff.mpr moves
  have bend_pos := changeBend_pos decay_pos weights change
  have : 0 < changeBend decay weights change * ‖change‖ ^ 2 := by positivity
  unfold IsSafeStep at safe
  linarith

/-- The network without weights has no slope, so to give one weight the value `1` is not safe. -/
example : ¬ IsSafeStep (1 / 100) (probe (0 : Fin 97) (0 : Fin 97) 0 0)
    (probe (0 : Fin 97) (0 : Fin 97) 1 0) := by
  refine not_isSafeStep (by norm_num) (fun zero => ?_) ?_
  · have := norm_sq_probe (0 : Fin 97) (0 : Fin 97) 1 0
    rw [zero, norm_zero] at this
    norm_num at this
  · rw [gradient_probe, inner_probe]
    norm_num

section Path

variable {decay wear beta1 beta2 eps : ℝ} {fields : ℕ → (Part k l → ℝ) → Part k l → ℝ}
  {path : ℕ → Part k l → ℝ} {step : ℕ}

/-- **If the loss falls to first order against the direction of an update of AdamW, the update is
safe at every small enough rate.** The two bounds of the rate are in `isSafeStep_of_speed`. -/
theorem adam_step_falls [DecidableEq k] [DecidableEq l] (decay_pos : 0 < decay)
    (down : 0 < ∑ part, wholeSlope decay (path step) part *
      adamDirection wear beta1 beta2 eps fields path step part) :
    ∃ largest > (0 : ℝ), ∀ rate, 0 ≤ rate → rate ≤ largest →
      IsSafeStep decay (fromParts (path step))
        (-(rate • fromParts (adamDirection wear beta1 beta2 eps fields path step))) := by
  obtain ⟨largest, largest_pos, safe⟩ := exists_isSafeStep decay_pos
    (weights := fromParts (path step))
    (direction := -fromParts (adamDirection wear beta1 beta2 eps fields path step)) (by
      rw [inner_neg_right, inner_wholeSlope]
      linarith)
  exact ⟨largest, largest_pos, fun rate rate_nonneg rate_le => by
    simpa using safe rate rate_nonneg rate_le⟩

/-- **If the loss rises to first order against the direction of an update of AdamW, no rate helps**:
every small enough rate raises the loss, and no rate makes the update safe. A large rate may lower
the loss by chance, and nothing is said about that. -/
theorem adam_step_rises [DecidableEq k] [DecidableEq l] (decay_pos : 0 < decay)
    (up : ∑ part, wholeSlope decay (path step) part *
      adamDirection wear beta1 beta2 eps fields path step part < 0) :
    (∃ largest > (0 : ℝ), ∀ rate, 0 < rate → rate ≤ largest →
      jointLoss decay (fromParts (path step)) < jointLoss decay (fromParts (path step) -
        rate • fromParts (adamDirection wear beta1 beta2 eps fields path step))) ∧
    ∀ rate > (0 : ℝ), ¬ IsSafeStep decay (fromParts (path step))
      (-(rate • fromParts (adamDirection wear beta1 beta2 eps fields path step))) := by
  constructor
  · obtain ⟨largest, largest_pos, rises⟩ := exists_rises decay
      (weights := fromParts (path step))
      (direction := -fromParts (adamDirection wear beta1 beta2 eps fields path step)) (by
        rw [inner_neg_right, inner_wholeSlope]
        linarith)
    exact ⟨largest, largest_pos, fun rate rate_pos rate_le => by
      simpa [sub_eq_add_neg] using rises rate rate_pos rate_le⟩
  · intro rate rate_pos safe
    refine not_isSafeStep decay_pos (fun still => ?_) ?_ safe
    · rw [neg_eq_zero, smul_eq_zero_iff_right rate_pos.ne'] at still
      rw [← inner_wholeSlope, still, inner_zero_right] at up
      exact up.false
    · rw [inner_neg_right, real_inner_smul_right, inner_wholeSlope]
      linarith [mul_neg_of_pos_of_neg rate_pos up]

end Path

end Transformer.TwoBases.SelfFound
