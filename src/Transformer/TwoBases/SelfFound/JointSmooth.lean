module

public import Transformer.TwoBases.SelfFound.TrainingJoint

/-!
# The loss of all weights is analytic and grows with the weights

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Set

variable {k l : Type*} [Fintype k] [Fintype l]

lemma analyticOnNhd_jointLoss (decay : ℝ) :
    AnalyticOnNhd ℝ (jointLoss decay : AllWeights k l → ℝ) univ := by
  have square : AnalyticOnNhd ℝ (fun weights : AllWeights k l => ‖weights‖ ^ 2) univ := by
    have h := ((innerSL ℝ (E := AllWeights k l)).analyticOnNhd_bilinear univ).comp
      (analyticOnNhd_id.prod analyticOnNhd_id)
        (mapsTo_univ _ (univ : Set (AllWeights k l)))
    refine h.congr isOpen_univ fun weights _ => ?_
    exact real_inner_self_eq_norm_sq weights
  exact analyticOnNhd_jointError.add (analyticOnNhd_const.mul square)

/-- With weight decay the networks with at most a given loss form a compact set. -/
lemma isCompact_jointLoss_le {decay : ℝ} (decay_pos : 0 < decay) (level : ℝ) :
    IsCompact {weights : AllWeights k l | jointLoss decay weights ≤ level} := by
  refine (Metric.isBounded_closedBall (x := (0 : AllWeights k l))
    (r := √(2 * level / decay))).isCompact_closure.of_isClosed_subset
      (isClosed_le (continuousOn_univ.mp (analyticOnNhd_jointLoss decay).continuousOn)
        continuous_const) fun weights h => subset_closure ?_
  rw [mem_closedBall_zero_iff]
  refine Real.le_sqrt_of_sq_le ?_
  rw [le_div_iff₀ decay_pos]
  have error_nonneg : 0 ≤ jointError weights := by unfold jointError; positivity
  have h' : jointError weights + decay / 2 * ‖weights‖ ^ 2 ≤ level := h
  linarith

example := isCompact_jointLoss_le (k := Fin 97) (l := Fin 97) one_pos 1

end Transformer.TwoBases.SelfFound
