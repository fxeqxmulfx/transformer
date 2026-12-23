module

public import Transformer.Landscape.SaddleAvoidance.Basic
public import Transformer.Grokking.Protocol.AdamConvergence.RateCone
public import Transformer.Grokking.Protocol.AdamConvergence.RateKept
public import Transformer.Grokking.Protocol.AdamConvergence.RateModes
public import Transformer.Grokking.Protocol.AdamConvergence.RateNonsingular

/-!
# The states from which AdamW stays near an unstable rest point are few

Source: arXiv:1710.07406 (Lee et al.), §4, for AdamW with its moments
(`experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`). Let the linear part of the update at a
rest point have a mode with a factor of modulus above one. Two runs that both stay near the rest
point for ever, from one late update on, differ only in the stable directions: an open cone around
the mode is excluded, and with it every nonzero multiple of the mode (`exists_stay_cone`). So the
states from which a run stays near the rest point form a null set in the space of states
(`exists_stay_null`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Metric MeasureTheory Transformer.Landscape.SaddleAvoidance

variable {ι : Type*} {hyper : Hyper} {decay : ι → ℝ} {field : (ι → ℝ) → ι → ℝ}

/-- The states after `count` further updates of a run that has `state` after update `start`. -/
noncomputable def rootTail (hyper : Hyper) (decay : ι → ℝ) (field : (ι → ℝ) → ι → ℝ) (start : ℕ)
    (state : MomentSpace ι) : ℕ → MomentSpace ι
  | 0 => state
  | count + 1 => rootStep hyper decay field (start + count + 1)
      (rootTail hyper decay field start state count)

variable [Fintype ι] {derivative : (ι → ℝ) →L[ℝ] ι → ℝ} {point : ι → ℝ}

/-- The states after update `start` whose run stays in a closed ball for ever. -/
def stayStates (hyper : Hyper) (decay : ι → ℝ) (field : (ι → ℝ) → ι → ℝ) (start : ℕ)
    (center : MomentSpace ι) (radius : ℝ) : Set (MomentSpace ι) :=
  {state | ∀ count, rootTail hyper decay field start state count ∈ closedBall center radius}

omit [Fintype ι] in
lemma continuous_rootTail (steady : SteadyHyper hyper) (continuous : Continuous field)
    (start count : ℕ) : Continuous fun state => rootTail hyper decay field start state count := by
  induction count with
  | zero => exact continuous_id
  | succ count previous => exact (continuous_rootStep steady continuous _).comp previous

lemma isClosed_stayStates (steady : SteadyHyper hyper) (continuous : Continuous field) (start : ℕ)
    (center : MomentSpace ι) (radius : ℝ) :
    IsClosed (stayStates hyper decay field start center radius) := by
  have split : stayStates hyper decay field start center radius =
      ⋂ count, (fun state => rootTail hyper decay field start state count) ⁻¹'
        closedBall center radius := by
    ext state
    simp [stayStates]
  rw [split]
  exact isClosed_iInter fun count =>
    isClosed_closedBall.preimage (continuous_rootTail steady continuous start count)

/-- **Two runs that rest near an unstable point differ only in the stable directions**: there are a
quadratic form, positive on the unstable mode, a weight, a ball around the rest point and an
update, such that the difference of any two states whose runs stay in the ball from a later update
on satisfies `form ≤ weight · |dropped roots|²`. -/
theorem exists_stay_cone (steady : SteadyHyper hyper) (continuous : Continuous field)
    (strict : HasStrictFDerivAt field derivative point) {factor : ℝ} (unstable : 1 < |factor|)
    {mode : MomentSpace ι} (nonzero : mode ≠ 0)
    (stretched : linearUpdate hyper decay (field point) derivative mode = factor • mode) :
    ∃ form : MomentSpace ι →L[ℝ] MomentSpace ι →L[ℝ] ℝ, 0 < form mode mode ∧
      ∃ weight : ℝ, ∃ radius > 0, ∃ late : ℕ, ∀ start ≥ late,
        ∀ one ∈ stayStates hyper decay field start (restState field point) radius,
        ∀ two ∈ stayStates hyper decay field start (restState field point) radius,
          form (keptPart (field point) (one - two)) (keptPart (field point) (one - two)) ≤
            weight * ‖droppedPart (field point) (one - two)‖ ^ 2 := by
  obtain ⟨form, growth, growth_gt, grows, positive⟩ :=
    exists_growing_form unstable nonzero stretched
  have fade_lt : √hyper.beta2 < 1 := (Real.sqrt_lt' one_pos).2 (by simpa using steady.beta2_lt)
  obtain ⟨leak, near⟩ := exists_near (decay := decay) steady continuous strict
  obtain ⟨weight, -, tolerance, tolerance_pos, bounded⟩ :=
    exists_cone_bound growth_gt grows leak (Real.sqrt_nonneg hyper.beta2) fade_lt
  obtain ⟨radius, radius_pos, late, follows⟩ := near tolerance tolerance_pos
  refine ⟨form, positive, weight, radius, radius_pos, late,
    fun start start_ge one one_stays two two_stays => ?_⟩
  refine bounded
    (fun count => keptPart (field point) (rootTail hyper decay field start one count -
      rootTail hyper decay field start two count))
    (fun count => ‖droppedPart (field point) (rootTail hyper decay field start one count -
      rootTail hyper decay field start two count)‖) (radius + radius)
    (fun count => norm_nonneg _)
    (fun count => (follows _ (by omega) _ (one_stays count) _ (two_stays count)).1)
    (fun count => (follows _ (by omega) _ (one_stays count) _ (two_stays count)).2)
    fun count => (norm_keptPart_le _ _).trans ?_
  rw [← sub_sub_sub_cancel_right _ _ (restState field point)]
  exact (norm_sub_le _ _).trans (add_le_add (mem_closedBall_iff_norm.1 (one_stays count))
    (mem_closedBall_iff_norm.1 (two_stays count)))

/-- **The states from which AdamW stays near an unstable rest point form a null set** in the space
of parameters, first moments and roots of second moments, after every late enough update. -/
theorem exists_stay_null (steady : SteadyHyper hyper) (continuous : Continuous field)
    (strict : HasStrictFDerivAt field derivative point) {factor : ℝ} (unstable : 1 < |factor|)
    {mode : MomentSpace ι} (nonzero : mode ≠ 0)
    (stretched : linearUpdate hyper decay (field point) derivative mode = factor • mode) :
    ∃ radius > 0, ∃ late : ℕ, ∀ start ≥ late,
      volume (stayStates hyper decay field start (restState field point) radius) = 0 := by
  obtain ⟨form, positive, weight, radius, radius_pos, late, cone⟩ :=
    exists_stay_cone steady continuous strict unstable nonzero stretched
  have factor_ne : factor ≠ 0 := fun zero => by norm_num [zero] at unstable
  refine ⟨radius, radius_pos, late, fun start start_ge => ?_⟩
  refine measure_eq_zero_of_line_meets_once volume
    (isClosed_stayStates steady continuous start _ _).measurableSet
    (isBounded_closedBall.subset fun state stays => stays 0) (e := mode)
    fun state stays time moved => ?_
  have bound := cone start start_ge _ moved _ stays
  rw [add_sub_cancel_left, keptPart_smul, keptPart_mode factor_ne stretched] at bound
  have none : droppedPart (field point) (time • mode) = 0 := funext fun i => by
    simp only [droppedPart, Prod.smul_snd, Pi.smul_apply, smul_eq_mul, Pi.zero_apply]
    split_ifs with zero
    · rw [mode_root_eq_zero factor_ne stretched zero, mul_zero]
    · rfl
  rw [none, norm_zero, zero_pow two_ne_zero, mul_zero] at bound
  simp only [map_smul, FunLike.coe_smul, Pi.smul_apply, smul_eq_mul, ← mul_assoc] at bound
  by_contra time_ne
  exact absurd bound (not_le.2 (mul_pos (mul_self_pos.2 time_ne) positive))

/-! The witnesses: the constants of the source on one coordinate with the gradient `x` and without
decay. The curvature `1` exceeds the flip weight `38 / 10⁵`, so some mode flips and grows. -/

example : (∃ radius > 0, ∃ late : ℕ, ∀ start ≥ late, volume (stayStates (Hyper.source 1) 0
      (fun point : Unit → ℝ => point) start (restState (fun point => point) 0) radius) = 0) ∧
    ∃ form : MomentSpace Unit →L[ℝ] MomentSpace Unit →L[ℝ] ℝ, (∃ mode, 0 < form mode mode) ∧
      ∃ weight : ℝ, ∃ radius > 0, ∃ late : ℕ, ∀ start ≥ late,
        ∀ one ∈ stayStates (Hyper.source 1) 0 (fun point => point) start
          (restState (fun point => point) 0) radius,
        ∀ two ∈ stayStates (Hyper.source 1) 0 (fun point => point) start
          (restState (fun point => point) 0) radius,
          form (keptPart 0 (one - two)) (keptPart 0 (one - two)) ≤
            weight * ‖droppedPart 0 (one - two)‖ ^ 2 := by
  obtain ⟨factor, below, mode, nonzero, stretched⟩ := exists_flipping_mode (decay := 0)
    (slope := 0) (derivative := .id ℝ (Unit → ℝ)) (direction := 1) steadyHyper_source
    (fun _ => by simp) (fun first second => by simp) (by
      simp only [Pi.zero_apply, flipWeight_zero_slope steadyHyper_source]
      norm_num [Hyper.source])
  have unstable : 1 < |factor| := by
    rw [abs_of_neg (by linarith)]
    linarith
  obtain ⟨form, positive, rest⟩ := exists_stay_cone steadyHyper_source continuous_id
    (hasStrictFDerivAt_id 0) unstable nonzero stretched
  exact ⟨exists_stay_null steadyHyper_source continuous_id (hasStrictFDerivAt_id 0) unstable nonzero
    stretched, form, ⟨mode, positive⟩, rest⟩

example := continuous_rootTail (decay := 0) (field := fun point : Unit → ℝ => point)
  steadyHyper_source continuous_id 2 3

example := isClosed_stayStates (decay := 0) (field := fun point : Unit → ℝ => point)
  steadyHyper_source continuous_id 2 0 1

end Transformer.Grokking.Protocol.AdamConvergence
