module

public import Transformer.Rotate90.CapriMicro.DivisionCyclePhaseHull
public import Mathlib.Analysis.Calculus.Deriv.Slope

/-!
# Positive mixtures of frozen phase directions

Source: `review/flat_spectrum.md`, *Combining sampler phases near a
boundary*. A finite list of small positive phase jumps has the weighted
sum of the velocities as its tangent at zero. Only continuity of the
frozen velocities is needed. The existing realization of frozen paths
then transfers an entry into an open target to the native continuation.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- Apply the selected phases in order, with all rates scaled together. -/
noncomputable def divisionMixedPhaseWeights (w : Weights 8 16 4) {p : ℕ}
    (batch : ℕ → List (Fin 9312)) (plan : List (Fin p × ℝ)) (scale : ℝ) : Weights 8 16 4 :=
  plan.foldl (fun v step => divisionFrozenPhaseStep v p batch step.1 (scale * step.2)) w

/-- The weighted sum of velocities at the common starting weights. -/
noncomputable def divisionMixedPhaseVelocity (w : Weights 8 16 4) {p : ℕ}
    (batch : ℕ → List (Fin 9312)) (plan : List (Fin p × ℝ)) : Weights 8 16 4 :=
  (plan.map fun step => step.2 • divisionFrozenPhaseVelocity w p batch step.1).sum

private theorem mixedPhaseWeights_snoc (w : Weights 8 16 4) {p : ℕ}
    (batch : ℕ → List (Fin 9312)) (plan : List (Fin p × ℝ)) (step : Fin p × ℝ) (t : ℝ) :
    divisionMixedPhaseWeights w batch (plan ++ [step]) t =
      divisionFrozenPhaseStep (divisionMixedPhaseWeights w batch plan t) p batch step.1 (t * step.2) := by
  simp [divisionMixedPhaseWeights, List.foldl_append]

@[simp]
theorem divisionMixedPhaseWeights_zero (w : Weights 8 16 4) {p : ℕ}
    (batch : ℕ → List (Fin 9312)) (plan : List (Fin p × ℝ)) :
    divisionMixedPhaseWeights w batch plan 0 = w := by
  induction plan using List.reverseRecOn with
  | nil => rfl
  | append_singleton plan step ih =>
    rw [mixedPhaseWeights_snoc, divisionFrozenPhaseStep_eq_add_velocity, ih, zero_mul,
      zero_smul, add_zero]

private theorem hasDerivAt_smul_continuousAt_zero {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] {f : ℝ → E} (hf : ContinuousAt f 0) :
    HasDerivAt (fun t => t • f t) (f 0) 0 := by
  apply hasDerivAt_iff_tendsto_slope_zero.mpr
  refine (hf.tendsto.mono_left nhdsWithin_le_nhds).congr' ?_
  filter_upwards [self_mem_nhdsWithin (s := ({0} : Set ℝ)ᶜ) (a := (0 : ℝ))] with t ht
  have hn : t ≠ 0 := by simpa using ht
  simp [inv_smul_smul₀ hn]

/-- Small positive jumps in any fixed order have the mixture velocity
as their tangent. Later jumps use the updated weights. -/
theorem hasDerivAt_divisionMixedPhaseWeights (w : Weights 8 16 4) {p : ℕ}
    (batch : ℕ → List (Fin 9312)) (plan : List (Fin p × ℝ))
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w) :
    ∀ i, HasDerivAt (fun t => divisionMixedPhaseWeights w batch plan t i)
      (divisionMixedPhaseVelocity w batch plan i) 0 := by
  induction plan using List.reverseRecOn with
  | nil =>
    intro i
    exact hasDerivAt_const 0 (w i)
  | append_singleton plan step ih =>
    intro i
    let f := divisionMixedPhaseWeights w batch plan
    let g := fun t => step.2 * divisionFrozenPhaseVelocity (f t) p batch step.1 i
    have hf : ContinuousAt f 0 := continuousAt_pi.mpr fun j => (ih j).continuousAt
    have hc : ContinuousAt (fun v => divisionFrozenPhaseVelocity v p batch step.1 i) (f 0) := by
      rw [show f 0 = w from divisionMixedPhaseWeights_zero _ _ _]
      exact continuousAt_pi.mp (continuousAt_divisionFrozenPhaseVelocity w p batch step.1
        (fun t => hgrad (batch t))) i
    have hg : ContinuousAt g 0 := by
      exact (hc.comp hf).const_mul step.2
    have h₀ : g 0 = step.2 * divisionFrozenPhaseVelocity w p batch step.1 i := by
      simp [g, f]
    have he (t : ℝ) : divisionMixedPhaseWeights w batch (plan ++ [step]) t i = f t i + t • g t := by
      rw [mixedPhaseWeights_snoc, divisionFrozenPhaseStep_eq_add_velocity]
      simp only [f, g, Pi.add_apply, Pi.smul_apply, smul_eq_mul, mul_assoc]
    simpa only [he, h₀, divisionMixedPhaseVelocity, List.map_append, List.map_cons,
      List.map_nil, List.sum_append, List.sum_cons, List.sum_nil, add_zero, Pi.add_apply, Pi.smul_apply,
      smul_eq_mul] using (ih i).fun_add (hasDerivAt_smul_continuousAt_zero hg)

/-- Small positive mixtures stay in the region of continuous gradients
at each intermediate step, giving a genuine finite frozen-phase path. -/
theorem eventually_divisionFrozenPhasePath_mixed {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    {w : Weights 8 16 4} (hw : w ∈ R) {p : ℕ} (batch : ℕ → List (Fin 9312))
    (plan : List (Fin p × ℝ)) (hplan : ∀ step ∈ plan, 0 < step.2)
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), DivisionFrozenPhasePath R p batch w (divisionMixedPhaseWeights w batch plan t) := by
  induction plan using List.reverseRecOn with
  | nil => exact Eventually.of_forall fun _ => .refl _
  | append_singleton plan step ih =>
    have he := ih (fun item hi => hplan item (List.mem_append_left _ hi))
    have hc : ContinuousAt (divisionMixedPhaseWeights w batch plan) 0 := continuousAt_pi.mpr
      fun i => (hasDerivAt_divisionMixedPhaseWeights w batch plan hgrad i).continuousAt
    have hinit : divisionMixedPhaseWeights w batch plan 0 ∈ R := by simpa using hw
    have hmem : ∀ᶠ t in 𝓝[>] (0 : ℝ), divisionMixedPhaseWeights w batch plan t ∈ R :=
      nhdsWithin_le_nhds (hc.preimage_mem_nhds (hR.mem_nhds hinit))
    have hstep : 0 < step.2 := hplan step (by simp)
    have hp : ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < t := self_mem_nhdsWithin
    filter_upwards [he, hmem, hp] with t ht hm hpos
    rw [mixedPhaseWeights_snoc]
    exact .step ht hm step.1 (mul_pos hpos hstep)

/-- An inward mixture at a reached checkpoint gives a limit inside the
open target, with the exact seed's scheduled batches and buffers. -/
theorem divisionContinuation_limit_mem_of_mixed_phase_tangent {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R S : Set (Weights 8 16 4)} (hR : IsOpen R) (hS : IsOpen S)
    (hstart : (old anchor).weights ∈ R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (plan : List (Fin p × ℝ)) (hplan : ∀ step ∈ plan, 0 < step.2)
    (hinward : ∀ {path : ℝ → Weights 8 16 4},
      path 0 = (old anchor).weights →
      (∀ i, HasDerivWithinAt (fun t => path t i)
        (divisionMixedPhaseVelocity (old anchor).weights batch plan i) (Ioi 0) 0) →
      ∀ᶠ t in 𝓝[>] (0 : ℝ), path t ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧ w ∈ S := by
  have hd := hasDerivAt_divisionMixedPhaseWeights (old anchor).weights batch plan (hgrad _ hstart)
  have hmem := hinward (divisionMixedPhaseWeights_zero _ _ _) (fun i => (hd i).hasDerivWithinAt)
  have hpath := eventually_divisionFrozenPhasePath_mixed hR hstart batch plan hplan (hgrad _ hstart)
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨_, hpath, hmem⟩ := (hpath.and hmem).exists
  exact divisionContinuation_limit_mem_of_frozen_phase_path hold hpositive hp hperiod hbatch
    hR hgrad hpath hS hmem

example (w : Weights 8 16 4) (batch : ℕ → List (Fin 9312))
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w) :=
  hasDerivAt_divisionMixedPhaseWeights w batch (p := 2) [(0, 1), (1, 1)] hgrad

end Transformer.Rotate90.CapriMicro
