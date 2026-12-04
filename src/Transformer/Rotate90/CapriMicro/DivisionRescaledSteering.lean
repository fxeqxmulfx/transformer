module

public import Transformer.Rotate90.CapriMicro.DivisionPhaseRays
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.Deriv.Slope

/-!
# Score descent after restoring the weight scale

Source: `review/flat_spectrum.md`, *Several decay steps before restoring scale*.
A negative derivative on the normalized displacement of a regular final
phase gives an improved line in the native reached closure.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

private theorem tendsto_sqrt_reciprocal_scale {b : ℝ} (hb : 0 < b) :
    Tendsto (fun t : ℝ => √(t / b)) (𝓝[>] (0 : ℝ)) (𝓝[>] 0) := by
  apply tendsto_nhdsWithin_iff.mpr
  have ht : ContinuousWithinAt (fun t : ℝ => √(t / b)) (Ioi 0) 0 :=
    ((continuous_id.div_const _).sqrt.continuousAt).continuousWithinAt
  refine ⟨by simpa only [zero_div, Real.sqrt_zero] using ht.tendsto, ?_⟩
  filter_upwards [self_mem_nhdsWithin] with t ht
  exact Real.sqrt_pos.2 (div_pos ht hb)

/-- A property that holds on a right neighborhood along curves with
the restored tangent is realized on a line in the native reached closure. -/
theorem divisionReached_line_mem_of_rescaled_curve {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ v ∈ R, ∀ batch : List (Fin 9312), ContinuousAt
      (fun u => divisionBatchGradient CapriMini.epsilon u batch) v)
    {w : Weights 8 16 4} (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b)
    (phase : ℕ) {x : ℝ → Weights 8 16 4} {scale : ℝ → ℝ}
    (hready : ∀ᶠ δ in 𝓝[>] (0 : ℝ), 0 < scale δ ∧
      x δ ∈ R ∧ x δ ∈ closure (divisionReachedWeights seed prefixRate anchor))
    {b : ℝ} (hb : 0 < b) {direction : Weights 8 16 4}
    (hdis : Tendsto (fun δ i => ((scale δ • (x δ - divisionFrozenPhaseStep (x δ) p batch phase 1)) i - w i) /
      (b * δ ^ 2)) (𝓝[>] (0 : ℝ)) (𝓝 direction))
    {S : Set (Weights 8 16 4)}
    (henter : ∀ {curve : ℝ → Weights 8 16 4}, curve 0 = w →
      HasDerivWithinAt curve direction (Ioi 0) 0 → ∀ᶠ t in 𝓝[>] (0 : ℝ), curve t ∈ S) :
    ∃ z ∈ S,
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  let z (δ : ℝ) := scale δ • (x δ - divisionFrozenPhaseStep (x δ) p batch phase 1)
  let curve (t : ℝ) := if 0 < t then z (√(t / b)) else w
  have hcurve : curve 0 = w := ite_eq_right (lt_irrefl _)
  have hsqrt := tendsto_sqrt_reciprocal_scale hb
  have hder : HasDerivWithinAt curve direction (Ioi 0) 0 := by
    rw [hasDerivWithinAt_iff_tendsto_slope' (lt_irrefl _)]
    apply (hdis.comp hsqrt).congr'
    filter_upwards [self_mem_nhdsWithin] with t ht
    have htpos : 0 < t := ht
    have hsq : b * √(t / b) ^ 2 = t := by
      rw [Real.sq_sqrt (by positivity), mul_comm, div_mul_cancel₀ _ hb.ne']
    rw [slope_def_module, hcurve, sub_zero, show curve t = z (√(t / b)) from ite_eq_left htpos]
    funext i
    simp only [Function.comp_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul, z, hsq]
    ring
  have hcurveLimit : Tendsto curve (𝓝[>] (0 : ℝ)) (𝓝 w) := by
    rw [← hcurve]
    exact hder.continuousWithinAt.tendsto
  have hregNear : ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (curve t) a b := by
    apply eventually_all.mpr
    intro slot
    exact hcurveLimit.eventually_mem ((isOpen_zeroEpsilonRegular (Reference.operands slot).1
      (Reference.operands slot).2).mem_nhds (hreg slot))
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  have hpositive : ∀ᶠ t : ℝ in 𝓝[>] (0 : ℝ), 0 < t := self_mem_nhdsWithin
  obtain ⟨t, htpos, hpass, hregt, hscale, hR', hreach⟩ :=
    (hpositive.and ((henter hcurve hder).and (hregNear.and (hsqrt.eventually hready)))).exists
  let δ := √(t / b)
  have hvalue : curve t = z δ := ite_eq_left htpos
  have hdir : (scale δ)⁻¹ • curve t = x δ - divisionFrozenPhaseStep (x δ) p batch phase 1 := by
    rw [hvalue]
    change (scale δ)⁻¹ • ((scale δ) • _) = _
    rw [smul_smul, inv_mul_cancel₀ hscale.ne', one_smul]
  have hreg' (slot : Fin 9312) := hdir ▸ zeroEpsilonRegular_smul (inv_pos.mpr hscale) (hregt slot)
  refine ⟨z δ, hvalue ▸ hpass, ?_⟩
  intro c
  change c • (scale δ • _) ∈ _
  rw [smul_smul]
  exact closure_divisionReachedWeights_smul_frozen_direction href hp hperiod hbatch hR hgrad
    hR' hreach phase (c * scale δ) hreg'

/-- Negative right slopes lower all the differentiable scores in a
finite family along one sufficiently short part of the curve. -/
theorem eventually_scores_lt_of_right_tangent {I : Type*} [Finite I]
    {curve : ℝ → Weights 8 16 4} {w direction : Weights 8 16 4}
    (hcurve : curve 0 = w) (hder : HasDerivWithinAt curve direction (Ioi 0) 0)
    {score : I → Weights 8 16 4 → ℝ} {D : I → Weights 8 16 4 →L[ℝ] ℝ}
    (hscore : ∀ i, HasFDerivAt (score i) (D i) w) (hdown : ∀ i, D i direction < 0) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ i, score i (curve t) < score i w := by
  apply eventually_all.mpr
  intro i
  have hscoreAt : HasFDerivAt (score i) (D i) (curve 0) := hcurve.symm ▸ hscore i
  have hchain := hscoreAt.comp_hasDerivWithinAt 0 hder
  have hlower := ((hasDerivWithinAt_iff_tendsto_slope' (lt_irrefl _)).mp hchain).eventually_lt_const (hdown i)
  filter_upwards [self_mem_nhdsWithin, hlower] with t ht hlt
  have hdiff : (score i (curve t) - score i w) / t < 0 := by
    simpa only [slope_def_field, Function.comp_apply, hcurve, sub_zero] using hlt
  exact sub_neg.mp (by simpa only [zero_mul] using (div_lt_iff₀ ht).mp hdiff)

/-- A regular scale-selected curve gives one reached line with all
scores strictly lowered when their derivatives are negative. -/
theorem divisionReached_line_decreases_scores_of_rescaled_curve {seed : UInt32}
    {I : Type*} [Finite I]
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ v ∈ R, ∀ batch : List (Fin 9312), ContinuousAt
      (fun u => divisionBatchGradient CapriMini.epsilon u batch) v)
    {w : Weights 8 16 4} (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b)
    (phase : ℕ) {x : ℝ → Weights 8 16 4} {scale : ℝ → ℝ}
    (hready : ∀ᶠ δ in 𝓝[>] (0 : ℝ), 0 < scale δ ∧
      x δ ∈ R ∧ x δ ∈ closure (divisionReachedWeights seed prefixRate anchor))
    {b : ℝ} (hb : 0 < b) {direction : Weights 8 16 4}
    (hdis : Tendsto (fun δ i => ((scale δ • (x δ - divisionFrozenPhaseStep (x δ) p batch phase 1)) i - w i) /
      (b * δ ^ 2)) (𝓝[>] (0 : ℝ)) (𝓝 direction))
    {score : I → Weights 8 16 4 → ℝ} {D : I → Weights 8 16 4 →L[ℝ] ℝ}
    (hscore : ∀ i, HasFDerivAt (score i) (D i) w) (hdown : ∀ i, D i direction < 0) :
    ∃ z : Weights 8 16 4, (∀ i, score i z < score i w) ∧
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) :=
  divisionReached_line_mem_of_rescaled_curve (S := {z | ∀ i, score i z < score i w})
    href hp hperiod hbatch hR hgrad hreg phase hready hb hdis
    (fun h0 hder => eventually_scores_lt_of_right_tangent h0 hder hscore hdown)

/-- For a regular native final phase, a scale-selected curve lowers a
differentiable score when its normalized displacement has negative slope. -/
theorem divisionReached_line_decreases_score_of_rescaled_curve {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ v ∈ R, ∀ batch : List (Fin 9312), ContinuousAt
      (fun u => divisionBatchGradient CapriMini.epsilon u batch) v)
    {w : Weights 8 16 4} (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b)
    (phase : ℕ) {x : ℝ → Weights 8 16 4} {scale : ℝ → ℝ}
    (hready : ∀ᶠ δ in 𝓝[>] (0 : ℝ), 0 < scale δ ∧
      x δ ∈ R ∧ x δ ∈ closure (divisionReachedWeights seed prefixRate anchor))
    {b : ℝ} (hb : 0 < b) {direction : Weights 8 16 4}
    (hdis : Tendsto (fun δ i => ((scale δ • (x δ - divisionFrozenPhaseStep (x δ) p batch phase 1)) i - w i) /
      (b * δ ^ 2)) (𝓝[>] (0 : ℝ)) (𝓝 direction))
    {score : Weights 8 16 4 → ℝ} {D : Weights 8 16 4 →L[ℝ] ℝ}
    (hscore : HasFDerivAt score D w) (hdown : D direction < 0) :
    ∃ z : Weights 8 16 4, score z < score w ∧
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  obtain ⟨z, hz, hline⟩ := divisionReached_line_decreases_scores_of_rescaled_curve (I := Unit)
    href hp hperiod hbatch hR hgrad hreg phase hready hb hdis (fun _ => hscore) (fun _ => hdown)
  exact ⟨z, hz (), hline⟩

end Transformer.Rotate90.CapriMicro
