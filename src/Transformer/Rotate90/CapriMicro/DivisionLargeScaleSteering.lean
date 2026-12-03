module

public import Transformer.Rotate90.CapriMicro.DivisionLargeScalePhase
public import Transformer.Rotate90.CapriMicro.DivisionPhaseRays
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.Deriv.Slope

/-!
# Descent from two selected AdamW phases

Source: `review/flat_spectrum.md`, *A rescaled pair of selected AdamW phases*.
When a reachable line admits the regular large-scale steps, the signed
first-moment combination gives a test for lowering a differentiable score.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

private theorem tendsto_sqrt_reciprocal_scale :
    Tendsto (fun t : ℝ => √(t / 100)) (𝓝[>] (0 : ℝ)) (𝓝[>] 0) := by
  apply tendsto_nhdsWithin_iff.mpr
  have ht : ContinuousWithinAt (fun t : ℝ => √(t / 100)) (Ioi 0) 0 :=
    ((continuous_id.div_const _).sqrt.continuousAt).continuousWithinAt
  refine ⟨by simpa only [zero_div, Real.sqrt_zero] using ht.tendsto, ?_⟩
  filter_upwards [self_mem_nhdsWithin] with t ht
  exact Real.sqrt_pos.2 (div_pos ht (by norm_num))

/-- A sufficiently large pair of phase moves lowers a differentiable
score if its derivative pairs negatively with `4 M_second - M_first`.
All signed scales of the improved point are still in the closure of exact
positive native continuations with the given prefix. -/
theorem divisionReached_line_decreases_score_of_rescaled_phases {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ v ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun u => divisionBatchGradient CapriMini.epsilon u b) v)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (first second : ℕ)
    (hregular : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ),
      δ⁻¹ • w ∈ R ∧ divisionHalfRateWeights w p batch first δ ∈ R)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b)
    (hzero : ∀ t i, ContinuousAt (fun z : ℝ × Weights 8 16 4 =>
      divisionBatchGradient z.1 z.2 (batch t) i) (0, w))
    {score : Weights 8 16 4 → ℝ} {D : Weights 8 16 4 →L[ℝ] ℝ}
    (hscore : HasFDerivAt score D w)
    (hdown : D (fun i => (4 * divisionZeroEpsilonPhaseMoment w p batch second i -
        divisionZeroEpsilonPhaseMoment w p batch first i) / (1 / 100000000)) < 0) :
    ∃ z : Weights 8 16 4, score z < score w ∧
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  let z := divisionRescaledTwoPhaseWeights w p batch first second
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
    continuous_id.continuousAt.continuousWithinAt
  have ht (c : ℝ) : Tendsto (fun δ : ℝ => CapriMini.epsilon * (c * δ) ^ 2) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa only [mul_zero, zero_pow (by decide : (2 : ℕ) ≠ 0)] using ((hδ.const_mul c).pow 2).const_mul CapriMini.epsilon
  have h₁ (t i) := (hzero t i).tendsto.comp ((ht 1).prodMk_nhds (tendsto_const_nhds (x := w)))
  simp only [Function.comp_def, one_mul] at h₁
  have hy := tendsto_divisionHalfRateWeights_normalized w p batch first h₁
  have h₂ (t i) := (hzero t i).tendsto.comp ((ht 2).prodMk_nhds hy)
  have hdis := tendsto_divisionRescaledTwoPhase_displacement w p batch first second h₁ h₂
  let direction : Weights 8 16 4 := fun i => (4 * divisionZeroEpsilonPhaseMoment w p batch second i -
    divisionZeroEpsilonPhaseMoment w p batch first i) / (1 / 100000000)
  let curve (t : ℝ) := if 0 < t then z (√(t / 100)) else w
  have hcurve : curve 0 = w := ite_eq_right (lt_irrefl _)
  have hder : HasDerivWithinAt curve direction (Ioi 0) 0 := by
    rw [hasDerivWithinAt_iff_tendsto_slope' (lt_irrefl _)]
    apply (hdis.comp tendsto_sqrt_reciprocal_scale).congr'
    filter_upwards [self_mem_nhdsWithin] with t ht
    have htpos : 0 < t := ht
    have hsq : 100 * √(t / 100) ^ 2 = t := by
      rw [Real.sq_sqrt (by positivity)]
      ring
    rw [slope_def_module, hcurve, sub_zero, show curve t = z (√(t / 100)) from ite_eq_left htpos]
    funext i
    simp only [Function.comp_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul, z, hsq]
    ring
  have hscoreAt : HasFDerivAt score D (curve 0) := by rwa [hcurve]
  have hchain := hscoreAt.comp_hasDerivWithinAt 0 hder
  have hlower := ((hasDerivWithinAt_iff_tendsto_slope' (lt_irrefl _)).mp hchain).eventually_lt_const
    (show D direction < 0 from hdown)
  have hcurveLimit : Tendsto curve (𝓝[>] (0 : ℝ)) (𝓝 w) := by
    rw [← hcurve]; exact hder.continuousWithinAt.tendsto
  have hregNear : ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (curve t) a b := by
    apply eventually_all.mpr
    intro slot
    exact hcurveLimit.eventually_mem ((isOpen_zeroEpsilonRegular (Reference.operands slot).1
      (Reference.operands slot).2).mem_nhds (hreg slot))
  have hnear := tendsto_sqrt_reciprocal_scale.eventually hregular
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  have hpositive : ∀ᶠ t : ℝ in 𝓝[>] (0 : ℝ), 0 < t := self_mem_nhdsWithin
  obtain ⟨t, htpos, hlow, hregt, hstart, hnext⟩ := (hpositive.and
    (hlower.and (hregNear.and hnear))).exists
  let δ := √(t / 100)
  have hδpos : 0 < δ := Real.sqrt_pos.2 (by positivity)
  have hvalue : curve t = z δ := ite_eq_left htpos
  have hdiff : (score (z δ) - score w) / t < 0 := by
    simpa only [slope_def_field, Function.comp_apply, hcurve, sub_zero,
      hvalue] using hlow
  have hx := closure_divisionReachedWeights_frozen_step href hp hperiod hbatch hR hgrad
    hstart (hline δ⁻¹) first (by norm_num : (0 : ℝ) < 50)
  let x := divisionHalfRateWeights w p batch first δ
  have hscale : 0 < 200 * δ := by positivity
  have hdir : (200 * δ)⁻¹ • curve t = x - divisionFrozenPhaseStep x p batch second 1 := by
    rw [hvalue]
    change (200 * δ)⁻¹ • ((200 * δ) • _) = _
    rw [smul_smul, inv_mul_cancel₀ hscale.ne', one_smul]
  have hreg' (slot : Fin 9312) := hdir ▸ zeroEpsilonRegular_smul (inv_pos.mpr hscale) (hregt slot)
  have hstrict : score (z δ) < score w := by
    exact sub_neg.mp (by simpa only [zero_mul] using (div_lt_iff₀ htpos).mp hdiff)
  refine ⟨z δ, hstrict, ?_⟩
  intro c
  change c • ((200 * δ) • _) ∈ _
  rw [smul_smul]
  exact closure_divisionReachedWeights_smul_frozen_direction href hp hperiod hbatch hR hgrad
    hnext hx second (c * (200 * δ)) hreg'

end Transformer.Rotate90.CapriMicro
