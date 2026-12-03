module

public import Transformer.Rotate90.CapriMicro.DivisionAdamWNegation
public import Transformer.Rotate90.CapriMicro.DivisionDecayPhaseRegularity

/-!
# Reflected AdamW phase steering

Source: `review/flat_spectrum.md`, *A reflected phase before restoring scale*.
The rate 200 changes the sign of the decoupled weight contribution. A
signed input scale then makes the first moment enter with a positive
coefficient when the original scale is restored.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- Start on the negative large-scale ray and use the native rate 200.
The decay multiplier returns the leading weight contribution to the positive ray. -/
noncomputable def divisionReflectedPhaseWeights (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phase : ℕ) (δ : ℝ) : Weights 8 16 4 :=
  divisionFrozenPhaseStep (-(δ⁻¹ • w)) p batch phase 200

private theorem divisionReflectedPhaseWeights_apply (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phase : ℕ) (δ : ℝ) (i : Coordinate 8 16 4) :
    divisionReflectedPhaseWeights w p batch phase δ i =
      δ⁻¹ * w i + 200 * divisionFrozenCycleDirection (δ⁻¹ • w) p batch i phase := by
  rw [divisionReflectedPhaseWeights, divisionFrozenPhaseStep_neg,
    divisionFrozenPhaseStep_reflected_twoHundred]
  rfl

private theorem tendsto_divisionReflectedPhaseWeights_normalized (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phase : ℕ)
    (hg : ∀ t i, Tendsto (fun δ : ℝ => divisionBatchGradient (CapriMini.epsilon * δ ^ 2) w (batch t) i)
      (𝓝[>] (0 : ℝ)) (𝓝 (divisionBatchGradient 0 w (batch t) i))) :
    Tendsto (fun δ => δ • divisionReflectedPhaseWeights w p batch phase δ) (𝓝[>] (0 : ℝ)) (𝓝 w) := by
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  apply tendsto_pi_nhds.mpr
  intro i
  have hd := tendsto_divisionFrozenCycleDirection_div_scale hδ hpos (weight := fun _ => w) hg p phase i
  have h := (tendsto_const_nhds (x := w i)).add (((hδ.pow 2).const_mul 200).mul hd)
  simp only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero, zero_mul, add_zero] at h
  apply h.congr'
  filter_upwards [hpos] with δ hδpos
  rw [Pi.smul_apply, smul_eq_mul, divisionReflectedPhaseWeights_apply]
  field_simp [hδpos.ne']

private theorem divisionReflected_displacement (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first second : ℕ) {δ : ℝ} (hδ : δ ≠ 0) (i : Coordinate 8 16 4) :
    let x := divisionReflectedPhaseWeights w p batch first δ
    (((100 * δ) • (x - divisionFrozenPhaseStep x p batch second 1)) i - w i) / (100 * δ ^ 2) =
      2 * (divisionFrozenCycleDirection (δ⁻¹ • w) p batch i first / δ) +
        divisionFrozenCycleDirection x p batch i second / δ := by
  let x := divisionReflectedPhaseWeights w p batch first δ
  change ((100 * δ) * (x i - ((1 - 1 / 100) * x i - 1 * divisionFrozenCycleDirection x p batch i second)) -
    w i) / (100 * δ ^ 2) = _
  have hx := divisionReflectedPhaseWeights_apply w p batch first δ i
  change x i = _ at hx
  rw [hx]
  field_simp [hδ]
  ring

/-- A reflected rate-200 step and restoration of the original scale give
the positive combination `2 M_first + M_second` of zero-epsilon moments,
in units of the original optimizer epsilon. -/
theorem tendsto_divisionReflected_displacement (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first second : ℕ)
    (hzero : ∀ t i, ContinuousAt (fun z : ℝ × Weights 8 16 4 =>
      divisionBatchGradient z.1 z.2 (batch t) i) (0, w)) :
    let x (δ : ℝ) := divisionReflectedPhaseWeights w p batch first δ
    Tendsto (fun δ i => (((100 * δ) • (x δ - divisionFrozenPhaseStep (x δ) p batch second 1)) i - w i) /
        (100 * δ ^ 2)) (𝓝[>] (0 : ℝ))
      (𝓝 (fun i => (2 * divisionZeroEpsilonPhaseMoment w p batch first i +
        divisionZeroEpsilonPhaseMoment w p batch second i) / (1 / 100000000))) := by
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have heps : Tendsto (fun δ : ℝ => CapriMini.epsilon * δ ^ 2) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero] using (hδ.pow 2).const_mul CapriMini.epsilon
  have h₁ (t i) := (hzero t i).tendsto.comp (heps.prodMk_nhds (tendsto_const_nhds (x := w)))
  have hx := tendsto_divisionReflectedPhaseWeights_normalized w p batch first h₁
  have h₂ (t i) := (hzero t i).tendsto.comp (heps.prodMk_nhds hx)
  dsimp only
  apply tendsto_pi_nhds.mpr
  intro i
  have hf := tendsto_divisionFrozenCycleDirection_div_scale hδ hpos (weight := fun _ => w) h₁ p first i
  have hs := tendsto_divisionFrozenCycleDirection_div_scale hδ hpos h₂ p second i
  rw [add_div, mul_div_assoc]
  apply ((hf.const_mul 2).add hs).congr'
  filter_upwards [hpos] with δ hδpos
  rw [divisionReflected_displacement w p batch first second hδpos.ne' i,
    smul_smul, inv_mul_cancel₀ hδpos.ne', one_smul]

/-- A regular reached line admits strict descent of a differentiable score
if the score derivative is negative on the zero-epsilon moment at one
scheduled phase. The resulting point again generates a reached line. -/
theorem divisionReached_line_decreases_score_of_reflected_phase {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (phase : ℕ) (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    {score : Weights 8 16 4 → ℝ} {D : Weights 8 16 4 →L[ℝ] ℝ} (hscore : HasFDerivAt score D w)
    (hdown : D (divisionZeroEpsilonPhaseMoment w p batch phase) < 0) :
    ∃ z : Weights 8 16 4, score z < score w ∧
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  let R := {v : Weights 8 16 4 | divisionBatchNonzeroPreactivations v (List.finRange 9312)}
  have hgrad (v : Weights 8 16 4) (hv : v ∈ R) (b : List (Fin 9312)) :
      ContinuousAt (fun u => divisionBatchGradient CapriMini.epsilon u b) v :=
    continuousAt_divisionBatchGradient b (fun slot _ => hv slot (List.mem_finRange slot))
  have hzero (t i) := continuousAt_divisionBatchGradient_zeroEpsilon (batch t) (fun slot _ => hreg slot) i
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have heps : Tendsto (fun δ : ℝ => CapriMini.epsilon * δ ^ 2) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero] using (hδ.pow 2).const_mul CapriMini.epsilon
  have h₁ (t i) := (hzero t i).tendsto.comp (heps.prodMk_nhds (tendsto_const_nhds (x := w)))
  let x := divisionReflectedPhaseWeights w p batch phase
  have hx := tendsto_divisionReflectedPhaseWeights_normalized w p batch phase h₁
  have hstart := eventually_divisionNativeNonzeroGates_of_normalized hδ hpos (weight := fun _ => w)
    tendsto_const_nhds hreg
  have hend := eventually_divisionNativeNonzeroGates_of_normalized hδ hpos hx hreg
  have hready : ∀ᶠ δ in 𝓝[>] (0 : ℝ), 0 < 100 * δ ∧ x δ ∈ R ∧
      x δ ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
    filter_upwards [hpos, hstart, hend] with δ hδpos ht hu
    rw [smul_smul, inv_mul_cancel₀ hδpos.ne', one_smul] at hu
    have hneg : -(δ⁻¹ • w) ∈ R := (divisionBatchNonzeroPreactivations_neg_iff _ _).2 ht
    have hreach : -(δ⁻¹ • w) ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
      simpa only [neg_smul] using hline (-δ⁻¹)
    exact ⟨by positivity, hu, closure_divisionReachedWeights_frozen_step href hp hperiod hbatch
      isOpen_divisionNativeNonzeroGates hgrad hneg hreach phase (by norm_num : (0 : ℝ) < 200)⟩
  let M := divisionZeroEpsilonPhaseMoment w p batch phase
  let direction : Weights 8 16 4 := fun i => (2 * M i + M i) / (1 / 100000000)
  have heq : direction = (300000000 : ℝ) • M := by
    funext i
    simp only [direction, Pi.smul_apply, smul_eq_mul]
    ring
  have hslope : D direction < 0 := by
    rw [heq, map_smul, smul_eq_mul]
    exact mul_neg_of_pos_of_neg (by norm_num) hdown
  exact divisionReached_line_decreases_score_of_rescaled_curve href hp hperiod hbatch
    isOpen_divisionNativeNonzeroGates hgrad (fun slot => (hreg slot).1)
    phase hready (by norm_num : (0 : ℝ) < 100)
    (tendsto_divisionReflected_displacement w p batch phase phase hzero) hscore hslope

/-- At a regular score minimum over the reached lines, all projected phase
moments are nonnegative and any one is at most twice any other. -/
theorem divisionReached_projected_moments_of_line_minimum {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    {score : Weights 8 16 4 → ℝ} {D : Weights 8 16 4 →L[ℝ] ℝ} (hscore : HasFDerivAt score D w)
    (hmin : ∀ z, (∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor)) → score w ≤ score z)
    (first second : ℕ) :
    0 ≤ D (divisionZeroEpsilonPhaseMoment w p batch second) ∧
      D (divisionZeroEpsilonPhaseMoment w p batch first) ≤ 2 * D (divisionZeroEpsilonPhaseMoment w p batch second) := by
  constructor
  · apply le_of_not_gt
    intro hneg
    obtain ⟨z, hz, hlinez⟩ := divisionReached_line_decreases_score_of_reflected_phase
      href hp hperiod hbatch hline second hreg hscore hneg
    exact (not_lt_of_ge (hmin z hlinez)) hz
  · apply le_of_not_gt
    intro hgap
    obtain ⟨z, hz, hlinez⟩ := divisionReached_line_decreases_score_of_regular_decay_window
      href hp hperiod hbatch hline first second hreg hscore hgap
    exact (not_lt_of_ge (hmin z hlinez)) hz

example (w : Weights 8 16 4) :
    Tendsto (fun δ => δ • divisionReflectedPhaseWeights w 1 (fun _ => []) 0 δ) (𝓝[>] (0 : ℝ)) (𝓝 w) := by
  apply tendsto_divisionReflectedPhaseWeights_normalized
  intro _ _
  simpa only [divisionBatchGradient, List.map_nil, List.sum_nil, zero_div] using
    (tendsto_const_nhds (x := (0 : ℝ)))

end Transformer.Rotate90.CapriMicro
