module

public import Transformer.Rotate90.CapriMicro.DivisionLargeScalePhase
public import Transformer.Rotate90.CapriMicro.DivisionRescaledSteering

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
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
    continuous_id.continuousAt.continuousWithinAt
  have ht (c : ℝ) : Tendsto (fun δ : ℝ => CapriMini.epsilon * (c * δ) ^ 2) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa only [mul_zero, zero_pow (by decide : (2 : ℕ) ≠ 0)] using ((hδ.const_mul c).pow 2).const_mul CapriMini.epsilon
  have h₁ (t i) := (hzero t i).tendsto.comp ((ht 1).prodMk_nhds (tendsto_const_nhds (x := w)))
  simp only [Function.comp_def, one_mul] at h₁
  have hy := tendsto_divisionHalfRateWeights_normalized w p batch first h₁
  have h₂ (t i) := (hzero t i).tendsto.comp ((ht 2).prodMk_nhds hy)
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have hready : ∀ᶠ δ in 𝓝[>] (0 : ℝ), 0 < 200 * δ ∧
      divisionHalfRateWeights w p batch first δ ∈ R ∧
      divisionHalfRateWeights w p batch first δ ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
    filter_upwards [hpos, hregular] with δ hδpos h
    exact ⟨by positivity, h.2, closure_divisionReachedWeights_frozen_step href hp hperiod hbatch hR hgrad
      h.1 (hline δ⁻¹) first (by norm_num : (0 : ℝ) < 50)⟩
  exact divisionReached_line_decreases_score_of_rescaled_curve href hp hperiod hbatch hR hgrad
    hreg second hready (by norm_num : (0 : ℝ) < 100)
    (tendsto_divisionRescaledTwoPhase_displacement w p batch first second h₁ h₂) hscore hdown

end Transformer.Rotate90.CapriMicro
