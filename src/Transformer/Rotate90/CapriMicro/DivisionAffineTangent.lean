module

public import Transformer.Rotate90.CapriMicro.DivisionSpectralTangent
public import Transformer.Rotate90.CapriMicro.DivisionProbeHull

/-!
# Inward tangents for the two-probe recovery certificate

Source: `review/flat_spectrum.md`, *Combining sampler phases near a
boundary*. Each affine lower support is fixed while the weights vary.
A positive slope at every zero score makes all signed comparisons
strict on the same right neighborhood, including the zero answer.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set
open scoped Topology

/-- Weak affine supports at a weight vector, with strictly positive
right slopes at supports whose recovered score is zero. -/
def HasDivisionInwardAffineSupports (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w u : Weights 8 16 4) : Prop :=
  ∀ cell ∉ observed, let y := division97Label cell.1 (divisionDenominator cell.2)
    ∀ wrong : Token, wrong ≠ y → ∃ (d : ℂ) (s offset : ℝ),
      let support := divisionProbeLinear d s
      let score := support (divisionProbePair χ w cell) + offset
      (∀ q : Token, support (divisionProbeCode χ q) + offset ≤
        if q = y then 1 else if q = wrong then -1 else 0) ∧
      0 ≤ score ∧ (score = 0 → 0 < support
        (divisionPhaseRightTangent χ w u cell.1 cell.2,
          (divisionPhaseRightTangent 1 w u cell.1 cell.2).re))

/-- The value of a fixed affine support has the right tangent obtained
by applying its linear part to the two probe tangents. -/
theorem hasDerivWithinAt_divisionAffineProbeScore (χ : MulChar (ZMod 97) ℂ)
    (cell : Token × Fin 96) (d : ℂ) (s offset : ℝ)
    {weights : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => weights t i) (u i) (Ioi 0) 0) :
    HasDerivWithinAt (fun t => divisionProbeLinear d s (divisionProbePair χ (weights t) cell) + offset)
      (divisionProbeLinear d s
        (divisionPhaseRightTangent χ (weights 0) u cell.1 cell.2,
          (divisionPhaseRightTangent 1 (weights 0) u cell.1 cell.2).re)) (Ioi 0) 0 := by
  have hχ := hasDerivWithinAt_divisionFeature_right χ hw cell.1 cell.2
  have h₁ := hasDerivWithinAt_divisionFeature_right 1 hw cell.1 cell.2
  have ha := Complex.reCLM.hasFDerivAt.comp_hasDerivWithinAt 0 (hχ.const_mul (star d))
  have hb := Complex.reCLM.hasFDerivAt.comp_hasDerivWithinAt 0 h₁
  simpa only [divisionProbeLinear_apply, divisionProbePair, Complex.reCLM_apply, Function.comp_def] using
    (ha.fun_add (hb.const_mul s)).add_const offset

/-- At a weak signed certificate, moving every active support inward
along one curve gives strict signed recovery on a right neighborhood. -/
theorem eventually_divisionAffineRecovery_of_inward (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96))
    {weights : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => weights t i) (u i) (Ioi 0) 0)
    (hinward : HasDivisionInwardAffineSupports χ observed (weights 0) u) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), HasDivisionAffineRecovery χ observed (weights t) := by
  let Valid := {p : (Token × Fin 96) × Token //
    p.1 ∉ observed ∧ p.2 ≠ division97Label p.1.1 (divisionDenominator p.1.2)}
  have he : ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ p : Valid,
      let y := division97Label p.1.1.1 (divisionDenominator p.1.1.2)
      ∃ (d : ℂ) (s offset : ℝ),
        (∀ q : Token, divisionProbeLinear d s (divisionProbeCode χ q) + offset ≤
          if q = y then 1 else if q = p.1.2 then -1 else 0) ∧
        0 < divisionProbeLinear d s (divisionProbePair χ (weights t) p.1.1) + offset := by
    apply eventually_all.mpr
    intro p
    obtain ⟨d, s, offset, hcode, hweak, hpos⟩ := hinward p.1.1 p.2.1 p.1.2 p.2.2
    have hd := hasDerivWithinAt_divisionAffineProbeScore χ p.1.1 d s offset hw
    filter_upwards [eventually_pos_of_right_tangent hd hweak hpos] with t ht
    exact ⟨d, s, offset, hcode, ht⟩
  filter_upwards [he] with t ht
  intro cell hcell
  dsimp only
  intro wrong hwrong
  obtain ⟨d, s, offset, hcode, hscore⟩ := ht ⟨(cell, wrong), hcell, hwrong⟩
  refine ⟨d, s, offset, ?_, ?_⟩
  · simpa only [divisionProbeLinear_apply, divisionProbeCode] using hcode
  · simp only [divisionProbeLinear_apply, divisionProbePair] at hscore
    simp only [mul_sub, Complex.sub_re]
    linarith only [hscore]

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :
    HasDivisionInwardAffineSupports χ univ w (fun _ => 0) := by
  simp [HasDivisionInwardAffineSupports]

end Transformer.Rotate90.CapriMicro
