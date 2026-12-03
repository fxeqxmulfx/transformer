module

public import Transformer.Rotate90.CapriMicro.DivisionRecoverySlope

/-!
# Inward comparison slopes from approximate directions

Source: `review/flat_spectrum.md`, *Finite histories for exact right slopes*.
Errors in relative logit tangents give a margin for every signed odds
slope. At a zero answer only the selected active witness needs slack.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Set

/-- The estimated gap slope exceeds the possible loss from its
coordinatewise tangent error. -/
def DivisionMarginInwardWithError (observed : Finset (Token × Fin 96))
    (j : DivisionHeldoutComparison observed) (w v e : Weights 8 16 4) : Prop :=
  divisionGapTangentError w e j.1.1 j.1.2 < divisionCorrectLogitGapTangent w v j.1.1 j.1.2

/-- An approximate gap slope larger than its error yields a negative
right derivative of the native margin violation. -/
theorem hasDerivWithinAt_divisionMarginViolation_of_error
    (observed : Finset (Token × Fin 96)) (j : DivisionHeldoutComparison observed)
    {path : ℝ → Weights 8 16 4} {u v e : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => path t i) (u i) (Ioi 0) 0)
    (h : ∀ i, |u i - v i| ≤ e i)
    (hpos : DivisionMarginInwardWithError observed j (path 0) v e) :
    ∃ d < 0, HasDerivWithinAt (fun t => divisionMarginViolation observed j (path t)) d (Ioi 0) 0 := by
  let a := j.1.1.1
  let b := divisionDenominator j.1.1.2
  let correct := division97Label a b
  let wrong := j.1.2
  have hd := (CapriNorm.hasDerivWithinAt_logits_right hw a b correct).sub
    (CapriNorm.hasDerivWithinAt_logits_right hw a b wrong)
  have herr :=
    (abs_le.mp (abs_divisionCorrectLogitGapTangent_sub_le (path 0) u v e h j.1.1 wrong)).1
  unfold DivisionMarginInwardWithError at hpos
  have hgap : 0 < divisionCorrectLogitGapTangent (path 0) u j.1.1 wrong :=
    by linarith only [herr, hpos]
  exact ⟨_, neg_lt_zero.mpr hgap, hd.neg⟩

/-- A weighted slope error is the sum of the corresponding odds times
the relative logit error. -/
noncomputable def divisionRelativeOddsSlopeError (w e : Weights 8 16 4) (a b correct : Token)
    (weight : Token → ℝ) : ℝ :=
  let z := CapriNorm.logits w a b
  ∑ q ∈ univ.erase correct, (weight q * Real.exp (z q - z correct)) *
    CapriNorm.logitGapRightTangentError w e a b correct q

/-- A finite error certificate for the signed right slope. A tied
zero-answer witness remains a valid branch at the fixed base weights. -/
def DivisionSignedOddsInwardWithError (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96))
    (i : DivisionSignedOddsTest observed) (w v e : Weights 8 16 4) : Prop :=
  match i with
  | .inl ⟨(cell, k), _⟩ =>
    let b := divisionDenominator cell.2
    let correct := division97Label cell.1 b
    let z := CapriNorm.logits w cell.1 b
    let dz := CapriNorm.logitRightTangent w v cell.1 b
    let weight := divisionCoordinateOddsWeight χ correct k
    divisionRelativeOddsSlope correct weight z dz +
      divisionRelativeOddsSlopeError w e cell.1 b correct weight < 0
  | .inr ⟨(cell, wrong), _⟩ =>
    let b := divisionDenominator cell.2
    let z := CapriNorm.logits w cell.1 b
    let dz := CapriNorm.logitRightTangent w v cell.1 b
    ∃ witness, divisionZeroWitnessViolation χ wrong witness z = divisionZeroOddsViolation χ wrong z ∧
      divisionZeroWitnessSlope χ witness z dz +
        divisionRelativeOddsSlopeError w e cell.1 b 0 (divisionZeroWitnessOddsWeight χ witness) < 0

/-- The error certificate implies the inward score test for the actual
tangent, even when a sign change occurs at a ReLU tie. -/
theorem divisionSignedOddsInward_of_error (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (i : DivisionSignedOddsTest observed)
    {w u v e : Weights 8 16 4} (h : ∀ k, |u k - v k| ≤ e k)
    (hin : DivisionSignedOddsInwardWithError χ observed i w v e) :
    DivisionSignedOddsInward χ observed i w u := by
  rcases i with ⟨⟨cell, k⟩, hc, hcorrect⟩ | ⟨⟨cell, wrong⟩, hc⟩
  · let b := divisionDenominator cell.2
    let correct := division97Label cell.1 b
    let weight := divisionCoordinateOddsWeight χ correct k
    have he := (abs_le.mp (abs_divisionRelativeOddsSlope_sub_le w u v e cell.1 b correct weight
      (fun _ hq => divisionCoordinateOddsWeight_nonneg χ hfive hcorrect k hq) h)).2
    change _ ≤ divisionRelativeOddsSlopeError w e cell.1 b correct weight at he
    simp only [DivisionSignedOddsInwardWithError] at hin
    change divisionRelativeOddsSlope correct weight (CapriNorm.logits w cell.1 b)
      (CapriNorm.logitRightTangent w u cell.1 b) < 0
    linarith only [he, hin]
  · let b := divisionDenominator cell.2
    obtain ⟨witness, hactive, hlt⟩ := hin
    refine ⟨witness, hactive, ?_⟩
    let weight := divisionZeroWitnessOddsWeight χ witness
    have hn (q : Token) (hq : q ≠ 0) : 0 ≤ weight q := by
      cases witness with
      | none => exact zero_le_one
      | some edge => exact divisionPhaseEdgeDeficit_nonneg χ hfive edge.1.property hq edge.2
    have he := (abs_le.mp (abs_divisionRelativeOddsSlope_sub_le w u v e cell.1 b 0 weight hn h)).2
    change _ ≤ divisionRelativeOddsSlopeError w e cell.1 b 0 weight at he
    simp only [divisionZeroWitnessSlope] at hlt ⊢
    linarith only [he, hlt]

/-- A signed certificate with slack for the tangent error gives a
negative right derivative on the actual curve. -/
theorem hasDerivWithinAt_divisionSignedOddsViolation_of_error (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (j : DivisionSignedOddsTest observed)
    {path : ℝ → Weights 8 16 4} {u v e : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => path t i) (u i) (Ioi 0) 0)
    (h : ∀ i, |u i - v i| ≤ e i)
    (hin : DivisionSignedOddsInwardWithError χ observed j (path 0) v e) :
    ∃ d < 0, HasDerivWithinAt (fun t => divisionSignedOddsViolation χ observed j (path t)) d (Ioi 0) 0 :=
  hasDerivWithinAt_divisionSignedOddsViolation_of_inward χ observed j hw
    (divisionSignedOddsInward_of_error χ hfive observed j h hin)

end Transformer.Rotate90.CapriMicro
