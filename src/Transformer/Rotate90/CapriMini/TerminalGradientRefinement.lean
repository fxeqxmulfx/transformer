module

public import Transformer.Rotate90.CapriMini.CertifiedSoftmax
public import Transformer.Rotate90.CapriMini.SoftmaxSecantBounds
public import Transformer.Rotate90.CapriMini.TerminalAdjointSecantBounds

/-! # Refine the terminal cotangent using a shared logit shift -/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs depth : ℕ+} {bits : ℕ}

def refineTerminalAdjoint (W : Coordinate pairs depth → DyadicBounds bits)
    (D : BoundForwardDifference pairs bits) (F : NormFrame pairs bits)
    (E : Vector (DyadicBounds bits) 97) (k : ℤ) (terms halvings : ℕ) (target : Token) :
    Option (BoundVector pairs bits × BoundAdjointReference pairs bits) := do
  let F₀ ← refinedNormFrame D.center
  let Z₀ := readoutBounds (midpointWeightBox W) F₀.value
  let E₀ ← exponentialRowBounds (shiftedLogitsBy Z₀ k) terms halvings
  let K ← softmaxSecantSlopes E E₀
  terminalAdjointSecantBounds W D F F₀ (probabilitiesFromExp E₀) K target

/-- Use separate checks for the reference RMS frame, reference exponentials
and shared softmax slopes. -/
theorem refineTerminalAdjoint_of_stages {W : Coordinate pairs depth → DyadicBounds bits}
    {D : BoundForwardDifference pairs bits} {F F₀ : NormFrame pairs bits}
    {E E₀ K : Vector (DyadicBounds bits) 97} {k : ℤ} {terms halvings : ℕ} {target : Token}
    (hFrame : refinedNormFrame D.center = some F₀)
    (hExp : exponentialRowBounds (shiftedLogitsBy (readoutBounds (midpointWeightBox W) F₀.value) k)
      terms halvings = some E₀)
    (hSlopes : softmaxSecantSlopes E E₀ = some K) :
    refineTerminalAdjoint W D F E k terms halvings target =
      terminalAdjointSecantBounds W D F F₀ (probabilitiesFromExp E₀) K target := by
  change (refinedNormFrame D.center).bind _ = _
  rw [hFrame, Option.bind_some]
  change (exponentialRowBounds (shiftedLogitsBy (readoutBounds (midpointWeightBox W) F₀.value) k)
    terms halvings).bind _ = _
  rw [hExp, Option.bind_some]
  change (softmaxSecantSlopes E E₀).bind _ = _
  rw [hSlopes, Option.bind_some]

theorem refineTerminalAdjoint_sound {W : Coordinate pairs depth → DyadicBounds bits}
    {w : Weights pairs depth} {D : BoundForwardDifference pairs bits} {F : NormFrame pairs bits}
    {E : Vector (DyadicBounds bits) 97} {k : ℤ} {terms halvings : ℕ} {target : Token}
    {V : BoundVector pairs bits} {R₀ : BoundAdjointReference pairs bits} {x c : Channel pairs → ℝ}
    (hW : ∀ i, (W i).Holds (w i)) (hD : D.EnclosesAt x c) (hF : F.Encloses x)
    (he : exponentialRowBounds (shiftedLogitsBy (readoutBounds W F.value) k) terms halvings = some E)
    (h : refineTerminalAdjoint W D F E k terms halvings target = some (V, R₀)) :
    let z := tiedReadout (embedding w) (rmsNorm epsilon x)
    let z₀ := tiedReadout (embedding (midpointWeights W)) (rmsNorm epsilon c)
    let v := rmsTangent x (readoutAdjoint (embedding w) (lossCotangent (softmaxValue z) target))
    let v₀ := rmsTangent c (readoutAdjoint (embedding (midpointWeights W)) (lossCotangent (softmaxValue z₀) target))
    V.Encloses v ∧ R₀.Encloses (x - c) v v₀ := by
  have hc := hD.2.choose_spec.1
  cases hF₀ : refinedNormFrame D.center with
  | none => simp [refineTerminalAdjoint, hF₀] at h
  | some F₀ =>
    let Z₀ := readoutBounds (midpointWeightBox W) F₀.value
    cases he₀ : exponentialRowBounds (shiftedLogitsBy Z₀ k) terms halvings with
    | none => simp [refineTerminalAdjoint, hF₀, Z₀, he₀] at h
    | some E₀ =>
      cases hK : softmaxSecantSlopes E E₀ with
      | none => simp [refineTerminalAdjoint, hF₀, Z₀, he₀, hK] at h
      | some K =>
        simp [refineTerminalAdjoint, hF₀, Z₀, he₀, hK] at h
        have hFrame₀ := refinedNormFrame_sound hc hF₀
        let z := tiedReadout (embedding w) (rmsNorm epsilon x)
        let z₀ := tiedReadout (embedding (midpointWeights W)) (rmsNorm epsilon c)
        let s : ℝ := (k : ℝ) / (DyadicBounds.scaleAt bits : ℝ)
        have hE := exponentialRowBounds_sound (shiftedLogitsBy_sound (readoutBounds_sound hW hF.1) k) he
        have hE₀ := exponentialRowBounds_sound
          (shiftedLogitsBy_sound (readoutBounds_sound (midpointWeightBox_sound W) hFrame₀.1) k) he₀
        obtain ⟨omega, hOmega, hp⟩ := softmaxSecantSlopes_sound hE hE₀ hK
        let z' := fun q => z q - s
        let z₀' := fun q => z₀ q - s
        change (∀ q, softmaxValue z' q - softmaxValue z₀' q =
          omega q * (z' q - z₀' q) - softmaxValue z₀' q * ∑ j, omega j * (z' j - z₀' j)) at hp
        rw [show softmaxValue z' = softmaxValue z from softmaxValue_shift z s,
          show softmaxValue z₀' = softmaxValue z₀ from softmaxValue_shift z₀ s] at hp
        have hDelta (q : Token) : z' q - z₀' q = z q - z₀ q := by dsimp only [z', z₀']; ring
        simp_rw [hDelta] at hp
        have hP₀ (q : Token) : ((probabilitiesFromExp E₀).get q).Holds (softmaxValue z₀ q) := by
          rw [← softmaxValue_shift z₀ s]
          exact probabilitiesFromExp_sound hE₀ q
        exact terminalAdjointSecantBounds_sound hW hD hF hFrame₀ hP₀
          (tokenSoftmax_sum z₀) hOmega hp h

end Transformer.Rotate90.CapriMini.Paired
