module

public import Transformer.Rotate90.CapriMini.RowAdjointBounds
public import Transformer.Rotate90.CapriMini.TerminalGradientRefinement

/-!
# Terminal cotangents for one capri-mini division row

The high-precision evaluator first computes the reference exponentials.
When the actual and reference logits are close, the actual exponentials
follow from a small Taylor correction. Both paths use the same readout.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs depth : ℕ+} {bits : ℕ}

abbrev BoundRowCotangent (pairs : ℕ+) (bits : ℕ) :=
  BoundVector pairs bits × Option (BoundAdjointReference pairs bits) × Vector (DyadicBounds bits) 97

variable {pairs depth : ℕ+} {bits : ℕ}

def rowGradientFinishResult (W : WeightBox pairs depth bits) (target : Token)
    (F : NormFrame pairs bits) (E : Vector (DyadicBounds bits) 97)
    (refined : Option (BoundVector pairs bits × BoundAdjointReference pairs bits)) :
    BoundRowCotangent pairs bits :=
  let P := probabilitiesFromExp E
  let D := lossCotangentBounds P target
  let U := (readoutAdjointBounds W D).intersect (centeredReadoutAdjointBounds W P target)
  let base := normFrameAdjoint F U
  (refined.map fun (V, V₀) => (base.intersect V, some V₀, D)).getD (base, none, D)

def rowGradientFinish (W : WeightBox pairs depth bits) (terms halvings : ℕ) (target : Token)
    (T : BoundForwardDifference pairs bits) (F : NormFrame pairs bits) :
    Option (BoundRowCotangent pairs bits) :=
  let Z := readoutBounds W F.value
  let k := logitShift (Vector.ofFn Z)
  (exponentialRowBounds (shiftedLogitsBy Z k) terms halvings).map fun E =>
    rowGradientFinishResult W target F E (refineTerminalAdjoint W T F E k terms halvings target)

/-- Check the logit shift, exponential row and refinement independently before
computing the terminal loss cotangent. -/
theorem rowGradientFinish_of_stages {W : WeightBox pairs depth bits}
    {terms halvings : ℕ} {target : Token} {T : BoundForwardDifference pairs bits}
    {F : NormFrame pairs bits} {E : Vector (DyadicBounds bits) 97} {k : ℤ}
    {refined : Option (BoundVector pairs bits × BoundAdjointReference pairs bits)}
    (hShift : logitShift (Vector.ofFn (readoutBounds W F.value)) = k)
    (hE : exponentialRowBounds (shiftedLogitsBy (readoutBounds W F.value) k) terms halvings = some E)
    (hRefine : refineTerminalAdjoint W T F E k terms halvings target = refined) :
    rowGradientFinish W terms halvings target T F = some (rowGradientFinishResult W target F E refined) := by
  simp only [rowGradientFinish, hShift, hE, Option.map_some, hRefine]

noncomputable def probabilitiesAt (w : Weights pairs depth) (x : Channel pairs → ℝ)
    (q : Token) : ℝ :=
  let z := tiedReadout (embedding w) (rmsNorm epsilon x)
  Real.exp (z q) / ∑ j, Real.exp (z j)

def BoundRowCotangent.Encloses (out : BoundRowCotangent pairs bits) (W : WeightBox pairs depth bits)
    (w : Weights pairs depth) (target : Token) (x c : Channel pairs → ℝ) : Prop :=
  let d := lossCotangent (probabilitiesAt w x) target
  let w₀ := midpointWeights W
  let v := rmsTangent x (readoutAdjoint (embedding w) d)
  let v₀ := rmsTangent c (readoutAdjoint (embedding w₀) (lossCotangent (probabilitiesAt w₀ c) target))
  out.1.Encloses v ∧ (∀ V₀, out.2.1 = some V₀ → V₀.Encloses (x - c) v v₀) ∧
    ∀ q, (out.2.2.get q).Holds (d q)

private theorem rowGradientFinishResult_sound {W : WeightBox pairs depth bits}
    {w : Weights pairs depth} {target : Token} {F : NormFrame pairs bits}
    {E : Vector (DyadicBounds bits) 97} {k : ℤ} {x c : Channel pairs → ℝ}
    {refined : Option (BoundVector pairs bits × BoundAdjointReference pairs bits)}
    (hW : W.Encloses w) (hF : F.Encloses x)
    (hE : ∀ q, (E.get q).Holds
      (Real.exp (tiedReadout (embedding w) (rmsNorm epsilon x) q - (k : ℝ) / DyadicBounds.scaleAt bits)))
    (hRef : let w₀ := midpointWeights W
      let v := rmsTangent x (readoutAdjoint (embedding w) (lossCotangent (probabilitiesAt w x) target))
      let v₀ := rmsTangent c (readoutAdjoint (embedding w₀) (lossCotangent (probabilitiesAt w₀ c) target))
      ∀ U U₀, refined = some (U, U₀) → U.Encloses v ∧ U₀.Encloses (x - c) v v₀) :
    (rowGradientFinishResult W target F E refined).Encloses W w target x c := by
  let z := tiedReadout (embedding w) (rmsNorm epsilon x)
  let s : ℝ := (k : ℝ) / DyadicBounds.scaleAt bits
  have hp (q : Token) : ((probabilitiesFromExp E).get q).Holds (probabilitiesAt w x q) := by
    change ((probabilitiesFromExp E).get q).Holds (softmaxValue z q)
    rw [← softmaxValue_shift z s]
    exact probabilitiesFromExp_sound hE q
  have hd := lossCotangentBounds_sound hp target
  have hsum : ∑ q, probabilitiesAt w x q = 1 := tokenSoftmax_sum _
  have hu := BoundVector.intersect_sound (readoutAdjointBounds_sound hW hd)
    (centeredReadoutAdjointBounds_sound hW hp target hsum)
  have hBase := normFrameAdjoint_sound hF hu
  cases hFit : refined with
  | none =>
    refine ⟨hBase, ?_, hd⟩
    intro U₀ hU₀
    cases hU₀
  | some fit =>
    obtain ⟨V, V₀⟩ := fit
    have hTight := hRef V V₀ hFit
    refine ⟨BoundVector.intersect_sound hBase hTight.1, ?_, hd⟩
    intro U₀ hU₀
    cases hU₀
    exact hTight.2

theorem rowGradientFinish_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {terms halvings : ℕ} {target : Token} {T : BoundForwardDifference pairs bits}
    {F : NormFrame pairs bits} {x c : Channel pairs → ℝ}
    {out : BoundRowCotangent pairs bits}
    (hW : W.Encloses w) (hT : T.EnclosesAt x c) (hF : F.Encloses x)
    (h : rowGradientFinish W terms halvings target T F = some out) :
    out.Encloses W w target x c := by
  let Z := readoutBounds W F.value
  let k := logitShift (Vector.ofFn Z)
  cases he : exponentialRowBounds (shiftedLogitsBy Z k) terms halvings with
  | none =>
    have he' : exponentialRowBounds (shiftedLogitsBy (readoutBounds W F.value)
        (logitShift (Vector.ofFn (readoutBounds W F.value)))) terms halvings = none := he
    simp only [rowGradientFinish, he', Option.map_none] at h
    cases h
  | some E =>
    have hStage := rowGradientFinish_of_stages (T := T) (target := target) (k := k) rfl he rfl
    rw [hStage, Option.some.injEq] at h
    subst out
    have hExp := exponentialRowBounds_sound (shiftedLogitsBy_sound (readoutBounds_sound hW hF.1) k) he
    exact rowGradientFinishResult_sound (c := c) (k := k) hW hF hExp
      (fun _ _ href => refineTerminalAdjoint_sound (c := c) hW hT hF he href)

/-- Compute the actual and reference softmax rows with a shared base exponential. -/
def rowGradientFinishAroundReference (W : WeightBox pairs depth bits) (terms halvings : ℕ) (target : Token)
    (T : BoundForwardDifference pairs bits) (F : NormFrame pairs bits) :
    Option (BoundRowCotangent pairs bits) := do
  let F₀ ← refinedNormFrame T.center
  let Z := Vector.ofFn (readoutBounds W F.value)
  let k := logitShift Z
  let X := shiftedLogitsBy Z.get k
  let X₀ := shiftedLogitsBy (readoutBounds (midpointWeightBox W) F₀.value) k
  let E₀ ← exponentialRowBounds X₀ terms halvings
  let E ← exponentialRowAround X X₀ E₀ terms halvings
  return rowGradientFinishResult W target F E (refineTerminalFromExponentials W T F F₀ E E₀ target)

/-- Check the reference frame, both exponential rows and the readout
refinement in separate kernel reductions. -/
theorem rowGradientFinishAroundReference_of_stages {W : WeightBox pairs depth bits}
    {terms halvings : ℕ} {target : Token} {T : BoundForwardDifference pairs bits}
    {F F₀ : NormFrame pairs bits} {Z E E₀ : Vector (DyadicBounds bits) 97} {k : ℤ}
    {refined : Option (BoundVector pairs bits × BoundAdjointReference pairs bits)}
    (hf : refinedNormFrame T.center = some F₀)
    (hz : Vector.ofFn (readoutBounds W F.value) = Z) (hk : logitShift Z = k)
    (he₀ : exponentialRowBounds (shiftedLogitsBy (readoutBounds (midpointWeightBox W) F₀.value) k)
      terms halvings = some E₀)
    (he : exponentialRowAround (shiftedLogitsBy Z.get k)
      (shiftedLogitsBy (readoutBounds (midpointWeightBox W) F₀.value) k) E₀ terms halvings = some E)
    (hr : refineTerminalFromExponentials W T F F₀ E E₀ target = refined) :
    rowGradientFinishAroundReference W terms halvings target T F =
      some (rowGradientFinishResult W target F E refined) := by
  change (refinedNormFrame T.center).bind _ = _
  rw [hf, Option.bind_some]
  dsimp only
  rw [hz, hk]
  let X₀ := shiftedLogitsBy (readoutBounds (midpointWeightBox W) F₀.value) k
  change (exponentialRowBounds X₀ terms halvings).bind _ = _
  rw [he₀, Option.bind_some]
  change (exponentialRowAround (shiftedLogitsBy Z.get k) X₀ E₀ terms halvings).bind _ = _
  rw [he, Option.bind_some, Option.pure_def, hr]

theorem rowGradientFinishAroundReference_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {terms halvings : ℕ} {target : Token} {T : BoundForwardDifference pairs bits}
    {F : NormFrame pairs bits} {x c : Channel pairs → ℝ} {out : BoundRowCotangent pairs bits}
    (hW : W.Encloses w) (hT : T.EnclosesAt x c) (hF : F.Encloses x)
    (h : rowGradientFinishAroundReference W terms halvings target T F = some out) :
    out.Encloses W w target x c := by
  change (refinedNormFrame T.center).bind _ = _ at h
  cases hF₀ : refinedNormFrame T.center with
  | none => rw [hF₀, Option.bind_none] at h; cases h
  | some F₀ =>
    rw [hF₀, Option.bind_some] at h
    let Z := Vector.ofFn (readoutBounds W F.value)
    let k := logitShift Z
    let X := shiftedLogitsBy Z.get k
    let X₀ := shiftedLogitsBy (readoutBounds (midpointWeightBox W) F₀.value) k
    change (exponentialRowBounds X₀ terms halvings).bind _ = _ at h
    cases he₀ : exponentialRowBounds X₀ terms halvings with
    | none => rw [he₀, Option.bind_none] at h; cases h
    | some E₀ =>
      rw [he₀, Option.bind_some] at h
      change (exponentialRowAround X X₀ E₀ terms halvings).bind _ = _ at h
      cases he : exponentialRowAround X X₀ E₀ terms halvings with
      | none => rw [he, Option.bind_none] at h; cases h
      | some E =>
        rw [he, Option.bind_some, Option.pure_def, Option.some.injEq] at h
        subst out
        have hf₀ := refinedNormFrame_sound hT.2.choose_spec.1 hF₀
        have hZ (q : Token) : (Z.get q).Holds (tiedReadout (embedding w) (rmsNorm epsilon x) q) := by
          simpa only [Z, Vector.get_ofFn] using readoutBounds_sound hW hF.1 q
        have hx := shiftedLogitsBy_sound hZ k
        have hx₀ := shiftedLogitsBy_sound (readoutBounds_sound (midpointWeightBox_sound W) hf₀.1) k
        have hExp₀ := exponentialRowBounds_sound hx₀ he₀
        have hExp := exponentialRowAround_sound hx hx₀ hExp₀ he
        exact rowGradientFinishResult_sound (c := c) (k := k) hW hF hExp
          (fun _ _ href => refineTerminalFromExponentials_sound (k := k) hW hT hF hf₀ hExp hExp₀ href)

def rowGradientFinishForReplay (W : WeightBox pairs depth bits) (terms halvings : ℕ) (target : Token)
    (T : BoundForwardDifference pairs bits) (F : NormFrame pairs bits) : Option (BoundRowCotangent pairs bits) :=
  if 1024 ≤ bits then
    match rowGradientFinishAroundReference W terms halvings target T F with
    | some out => some out
    | none => rowGradientFinish W terms halvings target T F
  else rowGradientFinish W terms halvings target T F

theorem rowGradientFinishForReplay_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {terms halvings : ℕ} {target : Token} {T : BoundForwardDifference pairs bits}
    {F : NormFrame pairs bits} {x c : Channel pairs → ℝ} {out : BoundRowCotangent pairs bits}
    (hW : W.Encloses w) (hT : T.EnclosesAt x c) (hF : F.Encloses x)
    (h : rowGradientFinishForReplay W terms halvings target T F = some out) :
    out.Encloses W w target x c := by
  unfold rowGradientFinishForReplay at h
  split at h
  · cases hf : rowGradientFinishAroundReference W terms halvings target T F with
    | none =>
      rw [hf] at h
      exact rowGradientFinish_sound hW hT hF h
    | some value =>
      rw [hf, Option.some.injEq] at h
      subst out
      exact rowGradientFinishAroundReference_sound hW hT hF hf
  · exact rowGradientFinish_sound hW hT hF h

end Transformer.Rotate90.CapriMini.Paired
