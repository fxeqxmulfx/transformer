module

public import Transformer.Rotate90.CapriMini.RowAdjointBounds
public import Transformer.Rotate90.CapriMini.TerminalGradientRefinement

/-!
# Differentiate one division row using dyadic enclosures

The row uses the same 97 probabilities and target as batchGradient.
The mask-92 block adjoints and the three writes into the tied table
are evaluated with outward rounding.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs depth : ℕ+} {bits : ℕ}

def rowGradientFinishResult (W : WeightBox pairs depth bits) (target : Token)
    (F : NormFrame pairs bits) (E : Vector (DyadicBounds bits) 97)
    (refined : Option (BoundVector pairs bits × BoundAdjointReference pairs bits)) :
    BoundVector pairs bits × Option (BoundAdjointReference pairs bits) × Vector (DyadicBounds bits) 97 :=
  let P := probabilitiesFromExp E
  let D := lossCotangentBounds P target
  let U := (readoutAdjointBounds W D).intersect (centeredReadoutAdjointBounds W P target)
  let base := normFrameAdjoint F U
  (refined.map fun (V, V₀) => (base.intersect V, some V₀, D)).getD (base, none, D)

def rowGradientFinish (W : WeightBox pairs depth bits) (terms halvings : ℕ) (target : Token)
    (T : BoundForwardDifference pairs bits) (F : NormFrame pairs bits) :
    Option (BoundVector pairs bits × Option (BoundAdjointReference pairs bits) × Vector (DyadicBounds bits) 97) :=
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

private noncomputable def probabilitiesAt (w : Weights pairs depth) (x : Channel pairs → ℝ)
    (q : Token) : ℝ :=
  let z := tiedReadout (embedding w) (rmsNorm epsilon x)
  Real.exp (z q) / ∑ j, Real.exp (z j)

private theorem rowGradientFinish_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {terms halvings : ℕ} {target : Token} {T : BoundForwardDifference pairs bits}
    {F : NormFrame pairs bits} {x c : Channel pairs → ℝ}
    {U : BoundVector pairs bits} {V : Option (BoundAdjointReference pairs bits)} {D : Vector (DyadicBounds bits) 97}
    (hW : W.Encloses w) (hT : T.EnclosesAt x c) (hF : F.Encloses x)
    (h : rowGradientFinish W terms halvings target T F = some (U, V, D)) :
    let d := lossCotangent (probabilitiesAt w x) target
    let w₀ := midpointWeights W
    let d₀ := lossCotangent (probabilitiesAt w₀ c) target
    let v := rmsTangent x (readoutAdjoint (embedding w) d)
    let v₀ := rmsTangent c (readoutAdjoint (embedding w₀) d₀)
    U.Encloses v ∧ (∀ V₀, V = some V₀ → V₀.Encloses (x - c) v v₀) ∧
      ∀ q, (D.get q).Holds (d q) := by
  let Z := readoutBounds W F.value
  let k := logitShift (Vector.ofFn Z)
  cases he : exponentialRowBounds (shiftedLogitsBy Z k) terms halvings with
  | none => simp [rowGradientFinish, Z, k, he] at h
  | some E =>
    unfold rowGradientFinish at h
    change (exponentialRowBounds (shiftedLogitsBy Z k) terms halvings).map _ = _ at h
    rw [he, Option.map_some, Option.some.injEq] at h
    unfold rowGradientFinishResult at h
    let z := tiedReadout (embedding w) (rmsNorm epsilon x)
    let s : ℝ := (k : ℝ) / (DyadicBounds.scaleAt bits : ℝ)
    have hp (q : Token) : ((probabilitiesFromExp E).get q).Holds (probabilitiesAt w x q) := by
      change ((probabilitiesFromExp E).get q).Holds (softmaxValue z q)
      rw [← softmaxValue_shift z s]
      exact probabilitiesFromExp_sound
        (exponentialRowBounds_sound (shiftedLogitsBy_sound (readoutBounds_sound hW hF.1) k) he) q
    have hd := lossCotangentBounds_sound hp target
    have hsum : ∑ q, probabilitiesAt w x q = 1 := tokenSoftmax_sum _
    have hu := BoundVector.intersect_sound (readoutAdjointBounds_sound hW hd)
      (centeredReadoutAdjointBounds_sound hW hp target hsum)
    have hBase := normFrameAdjoint_sound hF hu
    dsimp only at h
    generalize hFit : refineTerminalAdjoint W T F E k terms halvings target = fit at h
    cases fit with
    | none =>
      simp only [Option.map_none, Option.getD_none, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl⟩ := h
      exact ⟨hBase, by simp, hd⟩
    | some bounds =>
      rcases bounds with ⟨Tight, Ref⟩
      simp only [Option.map_some, Option.getD_some, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl⟩ := h
      have hTight := refineTerminalAdjoint_sound hW hT hF he hFit
      refine ⟨BoundVector.intersect_sound hBase hTight.1, ?_, hd⟩
      intro U₀ hU₀
      cases hU₀
      exact hTight.2

def rowGradientBounds (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) (slot : Fin 9312) : Option (WeightBox pairs depth bits) :=
  let row := SiLU.operands slot
  let initial := BoundForwardDifference.start (inputBounds W row.1 row.2)
  (stackAdjointBoundsWithOutput gain (fun t i j => W (.inr (t, i, j)))
    (rowGradientFinish W terms halvings (SiLU.quotient row)) (List.ofFn id) initial).map
    fun (R, D) => assembleRowAdjointBounds row.1 row.2 R D

theorem rowGradientBounds_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {gain : DyadicBounds bits} {terms halvings : ℕ} {slot : Fin 9312} {B : WeightBox pairs depth bits}
    (hW : W.Encloses w) (hg : gain.Holds (residualGain depth))
    (h : rowGradientBounds W gain terms halvings slot = some B) :
    B.Encloses (rowGradient w (SiLU.operands slot).1 (SiLU.operands slot).2) := by
  let row := SiLU.operands slot
  let target := SiLU.quotient row
  let A : Fin depth → BoundMatrix pairs bits := fun t i j => W (.inr (t, i, j))
  let layers : List (Fin depth) := List.ofFn id
  let initial := BoundForwardDifference.start (inputBounds W row.1 row.2)
  let finish := rowGradientFinish W terms halvings target
  let result := stackAdjointBoundsWithOutput gain A finish layers initial
  change result.map _ = some B at h
  cases hr : result with
  | none => simp [hr] at h
  | some S =>
    rcases S with ⟨R, D⟩
    simp only [hr, Option.map_some, Option.some.injEq] at h
    subst B
    let f := fun x => rmsTangent x (readoutAdjoint (embedding w) (lossCotangent (probabilitiesAt w x) target))
    let w₀ := midpointWeights W
    let f₀ := fun c => rmsTangent c (readoutAdjoint (embedding w₀) (lossCotangent (probabilitiesAt w₀ c) target))
    let valid := fun x (P : Vector (DyadicBounds bits) 97) =>
      ∀ q, (P.get q).Holds (lossCotangent (probabilitiesAt w x) target q)
    have hFinish (T : BoundForwardDifference pairs bits) (F : NormFrame pairs bits) (x c : Channel pairs → ℝ)
        {U : BoundVector pairs bits} {V : Option (BoundAdjointReference pairs bits)} {P : Vector (DyadicBounds bits) 97}
        (hT : T.EnclosesAt x c) (hF : F.Encloses x) (hf : finish T F = some (U, V, P)) :
        U.Encloses (f x) ∧ (∀ U₀, V = some U₀ → U₀.Encloses (x - c) (f x) (f₀ c)) ∧ valid x P :=
      rowGradientFinish_sound hW hT hF hf
    have hBounds := stackAdjointBoundsWithOutput_sound hg (M := blockMatrix w)
      (fun t i j => hW (.inr (t, i, j))) hFinish layers (inputBounds_sound row.1 row.2 hW) hr
    have hLayers : layers.map (blockMatrix w) = List.ofFn (blockMatrix w) := by simp [layers]
    let x := tiedInput (embedding w) row.1 row.2
    let last := Scale.stack epsilon (residualGain depth) (layers.map (blockMatrix w)) x
    let d := lossCotangent (rowProbabilities w row.1 row.2) target
    have hP : probabilitiesAt w last = rowProbabilities w row.1 row.2 := by
      dsimp only [last]
      rw [hLayers]
      rfl
    have hD : ∀ q, (D.get q).Holds (d q) := by
      have hp := hBounds.2
      change (∀ q, (D.get q).Holds (lossCotangent (probabilitiesAt w last) target q)) at hp
      rw [hP] at hp
      exact hp
    let f' := fun v => rmsTangent v (readoutAdjoint (embedding w) d)
    have hEq : f last = f' last := by simp only [f, f', hP, d]
    have hReverse := stackAdjoint_finish_congr (residualGain depth) (blockMatrix w) f f' layers x hEq
    have hR := hBounds.1
    change R.Encloses (stackAdjoint (residualGain depth) (blockMatrix w) f layers x) last at hR
    rw [hReverse] at hR
    exact assembleRowAdjointBounds_sound row.1 row.2 hD (by
      simpa only [f', layers, x, last, hLayers] using hR)

end Transformer.Rotate90.CapriMini.Paired
