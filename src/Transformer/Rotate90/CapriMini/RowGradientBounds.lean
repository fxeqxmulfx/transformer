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

def rowGradientFinish (W : WeightBox pairs depth bits) (terms halvings : ℕ) (target : Token)
    (T : BoundForwardDifference pairs bits) (F : NormFrame pairs bits) :
    Option (BoundVector pairs bits × Vector (DyadicBounds bits) 97) :=
  let Z := readoutBounds W F.value
  let k := logitShift (Vector.ofFn Z)
  (exponentialRowBounds (shiftedLogitsBy Z k) terms halvings).map fun E =>
    let P := probabilitiesFromExp E
    let D := lossCotangentBounds P target
    let U := (readoutAdjointBounds W D).intersect (centeredReadoutAdjointBounds W P target)
    let base := normFrameAdjoint F U
    let refined := refineTerminalAdjoint W T F E k terms halvings target
    ((refined.map (base.intersect ·)).getD base, D)

private noncomputable def probabilitiesAt (w : Weights pairs depth) (x : Channel pairs → ℝ)
    (q : Token) : ℝ :=
  let z := tiedReadout (embedding w) (rmsNorm epsilon x)
  Real.exp (z q) / ∑ j, Real.exp (z j)

private theorem rowGradientFinish_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {terms halvings : ℕ} {target : Token} {T : BoundForwardDifference pairs bits}
    {F : NormFrame pairs bits} {x : Channel pairs → ℝ}
    {U : BoundVector pairs bits} {D : Vector (DyadicBounds bits) 97}
    (hW : W.Encloses w) (hT : T.Encloses x) (hF : F.Encloses x)
    (h : rowGradientFinish W terms halvings target T F = some (U, D)) :
    let d := lossCotangent (probabilitiesAt w x) target
    U.Encloses (rmsTangent x (readoutAdjoint (embedding w) d)) ∧ ∀ q, (D.get q).Holds (d q) := by
  let Z := readoutBounds W F.value
  let k := logitShift (Vector.ofFn Z)
  cases he : exponentialRowBounds (shiftedLogitsBy Z k) terms halvings with
  | none => simp [rowGradientFinish, Z, k, he] at h
  | some E =>
    simp [rowGradientFinish, Z, k, he] at h
    obtain ⟨rfl, rfl⟩ := h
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
    refine ⟨?_, hd⟩
    cases hr : refineTerminalAdjoint W T F E k terms halvings target with
    | none =>
      rw [Option.map_none, Option.getD_none]
      exact hBase
    | some V =>
      have hV := refineTerminalAdjoint_sound hW hT hF he hr
      simpa only [hr, Option.map_some, Option.getD_some] using BoundVector.intersect_sound hBase hV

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
    let valid := fun x (P : Vector (DyadicBounds bits) 97) =>
      ∀ q, (P.get q).Holds (lossCotangent (probabilitiesAt w x) target q)
    have hFinish (T : BoundForwardDifference pairs bits) (F : NormFrame pairs bits) (x : Channel pairs → ℝ)
        {U : BoundVector pairs bits} {P : Vector (DyadicBounds bits) 97}
        (hT : T.Encloses x) (hF : F.Encloses x) (hf : finish T F = some (U, P)) :
        U.Encloses (f x) ∧ valid x P :=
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
