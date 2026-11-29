module

public import Transformer.Rotate90.CapriMini.CertifiedSoftmax
public import Transformer.Rotate90.CapriMini.ReadoutCenteredBounds
public import Transformer.Rotate90.CapriMini.RowAdjointBounds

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

def lossCotangentBounds (P : Vector (DyadicBounds bits) 97) (target : Token) :
    Vector (DyadicBounds bits) 97 :=
  Vector.ofFn fun q => (P.get q).add (.exact (if q = target then -1 else 0) bits)

theorem lossCotangentBounds_sound {P : Vector (DyadicBounds bits) 97} {p : Token → ℝ}
    (hp : ∀ q, (P.get q).Holds (p q)) (target q : Token) :
    ((lossCotangentBounds P target).get q).Holds (lossCotangent p target q) := by
  rw [lossCotangentBounds, Vector.get_ofFn, lossCotangent, sub_eq_add_neg]
  apply DyadicBounds.add_sound (hp q)
  split
  · simpa using DyadicBounds.exact_sound (-1) bits
  · simpa using DyadicBounds.exact_sound 0 bits

def rowGradientFinish (W : WeightBox pairs depth bits) (terms halvings : ℕ) (target : Token)
    (F : NormFrame pairs bits) : Option (BoundVector pairs bits × Vector (DyadicBounds bits) 97) :=
  (shiftedSoftmaxBounds (readoutBounds W F.value) terms halvings).map fun P =>
    let D := lossCotangentBounds P target
    let U := (readoutAdjointBounds W D).intersect (centeredReadoutAdjointBounds W P target)
    (normFrameAdjoint F U, D)

private noncomputable def probabilitiesAt (w : Weights pairs depth) (x : Channel pairs → ℝ)
    (q : Token) : ℝ :=
  let z := tiedReadout (embedding w) (rmsNorm epsilon x)
  Real.exp (z q) / ∑ j, Real.exp (z j)

private theorem rowGradientFinish_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {terms halvings : ℕ} {target : Token} {F : NormFrame pairs bits} {x : Channel pairs → ℝ}
    {U : BoundVector pairs bits} {D : Vector (DyadicBounds bits) 97}
    (hW : W.Encloses w) (hF : F.Encloses x) (h : rowGradientFinish W terms halvings target F = some (U, D)) :
    let d := lossCotangent (probabilitiesAt w x) target
    U.Encloses (rmsTangent x (readoutAdjoint (embedding w) d)) ∧ ∀ q, (D.get q).Holds (d q) := by
  unfold rowGradientFinish at h
  cases hP : shiftedSoftmaxBounds (readoutBounds W F.value) terms halvings with
  | none => simp [hP] at h
  | some P =>
    simp only [hP, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    have hp : ∀ q, (P.get q).Holds (probabilitiesAt w x q) :=
      shiftedSoftmaxBounds_sound (readoutBounds_sound hW hF.1) hP
    have hd := lossCotangentBounds_sound hp target
    have hsum : ∑ q, probabilitiesAt w x q = 1 := tokenSoftmax_sum _
    have hu := BoundVector.intersect_sound (readoutAdjointBounds_sound hW hd)
      (centeredReadoutAdjointBounds_sound hW hp target hsum)
    exact ⟨normFrameAdjoint_sound hF hu, hd⟩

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
    have hFinish (F : NormFrame pairs bits) (x : Channel pairs → ℝ)
        {U : BoundVector pairs bits} {P : Vector (DyadicBounds bits) 97}
        (hF : F.Encloses x) (hf : finish F = some (U, P)) : U.Encloses (f x) ∧ valid x P :=
      rowGradientFinish_sound hW hF hf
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
