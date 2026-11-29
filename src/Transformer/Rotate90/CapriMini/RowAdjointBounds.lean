module

public import Transformer.Rotate90.CapriMini.AdjointGradient
public import Transformer.Rotate90.CapriMini.StackAdjointBounds

/-!
# Enclose a capri-mini row adjoint for a supplied cotangent

The mask-92 block adjoints and the three writes into the tied table
are evaluated with outward rounding.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs depth : ℕ+} {bits : ℕ}

/-- One interval per actual trainable scalar. -/
abbrev WeightBox (pairs depth : ℕ+) (bits : ℕ) :=
  Coordinate pairs depth → DyadicBounds bits

def WeightBox.Encloses (W : WeightBox pairs depth bits) (w : Weights pairs depth) : Prop :=
  ∀ i, (W i).Holds (w i)

def inputAdjointBounds (a b q : Token) (U : BoundVector pairs bits) (i : Channel pairs) :
    DyadicBounds bits :=
  let zero := DyadicBounds.exact 0 bits
  let byNum := if q = a then U.get i else zero
  let byDen := if q = b then
    if i.2 = 0 then U.get (i.1, 1) else (U.get (i.1, 0)).neg else zero
  byNum.add byDen

theorem inputAdjointBounds_sound (a b q : Token) {U : BoundVector pairs bits}
    {u : Channel pairs → ℝ} (hU : U.Encloses u) (i : Channel pairs) :
    (inputAdjointBounds a b q U i).Holds (inputAdjoint a b q u i) := by
  have hzero : (DyadicBounds.exact 0 bits).Holds (0 : ℝ) := by
    simpa only [Int.cast_zero] using DyadicBounds.exact_sound 0 bits
  have ha : (if q = a then U.get i else DyadicBounds.exact 0 bits).Holds
      (if q = a then u i else 0) := by
    by_cases he : q = a <;> simp [he, hU i, hzero]
  have hb : (if q = b then
      if i.2 = 0 then U.get (i.1, 1) else (U.get (i.1, 0)).neg
      else DyadicBounds.exact 0 bits).Holds (if q = b then -rotate90 u i else 0) := by
    by_cases he : q = b
    · rw [ite_eq_left he, ite_eq_left he, rotate90]
      by_cases h : i.2 = 0
      · simpa only [h, ite_true, neg_neg] using hU (i.1, 1)
      · simpa only [h, ite_false] using DyadicBounds.neg_sound (hU (i.1, 0))
    · simpa only [he, ite_false] using hzero
  exact DyadicBounds.add_sound ha hb

def readoutAdjointBounds (W : WeightBox pairs depth bits) (D : Vector (DyadicBounds bits) 97) :
    BoundVector pairs bits :=
  BoundVector.ofFn fun i => .sum fun q => (embeddingBounds W q i).mul (D.get q)

theorem readoutAdjointBounds_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {D : Vector (DyadicBounds bits) 97} {d : Token → ℝ}
    (hW : W.Encloses w) (hD : ∀ q, (D.get q).Holds (d q)) :
    (readoutAdjointBounds W D).Encloses (readoutAdjoint (embedding w) d) := fun i => by
  rw [readoutAdjointBounds, BoundVector.get_ofFn]
  exact DyadicBounds.sum_sound fun q => DyadicBounds.mul_sound (hW (.inl (q, i))) (hD q)

def assembleRowAdjointBounds (a b : Token) (R : BoundStackAdjoint pairs bits (Fin depth))
    (D : Vector (DyadicBounds bits) 97) : WeightBox pairs depth bits
  | .inl (q, i) => ((R.last.value.get i).mul (D.get q)).add (inputAdjointBounds a b q R.input i)
  | .inr (t, i, j) => R.matrices t i j

theorem assembleRowAdjointBounds_sound {w : Weights pairs depth}
    {R : BoundStackAdjoint pairs bits (Fin depth)} {D : Vector (DyadicBounds bits) 97} {d : Token → ℝ}
    (a b : Token) (hD : ∀ q, (D.get q).Holds (d q))
    (hR : R.Encloses (stackAdjoint (residualGain depth) (blockMatrix w)
      (fun x => rmsTangent x (readoutAdjoint (embedding w) d)) (List.ofFn id) (tiedInput (embedding w) a b))
      (Scale.stack epsilon (residualGain depth) (List.ofFn (blockMatrix w)) (tiedInput (embedding w) a b))) :
    (assembleRowAdjointBounds a b R D).Encloses (rowAdjoint w a b d) := by
  intro k
  rcases k with ⟨q, i⟩ | ⟨t, i, j⟩
  · exact DyadicBounds.add_sound (DyadicBounds.mul_sound (hR.2.2.1 i) (hD q))
      (inputAdjointBounds_sound a b q hR.1 i)
  · exact hR.2.1 t i j

/-- Propagate a supplied readout cotangent through the stack and tied input embeddings. -/
def rowAdjointBoundsFromReadout (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (a b : Token) (D : Vector (DyadicBounds bits) 97) (U : BoundVector pairs bits) :
    Option (WeightBox pairs depth bits) :=
  let finish := fun F : NormFrame pairs bits => normFrameAdjoint F U
  (stackAdjointBounds gain (fun t i j => W (.inr (t, i, j)))
    finish (List.ofFn id) (inputBounds W a b)).map fun r => assembleRowAdjointBounds a b r D

private theorem rowAdjointBoundsFromReadout_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {gain : DyadicBounds bits} {D : Vector (DyadicBounds bits) 97} {d : Token → ℝ} {U : BoundVector pairs bits}
    (a b : Token)
    (hW : W.Encloses w) (hg : gain.Holds (residualGain depth)) (hD : ∀ q, (D.get q).Holds (d q))
    (hU : U.Encloses (readoutAdjoint (embedding w) d))
    {B : WeightBox pairs depth bits} (h : rowAdjointBoundsFromReadout W gain a b D U = some B) :
    B.Encloses (rowAdjoint w a b d) := by
  let finish := fun F : NormFrame pairs bits => normFrameAdjoint F U
  let A : Fin depth → BoundMatrix pairs bits := fun t i j => W (.inr (t, i, j))
  let finishReal := fun x => rmsTangent x (readoutAdjoint (embedding w) d)
  let layers : List (Fin depth) := List.ofFn id
  let result := stackAdjointBounds gain A finish layers (inputBounds W a b)
  change result.map _ = some B at h
  cases hr : result with
  | none => simp only [hr, Option.map_none] at h; cases h
  | some R =>
    rw [hr, Option.map_some, Option.some.injEq] at h
    subst B
    have hf (F : NormFrame pairs bits) (x : Channel pairs → ℝ) (hF : F.Encloses x) :
        (finish F).Encloses (finishReal x) :=
      normFrameAdjoint_sound hF hU
    have hR := stackAdjointBounds_sound hg (M := blockMatrix w)
      (fun t i j => hW (.inr (t, i, j))) hf layers (inputBounds_sound a b hW) hr
    exact assembleRowAdjointBounds_sound a b hD (by
      simpa only [layers, List.map_ofFn, Function.comp_id] using hR)

def rowAdjointBounds (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (a b : Token) (D : Vector (DyadicBounds bits) 97) : Option (WeightBox pairs depth bits) :=
  rowAdjointBoundsFromReadout W gain a b D (readoutAdjointBounds W D)

theorem rowAdjointBounds_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {gain : DyadicBounds bits} {D : Vector (DyadicBounds bits) 97} {d : Token → ℝ} (a b : Token)
    (hW : W.Encloses w) (hg : gain.Holds (residualGain depth)) (hD : ∀ q, (D.get q).Holds (d q))
    {B : WeightBox pairs depth bits} (h : rowAdjointBounds W gain a b D = some B) :
    B.Encloses (rowAdjoint w a b d) :=
  rowAdjointBoundsFromReadout_sound a b hW hg hD (readoutAdjointBounds_sound hW hD) h

end Transformer.Rotate90.CapriMini.Paired
