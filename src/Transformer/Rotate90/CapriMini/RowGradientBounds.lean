module

public import Transformer.Rotate90.CapriMini.CertifiedSoftmax
public import Transformer.Rotate90.CapriMini.ReadoutCenteredBounds
public import Transformer.Rotate90.CapriMini.StackAdjointBounds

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

/-- Propagate a supplied readout cotangent through the stack and tied input embeddings. -/
def rowAdjointBoundsFromReadout (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (a b : Token) (D : Vector (DyadicBounds bits) 97) (U : BoundVector pairs bits) :
    Option (WeightBox pairs depth bits) :=
  let finish := fun F : NormFrame pairs bits => normFrameAdjoint F U
  (stackAdjointBounds gain (fun t i j => W (.inr (t, i, j)))
    finish (List.ofFn id) (inputBounds W a b)).map fun r =>
      fun
      | .inl (q, i) =>
        ((r.last.value.get i).mul (D.get q)).add (inputAdjointBounds a b q r.input i)
      | .inr (t, i, j) => r.matrices t i j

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
    have hLast (i : Channel pairs) : (R.last.value.get i).Holds (hidden w a b i) := by
      simpa only [hidden, layers, List.map_ofFn, Function.comp_id] using hR.2.2.1 i
    intro k
    rcases k with ⟨q, i⟩ | ⟨t, i, j⟩
    · exact DyadicBounds.add_sound (DyadicBounds.mul_sound (hLast i) (hD q))
        (inputAdjointBounds_sound a b q hR.1 i)
    · exact hR.2.1 t i j

def rowAdjointBounds (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (a b : Token) (D : Vector (DyadicBounds bits) 97) : Option (WeightBox pairs depth bits) :=
  rowAdjointBoundsFromReadout W gain a b D (readoutAdjointBounds W D)

theorem rowAdjointBounds_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {gain : DyadicBounds bits} {D : Vector (DyadicBounds bits) 97} {d : Token → ℝ} (a b : Token)
    (hW : W.Encloses w) (hg : gain.Holds (residualGain depth)) (hD : ∀ q, (D.get q).Holds (d q))
    {B : WeightBox pairs depth bits} (h : rowAdjointBounds W gain a b D = some B) :
    B.Encloses (rowAdjoint w a b d) :=
  rowAdjointBoundsFromReadout_sound a b hW hg hD (readoutAdjointBounds_sound hW hD) h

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

def rowGradientBounds (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) (slot : Fin 9312) : Option (WeightBox pairs depth bits) :=
  let row := SiLU.operands slot
  (rowProbabilityBounds W gain row.1 row.2 terms halvings).bind fun P =>
    let target := SiLU.quotient row
    let D := lossCotangentBounds P target
    let U := (readoutAdjointBounds W D).intersect (centeredReadoutAdjointBounds W P target)
    rowAdjointBoundsFromReadout W gain row.1 row.2 D U

theorem rowGradientBounds_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {gain : DyadicBounds bits} {terms halvings : ℕ} {slot : Fin 9312} {B : WeightBox pairs depth bits}
    (hW : W.Encloses w) (hg : gain.Holds (residualGain depth))
    (h : rowGradientBounds W gain terms halvings slot = some B) :
    B.Encloses (rowGradient w (SiLU.operands slot).1 (SiLU.operands slot).2) := by
  let row := SiLU.operands slot
  unfold rowGradientBounds at h
  cases hp : rowProbabilityBounds W gain row.1 row.2 terms halvings with
  | none => simp [row, hp] at h
  | some P =>
    simp only [← show row = SiLU.operands slot from rfl, hp, Option.bind_some] at h
    let target := SiLU.quotient row
    have hP := rowProbabilityBounds_sound row.1 row.2 hW hg hp
    have hD := lossCotangentBounds_sound hP target
    have hU := BoundVector.intersect_sound (readoutAdjointBounds_sound hW hD)
      (centeredReadoutAdjointBounds_sound hW hP target (rowProbabilities_sum w row.1 row.2))
    exact rowAdjointBoundsFromReadout_sound row.1 row.2 hW hg hD hU h

end Transformer.Rotate90.CapriMini.Paired
