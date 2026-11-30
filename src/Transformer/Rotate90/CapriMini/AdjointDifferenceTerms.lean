module

public import Transformer.Rotate90.CapriMini.ForwardDifferenceTerms

/-! # Bound two signed uses of the same forward difference -/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Matrix

variable {pairs : ℕ+} {bits small : ℕ}

/-- Apply two signed maps to each forward perturbation, combining their
coefficients before multiplying by its source intervals. Cache the
composed maps while evaluating all matrix entries. -/
def combinedDifferenceBoundsOnGrid (P Q : BlockCoefficientColumns pairs small)
    (A B : BoundVector pairs small)
    (terms : List (BlockCoefficientColumns pairs small × BoundVector pairs bits)) :
    BlockCoefficientColumns pairs bits :=
  let maps := terms.map fun (M, source) => (P.mul M, Q.mul M, source)
  .ofFn fun i j => maps.foldr (fun (pm, qm, source) total =>
    total.add (DyadicBounds.mixedDotBounds (fun k =>
      ((A.get i).mul (pm.get j k)).add ((B.get j).mul (qm.get i k))) source.get)) (.exact 0 bits)

private theorem combinedDifferenceTerm_sound {P Q : BlockCoefficientColumns pairs small}
    {A B : BoundVector pairs small} {source : BoundVector pairs bits} {p q : Matrix (Channel pairs) (Channel pairs) ℝ}
    {a b s : Channel pairs → ℝ} (hP : P.Encloses p) (hQ : Q.Encloses q)
    (hA : A.Encloses a) (hB : B.Encloses b) (hS : source.Encloses s) (i j : Channel pairs) :
    (DyadicBounds.mixedDotBounds (fun k => ((A.get i).mul (P.get j k)).add
      ((B.get j).mul (Q.get i k))) source.get).Holds
      (a i * p.mulVec s j + b j * q.mulVec s i) := by
  have hd := DyadicBounds.mixedDotBounds_sound (fun k =>
    DyadicBounds.add_sound (DyadicBounds.mul_sound (hA i) (hP j k))
      (DyadicBounds.mul_sound (hB j) (hQ i k))) hS
  simpa only [Matrix.mulVec, dotProduct, add_mul, Finset.sum_add_distrib,
    Finset.mul_sum, mul_assoc] using hd

theorem combinedDifferenceBoundsOnGrid_sound {P Q : BlockCoefficientColumns pairs small}
    {A B : BoundVector pairs small} {terms : List (BlockCoefficientColumns pairs small × BoundVector pairs bits)}
    {p q : Matrix (Channel pairs) (Channel pairs) ℝ} {a b : Channel pairs → ℝ}
    {ts : List (DifferenceTerm pairs)} (hP : P.Encloses p) (hQ : Q.Encloses q)
    (hA : A.Encloses a) (hB : B.Encloses b)
    (hTerms : List.Forall₂ (fun t v => t.1.Encloses v.1 ∧ t.2.Encloses v.2) terms ts)
    (i j : Channel pairs) : ((combinedDifferenceBoundsOnGrid P Q A B terms).get i j).Holds
      (a i * p.mulVec (differenceSum ts) j + b j * q.mulVec (differenceSum ts) i) := by
  induction hTerms with
  | nil =>
    simpa only [combinedDifferenceBoundsOnGrid, BlockCoefficientColumns.get_ofFn, differenceSum,
      List.map_nil, List.foldr_nil, List.sum_nil,
      Matrix.mulVec_zero, Pi.zero_apply, mul_zero, zero_add, Int.cast_zero] using DyadicBounds.exact_sound 0 bits
  | @cons term t terms ts hTerm _ ih =>
    have h := DyadicBounds.add_sound ih (combinedDifferenceTerm_sound
        (BlockCoefficientColumns.mul_sound hP hTerm.1) (BlockCoefficientColumns.mul_sound hQ hTerm.1)
        hA hB hTerm.2 i j)
    simp only [combinedDifferenceBoundsOnGrid, BlockCoefficientColumns.get_ofFn, differenceSum,
      List.map_cons, List.foldr_cons, List.sum_cons,
      Matrix.mulVec_add, Matrix.mulVec_mulVec, Pi.add_apply, mul_add] at h ⊢
    convert h using 1
    ring

/-- Both factors of each coefficient product can be coarser because
the products are applied only to source differences. -/
def combinedDifferenceBounds (P Q : BlockCoefficientColumns pairs bits)
    (A B : BoundVector pairs bits) (terms : List (BoundDifferenceTerm pairs bits)) :
    BlockCoefficientColumns pairs bits :=
  if h : 4096 ≤ bits then
    let leBits : 96 ≤ bits := (by decide : 96 ≤ 4096).trans h
    combinedDifferenceBoundsOnGrid (P.trim leBits) (Q.trim leBits) (A.trim leBits) (B.trim leBits)
      (terms.map fun t => (t.1.trim leBits, t.2))
  else
    combinedDifferenceBoundsOnGrid P Q A B terms

theorem combinedDifferenceBounds_sound {P Q : BlockCoefficientColumns pairs bits}
    {A B : BoundVector pairs bits} {terms : List (BoundDifferenceTerm pairs bits)}
    {p q : Matrix (Channel pairs) (Channel pairs) ℝ} {a b : Channel pairs → ℝ}
    {ts : List (DifferenceTerm pairs)} (hP : P.Encloses p) (hQ : Q.Encloses q)
    (hA : A.Encloses a) (hB : B.Encloses b) (hTerms : List.Forall₂ BoundDifferenceTerm.Encloses terms ts)
    (i j : Channel pairs) : ((combinedDifferenceBounds P Q A B terms).get i j).Holds
      (a i * p.mulVec (differenceSum ts) j + b j * q.mulVec (differenceSum ts) i) := by
  unfold combinedDifferenceBounds
  split
  · rename_i h
    let leBits : 96 ≤ bits := (by decide : 96 ≤ 4096).trans h
    have hTrim : List.Forall₂ (fun t v => t.1.Encloses v.1 ∧ t.2.Encloses v.2)
        (terms.map fun t => (t.1.trim leBits, t.2)) ts := by
      induction hTerms with
      | nil => exact .nil
      | cons hTerm _ ih =>
        exact .cons ⟨BlockCoefficientColumns.trim_sound leBits hTerm.1, hTerm.2⟩ ih
    exact combinedDifferenceBoundsOnGrid_sound
      (BlockCoefficientColumns.trim_sound leBits hP) (BlockCoefficientColumns.trim_sound leBits hQ)
      (BoundVector.trim_sound leBits hA) (BoundVector.trim_sound leBits hB) hTrim i j
  · exact combinedDifferenceBoundsOnGrid_sound hP hQ hA hB hTerms i j

end Transformer.Rotate90.CapriMini.Paired
