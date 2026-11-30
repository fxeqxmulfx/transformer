module

public import Transformer.Rotate90.CapriMini.DifferenceMatrixBounds

/-! # Signed terms of a capri-mini activation difference -/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Matrix

variable {pairs : ℕ+} {bits : ℕ}

abbrev DifferenceTerm (pairs : ℕ+) := Matrix (Channel pairs) (Channel pairs) ℝ × (Channel pairs → ℝ)

abbrev BoundDifferenceTerm (pairs : ℕ+) (bits : ℕ) :=
  BlockCoefficientColumns pairs bits × BoundVector pairs bits

def BoundDifferenceTerm.Encloses (U : BoundDifferenceTerm pairs bits) (u : DifferenceTerm pairs) : Prop :=
  U.1.Encloses u.1 ∧ U.2.Encloses u.2

noncomputable def differenceSum (terms : List (DifferenceTerm pairs)) : Channel pairs → ℝ :=
  (terms.map fun t => t.1.mulVec t.2).sum

def differenceSumBounds (terms : List (BoundDifferenceTerm pairs bits)) : BoundVector pairs bits :=
  terms.foldr (fun t acc =>
    let value := t.1.applyForDifference t.2
    BoundVector.ofFn fun i => (value.get i).add (acc.get i)) (BoundVector.ofFn fun _ => .exact 0 bits)

theorem differenceSumBounds_sound {terms : List (BoundDifferenceTerm pairs bits)} {ts : List (DifferenceTerm pairs)}
    (h : List.Forall₂ BoundDifferenceTerm.Encloses terms ts) :
    (differenceSumBounds terms).Encloses (differenceSum ts) := by
  induction h with
  | nil =>
    intro i
    simpa only [differenceSum, differenceSumBounds, List.foldr_nil, List.map_nil, List.sum_nil,
      Pi.zero_apply, BoundVector.get_ofFn, Int.cast_zero] using DyadicBounds.exact_sound 0 bits
  | cons h₁ _ ih =>
    intro i
    simp only [differenceSumBounds, List.foldr_cons, BoundVector.get_ofFn, differenceSum,
      List.map_cons, List.sum_cons, Pi.add_apply]
    exact DyadicBounds.add_sound (BlockCoefficientColumns.applyForDifference_sound h₁.1 h₁.2 i) (ih i)

theorem transportTerms_sound {T : BlockCoefficientColumns pairs bits}
    {τ : Matrix (Channel pairs) (Channel pairs) ℝ} (hT : T.Encloses τ)
    {terms : List (BoundDifferenceTerm pairs bits)} {ts : List (DifferenceTerm pairs)}
    (h : List.Forall₂ BoundDifferenceTerm.Encloses terms ts) :
    List.Forall₂ BoundDifferenceTerm.Encloses (terms.map fun t => (T.mulForDifference t.1, t.2))
      (ts.map fun t => (τ * t.1, t.2)) := by
  induction h with
  | nil => exact .nil
  | cons h₁ _ ih => exact .cons ⟨BlockCoefficientColumns.mulForDifference_sound hT h₁.1, h₁.2⟩ ih

theorem differenceSum_transport (τ : Matrix (Channel pairs) (Channel pairs) ℝ)
    (ts : List (DifferenceTerm pairs)) :
    differenceSum (ts.map fun t => (τ * t.1, t.2)) = τ.mulVec (differenceSum ts) := by
  induction ts with
  | nil => simp [differenceSum]
  | cons t ts ih =>
    simp only [differenceSum, List.map_cons, List.sum_cons]
    change (τ * t.1).mulVec t.2 + differenceSum (ts.map fun t => (τ * t.1, t.2)) =
      τ.mulVec (t.1.mulVec t.2 + differenceSum ts)
    rw [ih, Matrix.mulVec_add, Matrix.mulVec_mulVec]

end Transformer.Rotate90.CapriMini.Paired
