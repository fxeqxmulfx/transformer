module

public import Transformer.Rotate90.CapriMini.NormalizationBounds
public import Mathlib.Data.Matrix.Mul

/-!
# Signed dyadic matrices on the capri-mini channels

Cache coefficient columns and round each dot product once.
These matrices carry forward differences and backward cotangents.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

variable {pairs : ℕ+} {bits : ℕ}

def midpointMatrixBounds (A : BoundMatrix pairs bits) : BoundMatrix pairs bits :=
  fun i j => .point (((A i j).lo + (A i j).hi) / 2) bits

noncomputable def midpointMatrix (A : BoundMatrix pairs bits) :
    Matrix (Channel pairs) (Channel pairs) ℝ :=
  fun i j => ((((A i j).lo + (A i j).hi) / 2 : ℤ) : ℝ) / (DyadicBounds.scaleAt bits : ℝ)

theorem midpointMatrixBounds_sound (A : BoundMatrix pairs bits) :
    (midpointMatrixBounds A).Encloses (midpointMatrix A) := fun i j =>
  DyadicBounds.point_sound (((A i j).lo + (A i j).hi) / 2)

/-- Store each column so the two projections reuse the same coefficients. -/
abbrev BlockCoefficientColumns (pairs : ℕ+) (bits : ℕ) :=
  Vector (Vector (BoundVector pairs bits) 2) pairs

def BlockCoefficientColumns.get (B : BlockCoefficientColumns pairs bits) (i j : Channel pairs) :
    DyadicBounds bits :=
  ((Vector.get B j.1).get j.2).get i

def BlockCoefficientColumns.ofFn (f : BoundMatrix pairs bits) : BlockCoefficientColumns pairs bits :=
  Vector.ofFn fun p => Vector.ofFn fun c => BoundVector.ofFn fun i => f i (p, c)

@[simp] theorem BlockCoefficientColumns.get_ofFn (f : BoundMatrix pairs bits) (i j : Channel pairs) :
    (ofFn f).get i j = f i j := by
  simp [get, ofFn]

def BlockCoefficientColumns.Encloses (B : BlockCoefficientColumns pairs bits)
    (M : Matrix (Channel pairs) (Channel pairs) ℝ) : Prop :=
  ∀ i j, (B.get i j).Holds (M i j)

def BlockCoefficientColumns.identity (pairs : ℕ+) (bits : ℕ) : BlockCoefficientColumns pairs bits :=
  ofFn fun i j => .exact (if i = j then 1 else 0) bits

theorem BlockCoefficientColumns.identity_sound (pairs : ℕ+) (bits : ℕ) :
    (identity pairs bits).Encloses 1 := by
  intro i j
  by_cases h : i = j
  · simpa [identity, Matrix.one_apply, h] using DyadicBounds.exact_sound 1 bits
  · simpa [identity, Matrix.one_apply, h] using DyadicBounds.exact_sound 0 bits

def BlockCoefficientColumns.add (A B : BlockCoefficientColumns pairs bits) : BlockCoefficientColumns pairs bits :=
  ofFn fun i j => (A.get i j).add (B.get i j)

theorem BlockCoefficientColumns.add_sound {A B : BlockCoefficientColumns pairs bits}
    {M N : Matrix (Channel pairs) (Channel pairs) ℝ} (hA : A.Encloses M) (hB : B.Encloses N) :
    (A.add B).Encloses (M + N) := fun i j => by
  rw [add, get_ofFn, Matrix.add_apply]
  exact DyadicBounds.add_sound (hA i j) (hB i j)

/-- Compose two outward matrices with one rounding per entry. -/
def BlockCoefficientColumns.mul (A B : BlockCoefficientColumns pairs bits) :
    BlockCoefficientColumns pairs bits :=
  ofFn fun i j => DyadicBounds.dotBounds (A.get i) (fun k => B.get k j)

theorem BlockCoefficientColumns.mul_sound {A B : BlockCoefficientColumns pairs bits}
    {M N : Matrix (Channel pairs) (Channel pairs) ℝ} (hA : A.Encloses M) (hB : B.Encloses N) :
    (A.mul B).Encloses (M * N) := fun i j => by
  rw [mul, get_ofFn, Matrix.mul_apply]
  exact DyadicBounds.dotBounds_sound (hA i) (fun k => hB k j)

def BlockCoefficientColumns.applyBounds (B : BlockCoefficientColumns pairs bits)
    (U : BoundVector pairs bits) : BoundVector pairs bits :=
  BoundVector.ofFn fun i => DyadicBounds.dotBounds (B.get i) U.get

theorem BlockCoefficientColumns.applyBounds_sound {B : BlockCoefficientColumns pairs bits}
    {U : BoundVector pairs bits} {M : Matrix (Channel pairs) (Channel pairs) ℝ}
    {u : Channel pairs → ℝ} (hB : B.Encloses M) (hU : U.Encloses u) :
    (B.applyBounds U).Encloses (M.mulVec u) := fun i => by
  rw [applyBounds, BoundVector.get_ofFn]
  exact DyadicBounds.dotBounds_sound (hB i) hU

/-- Apply a signed coefficient matrix, with its common scale outside the dot product. -/
def BlockCoefficientColumns.scaledApply (B : BlockCoefficientColumns pairs bits)
    (scale : DyadicBounds bits) (U : BoundVector pairs bits) : BoundVector pairs bits :=
  BoundVector.ofFn fun i => scale.mul (DyadicBounds.dotBounds (B.get i) U.get)

theorem BlockCoefficientColumns.scaledApply_sound {B : BlockCoefficientColumns pairs bits}
    {scale : DyadicBounds bits} {U : BoundVector pairs bits}
    {M : Matrix (Channel pairs) (Channel pairs) ℝ} {r : ℝ} {u : Channel pairs → ℝ}
    (hB : B.Encloses M) (hr : scale.Holds r) (hU : U.Encloses u) :
    (B.scaledApply scale U).Encloses (fun i => r * (M.mulVec u) i) := fun i => by
  rw [scaledApply, BoundVector.get_ofFn]
  exact DyadicBounds.mul_sound hr (DyadicBounds.dotBounds_sound (hB i) hU)

end Transformer.Rotate90.CapriMini.Paired
