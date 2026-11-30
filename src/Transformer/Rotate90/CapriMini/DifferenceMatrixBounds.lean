module

public import Transformer.Rotate90.CapriMini.CoefficientMatrixBounds
public import Transformer.Rotate90.CapriMini.ExpFastBounds
public import Transformer.Rotate90.CapriMini.MixedDotProductBounds

/-!
# Coarser coefficient matrices for signed differences

Transport matrices multiply enclosed offsets from a reference. The
coefficients can use a coarser grid while the offsets and the reference
values remain on the full grid.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

variable {pairs : ℕ+} {bits small : ℕ}

/-- Coefficients of retained weight terms use a smaller grid than their offsets. -/
def weightOffsetCoefficientBits (bits : ℕ) : ℕ := min 28 bits

private theorem dyadicCast_sound {a b : ℕ} (h : a = b) {X : DyadicBounds a} {x : ℝ}
    (hx : X.Holds x) : (cast (congrArg (fun q : ℕ => DyadicBounds q) h) X).Holds x := by
  subst b
  exact hx

def trimDyadicBounds (A : DyadicBounds bits) (h : small ≤ bits) : DyadicBounds small :=
  let value : DyadicBounds (small + (bits - small)) :=
    cast (congrArg (fun q : ℕ => DyadicBounds q) (Nat.add_sub_of_le h).symm) A
  value.trimPrecision

theorem trimDyadicBounds_sound {A : DyadicBounds bits} {a : ℝ} (h : small ≤ bits) (hA : A.Holds a) :
    (trimDyadicBounds A h).Holds a :=
  DyadicBounds.trimPrecision_sound (dyadicCast_sound (Nat.add_sub_of_le h).symm hA)

def BlockCoefficientColumns.trim (A : BlockCoefficientColumns pairs bits) (h : small ≤ bits) :
    BlockCoefficientColumns pairs small :=
  .ofFn fun i j => trimDyadicBounds (A.get i j) h

theorem BlockCoefficientColumns.trim_sound {A : BlockCoefficientColumns pairs bits}
    {M : Matrix (Channel pairs) (Channel pairs) ℝ} (h : small ≤ bits) (hA : A.Encloses M) :
    (A.trim h).Encloses M := fun i j => by
  rw [trim, get_ofFn]
  exact trimDyadicBounds_sound h (hA i j)

def BlockCoefficientColumns.pad (A : BlockCoefficientColumns pairs small) (h : small ≤ bits) :
    BlockCoefficientColumns pairs bits :=
  .ofFn fun i j => cast (congrArg (fun q : ℕ => DyadicBounds q) (Nat.add_sub_of_le h))
    ((A.get i j).padPrecision (bits - small))

theorem BlockCoefficientColumns.pad_sound {A : BlockCoefficientColumns pairs small}
    {M : Matrix (Channel pairs) (Channel pairs) ℝ} (h : small ≤ bits) (hA : A.Encloses M) :
    (A.pad h).Encloses M := fun i j => by
  rw [pad, get_ofFn]
  exact dyadicCast_sound (Nat.add_sub_of_le h) (DyadicBounds.padPrecision_sound (hA i j) _)

/-- Compose two coefficients that will be applied to the same small
source offset. The coarse product is padded back for the full-grid
difference calculation. -/
def BlockCoefficientColumns.mulForDifference (A B : BlockCoefficientColumns pairs bits) :
    BlockCoefficientColumns pairs bits :=
  if h : 4096 ≤ bits then
    let leBits : 96 ≤ bits := (by decide : 96 ≤ 4096).trans h
    ((A.trim leBits).mul (B.trim leBits)).pad leBits
  else
    A.mul B

theorem BlockCoefficientColumns.mulForDifference_sound
    {A B : BlockCoefficientColumns pairs bits}
    {M N : Matrix (Channel pairs) (Channel pairs) ℝ} (hA : A.Encloses M) (hB : B.Encloses N) :
    (A.mulForDifference B).Encloses (M * N) := by
  unfold mulForDifference
  split
  · rename_i h
    let leBits : 96 ≤ bits := (by decide : 96 ≤ 4096).trans h
    exact pad_sound leBits (mul_sound (trim_sound leBits hA) (trim_sound leBits hB))
  · exact mul_sound hA hB

def BoundVector.trim (A : BoundVector pairs bits) (h : small ≤ bits) : BoundVector pairs small :=
  .ofFn fun i => trimDyadicBounds (A.get i) h

theorem BoundVector.trim_sound {A : BoundVector pairs bits} {a : Channel pairs → ℝ}
    (h : small ≤ bits) (hA : A.Encloses a) : (A.trim h).Encloses a := fun i => by
  rw [trim, get_ofFn]
  exact trimDyadicBounds_sound h (hA i)

def scaleColumns (s : DyadicBounds bits) (P : BlockCoefficientColumns pairs bits) :
    BlockCoefficientColumns pairs bits := .ofFn fun i j => s.mul (P.get i j)

theorem scaleColumns_sound {s : DyadicBounds bits} {P : BlockCoefficientColumns pairs bits}
    {r : ℝ} {p : Matrix (Channel pairs) (Channel pairs) ℝ} (hs : s.Holds r) (hP : P.Encloses p) :
    (scaleColumns s P).Encloses (r • p) := fun i j => by
  simp only [scaleColumns, BlockCoefficientColumns.get_ofFn, Matrix.smul_apply, smul_eq_mul]
  exact DyadicBounds.mul_sound hs (hP i j)

/-- Only the coefficients are trimmed. Round the result on the
original grid of the enclosed differences. -/
def BlockCoefficientColumns.applyForDifference (A : BlockCoefficientColumns pairs bits)
    (U : BoundVector pairs bits) : BoundVector pairs bits :=
  if h : 4096 ≤ bits then
    let leBits : 96 ≤ bits := (by decide : 96 ≤ 4096).trans h
    let coefficients := A.trim leBits
    .ofFn fun i => DyadicBounds.mixedDotBounds (coefficients.get i) U.get
  else
    A.applyBounds U

theorem BlockCoefficientColumns.applyForDifference_sound {A : BlockCoefficientColumns pairs bits}
    {U : BoundVector pairs bits} {M : Matrix (Channel pairs) (Channel pairs) ℝ}
    {u : Channel pairs → ℝ} (hA : A.Encloses M) (hU : U.Encloses u) :
    (A.applyForDifference U).Encloses (M.mulVec u) := by
  unfold applyForDifference
  split
  · rename_i h
    let leBits : 96 ≤ bits := (by decide : 96 ≤ 4096).trans h
    have hCoarse := trim_sound leBits hA
    intro i
    rw [BoundVector.get_ofFn]
    exact DyadicBounds.mixedDotBounds_sound (hCoarse i) hU
  · exact applyBounds_sound hA hU

end Transformer.Rotate90.CapriMini.Paired
