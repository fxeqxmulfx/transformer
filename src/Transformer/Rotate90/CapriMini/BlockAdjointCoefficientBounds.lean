module

public import Transformer.Rotate90.CapriMini.BlockAdjointBounds
public import Transformer.Rotate90.CapriMini.BlockAdjointCoefficients
public import Transformer.Rotate90.CapriMini.DotProductBounds

/-!
# Interval matrices for the residual-block adjoint

Combining the skip and FFN paths before applying the upstream cotangent
retains cancellation between their coefficients. Each RMSNorm contributes
a rank-one projection in addition to its reciprocal RMS.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs : ℕ+} {bits : ℕ}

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

/-- Compose two outward matrices with one rounding per entry. -/
def BlockCoefficientColumns.mul (A B : BlockCoefficientColumns pairs bits) :
    BlockCoefficientColumns pairs bits :=
  ofFn fun i j => DyadicBounds.dotBounds (A.get i) (fun k => B.get k j)

theorem BlockCoefficientColumns.mul_sound {A B : BlockCoefficientColumns pairs bits}
    {M N : Matrix (Channel pairs) (Channel pairs) ℝ} (hA : A.Encloses M) (hB : B.Encloses N) :
    (A.mul B).Encloses (M * N) := fun i j => by
  rw [mul, get_ofFn, Matrix.mul_apply]
  exact DyadicBounds.dotBounds_sound (hA i) (fun k => hB k j)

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

/-- Assemble the signed skip and FFN coefficients before applying a cotangent. -/
def skipBranchCoeffBounds (gain : DyadicBounds bits) (A : BoundMatrix pairs bits)
    (F : NormFrame pairs bits) : BlockCoefficientColumns pairs bits :=
  let count := Fintype.card (Channel pairs)
  let proj := BoundVector.ofFn fun i => (DyadicBounds.sum fun j => (A i j).mul (F.value.get j)).divNat count
  let factor := BoundVector.ofFn fun j => (reluAdjointBounds (F.value.get j) gain).mul F.inverse
  BlockCoefficientColumns.ofFn fun i j => (DyadicBounds.exact (if j = i then 1 else 0) bits).add
    ((factor.get j).mul ((A i j).add ((proj.get i).mul (F.value.get j)).neg))

theorem skipBranchCoeffBounds_sound {gain : DyadicBounds bits} {A : BoundMatrix pairs bits}
    {F : NormFrame pairs bits} {g : ℝ} {M : Channel pairs → Channel pairs → ℝ}
    {pre : Channel pairs → ℝ} (hG : gain.Holds g) (hA : A.Encloses M) (hF : F.Encloses pre)
    (i j : Channel pairs) :
    ((skipBranchCoeffBounds gain A F).get i j).Holds
      (skipBranchCoeff g M (rmsNorm epsilon pre) (Real.sqrt (epsilon + meanSquare pre))⁻¹ i j) := by
  have hCount : 0 < Fintype.card (Channel pairs) := by positivity
  have hProj := DyadicBounds.divNat_sound
    (DyadicBounds.sum_sound fun k => DyadicBounds.mul_sound (hA i k) (hF.1 k)) hCount
  have hFactor := DyadicBounds.mul_sound (reluAdjointBounds_sound (hF.1 j) hG) hF.2
  have hIdentity : (DyadicBounds.exact (if j = i then 1 else 0) bits).Holds
      (if j = i then (1 : ℝ) else 0) := by
    split
    · simpa only [ite_true, *, Int.cast_one] using DyadicBounds.exact_sound 1 bits
    · simpa only [ite_false, *, Int.cast_zero] using DyadicBounds.exact_sound 0 bits
  simp only [skipBranchCoeffBounds, BlockCoefficientColumns.get_ofFn,
    BoundVector.get_ofFn, skipBranchCoeff, sub_eq_add_neg]
  exact DyadicBounds.add_sound hIdentity (DyadicBounds.mul_sound hFactor
    (DyadicBounds.add_sound (hA i j) (DyadicBounds.neg_sound (DyadicBounds.mul_sound hProj (hF.1 j)))))

/-- Compose the input RMSNorm projection with the skip and FFN matrix. -/
def blockInputProjectionBounds (gain : DyadicBounds bits) (A : BoundMatrix pairs bits)
    (F : BlockFrame pairs bits) : BlockCoefficientColumns pairs bits :=
  let B := skipBranchCoeffBounds gain A F.preNorm
  let count := Fintype.card (Channel pairs)
  let projected := BoundVector.ofFn fun j =>
    (DyadicBounds.sum fun k => (F.inputNorm.value.get k).mul (B.get k j)).divNat count
  BlockCoefficientColumns.ofFn fun i j =>
    (B.get i j).add ((F.inputNorm.value.get i).mul (projected.get j)).neg

theorem blockInputProjectionBounds_sound {gain : DyadicBounds bits} {A : BoundMatrix pairs bits}
    {F : BlockFrame pairs bits} {g : ℝ} {M : Channel pairs → Channel pairs → ℝ}
    {x : Channel pairs → ℝ} (hG : gain.Holds g) (hA : A.Encloses M) (hF : F.Encloses M x) :
    (blockInputProjectionBounds gain A F).Encloses (blockInputProjection g M x) := fun i j => by
  let n := rmsNorm epsilon x
  let pre := dense M n
  let y := rmsNorm epsilon pre
  let B := skipBranchCoeff g M y (Real.sqrt (epsilon + meanSquare pre))⁻¹
  have hCount : 0 < Fintype.card (Channel pairs) := by positivity
  have hB (k j : Channel pairs) : ((skipBranchCoeffBounds gain A F.preNorm).get k j).Holds (B k j) :=
    skipBranchCoeffBounds_sound hG hA hF.2 k j
  simp only [blockInputProjectionBounds, BlockCoefficientColumns.get_ofFn, BoundVector.get_ofFn,
    blockInputProjection, sub_eq_add_neg]
  have hProj := DyadicBounds.divNat_sound (DyadicBounds.sum_sound fun k =>
    DyadicBounds.mul_sound (hF.1.1 k) (hB k j)) hCount
  exact DyadicBounds.add_sound (hB i j)
    (DyadicBounds.neg_sound (DyadicBounds.mul_sound (hF.1.1 i) hProj))

/-- Apply the projected block coefficients and the common input RMS reciprocal. -/
def blockInputCoeffBounds (gain : DyadicBounds bits) (A : BoundMatrix pairs bits)
    (F : BlockFrame pairs bits) (U : BoundVector pairs bits) : BoundVector pairs bits :=
  (blockInputProjectionBounds gain A F).scaledApply F.inputNorm.inverse U

theorem blockInputCoeffBounds_sound {gain : DyadicBounds bits} {A : BoundMatrix pairs bits}
    {F : BlockFrame pairs bits} {U : BoundVector pairs bits}
    {g : ℝ} {M : Channel pairs → Channel pairs → ℝ} {x u : Channel pairs → ℝ}
    (hG : gain.Holds g) (hA : A.Encloses M) (hF : F.Encloses M x) (hU : U.Encloses u) :
    (blockInputCoeffBounds gain A F U).Encloses (blockAdjoint g M x u).input := fun i => by
  rw [blockAdjoint_input_mulVec]
  exact BlockCoefficientColumns.scaledApply_sound
    (blockInputProjectionBounds_sound hG hA hF) hF.1.2 hU i

/-- Intersect enclosures of the same cotangent, coordinate by coordinate. -/
def BoundVector.intersect (A B : BoundVector pairs bits) : BoundVector pairs bits :=
  BoundVector.ofFn fun i =>
    let a := A.get i
    let b := B.get i
    ⟨max a.lo b.lo, min a.hi b.hi⟩

theorem BoundVector.intersect_sound {A B : BoundVector pairs bits} {x : Channel pairs → ℝ}
    (hA : A.Encloses x) (hB : B.Encloses x) : (A.intersect B).Encloses x := fun i => by
  simp only [intersect, get_ofFn, DyadicBounds.Holds, Int.cast_max, Int.cast_min]
  exact ⟨max_le (hA i).1 (hB i).1, le_min (hA i).2 (hB i).2⟩

/-- Intersect the two input estimates and retain the direct matrix cotangent. -/
def refinedBlockFrameAdjoint (gain : DyadicBounds bits) (A : BoundMatrix pairs bits)
    (F : BlockFrame pairs bits) (U : BoundVector pairs bits) : BoundBlockAdjoint pairs bits :=
  let direct := blockFrameAdjoint gain A F U
  let fused := blockInputCoeffBounds gain A F U
  { direct with input := direct.input.intersect fused }

theorem refinedBlockFrameAdjoint_sound {gain : DyadicBounds bits} {A : BoundMatrix pairs bits}
    {F : BlockFrame pairs bits} {U : BoundVector pairs bits}
    {g : ℝ} {M : Channel pairs → Channel pairs → ℝ} {x u : Channel pairs → ℝ}
    (hG : gain.Holds g) (hA : A.Encloses M) (hF : F.Encloses M x) (hU : U.Encloses u) :
    (refinedBlockFrameAdjoint gain A F U).Encloses (blockAdjoint g M x u) := by
  have hDirect := blockFrameAdjoint_sound hG hA hF hU
  have hFused := blockInputCoeffBounds_sound hG hA hF hU
  exact ⟨BoundVector.intersect_sound hDirect.1 hFused, hDirect.2⟩

end Transformer.Rotate90.CapriMini.Paired
