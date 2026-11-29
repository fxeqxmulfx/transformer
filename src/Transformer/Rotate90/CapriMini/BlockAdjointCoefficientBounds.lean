module

public import Transformer.Rotate90.CapriMini.BlockAdjointBounds
public import Transformer.Rotate90.CapriMini.BlockAdjointCoefficients
public import Transformer.Rotate90.CapriMini.CoefficientMatrixBounds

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
