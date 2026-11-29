module

public import Transformer.Rotate90.CapriMini.BlockAdjointBounds

/-!
# Residual-block adjoint as one signed linear map

Combining the skip and FFN paths before applying the upstream cotangent
retains cancellation between their coefficients. Each RMSNorm contributes
a rank-one projection in addition to its reciprocal RMS.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {C : Type*} [Fintype C]

private theorem denseAdjoint_rmsTangent (A : C → C → ℝ) (x u : C → ℝ) (i : C) :
    let y := rmsNorm epsilon x
    denseAdjoint A (rmsTangent x u) i =
      (∑ j, (A i j - (denseAdjoint A y i / Fintype.card C) * y j) * u j) /
        Real.sqrt (epsilon + meanSquare x) := by
  let y := rmsNorm epsilon x
  let r := Real.sqrt (epsilon + meanSquare x)
  let count : ℝ := Fintype.card C
  let proj := ∑ j, y j * u j
  change (∑ j, A i j * ((u j - y j * (proj / count)) / r)) =
    (∑ j, (A i j - (denseAdjoint A y i / count) * y j) * u j) / r
  simp_rw [← mul_div_assoc]
  rw [← Finset.sum_div]
  congr 1
  simp_rw [mul_sub, sub_mul, Finset.sum_sub_distrib]
  congr 1
  calc
    _ = (∑ j, A i j * y j) * (proj / count) := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro j _
      ring
    _ = (denseAdjoint A y i / count) * proj := by
      unfold denseAdjoint
      ring
    _ = _ := by
      dsimp only [proj]
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      ring

private theorem rmsTangent_matrix (x u : C → ℝ) (B : C → C → ℝ) (i : C) :
    let n := rmsNorm epsilon x
    rmsTangent x (fun k => ∑ j, B k j * u j) i =
      (Real.sqrt (epsilon + meanSquare x))⁻¹ *
        ∑ j, (B i j - n i * ((∑ k, n k * B k j) / Fintype.card C)) * u j := by
  let n := rmsNorm epsilon x
  let count : ℝ := Fintype.card C
  let r := Real.sqrt (epsilon + meanSquare x)
  have hsum : (∑ k, n k * ∑ j, B k j * u j) / count =
      ∑ j, ((∑ k, n k * B k j) / count) * u j := by
    simp_rw [Finset.mul_sum, ← mul_assoc]
    rw [Finset.sum_comm]
    simp_rw [← Finset.sum_mul]
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro j _
    ring
  change ((∑ j, B i j * u j) - n i * ((∑ k, n k * ∑ j, B k j * u j) / count)) / r =
    r⁻¹ * ∑ j, (B i j - n i * ((∑ k, n k * B k j) / count)) * u j
  rw [div_eq_mul_inv, mul_comm _ r⁻¹, hsum]
  congr 1
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro j _
  ring

variable [DecidableEq C]

/-- The skip and FFN adjoints before applying the input RMSNorm. -/
noncomputable def skipBranchCoeff (gain : ℝ) (A : C → C → ℝ) (y : C → ℝ) (inv : ℝ)
    (i j : C) : ℝ :=
  (if j = i then 1 else 0) + (reluTangent (y j) gain * inv) *
    (A i j - (denseAdjoint A y i / Fintype.card C) * y j)

private theorem skipBranchCoeff_apply (gain : ℝ) (A : C → C → ℝ) (pre u : C → ℝ) (i : C) :
    let y := rmsNorm epsilon pre
    let inv := (Real.sqrt (epsilon + meanSquare pre))⁻¹
    u i + denseAdjoint A (rmsTangent pre (fun j => reluTangent (y j) (gain * u j))) i =
      ∑ j, skipBranchCoeff gain A y inv i j * u j := by
  let y := rmsNorm epsilon pre
  let r := Real.sqrt (epsilon + meanSquare pre)
  dsimp only
  rw [denseAdjoint_rmsTangent]
  simp only [skipBranchCoeff, add_mul, Finset.sum_add_distrib, ite_mul, one_mul, zero_mul,
    Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  congr 1
  rw [Finset.sum_div]
  apply Finset.sum_congr rfl
  intro j _
  change (A i j - (denseAdjoint A y i / Fintype.card C) * y j) *
    reluTangent (y j) (gain * u j) / r =
      reluTangent (y j) gain * r⁻¹ *
        (A i j - (denseAdjoint A y i / Fintype.card C) * y j) * u j
  by_cases hj : 0 < y j
  · simp only [reluTangent, hj, ite_true, div_eq_mul_inv]
    ring
  · simp [reluTangent, hj]

theorem blockAdjoint_input_coeff {pairs : ℕ+} (gain : ℝ)
    (A : Channel pairs → Channel pairs → ℝ) (x u : Channel pairs → ℝ) (i : Channel pairs) :
    let n := rmsNorm epsilon x
    let pre := dense A n
    let y := rmsNorm epsilon pre
    let B := skipBranchCoeff gain A y (Real.sqrt (epsilon + meanSquare pre))⁻¹
    (blockAdjoint gain A x u).input i =
      (Real.sqrt (epsilon + meanSquare x))⁻¹ *
        ∑ j, (B i j - n i * ((∑ k, n k * B k j) / Fintype.card (Channel pairs))) * u j := by
  let n := rmsNorm epsilon x
  let pre := dense A n
  let y := rmsNorm epsilon pre
  let B := skipBranchCoeff gain A y (Real.sqrt (epsilon + meanSquare pre))⁻¹
  change rmsTangent x
    (fun k => u k + denseAdjoint A (rmsTangent pre (fun j => reluTangent (y j) (gain * u j))) k) i = _
  have h : (fun k => u k + denseAdjoint A (rmsTangent pre (fun j => reluTangent (y j) (gain * u j))) k) =
      (fun k => ∑ j, B k j * u j) := funext fun k => skipBranchCoeff_apply gain A pre u k
  rw [h]
  exact rmsTangent_matrix x u B i

variable {pairs : ℕ+} {bits : ℕ}

/-- Store each column so the two projections reuse the same coefficients. -/
abbrev BlockCoefficientColumns (pairs : ℕ+) (bits : ℕ) :=
  Vector (Vector (BoundVector pairs bits) 2) pairs

def BlockCoefficientColumns.get (B : BlockCoefficientColumns pairs bits) (i j : Channel pairs) :
    DyadicBounds bits :=
  ((Vector.get B j.1).get j.2).get i

/-- Assemble the signed skip and FFN coefficients before applying a cotangent. -/
def skipBranchCoeffBounds (gain : DyadicBounds bits) (A : BoundMatrix pairs bits)
    (F : NormFrame pairs bits) : BlockCoefficientColumns pairs bits :=
  let count := Fintype.card (Channel pairs)
  let proj := BoundVector.ofFn fun i => (DyadicBounds.sum fun j => (A i j).mul (F.value.get j)).divNat count
  let factor := BoundVector.ofFn fun j => (reluAdjointBounds (F.value.get j) gain).mul F.inverse
  Vector.ofFn fun p => Vector.ofFn fun c =>
    let j : Channel pairs := (p, c)
    BoundVector.ofFn fun i => (DyadicBounds.exact (if j = i then 1 else 0) bits).add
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
  simp only [skipBranchCoeffBounds, BlockCoefficientColumns.get, Vector.get_ofFn,
    BoundVector.get_ofFn, skipBranchCoeff, sub_eq_add_neg, Prod.mk.eta]
  exact DyadicBounds.add_sound hIdentity (DyadicBounds.mul_sound hFactor
    (DyadicBounds.add_sound (hA i j) (DyadicBounds.neg_sound (DyadicBounds.mul_sound hProj (hF.1 j)))))

/-- Compose the input RMSNorm projection with the skip and FFN matrix.
Each upstream coordinate appears once in the final dot product. -/
def blockInputCoeffBounds (gain : DyadicBounds bits) (A : BoundMatrix pairs bits)
    (F : BlockFrame pairs bits) (U : BoundVector pairs bits) : BoundVector pairs bits :=
  let B := skipBranchCoeffBounds gain A F.preNorm
  let count := Fintype.card (Channel pairs)
  let projected := BoundVector.ofFn fun j =>
    (DyadicBounds.sum fun k => (F.inputNorm.value.get k).mul (B.get k j)).divNat count
  BoundVector.ofFn fun i => F.inputNorm.inverse.mul (DyadicBounds.sum fun j =>
    ((B.get i j).add ((F.inputNorm.value.get i).mul (projected.get j)).neg).mul (U.get j))

theorem blockInputCoeffBounds_sound {gain : DyadicBounds bits} {A : BoundMatrix pairs bits}
    {F : BlockFrame pairs bits} {U : BoundVector pairs bits}
    {g : ℝ} {M : Channel pairs → Channel pairs → ℝ} {x u : Channel pairs → ℝ}
    (hG : gain.Holds g) (hA : A.Encloses M) (hF : F.Encloses M x) (hU : U.Encloses u) :
    (blockInputCoeffBounds gain A F U).Encloses (blockAdjoint g M x u).input := fun i => by
  let n := rmsNorm epsilon x
  let pre := dense M n
  let y := rmsNorm epsilon pre
  let B := skipBranchCoeff g M y (Real.sqrt (epsilon + meanSquare pre))⁻¹
  have hCount : 0 < Fintype.card (Channel pairs) := by positivity
  have hB (k j : Channel pairs) : ((skipBranchCoeffBounds gain A F.preNorm).get k j).Holds (B k j) :=
    skipBranchCoeffBounds_sound hG hA hF.2 k j
  rw [blockInputCoeffBounds, BoundVector.get_ofFn, blockAdjoint_input_coeff]
  apply DyadicBounds.mul_sound hF.1.2
  apply DyadicBounds.sum_sound
  intro j
  rw [BoundVector.get_ofFn, sub_eq_add_neg]
  have hProj := DyadicBounds.divNat_sound (DyadicBounds.sum_sound fun k =>
    DyadicBounds.mul_sound (hF.1.1 k) (hB k j)) hCount
  exact DyadicBounds.mul_sound (DyadicBounds.add_sound (hB i j)
    (DyadicBounds.neg_sound (DyadicBounds.mul_sound (hF.1.1 i) hProj))) (hU j)

/-- Intersect the two input estimates and retain the direct matrix cotangent. -/
def refinedBlockFrameAdjoint (gain : DyadicBounds bits) (A : BoundMatrix pairs bits)
    (F : BlockFrame pairs bits) (U : BoundVector pairs bits) : BoundBlockAdjoint pairs bits :=
  let direct := blockFrameAdjoint gain A F U
  let fused := blockInputCoeffBounds gain A F U
  { direct with input := BoundVector.ofFn fun i =>
    let d := direct.input.get i
    let c := fused.get i
    ⟨max d.lo c.lo, min d.hi c.hi⟩ }

theorem refinedBlockFrameAdjoint_sound {gain : DyadicBounds bits} {A : BoundMatrix pairs bits}
    {F : BlockFrame pairs bits} {U : BoundVector pairs bits}
    {g : ℝ} {M : Channel pairs → Channel pairs → ℝ} {x u : Channel pairs → ℝ}
    (hG : gain.Holds g) (hA : A.Encloses M) (hF : F.Encloses M x) (hU : U.Encloses u) :
    (refinedBlockFrameAdjoint gain A F U).Encloses (blockAdjoint g M x u) := by
  have hDirect := blockFrameAdjoint_sound hG hA hF hU
  have hFused := blockInputCoeffBounds_sound hG hA hF hU
  refine ⟨fun i => ?_, hDirect.2⟩
  simp only [refinedBlockFrameAdjoint, BoundVector.get_ofFn, DyadicBounds.Holds, Int.cast_max, Int.cast_min]
  exact ⟨max_le (hDirect.1 i).1 (hFused i).1, le_min (hDirect.1 i).2 (hFused i).2⟩

end Transformer.Rotate90.CapriMini.Paired
