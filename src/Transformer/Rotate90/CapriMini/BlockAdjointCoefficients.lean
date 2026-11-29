module

public import Transformer.Rotate90.CapriMini.BlockAdjoint
public import Mathlib.Data.Matrix.Mul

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

/-- The signed input adjoint matrix with the input RMS reciprocal factored out. -/
noncomputable def blockInputProjection {pairs : ℕ+} (gain : ℝ)
    (A : Channel pairs → Channel pairs → ℝ) (x : Channel pairs → ℝ) :
    Matrix (Channel pairs) (Channel pairs) ℝ :=
  let n := rmsNorm epsilon x
  let pre := dense A n
  let y := rmsNorm epsilon pre
  let B := skipBranchCoeff gain A y (Real.sqrt (epsilon + meanSquare pre))⁻¹
  fun i j => B i j - n i * ((∑ k, n k * B k j) / Fintype.card (Channel pairs))

theorem blockAdjoint_input_mulVec {pairs : ℕ+} (gain : ℝ)
    (A : Channel pairs → Channel pairs → ℝ) (x u : Channel pairs → ℝ) (i : Channel pairs) :
    (blockAdjoint gain A x u).input i = (Real.sqrt (epsilon + meanSquare x))⁻¹ *
      ((blockInputProjection gain A x).mulVec u) i :=
  blockAdjoint_input_coeff gain A x u i

end Transformer.Rotate90.CapriMini.Paired
