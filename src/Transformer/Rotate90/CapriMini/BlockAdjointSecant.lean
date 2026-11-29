module

public import Transformer.Rotate90.CapriMini.RMSAdjointSecant
public import Transformer.Rotate90.CapriMini.BlockAdjoint

/-!
# Signed changes of a capri-mini residual block adjoint

The model uses the backward equations in `experiments/rotate90_analytic/src/stacks/program.rs`.
When the actual and reference preactivations have the same ReLU mask,
both RMSNorm projections can be composed before applying the changes
in the weights, activation, and upstream cotangent.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural Matrix

variable {pairs : ℕ+}

noncomputable def reluGateMatrix (gain : ℝ) (y : Channel pairs → ℝ) :
    Matrix (Channel pairs) (Channel pairs) ℝ :=
  Matrix.diagonal fun j => if 0 < y j then gain else 0

theorem reluGateMatrix_apply (gain : ℝ) (y u : Channel pairs → ℝ) (i : Channel pairs) :
    (reluGateMatrix gain y).mulVec u i = reluTangent (y i) (gain * u i) := by
  simp only [reluGateMatrix, Matrix.mulVec, dotProduct, Matrix.diagonal_apply, ite_mul,
    zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, reluTangent]

theorem rmsTangent_transport_vec (x c u u₀ : Channel pairs → ℝ) :
    rmsTangent x u - rmsTangent c u₀ =
      (Real.sqrt (epsilon + meanSquare x))⁻¹ •
        ((rmsAdjointProjection x).mulVec (u - u₀) + (rmsAdjointStateMap x c u₀).mulVec (x - c)) := by
  funext i
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Pi.add_apply]
  rw [rmsTangent_transport x c u u₀ i]
  ring

theorem dense_transpose_apply (A : Matrix (Channel pairs) (Channel pairs) ℝ)
    (x : Channel pairs → ℝ) : Aᵀ.mulVec x = dense A x := by
  funext j
  simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, dense]
  apply Finset.sum_congr rfl
  intro i _
  exact mul_comm _ _

theorem dense_input_difference (A A₀ : Matrix (Channel pairs) (Channel pairs) ℝ)
    (x x₀ : Channel pairs → ℝ) :
    dense A (rmsNorm epsilon x) - dense A₀ (rmsNorm epsilon x₀) =
      (Aᵀ * rmsSecant epsilon x x₀).mulVec (x - x₀) + (A - A₀)ᵀ.mulVec (rmsNorm epsilon x₀) := by
  have he : 0 < epsilon := by norm_num [epsilon]
  rw [← Matrix.mulVec_mulVec, ← rmsSecant_mulVec he, Matrix.mulVec_sub, Matrix.transpose_sub,
    Matrix.sub_mulVec]
  rw [sub_add_sub_cancel, dense_transpose_apply, dense_transpose_apply]

theorem blockAdjoint_pre_difference (gain : ℝ) (A A₀ : Matrix (Channel pairs) (Channel pairs) ℝ)
    (x x₀ u u₀ : Channel pairs → ℝ)
    (hGate : ∀ j, let pre := dense A (rmsNorm epsilon x)
      let pre₀ := dense A₀ (rmsNorm epsilon x₀)
      (0 < rmsNorm epsilon pre j) ↔ (0 < rmsNorm epsilon pre₀ j)) :
    let n₀ := rmsNorm epsilon x₀
    let pre := dense A (rmsNorm epsilon x)
    let pre₀ := dense A₀ n₀
    let y₀ := rmsNorm epsilon pre₀
    let mask₀ := (reluGateMatrix gain y₀).mulVec u₀
    let P := rmsAdjointProjection pre
    let Q := rmsAdjointStateMap pre pre₀ mask₀
    let U := P * reluGateMatrix gain y₀
    let X := Q * Aᵀ * rmsSecant epsilon x x₀
    (blockAdjoint gain A x u).preactivation - (blockAdjoint gain A₀ x₀ u₀).preactivation =
      (Real.sqrt (epsilon + meanSquare pre))⁻¹ •
        (U.mulVec (u - u₀) + X.mulVec (x - x₀) + Q.mulVec ((A - A₀)ᵀ.mulVec n₀)) := by
  dsimp only
  let n₀ := rmsNorm epsilon x₀
  let pre := dense A (rmsNorm epsilon x)
  let pre₀ := dense A₀ n₀
  let y₀ := rmsNorm epsilon pre₀
  let mask := fun j => reluTangent (rmsNorm epsilon pre j) (gain * u j)
  let mask₀ := fun j => reluTangent (y₀ j) (gain * u₀ j)
  have hm₀ : (reluGateMatrix gain y₀).mulVec u₀ = mask₀ := by
    funext j
    exact reluGateMatrix_apply gain y₀ u₀ j
  have hm : mask = (reluGateMatrix gain y₀).mulVec u := by
    funext j
    rw [reluGateMatrix_apply]
    have h : (0 < rmsNorm epsilon pre j) ↔ (0 < y₀ j) := hGate j
    by_cases hy : 0 < y₀ j
    · simp only [mask, reluTangent, hy, h.mpr hy, ite_true]
    · simp only [mask, reluTangent, hy, h.not.mpr hy, ite_false]
  change rmsTangent pre mask - rmsTangent pre₀ mask₀ = _
  rw [rmsTangent_transport_vec, hm, ← hm₀, ← Matrix.mulVec_sub, dense_input_difference A A₀ x x₀]
  simp only [Matrix.mulVec_add, Matrix.mulVec_mulVec, mul_assoc, add_assoc]
  rfl


theorem sharedMatrixOffset {C : Type*} [Fintype C] (P Q M : Matrix C C ℝ) (n p : C → ℝ) (i : C) :
    Q.mulVec (Mᵀ.mulVec n) i + P.mulVec (M.mulVec p) i =
      ∑ j, ∑ k, (Q i k * n j + P i j * p k) * M j k := by
  simp only [Matrix.mulVec, Matrix.transpose_apply, dotProduct, add_mul, Finset.sum_add_distrib]
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm (f := fun k j => Q i k * (M j k * n j))]
  congr 1 <;> apply Finset.sum_congr rfl <;> intro j _ <;> apply Finset.sum_congr rfl <;> intro k _ <;> ring

/-- The exact change at the input of one residual block. The existing
preactivation secant supplies the three terms of the change in dz. -/
theorem blockAdjoint_input_difference (gain : ℝ) (A A₀ : Matrix (Channel pairs) (Channel pairs) ℝ)
    (x x₀ u u₀ : Channel pairs → ℝ) (i : Channel pairs) :
    let dp := (blockAdjoint gain A x u).preactivation
    let dp₀ := (blockAdjoint gain A₀ x₀ u₀).preactivation
    let v₀ := u₀ + A₀.mulVec dp₀
    let P := rmsAdjointProjection x
    (blockAdjoint gain A x u).input i - (blockAdjoint gain A₀ x₀ u₀).input i =
      (P.mulVec (u - u₀) i + (P * A).mulVec (dp - dp₀) i +
        (P * (A - A₀)).mulVec dp₀ i + (rmsAdjointStateMap x x₀ v₀).mulVec (x - x₀) i) /
        Real.sqrt (epsilon + meanSquare x) := by
  dsimp only
  let dp := (blockAdjoint gain A x u).preactivation
  let dp₀ := (blockAdjoint gain A₀ x₀ u₀).preactivation
  let v := u + A.mulVec dp
  let v₀ := u₀ + A₀.mulVec dp₀
  let P := rmsAdjointProjection x
  have hV : v - v₀ = (u - u₀) + (A.mulVec (dp - dp₀)) + (A - A₀).mulVec dp₀ := by
    rw [Matrix.mulVec_sub, Matrix.sub_mulVec]
    funext j
    simp only [v, v₀, Pi.add_apply, Pi.sub_apply]
    ring
  have h := congrFun (rmsTangent_transport_vec x x₀ v v₀) i
  rw [hV] at h
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Pi.add_apply, Matrix.mulVec_add,
    Matrix.mulVec_mulVec] at h
  change rmsTangent x v i - rmsTangent x₀ v₀ i =
    (P.mulVec (u - u₀) i + (P * A).mulVec (dp - dp₀) i +
      (P * (A - A₀)).mulVec dp₀ i + (rmsAdjointStateMap x x₀ v₀).mulVec (x - x₀) i) /
      Real.sqrt (epsilon + meanSquare x)
  rw [h]
  ring

/-- Compose the input and preactivation changes before applying the upstream
cotangent and activation perturbations. -/
theorem blockAdjoint_input_compose (gain : ℝ) (A A₀ : Matrix (Channel pairs) (Channel pairs) ℝ)
    (x x₀ u u₀ : Channel pairs → ℝ)
    (hGate : ∀ j, let pre := dense A (rmsNorm epsilon x)
      let pre₀ := dense A₀ (rmsNorm epsilon x₀)
      (0 < rmsNorm epsilon pre j) ↔ (0 < rmsNorm epsilon pre₀ j)) (i : Channel pairs) :
    let n₀ := rmsNorm epsilon x₀
    let pre := dense A (rmsNorm epsilon x)
    let pre₀ := dense A₀ n₀
    let B := reluGateMatrix gain (rmsNorm epsilon pre₀)
    let Q := rmsAdjointStateMap pre pre₀ (B.mulVec u₀)
    let Z := rmsAdjointProjection pre * B
    let r := (Real.sqrt (epsilon + meanSquare pre))⁻¹
    let P := rmsAdjointProjection x
    let F := r • (P * A)
    let dp₀ := (blockAdjoint gain A₀ x₀ u₀).preactivation
    let S := rmsAdjointStateMap x x₀ (u₀ + A₀.mulVec dp₀)
    let U := P + F * Z
    let X := S + F * (Q * Aᵀ * rmsSecant epsilon x x₀)
    (blockAdjoint gain A x u).input i - (blockAdjoint gain A₀ x₀ u₀).input i =
      (U.mulVec (u - u₀) i + X.mulVec (x - x₀) i +
        ∑ j, ∑ k, ((F * Q) i k * n₀ j + P i j * dp₀ k) * (A - A₀) j k) /
          Real.sqrt (epsilon + meanSquare x) := by
  dsimp only
  rw [blockAdjoint_input_difference, blockAdjoint_pre_difference gain A A₀ x x₀ u u₀ hGate]
  rw [← sharedMatrixOffset]
  simp only [Matrix.mulVec_smul, Matrix.mulVec_add, Matrix.mulVec_mulVec, Matrix.add_mulVec,
    Matrix.smul_mul, Matrix.smul_mulVec, Pi.smul_apply, Pi.add_apply, smul_eq_mul, mul_assoc]
  ring

end Transformer.Rotate90.CapriMini.Paired
