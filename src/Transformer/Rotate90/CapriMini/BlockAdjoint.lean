module

public import Transformer.Rotate90.CapriMini.RMSBounds

/-!
# The adjoint of a mask-92 residual block

The source is the FFN and residual backward kernel in
experiments/rotate90_analytic/src/stacks/program.rs. The matrix
cotangent is the outer product of the normalized block input and the
cotangent at the dense output. The theorem pairs it with the exact
tangent used by the real training recurrence.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs : ℕ+}

/-- Apply a transposed dense map to a cotangent. -/
noncomputable def denseAdjoint {C H : Type*} [Fintype H]
    (A : C → H → ℝ) (dy : H → ℝ) (i : C) : ℝ :=
  ∑ j, A i j * dy j

theorem denseAdjoint_pair {C H : Type*} [Fintype C] [Fintype H]
    (A : C → H → ℝ) (x : C → ℝ) (y : H → ℝ) :
    (∑ j, dense A x j * y j) = ∑ i, x i * denseAdjoint A y i := by
  simp only [dense, denseAdjoint, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- The input cotangent and two factors of the matrix cotangent. -/
structure BlockAdjoint (C : Type*) where
  input : C → ℝ
  normalized : C → ℝ
  preactivation : C → ℝ

/-- Differentiate the pre-ReLU RMSNorm and the skip and FFN paths
before applying the shared input RMSNorm adjoint. -/
noncomputable def blockAdjoint (gain : ℝ) (A : Channel pairs → Channel pairs → ℝ)
    (x upstream : Channel pairs → ℝ) : BlockAdjoint (Channel pairs) :=
  let n := rmsNorm epsilon x
  let pre := dense A n
  let y := rmsNorm epsilon pre
  let dz := rmsTangent pre (fun i => reluTangent (y i) (gain * upstream i))
  let dn := fun i => upstream i + denseAdjoint A dz i
  ⟨rmsTangent x dn, n, dz⟩

private theorem reluTangent_pair (x u v gain : ℝ) :
    (gain * reluTangent x u) * v = u * reluTangent x (gain * v) := by
  by_cases h : 0 < x
  · simp only [reluTangent, h, ite_true]
    ring
  · simp [reluTangent, h]

theorem blockAdjoint_pair (gain : ℝ) (A dA : Channel pairs → Channel pairs → ℝ)
    (x dx upstream : Channel pairs → ℝ) :
    let b := blockAdjoint gain A x upstream
    (∑ j, blockTangent gain A dA x dx j * upstream j) =
      (∑ i, dx i * b.input i) +
        ∑ i, ∑ j, dA i j * (b.normalized i * b.preactivation j) := by
  let n := rmsNorm epsilon x
  let dn := rmsTangent x dx
  let pre := dense A n
  let y := rmsNorm epsilon pre
  let dpre := fun j => dense A dn j + dense dA n j
  let masked := fun j => reluTangent (y j) (gain * upstream j)
  let dz := rmsTangent pre masked
  have hmatrix :
      (∑ i, n i * denseAdjoint dA dz i) =
        ∑ i, ∑ j, dA i j * (n i * dz j) := by
    simp only [denseAdjoint, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    ring
  calc
    _ = (∑ j, dn j * upstream j) +
        ∑ j, rmsTangent pre dpre j * masked j := by
      simp only [blockTangent, add_mul, Finset.sum_add_distrib, reluTangent_pair, dn, masked, y, pre,
        dpre, n]
    _ = (∑ i, dn i * upstream i) + ∑ j, dpre j * dz j := by
      rw [rmsTangent_selfAdjoint pre dpre masked]
    _ = (∑ i, dn i * (upstream i + denseAdjoint A dz i)) +
        ∑ i, ∑ j, dA i j * (n i * dz j) := by
      simp only [dpre, add_mul, Finset.sum_add_distrib, denseAdjoint_pair, hmatrix, mul_add, add_assoc]
    _ = _ := by
      rw [rmsTangent_selfAdjoint x dx (fun i => upstream i + denseAdjoint A dz i)]
      rfl

end Transformer.Rotate90.CapriMini.Paired
