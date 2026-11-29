module

public import Transformer.Rotate90.CapriMini.ForwardSecant

/-! # Finite differences of an RMSNorm adjoint

The projection transports a change in the incoming cotangent. A second
signed matrix accounts for the change in the normalized activation and its
root mean square.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Landscape.Neural Paired

variable {C : Type*} [Fintype C]

theorem rmsTangent_difference (x x₀ u u₀ : C → ℝ) (i : C) :
    let r := Real.sqrt (epsilon + meanSquare x)
    let r₀ := Real.sqrt (epsilon + meanSquare x₀)
    let y := rmsNorm epsilon x
    let y₀ := rmsNorm epsilon x₀
    let average := fun (a b : C → ℝ) => (∑ j, a j * b j) / Fintype.card C
    let dy := y - y₀
    let du := u - u₀
    rmsTangent x u i - rmsTangent x₀ u₀ i =
      (du i - y i * average y du - y i * average dy u₀ - dy i * average y₀ u₀ -
        (r - r₀) * rmsTangent x₀ u₀ i) / r := by
  dsimp only
  let r := Real.sqrt (epsilon + meanSquare x)
  let r₀ := Real.sqrt (epsilon + meanSquare x₀)
  let y := rmsNorm epsilon x
  let y₀ := rmsNorm epsilon x₀
  let average := fun (a b : C → ℝ) => (∑ j, a j * b j) / Fintype.card C
  let ref := rmsTangent x₀ u₀ i
  have he : 0 < epsilon := by norm_num [epsilon]
  have hr : r ≠ 0 := (Real.sqrt_pos.2 (rmsNorm_radicand_pos he x)).ne'
  have hr₀ : r₀ ≠ 0 := (Real.sqrt_pos.2 (rmsNorm_radicand_pos he x₀)).ne'
  have hRef : ref * r₀ = u₀ i - y₀ i * average y₀ u₀ := div_mul_cancel₀ _ hr₀
  have hCoupling : average y u = average y (u - u₀) + average (y - y₀) u₀ + average y₀ u₀ := by
    simp only [average, Pi.sub_apply, mul_sub, sub_mul, Finset.sum_sub_distrib]
    ring
  change (u i - y i * average y u) / r - ref =
    ((u i - u₀ i) - y i * average y (u - u₀) - y i * average (y - y₀) u₀ -
      (y i - y₀ i) * average y₀ u₀ - (r - r₀) * ref) / r
  apply mul_right_cancel₀ hr
  rw [sub_mul, div_mul_cancel₀ _ hr, div_mul_cancel₀ _ hr, hCoupling]
  nlinarith only [hRef]


theorem rmsRoot_difference (x c : C → ℝ) :
    Real.sqrt (epsilon + meanSquare x) - Real.sqrt (epsilon + meanSquare c) =
      ∑ j, rmsRootSlope epsilon x c j * (x j - c j) := by
  let r := Real.sqrt (epsilon + meanSquare x)
  let r₀ := Real.sqrt (epsilon + meanSquare c)
  have he : 0 < epsilon := by norm_num [epsilon]
  have hx := rmsNorm_radicand_pos he x
  have hc := rmsNorm_radicand_pos he c
  have hsq : (r - r₀) * (r + r₀) = meanSquare x - meanSquare c := by
    nlinarith only [Real.sq_sqrt hx.le, Real.sq_sqrt hc.le]
  have hpos : 0 < r + r₀ := add_pos (Real.sqrt_pos.2 hx) (Real.sqrt_pos.2 hc)
  simp only [rmsRootSlope]
  simp_rw [div_mul_eq_mul_div]
  rw [← Finset.sum_div, ← div_div]
  have hterm (j : C) : (x j + c j) * (x j - c j) = (x j) ^ 2 - (c j) ^ 2 := by ring
  simp_rw [hterm]
  rw [Finset.sum_sub_distrib, ← div_sub_div_same]
  exact (eq_div_iff hpos.ne').2 hsq

open Matrix

variable [DecidableEq C]

noncomputable def diagonalMinusOuter (d : ℝ) (y u : C → ℝ) : Matrix C C ℝ := fun i j =>
  (if i = j then d else 0) - y i * u j

theorem diagonalMinusOuter_mulVec (d : ℝ) (y u v : C → ℝ) (i : C) :
    (diagonalMinusOuter d y u).mulVec v i = d * v i - y i * ∑ j, u j * v j := by
  simp only [Matrix.mulVec, dotProduct, diagonalMinusOuter, sub_mul, Finset.sum_sub_distrib,
    ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, Finset.mul_sum, mul_assoc]

noncomputable def rmsAdjointProjection (x : C → ℝ) : Matrix C C ℝ :=
  let y := rmsNorm epsilon x
  diagonalMinusOuter 1 y (fun j => y j / Fintype.card C)

noncomputable def rmsAdjointStateMap (x c u₀ : C → ℝ) : Matrix C C ℝ :=
  let y := rmsNorm epsilon x
  let y₀ := rmsNorm epsilon c
  let mean := (∑ j, y₀ j * u₀ j) / Fintype.card C
  (diagonalMinusOuter (-mean) y (fun j => u₀ j / Fintype.card C)) * rmsSecant epsilon x c -
    Matrix.of (fun i j => rmsTangent c u₀ i * rmsRootSlope epsilon x c j)

theorem rmsTangent_transport (x c u u₀ : C → ℝ) (i : C) :
    rmsTangent x u i =
      rmsTangent c u₀ i + ((rmsAdjointProjection x).mulVec (u - u₀) i +
        (rmsAdjointStateMap x c u₀).mulVec (x - c) i) /
        Real.sqrt (epsilon + meanSquare x) := by
  have he : 0 < epsilon := by norm_num [epsilon]
  have h := rmsTangent_difference x c u u₀ i
  dsimp only at h
  rw [sub_eq_iff_eq_add] at h
  rw [h]
  simp only [rmsAdjointProjection, rmsAdjointStateMap, Matrix.sub_mulVec, Pi.sub_apply,
    diagonalMinusOuter_mulVec, one_mul, div_mul_eq_mul_div, ← Finset.sum_div]
  rw [← Matrix.mulVec_mulVec, ← rmsSecant_mulVec he x c, diagonalMinusOuter_mulVec]
  simp only [Pi.sub_apply, div_mul_eq_mul_div, ← Finset.sum_div]
  have hg : (Matrix.of fun j k => rmsTangent c u₀ j * rmsRootSlope epsilon x c k).mulVec (x - c) i =
      rmsTangent c u₀ i * (Real.sqrt (epsilon + meanSquare x) -
        Real.sqrt (epsilon + meanSquare c)) := by
    simp only [Matrix.mulVec, dotProduct, Matrix.of_apply, Pi.sub_apply, mul_assoc,
      ← Finset.mul_sum, ← rmsRoot_difference]
  rw [hg]
  have hComm (j : C) : u₀ j * (rmsNorm epsilon x j - rmsNorm epsilon c j) =
      (rmsNorm epsilon x j - rmsNorm epsilon c j) * u₀ j := mul_comm _ _
  simp_rw [hComm]
  ring

/-- Compose the hidden-state term with a signed map of the normalized activation. -/
theorem rmsTangent_transport_compose {V : Type*} [Fintype V] (x c u u₀ : C → ℝ)
    (A : Matrix C C ℝ) (table : V → C → ℝ)
    (h : u - u₀ = A.mulVec (rmsNorm epsilon x - rmsNorm epsilon c) + ∑ q, table q)
    (i : C) :
    let P := rmsAdjointProjection x
    let T := P * A * rmsSecant epsilon x c + rmsAdjointStateMap x c u₀
    rmsTangent x u i = rmsTangent c u₀ i +
      (T.mulVec (x - c) i + ∑ q, P.mulVec (table q) i) / Real.sqrt (epsilon + meanSquare x) := by
  have he : 0 < epsilon := by norm_num [epsilon]
  dsimp only
  rw [rmsTangent_transport x c u u₀ i, h, rmsSecant_mulVec he x c]
  simp only [Matrix.mulVec_add, Matrix.mulVec_sum, Matrix.mulVec_mulVec, Matrix.add_mulVec,
    Pi.add_apply, Finset.sum_apply, mul_assoc]
  ring

end Transformer.Rotate90.CapriMini
