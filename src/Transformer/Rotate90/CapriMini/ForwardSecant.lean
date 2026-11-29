module

public import Transformer.Rotate90.CapriMini.RMSBounds
public import Mathlib.Data.Matrix.Mul

/-!
# Finite differences through a capri-mini residual block

A signed secant matrix propagates the input difference. A second
linear term transports the direct change of the dense weights.
The identities use the mask-92 forward equations in Scale.block.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini
open Landscape.Neural Matrix
variable {C : Type*} [Fintype C] [DecidableEq C]

noncomputable def rmsRootSlope (eps : ℝ) (x c : C → ℝ) (j : C) : ℝ :=
  (x j + c j) / (Fintype.card C *
    (Real.sqrt (eps + meanSquare x) + Real.sqrt (eps + meanSquare c)))

noncomputable def rmsSecant (eps : ℝ) (x c : C → ℝ) : Matrix C C ℝ := fun i j =>
  let r := Real.sqrt (eps + meanSquare x)
  ((if i = j then 1 else 0) - rmsNorm eps c i * rmsRootSlope eps x c j) / r

theorem rmsSecant_mulVec {eps : ℝ} (he : 0 < eps) (x c : C → ℝ) :
    rmsNorm eps x - rmsNorm eps c = (rmsSecant eps x c).mulVec (x - c) := by
  funext i
  rw [Pi.sub_apply, rmsNorm_centered he x c i, add_sub_cancel_left]
  let r := Real.sqrt (eps + meanSquare x)
  let r₀ := Real.sqrt (eps + meanSquare c)
  let gain := fun j => (x j + c j) / ((Fintype.card C : ℝ) * (r + r₀))
  let center := rmsNorm eps c i
  change ((1 - center * gain i) * (x i - c i) -
    center * ∑ j ∈ Finset.univ.erase i, gain j * (x j - c j)) / r =
    ∑ j, (((if i = j then 1 else 0) - center * gain j) / r) * (x j - c j)
  simp_rw [div_mul_eq_mul_div]
  rw [← Finset.sum_div]
  congr 1
  rw [← Finset.sum_erase_add Finset.univ _ (Finset.mem_univ i), ite_eq_left rfl]
  have hOff (j : C) (hj : j ∈ Finset.univ.erase i) :
      ((if i = j then 1 else 0) - center * gain j) * (x j - c j) =
        -center * (gain j * (x j - c j)) := by
    rw [ite_eq_right (Finset.ne_of_mem_erase hj).symm]
    ring
  rw [Finset.sum_congr rfl hOff, ← Finset.mul_sum]
  ring

noncomputable def reluSecant (a b : ℝ) : ℝ :=
  if a = b then if 0 < b then 1 else 0 else (max 0 a - max 0 b) / (a - b)

theorem reluSecant_mul (a b : ℝ) :
    reluSecant a b * (a - b) = max 0 a - max 0 b := by
  by_cases h : a = b
  · simp [h]
  · rw [reluSecant, ite_eq_right h, div_mul_cancel₀ _ (sub_ne_zero.mpr h)]



theorem reluSecant_of_pos {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : reluSecant a b = 1 := by
  by_cases h : a = b
  · simp only [reluSecant, h, ite_true, ite_eq_left hb]
  · simp only [reluSecant, ite_eq_right h, max_eq_right ha.le, max_eq_right hb.le]
    exact div_self (sub_ne_zero.mpr h)

theorem reluSecant_of_nonpos {a b : ℝ} (ha : a ≤ 0) (hb : b ≤ 0) : reluSecant a b = 0 := by
  by_cases h : a = b
  · simp only [reluSecant, h, ite_true, ite_eq_right (not_lt.mpr hb)]
  · simp only [reluSecant, ite_eq_right h, max_eq_left ha, max_eq_left hb, sub_self, zero_div]

private theorem reluSecant_symm (a b : ℝ) : reluSecant a b = reluSecant b a := by
  by_cases h : a = b
  · rw [h]
  · rw [reluSecant, reluSecant, ite_eq_right h, ite_eq_right (Ne.symm h)]
    rw [show b - a = -(a - b) by ring, show max 0 b - max 0 a = -(max 0 a - max 0 b) by ring]
    rw [neg_div_neg_eq]

theorem reluSecant_mem (a b : ℝ) : 0 ≤ reluSecant a b ∧ reluSecant a b ≤ 1 := by
  have hOrder (a b : ℝ) (h : b < a) : 0 ≤ reluSecant a b ∧ reluSecant a b ≤ 1 := by
    have hd := sub_pos.mpr h
    rw [reluSecant, ite_eq_right (ne_of_gt h)]
    refine ⟨div_nonneg (sub_nonneg.mpr (max_le_max_left 0 h.le)) hd.le, ?_⟩
    rw [div_le_iff₀ hd, one_mul]
    by_cases ha : 0 ≤ a
    · rw [max_eq_right ha]
      exact sub_le_sub_left (le_max_right 0 b) a
    · rw [max_eq_left (le_of_not_ge ha), max_eq_left (h.le.trans (le_of_not_ge ha)), sub_self]
      exact hd.le
  rcases lt_trichotomy a b with h | h | h
  · rw [reluSecant_symm]
    exact hOrder b a h
  · subst b
    rw [reluSecant, ite_eq_left rfl]
    split <;> norm_num
  · exact hOrder a b h

noncomputable def branchSecant (eps gain : ℝ) (p p₀ : C → ℝ) : Matrix C C ℝ :=
  fun i j => gain * reluSecant (rmsNorm eps p i) (rmsNorm eps p₀ i) * rmsSecant eps p p₀ i j

theorem branchSecant_mulVec {eps : ℝ} (he : 0 < eps) (gain : ℝ) (p p₀ : C → ℝ) (i : C) :
    (branchSecant eps gain p p₀).mulVec (p - p₀) i =
      gain * (max 0 (rmsNorm eps p i) - max 0 (rmsNorm eps p₀ i)) := by
  calc
    _ = gain * reluSecant (rmsNorm eps p i) (rmsNorm eps p₀ i) * (rmsSecant eps p p₀).mulVec (p - p₀) i := by
      simp only [Matrix.mulVec, dotProduct, branchSecant, mul_assoc, Finset.mul_sum]
    _ = _ := by
      rw [← rmsSecant_mulVec he p p₀, Pi.sub_apply, mul_assoc, reluSecant_mul]

omit [DecidableEq C] in
private theorem mulVec_dense_transpose (A : Matrix C C ℝ) (n : C → ℝ) :
    Aᵀ.mulVec n = dense A n := by
  funext i
  exact Finset.sum_congr rfl fun j _ => mul_comm (A j i) (n j)

theorem block_secant {eps : ℝ} (he : 0 < eps) (gain : ℝ) (A A₀ : Matrix C C ℝ) (x x₀ : C → ℝ) :
    let n₀ := rmsNorm eps x₀
    let p := dense A (rmsNorm eps x)
    let p₀ := dense A₀ n₀
    let R := rmsSecant eps x x₀
    let B := branchSecant eps gain p p₀
    Scale.block eps gain A x - Scale.block eps gain A₀ x₀ =
      ((1 + B * Aᵀ) * R).mulVec (x - x₀) + B.mulVec ((Aᵀ - A₀ᵀ).mulVec n₀) := by
  dsimp only
  let n := rmsNorm eps x
  let n₀ := rmsNorm eps x₀
  let p := dense A n
  let p₀ := dense A₀ n₀
  let R := rmsSecant eps x x₀
  let B := branchSecant eps gain p p₀
  change Scale.block eps gain A x - Scale.block eps gain A₀ x₀ =
    ((1 + B * Aᵀ) * R).mulVec (x - x₀) + B.mulVec ((Aᵀ - A₀ᵀ).mulVec n₀)
  have hDense : Aᵀ.mulVec (n - n₀) + (Aᵀ - A₀ᵀ).mulVec n₀ = p - p₀ := by
    rw [Matrix.mulVec_sub, Matrix.sub_mulVec, ← add_sub_assoc, sub_add_cancel, mulVec_dense_transpose,
      mulVec_dense_transpose]
  simp only [← Matrix.mulVec_mulVec, Matrix.add_mulVec, Matrix.one_mulVec]
  rw [← rmsSecant_mulVec he x x₀, add_assoc, ← Matrix.mulVec_add, hDense]
  funext i
  simp only [Pi.add_apply, Pi.sub_apply, B, branchSecant_mulVec he, Scale.block, Scale.branch, p, p₀, n, n₀]
  ring
end Transformer.Rotate90.CapriMini
