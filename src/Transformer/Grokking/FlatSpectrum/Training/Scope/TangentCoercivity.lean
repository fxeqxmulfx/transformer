module

public import Transformer.Grokking.FlatSpectrum.ContractionDual
public import Transformer.Grokking.FlatSpectrum.OnesCertificate
public import Mathlib.Analysis.Real.Sqrt

/-!
# Observed error on additive row and column modes

Source: `review/flat_spectrum.md`, *From the observed block to every nonzero answer*.
A doubly stochastic observation certificate sees both additive modes.
Its centered contraction factor bounds the cross term between them.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training.Scope

open Finset Matrix

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- In the gauge where the column mode sums to zero, a contraction
factor `κ` of the centered observation matrix gives coercivity
`1-κ` on the additive row and column errors. -/
theorem weighted_additive_sq_ge_of_centered_contraction {Y : Matrix n n ℂ}
    (hreal : ∀ i j, ((Y i j).re : ℂ) = Y i j)
    (hrow : ∀ i, ∑ j, Y i j = 1) (hcol : ∀ j, ∑ i, Y i j = 1)
    {κ : ℝ} (hκ : 0 < κ) (hY : IsContraction ((κ : ℂ)⁻¹ • (Y - meanProj n)))
    (r c : n → ℂ) (hc : ∑ j, c j = 0) :
    (1 - κ) * ((∑ i, ‖r i‖ ^ 2) + ∑ j, ‖c j‖ ^ 2) ≤
      ∑ i, ∑ j, (Y i j).re * ‖r i + c j‖ ^ 2 := by
  let R : ℝ := ∑ i, ‖r i‖ ^ 2
  let C : ℝ := ∑ j, ‖c j‖ ^ 2
  let V : ℝ := ∑ i, ‖(Y *ᵥ c) i‖ ^ 2
  let A : ℝ := ∑ i, (star (r i) * (Y *ᵥ c) i).re
  have hR : 0 ≤ R := sum_nonneg fun _ _ => sq_nonneg _
  have hC : 0 ≤ C := sum_nonneg fun _ _ => sq_nonneg _
  have hV₀ : 0 ≤ V := sum_nonneg fun _ _ => sq_nonneg _
  have hQc (i : n) : (meanProj n *ᵥ c) i = 0 := by
    simp only [meanProj, mulVec, dotProduct, of_apply, ← mul_sum, hc, mul_zero]
  have hW := isContraction_iff_sum_norm_sq_le.mp hY c
  have hw (i : n) : ‖((((κ : ℂ)⁻¹ • (Y - meanProj n)) *ᵥ c) i)‖ ^ 2 =
      (κ ^ 2)⁻¹ * ‖(Y *ᵥ c) i‖ ^ 2 := by
    rw [smul_mulVec, Pi.smul_apply, smul_eq_mul, sub_mulVec, Pi.sub_apply, hQc, sub_zero,
      norm_mul, norm_inv, Complex.norm_real, Real.norm_of_nonneg hκ.le, mul_pow, inv_pow]
  simp only [hw, ← mul_sum] at hW
  have hV : V ≤ κ ^ 2 * C := (inv_mul_le_iff₀ (sq_pos_of_pos hκ)).mp hW
  have hA : |A| ≤ √R * √V := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    refine (sum_le_sum fun i _ => ?_).trans (Real.sum_mul_le_sqrt_mul_sqrt _ _ _)
    rw [← norm_star (r i), ← norm_mul]
    exact Complex.abs_re_le_norm _
  have hroot : √V ≤ κ * √C := calc
    _ ≤ √(κ ^ 2 * C) := Real.sqrt_le_sqrt hV
    _ = _ := by rw [Real.sqrt_mul (sq_nonneg κ), Real.sqrt_sq hκ.le]
  have hcross : -κ * (R + C) ≤ 2 * A := by
    have hprod := mul_le_mul_of_nonneg_left hroot (Real.sqrt_nonneg R)
    have hsum : 2 * (√R * √C) ≤ R + C := by
      nlinarith only [sq_nonneg (√R - √C), Real.sq_sqrt hR, Real.sq_sqrt hC]
    nlinarith only [hA, hprod, neg_abs_le A, mul_le_mul_of_nonneg_left hsum hκ.le]
  have hrowRe (i : n) : ∑ j, (Y i j).re = 1 := by
    rw [← Complex.re_sum, hrow, Complex.one_re]
  have hcolRe (j : n) : ∑ i, (Y i j).re = 1 := by
    rw [← Complex.re_sum, hcol, Complex.one_re]
  have expand (i j : n) : ‖r i + c j‖ ^ 2 =
      ‖r i‖ ^ 2 + ‖c j‖ ^ 2 + 2 * (star (r i) * c j).re := by
    rw [Complex.sq_norm, Complex.normSq_add, Complex.normSq_eq_norm_sq, Complex.normSq_eq_norm_sq]
    simp only [Complex.mul_re, Complex.star_def, Complex.conj_re, Complex.conj_im]
    ring
  have hrows : ∑ i, ∑ j, (Y i j).re * ‖r i‖ ^ 2 = R := by
    simp only [← sum_mul, hrowRe, one_mul, R]
  have hcols : ∑ i, ∑ j, (Y i j).re * ‖c j‖ ^ 2 = C := by
    rw [sum_comm]
    simp only [← sum_mul, hcolRe, one_mul, C]
  have hre (i : n) :
      ∑ j, (Y i j).re * (star (r i) * c j).re = (star (r i) * (Y *ᵥ c) i).re := by
    simp only [mulVec, dotProduct, mul_sum, Complex.re_sum]
    apply sum_congr rfl
    intro j _
    rw [← hreal i j]
    simp only [Complex.mul_re, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, zero_mul,
      sub_zero, add_zero]
    ring
  have hinner : ∑ i, ∑ j, (Y i j).re * (2 * (star (r i) * c j).re) = 2 * A := by
    have he (i j : n) : (Y i j).re * (2 * (star (r i) * c j).re) =
        2 * ((Y i j).re * (star (r i) * c j).re) := by ring
    simp only [he, ← mul_sum, hre, A]
  have hdecomp : ∑ i, ∑ j, (Y i j).re * ‖r i + c j‖ ^ 2 = R + C + 2 * A := by
    simp only [expand, mul_add, sum_add_distrib, hrows, hcols, hinner]
  rw [hdecomp]
  change (1 - κ) * (R + C) ≤ R + C + 2 * A
  linarith only [hcross]

example (r : Fin 2 → ℂ) :=
  weighted_additive_sq_ge_of_centered_contraction (Y := meanProj (Fin 2))
    (fun _ _ => by norm_num [meanProj]) sum_meanProj
    (fun _ => by simp [meanProj]) (κ := 1 / 2) (by norm_num)
    (by rw [sub_self, smul_zero]; exact isContraction_zero)
    r (fun _ => 0) (by simp)

end Transformer.Grokking.FlatSpectrum.Training.Scope
