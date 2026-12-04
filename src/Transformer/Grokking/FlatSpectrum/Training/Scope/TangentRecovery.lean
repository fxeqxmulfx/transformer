module

public import Transformer.Grokking.FlatSpectrum.Training.Scope.TangentCoercivity
public import Transformer.Grokking.FlatSpectrum.Training.SquaredLoss
public import Transformer.Grokking.FlatSpectrum.Training.Margin
public import Transformer.Grokking.FlatSpectrum.NuclearBounds

/-!
# Entrywise recovery from a flat observation certificate

Source: `review/flat_spectrum.md`, *From the observed block to every nonzero answer*.
The certificate bounds both additive modes from their observed fitting
error, once the normal component is bounded. Combining the two estimates
gives a pointwise error on every cell.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training.Scope

open Finset Matrix

variable {n : Type*} [Fintype n] [DecidableEq n] [Nonempty n]

omit [Nonempty n] [DecidableEq n] in
private theorem frobeniusSq_sub_le_of_bounds {X Y : Matrix n n ℂ} {ρ ν : ℝ}
    (hρ : 0 ≤ ρ) (hν : 0 ≤ ν) (hX : frobeniusSq X ≤ ρ ^ 2) (hY : frobeniusSq Y ≤ ν ^ 2) :
    frobeniusSq (X - Y) ≤ (ρ + ν) ^ 2 := by
  have hpair : |pairing X Y| ≤ ρ * ν := by
    apply abs_pairing_le (mul_nonneg hρ hν)
    rw [mul_pow]
    exact mul_le_mul hX hY (frobeniusSq_nonneg _) (sq_nonneg _)
  rw [frobeniusSq_sub]
  nlinarith only [hX, hY, (abs_le.mp hpair).1]

/-- On an observed mask supporting a doubly stochastic certificate
with entries at most `1/d`, centered contraction factor `κ`, and
masked error at most `ρ`, a normal bound `ν` yields a uniform
pointwise bound `ν + √(2/(d (1-κ))) (ρ+ν)`. -/
theorem norm_entry_le_of_masked_error_and_normal
    {Ω : Set (n × n)} {Y : Matrix n n ℂ}
    (hreal : ∀ i j, ((Y i j).re : ℂ) = Y i j)
    (hsupp : ∀ i j, (i, j) ∉ Ω → Y i j = 0)
    (hrow : ∀ i, ∑ j, Y i j = 1) (hcol : ∀ j, ∑ i, Y i j = 1)
    {d κ : ℝ} (hd : 0 < d) (hκ : 0 < κ) (hκ' : κ < 1)
    (hentry : ∀ i j, (Y i j).re ≤ d⁻¹)
    (hY : IsContraction ((κ : ℂ)⁻¹ • (Y - meanProj n)))
    (H : Matrix n n ℂ) {ρ ν : ℝ} (hρ : 0 ≤ ρ)
    (hfit : frobeniusSq (mask Ω H) ≤ ρ ^ 2)
    (hnormal : nuclearNorm ((1 - meanProj n) * H * (1 - meanProj n)) ≤ ν)
    (i j : n) :
    ‖H i j‖ ≤ ν + √(2 / (d * (1 - κ))) * (ρ + ν) := by
  classical
  let Q := meanProj n
  let P := 1 - Q
  let N := P * H * P
  let i₀ : n := Classical.choice (inferInstance : Nonempty n)
  let r (i : n) := (H * Q) i i₀
  let c (j : n) := (Q * (H * P)) i₀ j
  let R : ℝ := (∑ k, ‖r k‖ ^ 2) + ∑ k, ‖c k‖ ^ 2
  have hν : 0 ≤ ν := (nuclearNorm_nonneg N).trans hnormal
  have hQsum (M : Matrix n n ℂ) (a : n) : ∑ b, (M * Q) a b = ∑ b, M a b := by
    simp only [Matrix.mul_apply]
    rw [sum_comm]
    simp only [← mul_sum, Q, sum_meanProj, mul_one]
  have hc : ∑ j, c j = 0 := by
    change ∑ j, (Q * (H * P)) i₀ j = 0
    rw [← Matrix.mul_assoc Q H P]
    simp only [P, Matrix.mul_sub, Matrix.mul_one, Matrix.sub_apply, sum_sub_distrib, hQsum, sub_self]
  have hdecomp : H - N = H * Q + Q * (H * P) := by
    simp only [N, P, Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, Matrix.mul_assoc]
    abel
  have ht (a b : n) : (H - N) a b = r a + c b := by
    rw [hdecomp, Matrix.add_apply, mul_meanProj_apply H a b i₀, meanProj_mul_apply (H * P) a i₀ b]
  have hN : frobeniusSq (mask Ω N) ≤ ν ^ 2 :=
    (frobeniusSq_mask_le Ω N).trans ((frobeniusSq_le_nuclearNorm_sq N).trans
      (pow_le_pow_left₀ (nuclearNorm_nonneg N) hnormal _))
  have hT : frobeniusSq (mask Ω (H - N)) ≤ (ρ + ν) ^ 2 := by
    rw [mask_sub]
    exact frobeniusSq_sub_le_of_bounds hρ hν hfit hN
  have hweighted : ∑ a, ∑ b, (Y a b).re * ‖r a + c b‖ ^ 2 ≤
      d⁻¹ * frobeniusSq (mask Ω (H - N)) := by
    simp only [frobeniusSq, mul_sum]
    refine sum_le_sum fun a _ => sum_le_sum fun b _ => ?_
    by_cases hab : (a, b) ∈ Ω
    · rw [mask, of_apply, ite_eq_left hab, ht]
      exact mul_le_mul_of_nonneg_right (hentry a b) (sq_nonneg _)
    · rw [hsupp a b hab, Complex.zero_re, zero_mul, mask, of_apply, ite_eq_right hab,
        norm_zero, zero_pow two_ne_zero, mul_zero]
  have hw := (weighted_additive_sq_ge_of_centered_contraction hreal hrow hcol hκ hY r c hc).trans
    (hweighted.trans (mul_le_mul_of_nonneg_left hT (inv_nonneg.mpr hd.le)))
  have hdκ : 0 < d * (1 - κ) := mul_pos hd (sub_pos.mpr hκ')
  have hR : R ≤ (ρ + ν) ^ 2 / (d * (1 - κ)) := by
    apply (le_div_iff₀ hdκ).mpr
    have hm := mul_le_mul_of_nonneg_left hw hd.le
    rw [← mul_assoc, ← mul_assoc, mul_inv_cancel₀ hd.ne', one_mul] at hm
    simpa only [mul_comm R] using hm
  have hpair : ‖r i‖ ^ 2 + ‖c j‖ ^ 2 ≤ R :=
    add_le_add (single_le_sum (fun k _ => sq_nonneg ‖r k‖) (mem_univ i))
      (single_le_sum (fun k _ => sq_nonneg ‖c k‖) (mem_univ j))
  have hnormsq : ‖r i + c j‖ ^ 2 ≤ 2 * R := by
    have h := pow_le_pow_left₀ (norm_nonneg _) (norm_add_le (r i) (c j)) 2
    nlinarith only [h, hpair, sq_nonneg (‖r i‖ - ‖c j‖)]
  have hcoeff : 0 ≤ 2 / (d * (1 - κ)) := div_nonneg (by norm_num) hdκ.le
  have hmode : ‖r i + c j‖ ≤ √(2 / (d * (1 - κ))) * (ρ + ν) := by
    apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) (add_nonneg hρ hν))).mp
    rw [mul_pow, Real.sq_sqrt hcoeff]
    exact hnormsq.trans ((mul_le_mul_of_nonneg_left hR (by norm_num : (0 : ℝ) ≤ 2)).trans_eq
      (by ring))
  have heq : H i j = N i j + (r i + c j) := by
    have h := ht i j
    rw [Matrix.sub_apply] at h
    linear_combination h
  rw [heq]
  exact (norm_add_le _ _).trans
    (add_le_add ((norm_apply_le_nuclearNorm N i j).trans hnormal) hmode)

example (i j : Fin 2) :=
  norm_entry_le_of_masked_error_and_normal (Ω := Set.univ) (Y := meanProj (Fin 2))
    (fun _ _ => by norm_num [meanProj]) (fun _ _ h => (h (Set.mem_univ _)).elim)
    sum_meanProj (fun _ => by simp [meanProj])
    (d := 2) (κ := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
    (fun _ _ => by norm_num [meanProj]) (by rw [sub_self, smul_zero]; exact isContraction_zero)
    (0 : Matrix (Fin 2) (Fin 2) ℂ) (ρ := 0) (ν := 0) le_rfl
    (by simp [mask, frobeniusSq]) (by simp [nuclearNorm_zero]) i j

end Transformer.Grokking.FlatSpectrum.Training.Scope
