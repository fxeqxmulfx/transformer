module

public import Transformer.Rotate90.CapriMicro.DivisionRowRateBound

/-!
# First-order expansion of a reweighted complex expectation

Source: the softmax character expectation in `review/flat_spectrum.md`,
*Minibatch AdamW on the same split*. An exponential logit change
multiplies the old probability before renormalization. The linear
term of the new expectation pairs that change with the symbol minus
its old expectation. The normalization error is included separately.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

variable {I : Type*} [Fintype I]

/-- The linear term after multiplying old probabilities by
`1 + t * d` and renormalizing. -/
noncomputable def reweightedExpectationSlope (p d : I → ℝ) (code : I → ℂ) : ℂ :=
  let base := ∑ q, p q • code q
  ∑ q, (p q * d q) • (code q - base)

/-- A bound on the quadratic error. The normalization factor is at least
`floor` on the rate interval and each unnormalized factor has error `e`. -/
noncomputable def reweightedExpectationError (stop floor : ℝ) (p d e : I → ℝ)
    (code : I → ℂ) : ℝ :=
  let base := ∑ q, p q • code q
  ((∑ q, p q * e q * ‖code q - base‖) +
    ‖reweightedExpectationSlope p d code‖ * (∑ q, p q * (|d q| + stop * e q))) / floor

/-- Renormalizing preserves a quadratic remainder after the
probability-weighted centered linear term. -/
theorem norm_reweightedExpectation_error_le {p d e u : I → ℝ} (code : I → ℂ)
    {t stop floor : ℝ} (ht : 0 ≤ t) (hle : t ≤ stop) (hf : 0 < floor)
    (hp : ∀ q, 0 ≤ p q) (hp₁ : ∑ q, p q = 1) (he : ∀ q, 0 ≤ e q)
    (hu : ∀ q, |u q - (1 + t * d q)| ≤ t ^ 2 * e q)
    (hfloor : floor ≤ ∑ q, p q * u q) :
    let D := ∑ q, p q * u q
    ‖(∑ q, (p q * u q / D) • code q) -
      ((∑ q, p q • code q) + t • reweightedExpectationSlope p d code)‖ ≤
      t ^ 2 * reweightedExpectationError stop floor p d e code := by
  let D := ∑ q, p q * u q
  let base := ∑ q, p q • code q
  let V := reweightedExpectationSlope p d code
  let A := ∑ q, p q * e q * ‖code q - base‖
  let G := ∑ q, p q * (|d q| + stop * e q)
  let N := ∑ q, (p q * u q) • (code q - base)
  have hD : 0 < D := hf.trans_le hfloor
  have hN : N = ∑ q, (p q * (u q - 1)) • (code q - base) := by
    have hzero : (∑ q, p q • (code q - base)) = 0 := by
      simp only [smul_sub, sum_sub_distrib, ← sum_smul, hp₁, one_smul, base, sub_self]
    simp only [N, mul_sub, mul_one, sub_smul, sum_sub_distrib, hzero, sub_zero]
  have hnum : ‖N - t • V‖ ≤ t ^ 2 * A := by
    rw [hN, show V = ∑ q, (p q * d q) • (code q - base) by rfl,
      smul_sum, ← sum_sub_distrib, mul_sum]
    refine (norm_sum_le ..).trans (sum_le_sum fun q _ => ?_)
    rw [smul_smul, ← sub_smul, show p q * (u q - 1) - t * (p q * d q) =
      p q * (u q - (1 + t * d q)) by ring, norm_smul, Real.norm_eq_abs, abs_mul,
      abs_of_nonneg (hp q)]
    calc
      _ ≤ (p q * (t ^ 2 * e q)) * ‖code q - base‖ :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hu q) (hp q)) (norm_nonneg _)
      _ = _ := by ring
  have hdel (q : I) : |u q - 1| ≤ t * (|d q| + stop * e q) := by
    have hm := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hle (he q)) ht
    calc
      _ = |(u q - (1 + t * d q)) + t * d q| := by congr 1; ring
      _ ≤ |u q - (1 + t * d q)| + |t * d q| := abs_add_le ..
      _ ≤ t * (|d q| + stop * e q) := by
        rw [abs_mul, abs_of_nonneg ht]
        nlinarith only [hu q, hm]
  have hden : |D - 1| ≤ t * G := by
    have heq : D - 1 = ∑ q, p q * (u q - 1) := by
      simp only [D, mul_sub, mul_one, sum_sub_distrib, hp₁]
    dsimp only [G]
    rw [heq, mul_sum]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun q _ => ?_)
    rw [abs_mul, abs_of_nonneg (hp q), mul_left_comm t]
    exact mul_le_mul_of_nonneg_left (hdel q) (hp q)
  have hnormalized :
      (∑ q, (p q * u q / D) • code q) - base = D⁻¹ • N := by
    have hs : (∑ q, (p q * u q / D) • code q) = D⁻¹ • ∑ q, (p q * u q) • code q := by
      simp only [smul_sum, smul_smul, div_eq_inv_mul]
    rw [hs]
    dsimp only [N]
    simp only [smul_sub, sum_sub_distrib, ← sum_smul, smul_smul]
    change D⁻¹ • (∑ q, (p q * u q) • code q) - base =
      D⁻¹ • (∑ q, (p q * u q) • code q) - (D⁻¹ * D) • base
    rw [inv_mul_cancel₀ hD.ne', one_smul]
  have hsplit :
      (∑ q, (p q * u q / D) • code q) - (base + t • V) =
        D⁻¹ • (N - t • V) + (D⁻¹ - 1) • (t • V) := by
    rw [← sub_sub, hnormalized, smul_sub, sub_smul, one_smul]
    abel
  have hinv : |D⁻¹ - 1| = |D - 1| / D := by
    rw [show D⁻¹ - 1 = (1 - D) / D by field_simp,
      abs_div, abs_of_pos hD, abs_sub_comm]
  change ‖(∑ q, (p q * u q / D) • code q) - (base + t • V)‖ ≤ t ^ 2 * ((A + ‖V‖ * G) / floor)
  rw [hsplit]
  refine (norm_add_le ..).trans ?_
  rw [norm_smul, norm_smul (D⁻¹ - 1), norm_smul t, Real.norm_eq_abs, Real.norm_eq_abs,
    Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hD.le), abs_of_nonneg ht, hinv]
  have h1 := mul_le_mul_of_nonneg_left hnum (inv_nonneg.mpr hD.le)
  have h2 := mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right hden hD.le)
    (mul_nonneg ht (norm_nonneg V))
  have hA : 0 ≤ A := sum_nonneg fun q _ => mul_nonneg (mul_nonneg (hp q) (he q)) (norm_nonneg _)
  have hG : 0 ≤ G := sum_nonneg fun q _ => mul_nonneg (hp q)
    (add_nonneg (abs_nonneg _) (mul_nonneg (ht.trans hle) (he q)))
  have hNn : 0 ≤ t ^ 2 * (A + ‖V‖ * G) := by positivity
  calc
    _ ≤ D⁻¹ * (t ^ 2 * A) + (t * G / D) * (t * ‖V‖) := add_le_add h1 h2
    _ = (t ^ 2 * (A + ‖V‖ * G)) / D := by field_simp [hD.ne']
    _ ≤ (t ^ 2 * (A + ‖V‖ * G)) / floor := div_le_div_of_nonneg_left hNn hf hfloor
    _ = _ := by ring

example (code : Fin 1 → ℂ) :=
  norm_reweightedExpectation_error_le (p := fun _ => 1) (d := fun _ => 2)
    (e := fun _ => 0) (u := fun _ => 2) code (t := 1 / 2) (stop := 1) (floor := 1)
    (by norm_num) (by norm_num) (by norm_num) (fun _ => by norm_num) (by simp)
    (fun _ => by norm_num) (fun _ => by norm_num) (by simp)

end Transformer.Rotate90.CapriMicro
