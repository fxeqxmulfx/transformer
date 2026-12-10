module

public import Transformer.Rotate90.CapriMicro.EmbeddingScale

/-!
# An RMSNorm in front of a normalized linear map only moves epsilon

Source: §3 of `model_v2.md` in the Capri-Centi repository, which drops the RMSNorm between SiLU
and `W_down`, and step 11 of “Normalization order and residual scaling matter” (bit 32, the
RMSNorm between ReLU and Down).

Write `rms_ε(v) = v / √(ε + mean(v²))`. For a linear map `L` and `ε' + mean(a²) > 0`,

  `rms_ε(L(rms_ε'(a))) = rms_{ε·(ε' + mean(a²))}(L a)`   (`rmsNorm_map_rmsNorm`).

The inner norm divides `a` by one positive number, `L` passes that number through, and the
outer norm cancels it everywhere except in its epsilon term (`rmsNorm_mul`). With both epsilons
zero the two sides are equal for every `a` (`rmsNorm_zero_map_rmsNorm_zero`). Two epsilons give
vectors that differ by one positive factor (`rmsNorm_eps_change`), and that factor is within
`|e₂ − e₁| / (e₁ + mean(v²))` of 1 (`eps_change_factor_le`). Nothing here depends on the
activation that produced `a`. These are statements about real arithmetic, not FP32.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.CapriCenti

open Landscape.Neural (meanSquare meanSquare_nonneg rmsNorm)
open Rotate90.CapriMicro (rmsNorm_mul rmsNorm_eps_change)

variable {W O : Type*} [Fintype W] [Fintype O]

/-- Only the zero vector has mean square zero. -/
theorem eq_zero_of_meanSquare_eq_zero {v : O → ℝ} (h : meanSquare v = 0) : v = 0 := by
  funext i
  have : Nonempty O := ⟨i⟩
  have hcard : (Fintype.card O : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have hsum : ∑ j, v j ^ 2 = 0 := (div_eq_zero_iff.mp h).resolve_right hcard
  have hi := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (v j)).mp hsum i
    (Finset.mem_univ i)
  exact pow_eq_zero_iff (n := 2) (by norm_num) |>.mp hi

/-- **The inner norm only moves the outer epsilon**, from `eps` to `eps * (eps' + mean(a²))`.
`L` is any linear map, for instance `a ↦ a·W_down`; `a` is any vector, for instance
`silu(Y·W_up)`. -/
theorem rmsNorm_map_rmsNorm {eps eps' : ℝ} (L : (W → ℝ) →ₗ[ℝ] (O → ℝ)) (a : W → ℝ)
    (h : 0 < eps' + meanSquare a) :
    rmsNorm eps (L (rmsNorm eps' a)) = rmsNorm (eps * (eps' + meanSquare a)) (L a) := by
  have hc : 0 < Real.sqrt (eps' + meanSquare a) := Real.sqrt_pos.mpr h
  have hin : rmsNorm eps' a = (Real.sqrt (eps' + meanSquare a))⁻¹ • a := by
    funext i
    simp only [rmsNorm, Pi.smul_apply, smul_eq_mul, div_eq_inv_mul]
  rw [hin, L.map_smul]
  change rmsNorm eps (fun i => (Real.sqrt (eps' + meanSquare a))⁻¹ * L a i) = _
  rw [rmsNorm_mul (inv_pos.mpr hc), inv_pow, div_inv_eq_mul, Real.sq_sqrt h.le]

/-- A positive inner epsilon always satisfies the hypothesis of `rmsNorm_map_rmsNorm`. -/
theorem rmsNorm_map_rmsNorm_of_pos {eps eps' : ℝ} (heps' : 0 < eps')
    (L : (W → ℝ) →ₗ[ℝ] (O → ℝ)) (a : W → ℝ) :
    rmsNorm eps (L (rmsNorm eps' a)) = rmsNorm (eps * (eps' + meanSquare a)) (L a) :=
  rmsNorm_map_rmsNorm L a (add_pos_of_pos_of_nonneg heps' (meanSquare_nonneg a))

/-- **Without epsilon the inner norm does nothing**, for every input, the zero vector
included. -/
theorem rmsNorm_zero_map_rmsNorm_zero (L : (W → ℝ) →ₗ[ℝ] (O → ℝ)) (a : W → ℝ) :
    rmsNorm 0 (L (rmsNorm 0 a)) = rmsNorm 0 (L a) := by
  rcases (meanSquare_nonneg a).lt_or_eq with h | h
  · rw [rmsNorm_map_rmsNorm L a (by simpa using h), zero_mul]
  · obtain rfl : a = 0 := eq_zero_of_meanSquare_eq_zero h.symm
    have hz : rmsNorm 0 (0 : W → ℝ) = 0 := by
      funext i
      simp [rmsNorm]
    rw [hz]

/-- The factor `√(b + m) / √(a + m)` of `rmsNorm_eps_change`, which turns RMSNorm with epsilon
`b` into RMSNorm with epsilon `a`, is within `|b − a| / (a + m)` of 1. -/
theorem eps_change_factor_le {a b m : ℝ} (ha : 0 < a + m) (hb : 0 ≤ b + m) :
    |Real.sqrt (b + m) / Real.sqrt (a + m) - 1| ≤ |b - a| / (a + m) := by
  rw [← Real.sqrt_div' _ ha.le]
  set x := (b + m) / (a + m)
  have hx : 0 ≤ x := div_nonneg hb ha.le
  have hprod : (Real.sqrt x - 1) * (Real.sqrt x + 1) = x - 1 := by
    rw [show (Real.sqrt x - 1) * (Real.sqrt x + 1) = Real.sqrt x ^ 2 - 1 by ring,
      Real.sq_sqrt hx]
  have hx1 : x - 1 = (b - a) / (a + m) := by
    simp only [x]
    field_simp
    ring
  have hpos : (0 : ℝ) ≤ Real.sqrt x + 1 := by positivity
  have key : |Real.sqrt x - 1| * (Real.sqrt x + 1) = |x - 1| := by
    rw [← hprod, abs_mul, abs_of_nonneg hpos]
  have hle : |Real.sqrt x - 1| ≤ |x - 1| := by
    rw [← key]
    exact le_mul_of_one_le_right (abs_nonneg _) (by linarith [Real.sqrt_nonneg x])
  rwa [hx1, abs_div, abs_of_pos ha] at hle

/-- Capri-Centi before and after: the FFN write without the inner norm (epsilon `eps`) is the
write with it (epsilon `eps * (eps + mean(a²))`) times a positive factor. -/
theorem rmsNorm_map_eq_smul_rmsNorm_map_rmsNorm {eps : ℝ} (heps : 0 < eps)
    (L : (W → ℝ) →ₗ[ℝ] (O → ℝ)) (a : W → ℝ) :
    rmsNorm eps (L a) = fun i =>
      Real.sqrt (eps * (eps + meanSquare a) + meanSquare (L a)) /
        Real.sqrt (eps + meanSquare (L a)) * rmsNorm eps (L (rmsNorm eps a)) i := by
  rw [rmsNorm_map_rmsNorm_of_pos heps]
  exact rmsNorm_eps_change _ _ _
    (add_pos_of_pos_of_nonneg (mul_pos heps (add_pos_of_pos_of_nonneg heps
      (meanSquare_nonneg a))) (meanSquare_nonneg _))

/-- The model's epsilon on a unit-mean-square activation: the inner norm leaves the outer
epsilon unchanged up to `10⁻¹⁰`. -/
example : (1 / 100000 : ℝ) * (1 / 100000 + 1) = 1 / 100000 + 1 / 10000000000 := by norm_num

end Transformer.CapriCenti
