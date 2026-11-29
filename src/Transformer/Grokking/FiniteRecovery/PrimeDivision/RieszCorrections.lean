module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.RieszZeroBound
public import TauCeti.Analysis.SpecialFunctions.Gamma.LogDeriv.Riesz

/-!
# Lower-order terms of the Riesz formulas

The gamma correction decays as `1/x` or faster. The origin contributes an
affine function of `log x`. The zeta pole yields the main term `x` of the
ordinary von Mangoldt sum, with a bounded error at the integer endpoints.
-/

public section

open Complex TauCeti

namespace Transformer.Grokking.FiniteRecovery

private theorem log_difference_bounds {x : ℝ} (hx : 0 < x) :
    1 / (x + 1) ≤ Real.log (x + 1) - Real.log x ∧
      Real.log (x + 1) - Real.log x ≤ 1 / x := by
  have h₁ : 0 < x + 1 := by linarith
  rw [← Real.log_div h₁.ne' hx.ne']
  constructor
  · convert Real.one_sub_inv_le_log_of_pos (div_pos h₁ hx) using 1
    field_simp
    ring
  · convert Real.log_le_sub_one_of_pos (div_pos h₁ hx) using 1
    field_simp
    ring

/-- The additive constant and logarithm are bounded by the error scale on `[2,∞)`. -/
theorem one_add_log_le_sqrt_mul_log_sq {x : ℝ} (hx : 2 ≤ x) :
    1 + Real.log x ≤ (1 / Real.log 2 ^ 2 + 1 / Real.log 2) *
      Real.sqrt x * Real.log x ^ 2 := by
  have hlog : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hl := Real.log_le_log (by norm_num : (0 : ℝ) < 2) hx
  have hs : 1 ≤ Real.sqrt x := by
    simpa only [Real.sqrt_one] using Real.sqrt_le_sqrt (show 1 ≤ x by linarith)
  have h₁ : 1 ≤ Real.log x ^ 2 / Real.log 2 ^ 2 := by
    apply (le_div_iff₀ (by positivity)).2
    nlinarith [mul_nonneg (sub_nonneg.mpr hl) (show 0 ≤ Real.log x + Real.log 2 by linarith)]
  have h₂ : Real.log x ≤ Real.log x ^ 2 / Real.log 2 := by
    apply (le_div_iff₀ hlog).2
    nlinarith [mul_nonneg (sub_nonneg.mpr hl) (show 0 ≤ Real.log x by linarith)]
  calc
    _ ≤ Real.log x ^ 2 / Real.log 2 ^ 2 + Real.log x ^ 2 / Real.log 2 := add_le_add h₁ h₂
    _ = (1 / Real.log 2 ^ 2 + 1 / Real.log 2) * 1 * Real.log x ^ 2 := by ring
    _ ≤ _ := by gcongr

private theorem exists_norm_rieszDifference_gamma_le {a : ℝ} (ha : 1 ≤ a) :
    ∃ G ≥ 0, ∀ x ≥ 2, ‖rieszDifference (rieszGammaCorrection a 2) x‖ ≤ G := by
  obtain ⟨C, hC⟩ := exists_norm_rieszGammaCorrection_le
    (zero_lt_one.trans_le ha) (by norm_num : 0 < (2 : ℝ))
  let A := max C 0
  have hA : 0 ≤ A := le_max_right _ _
  have hb (y : ℝ) (hy : 1 ≤ y) : ‖rieszGammaCorrection a 2 y‖ ≤ A / y := by
    refine (hC y hy).trans ?_
    calc
      _ ≤ A * y ^ (-a) := mul_le_mul_of_nonneg_right (le_max_left _ _) (by positivity)
      _ ≤ A * y ^ (-1 : ℝ) := by
        exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hy (by linarith)) hA
      _ = _ := by rw [Real.rpow_neg_one, div_eq_mul_inv]
  refine ⟨3 * A, by positivity, fun x hx => ?_⟩
  have hx₀ : 0 < x := by linarith
  have h₁ := hb x (by linarith)
  have h₂ := (hb (x + 1) (by linarith)).trans
    (div_le_div_of_nonneg_left hA hx₀ (by linarith))
  have h₃ : A / x ≤ A := (div_le_self hA (by linarith))
  apply (norm_sub_le _ _).trans
  rw [norm_mul, norm_real, Real.norm_eq_abs, abs_of_pos hx₀]
  calc
    _ ≤ x * (A / x + A / x) + A := add_le_add
      (mul_le_mul_of_nonneg_left ((norm_sub_le _ _).trans (add_le_add h₂ h₁)) hx₀.le)
      (h₁.trans h₃)
    _ = _ := by field_simp; ring

private theorem norm_rieszDifference_origin_le (c d : ℂ) {x : ℝ} (hx : 2 ≤ x) :
    ‖rieszDifference (fun y => c + d * (1 + (Real.log y : ℂ))) x‖ ≤
      ‖c‖ + ‖d‖ * (2 + Real.log x) := by
  have hx₀ : 0 < x := by linarith
  obtain ⟨hlo, hhi⟩ := log_difference_bounds hx₀
  have hlow : 0 ≤ x * (Real.log (x + 1) - Real.log x) :=
    mul_nonneg hx₀.le ((by positivity : 0 ≤ 1 / (x + 1)).trans hlo)
  have hu : x * (Real.log (x + 1) - Real.log x) ≤ 1 := by
    simpa [hx₀.ne'] using mul_le_mul_of_nonneg_left hhi hx₀.le
  have hlx : 0 ≤ Real.log x := Real.log_nonneg (by linarith)
  have hs : |x * (Real.log (x + 1) - Real.log x) - (1 + Real.log x)| ≤ 2 + Real.log x :=
    (abs_sub _ _).trans (by rw [abs_of_nonneg hlow, abs_of_nonneg (by positivity)]; linarith)
  have he : rieszDifference (fun y => c + d * (1 + (Real.log y : ℂ))) x =
      -c + d * (↑(x * (Real.log (x + 1) - Real.log x) - (1 + Real.log x)) : ℂ) := by
    rw [rieszDifference]
    push_cast
    ring
  rw [he]
  exact (norm_add_le _ _).trans (by
    rw [norm_neg, norm_mul, norm_real, Real.norm_eq_abs]
    gcongr)

/-- Adding the negative gamma poles and the finite part at the origin preserves the
`√x log² x` estimate. The origin is in the normalization of TauCeti's `Riesz.ZeroSide`. -/
theorem exists_norm_rieszDifference_add_corrections_le (f : ℝ → ℂ) {a : ℝ} (ha : 1 ≤ a)
    (c d : ℂ) {B : ℝ} (hB : 0 < B)
    (hb : ∀ x ≥ 2, ‖rieszDifference f x‖ ≤ B * Real.sqrt x * Real.log x ^ 2) :
    ∃ K > 0, ∀ x ≥ 2,
      ‖rieszDifference (fun y => f y + rieszGammaCorrection a 2 y +
        (c + d * (1 + (Real.log y : ℂ)))) x‖ ≤ K * Real.sqrt x * Real.log x ^ 2 := by
  obtain ⟨G, hG, hg⟩ := exists_norm_rieszDifference_gamma_le ha
  let M := G + ‖c‖ + 2 * ‖d‖
  have hM : 0 ≤ M := by dsimp [M]; positivity
  let A := 1 / Real.log 2 ^ 2 + 1 / Real.log 2
  refine ⟨B + M * A, by dsimp [A]; positivity, fun x hx => ?_⟩
  have he : rieszDifference (fun y => f y + rieszGammaCorrection a 2 y +
      (c + d * (1 + (Real.log y : ℂ)))) x =
      rieszDifference f x + rieszDifference (rieszGammaCorrection a 2) x +
      rieszDifference (fun y => c + d * (1 + (Real.log y : ℂ))) x := by
    simp only [rieszDifference]
    ring
  rw [he]
  refine (norm_add_le _ _).trans (add_le_add (norm_add_le _ _) le_rfl) |>.trans ?_
  refine (add_le_add (add_le_add (hb x hx) (hg x hx)) (norm_rieszDifference_origin_le c d hx)).trans ?_
  have hlog : 0 ≤ Real.log x := Real.log_nonneg (by linarith)
  have h₁ : G + (‖c‖ + ‖d‖ * (2 + Real.log x)) ≤ M * (1 + Real.log x) := by
    dsimp [M]
    nlinarith [mul_nonneg hG hlog, mul_nonneg (norm_nonneg c) hlog,
      mul_nonneg (norm_nonneg d) hlog]
  have h₂ := mul_le_mul_of_nonneg_left (one_add_log_le_sqrt_mul_log_sq hx) hM
  calc
    _ ≤ B * Real.sqrt x * Real.log x ^ 2 + M * (1 + Real.log x) := by linarith
    _ ≤ _ := by dsimp [A]; nlinarith only [h₂]

/-- The unsmoothed zeta pole contribution is `x` up to a bounded error. -/
theorem norm_rieszDifference_mul_log_sub_le {x : ℝ} (hx : 2 ≤ x) :
    ‖rieszDifference (fun y => (y : ℂ) * (Real.log y : ℂ)) x - (x : ℂ)‖ ≤ 1 := by
  have hx₀ : 0 < x := by linarith
  obtain ⟨hlo, hhi⟩ := log_difference_bounds hx₀
  have he : rieszDifference (fun y => (y : ℂ) * (Real.log y : ℂ)) x - (x : ℂ) =
      (↑(x * (x + 1) * (Real.log (x + 1) - Real.log x) - x) : ℂ) := by
    rw [rieszDifference]
    push_cast
    ring
  have hlow := mul_le_mul_of_nonneg_left hlo (show 0 ≤ x * (x + 1) by positivity)
  have hhigh := mul_le_mul_of_nonneg_left hhi (show 0 ≤ x * (x + 1) by positivity)
  rw [show x * (x + 1) * (1 / (x + 1)) = x by field_simp] at hlow
  rw [show x * (x + 1) * (1 / x) = x + 1 by field_simp] at hhigh
  rw [he, norm_real, Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr hlow)]
  linarith

example : ‖rieszDifference (fun y => (y : ℂ) * (Real.log y : ℂ)) 2 - 2‖ ≤ 1 :=
  norm_rieszDifference_mul_log_sub_le le_rfl

example := one_add_log_le_sqrt_mul_log_sq (x := 2) le_rfl

example := exists_norm_rieszDifference_add_corrections_le (fun _ => 0)
  (a := 2) (by norm_num) 0 1 (B := 1) (by norm_num)
  (fun _ _ => by simp [rieszDifference]; positivity)

end Transformer.Grokking.FiniteRecovery
