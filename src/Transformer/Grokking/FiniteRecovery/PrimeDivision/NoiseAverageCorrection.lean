module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.NoiseFloorCorrection
import Transformer.GRH

/-!
# Cancellation of the first-order averaged error at batch size 189

At 189 draws the normalized floor denominator is 1 - 2u, where u
is the relative class error. The lag correction multiplies by
(1 - u) / (1 + u). Their quotient has an exact quadratic excess.
-/

@[expose] public section

open Filter

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ

/-- The averaged SGD constant has a quadratic remainder in every class at size 189. -/
theorem primeDivisionAveragedNoiseConstant97_sub_eq {p : ℝ} (s : ℝ)
    (hu : |96 * p - 1| ≤ 1 / 4) :
    let u := 96 * p - 1
    primeDivisionAveragedNoiseConstant97 189 p s - 96 * s / 94 =
      (96 * s / 94) * (2 * u ^ 2 / ((1 - 2 * u) * (1 + u))) := by
  dsimp only
  let u := 96 * p - 1
  have hu' : |u| ≤ 1 / 4 := hu
  have h₁ : 0 < 1 - 2 * u := by linarith [(abs_le.mp hu').2]
  have h₂ : 0 < 1 + u := by linarith [(abs_le.mp hu').1]
  have hp : 0 < p := by dsimp [u] at h₂; linarith
  rw [primeDivisionAveragedNoiseConstant97, primeDivisionNoiseFloor97_eq_div (by decide) hp]
  have hd : (↑(189 : ℕ) : ℝ) - 95 - ((↑(189 : ℕ) : ℝ) - 1) * u = 94 * (1 - 2 * u) := by
    norm_num
    ring
  rw [show 1 + (1 - 96 * p) = 1 - u by dsimp [u]; ring,
    show 1 - (1 - 96 * p) = 1 + u by dsimp [u]; ring]
  change 96 * s / ((↑(189 : ℕ) : ℝ) - 95 - ((↑(189 : ℕ) : ℝ) - 1) * u) *
    (1 - u) / (1 + u) - 96 * s / 94 =
      (96 * s / 94) * (2 * u ^ 2 / ((1 - 2 * u) * (1 + u)))
  rw [hd]
  field_simp [h₁.ne', h₂.ne']
  ring

/-- GRH gives a quadratic classwise rate for the averaged constant at size 189. -/
theorem eventually_primeDivisionAveragedNoiseConstant97_189_bounds_of_grh
    (grh : DirichletLZerosOnLine) {s : ℝ} (hs : 0 ≤ s) :
    ∃ C > 0, ∀ᶠ x : ℝ in atTop, ∀ b q : Units97,
      let excess := primeDivisionAveragedNoiseConstant97 189 (primeDivisionFrequency97 b q x) s -
        96 * s / 94
      0 ≤ excess ∧ excess ≤ C * (Real.log x ^ 4 / x) := by
  obtain ⟨C, hC, hRate⟩ := eventually_sq_primeDivisionRelativeError97_le_of_grh grh
  let V := 96 * s / 94
  have hV : 0 ≤ V := by dsimp [V]; positivity
  refine ⟨8 * V * C + 1, by positivity, ?_⟩
  filter_upwards [hRate, eventually_ge_atTop (2 : ℝ),
    eventually_primeDivisionRelativeError97_lt_of_grh grh (show (0 : ℝ) < 1 / 4 by norm_num)]
    with x hx hx₂ hε b q
  dsimp only
  let u := 96 * primeDivisionFrequency97 b q x - 1
  have hub : |u| ≤ primeDivisionRelativeError97 b x := abs_primeDivisionFrequency97_le b q x
  have hu : |u| ≤ 1 / 4 := hub.trans (hε b).le
  rw [primeDivisionAveragedNoiseConstant97_sub_eq s hu]
  let D := (1 - 2 * u) * (1 + u)
  have h₁ : 1 / 2 ≤ 1 - 2 * u := by linarith [(abs_le.mp hu).2]
  have h₂ : 3 / 4 ≤ 1 + u := by linarith [(abs_le.mp hu).1]
  have hD : 3 / 8 ≤ D := by
    have h := mul_le_mul h₁ h₂ (by norm_num : (0 : ℝ) ≤ 3 / 4) (by linarith)
    norm_num at h
    exact h
  have hd : 0 < D := by linarith
  have hsq : u ^ 2 ≤ primeDivisionRelativeError97 b x ^ 2 := by
    rw [← sq_abs]
    exact (sq_le_sq₀ (abs_nonneg _) ((abs_nonneg _).trans hub)).mpr hub
  change 0 ≤ V * (2 * u ^ 2 / D) ∧ _ ≤ _
  refine ⟨by positivity, ?_⟩
  have hnum : 2 * u ^ 2 / D ≤ 8 * primeDivisionRelativeError97 b x ^ 2 := by
    apply (div_le_iff₀ hd).mpr
    calc
      _ ≤ 2 * primeDivisionRelativeError97 b x ^ 2 := by linarith
      _ ≤ (8 * D) * primeDivisionRelativeError97 b x ^ 2 :=
        mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _)
      _ = _ := by ring
  calc
    _ ≤ V * (8 * primeDivisionRelativeError97 b x ^ 2) := mul_le_mul_of_nonneg_left hnum hV
    _ = (8 * V) * primeDivisionRelativeError97 b x ^ 2 := by ring
    _ ≤ (8 * V) * (C * (Real.log x ^ 4 / x)) := mul_le_mul_of_nonneg_left (hx b) (by positivity)
    _ ≤ _ := by rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right (by linarith) (by positivity)

example := primeDivisionAveragedNoiseConstant97_sub_eq (p := 1 / 96) 1 (by norm_num)

example := eventually_primeDivisionAveragedNoiseConstant97_189_bounds_of_grh
  Transformer.GRH.LFunction_eq_zero_re (s := 1) (by norm_num)

end Transformer.Grokking.FiniteRecovery
