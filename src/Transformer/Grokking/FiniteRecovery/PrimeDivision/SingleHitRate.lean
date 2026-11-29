module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.SGDLogLaw
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Transformer.GRH

/-!
# The probability of one hit in a 96-row prime batch

The binomial probability is maximized at the uniform class frequency.
Its derivative vanishes there, so the loss of probability is quadratic
in the relative class error.
-/

@[expose] public section

open Filter Set

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ

/-- The mass at one under the binomial law for a fresh batch of size 96. -/
noncomputable def primeDivisionSingleHit97 (p : ℝ) : ℝ := 96 * p * (1 - p) ^ 95

private theorem hasDerivAt_primeDivisionSingleHit97 (p : ℝ) :
    HasDerivAt primeDivisionSingleHit97 (96 * (1 - 96 * p) * (1 - p) ^ 94) p := by
  have h₁ : HasDerivAt (fun x : ℝ => 96 * x) 96 p := by
    simpa using (hasDerivAt_id p).const_mul (c := (96 : ℝ))
  have h₂ : HasDerivAt (fun x : ℝ => 1 - x) (-1) p := by
    simpa only [id_eq] using (hasDerivAt_id p).const_sub (c := (1 : ℝ))
  convert h₁.mul (h₂.pow 95) using 1
  · funext x
    rfl
  · change _ = 96 * (1 - p) ^ 95 + 96 * p * (95 * (1 - p) ^ 94 * (-1))
    rw [show (1 - p) ^ 95 = (1 - p) ^ 94 * (1 - p) by rw [← pow_succ]]
    ring

private theorem primeDivisionSingleHit97_sub_eq {a b : ℝ} (hab : a < b) :
    ∃ c ∈ Ioo a b,
      primeDivisionSingleHit97 b - primeDivisionSingleHit97 a =
        (b - a) * (96 * (1 - 96 * c) * (1 - c) ^ 94) := by
  have hc : Continuous primeDivisionSingleHit97 :=
    continuous_iff_continuousAt.mpr fun p => (hasDerivAt_primeDivisionSingleHit97 p).continuousAt
  obtain ⟨c, hc, he⟩ := exists_hasDerivAt_eq_slope primeDivisionSingleHit97
    (fun p => 96 * (1 - 96 * p) * (1 - p) ^ 94) hab hc.continuousOn
    (fun p _ => hasDerivAt_primeDivisionSingleHit97 p)
  refine ⟨c, hc, ?_⟩
  rw [mul_comm (b - a)]
  exact ((eq_div_iff (sub_pos.mpr hab).ne').mp he).symm

theorem primeDivisionSingleHit97_uniform :
    primeDivisionSingleHit97 (1 / 96) = (95 / 96 : ℝ) ^ 95 := by
  unfold primeDivisionSingleHit97
  rw [show (1 : ℝ) - 1 / 96 = 95 / 96 by norm_num]
  rw [show (96 : ℝ) * (1 / 96) = 1 by norm_num, one_mul]

/-- The loss in the chance of a single hit is nonnegative and at most the
square of the relative frequency error, throughout the probability interval. -/
theorem primeDivisionSingleHit97_deficit_bounds {p : ℝ} (hp : p ∈ Icc (0 : ℝ) 1) :
    0 ≤ (95 / 96 : ℝ) ^ 95 - primeDivisionSingleHit97 p ∧
      (95 / 96 : ℝ) ^ 95 - primeDivisionSingleHit97 p ≤ (96 * p - 1) ^ 2 := by
  rw [← primeDivisionSingleHit97_uniform]
  rcases lt_trichotomy p (1 / 96 : ℝ) with h | rfl | h
  · obtain ⟨c, hc, he⟩ := primeDivisionSingleHit97_sub_eq h
    rw [he]
    have hpow₀ : 0 ≤ (1 - c) ^ 94 := pow_nonneg (by linarith [hc.2]) _
    have hpow : (1 - c) ^ 94 ≤ 1 := pow_le_one₀ (by linarith [hc.2]) (by linarith [hc.1, hp.1])
    have hc₀ : 0 ≤ 96 * (1 - 96 * c) := by linarith [hc.2]
    have hp₀ : 0 ≤ (1 / 96 : ℝ) - p := sub_nonneg.mpr h.le
    have hb : 96 * (1 - 96 * c) * (1 - c) ^ 94 ≤ 96 * (1 - 96 * p) := by
      calc
        _ ≤ 96 * (1 - 96 * c) * 1 := mul_le_mul_of_nonneg_left hpow hc₀
        _ ≤ 96 * (1 - 96 * p) := by linarith [hc.1]
    exact ⟨mul_nonneg hp₀ (mul_nonneg hc₀ hpow₀),
      (mul_le_mul_of_nonneg_left hb hp₀).trans_eq (by ring)⟩
  · simp
  · obtain ⟨c, hc, he⟩ := primeDivisionSingleHit97_sub_eq h
    have he' : primeDivisionSingleHit97 (1 / 96) - primeDivisionSingleHit97 p =
        (p - 1 / 96) * (96 * (96 * c - 1) * (1 - c) ^ 94) := by
      rw [← neg_sub, he]
      ring
    rw [he']
    have hpow₀ : 0 ≤ (1 - c) ^ 94 := pow_nonneg (by linarith [hc.2, hp.2]) _
    have hpow : (1 - c) ^ 94 ≤ 1 := pow_le_one₀ (by linarith [hc.2, hp.2]) (by linarith [hc.1])
    have hc₀ : 0 ≤ 96 * (96 * c - 1) := by linarith [hc.1]
    have hp₀ : 0 ≤ p - (1 / 96 : ℝ) := sub_nonneg.mpr h.le
    have hb : 96 * (96 * c - 1) * (1 - c) ^ 94 ≤ 96 * (96 * p - 1) := by
      calc
        _ ≤ 96 * (96 * c - 1) * 1 := mul_le_mul_of_nonneg_left hpow hc₀
        _ ≤ 96 * (96 * p - 1) := by linarith [hc.2]
    exact ⟨mul_nonneg hp₀ (mul_nonneg hc₀ hpow₀),
      (mul_le_mul_of_nonneg_left hb hp₀).trans_eq (by ring)⟩

/-- GRH gives a uniform quadratic rate for the loss in one-hit probability. -/
theorem eventually_primeDivisionSingleHit97_deficit_bounds_of_grh (grh : DirichletLZerosOnLine) :
    ∃ C > 0, ∀ᶠ x : ℝ in atTop, ∀ b q : Units97,
      let deficit := (95 / 96 : ℝ) ^ 95 -
        primeDivisionSingleHit97 (primeDivisionFrequency97 b q x)
      0 ≤ deficit ∧ deficit ≤ C * (Real.log x ^ 4 / x) := by
  obtain ⟨C, hC, h⟩ := eventually_sq_primeDivisionRelativeError97_le_of_grh grh
  refine ⟨C, hC, ?_⟩
  filter_upwards [h, eventually_ge_atTop (2 : ℝ)] with x h hx b q
  obtain ⟨h₀, h₁⟩ := primeDivisionSingleHit97_deficit_bounds (primeDivisionFrequency97_mem_Icc b q hx)
  have hu := abs_primeDivisionFrequency97_le b q x
  refine ⟨h₀, h₁.trans ((?_ : (96 * primeDivisionFrequency97 b q x - 1) ^ 2 ≤
    primeDivisionRelativeError97 b x ^ 2).trans (h b))⟩
  rw [← sq_abs]
  exact (sq_le_sq₀ (abs_nonneg _) ((abs_nonneg _).trans hu)).mpr hu

example := primeDivisionSingleHit97_deficit_bounds (p := 1 / 192) (by constructor <;> norm_num)

example := eventually_primeDivisionSingleHit97_deficit_bounds_of_grh Transformer.GRH.LFunction_eq_zero_re

end Transformer.Grokking.FiniteRecovery
