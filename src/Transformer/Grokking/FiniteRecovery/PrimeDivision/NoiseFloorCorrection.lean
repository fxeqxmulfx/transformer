module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.NoiseSGD
import Transformer.GRH

/-!
# Finite-cutoff corrections to the prime-division noise floor

The 96 relative probability errors sum to zero. Expanding the reciprocal
denominator leaves a nonnegative quadratic remainder in the class average.
-/

@[expose] public section

open Filter Finset

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- Factor the stability denominator by the positive hit probability. -/
theorem primeDivisionNoiseFloor97_eq_div {m : ℕ} (hm : 0 < m) {p : ℝ} (hp : 0 < p)
    (s : ℝ) :
    primeDivisionNoiseFloor97 m p s =
      96 * s / ((m : ℝ) - 95 - ((m : ℝ) - 1) * (96 * p - 1)) := by
  have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  let D := (m : ℝ) - 95 - ((m : ℝ) - 1) * (96 * p - 1)
  have hD : 1 - primeDivisionBatchSecondMoment97 m p = (96 * p / m) * D := by
    dsimp [D, primeDivisionBatchSecondMoment97]
    field_simp
    ring
  rw [primeDivisionNoiseFloor97, hD]
  change _ / (_ * D) = _ / D
  rw [← div_div, div_div_eq_mul_div]
  field_simp

private theorem noise_floor_expansion (A D B u : ℝ) (hD : 0 < D) (hu : 0 < D - B * u) :
    A / (D - B * u) - A / D =
      A * B / D ^ 2 * u + A * B ^ 2 / D ^ 2 * (u ^ 2 / (D - B * u)) := by
  field_simp
  ring

/-- The average excess floor is an exact sum of quadratic remainders. -/
theorem average_primeDivisionNoiseFloor97_sub_eq {m : ℕ} (hm : 96 ≤ m)
    (b : Units97) {x : ℝ} (hx : 2 ≤ x) (s : ℝ)
    (hε : primeDivisionRelativeError97 b x < 1)
    (hD : ((m : ℝ) - 1) * primeDivisionRelativeError97 b x ≤ ((m : ℝ) - 95) / 2) :
    let D := (m : ℝ) - 95
    let B := (m : ℝ) - 1
    let u := fun q => 96 * primeDivisionFrequency97 b q x - 1
    (∑ q : Units97, primeDivisionNoiseFloor97 m (primeDivisionFrequency97 b q x) s) / 96 -
        96 * s / D =
      (s * B ^ 2 / D ^ 2) * ∑ q : Units97, u q ^ 2 / (D - B * u q) := by
  dsimp only
  let D := (m : ℝ) - 95
  let B := (m : ℝ) - 1
  let u (q : Units97) := 96 * primeDivisionFrequency97 b q x - 1
  let V (q : Units97) := primeDivisionNoiseFloor97 m (primeDivisionFrequency97 b q x) s
  change (∑ q, V q) / 96 - 96 * s / D = _ * ∑ q, u q ^ 2 / (D - B * u q)
  have hm' : (96 : ℝ) ≤ m := by exact_mod_cast hm
  have hD' : 0 < D := by dsimp [D]; linarith
  have hB : 0 ≤ B := by dsimp [B]; linarith
  have hden (q : Units97) : 0 < D - B * u q := by
    have hb := mul_le_mul_of_nonneg_left
      ((le_abs_self (u q)).trans (abs_primeDivisionFrequency97_le b q x)) hB
    change B * primeDivisionRelativeError97 b x ≤ D / 2 at hD
    linarith only [hb, hD, hD']
  have hp (q : Units97) : 0 < primeDivisionFrequency97 b q x := by
    have h := (abs_lt.mp ((abs_primeDivisionFrequency97_le b q x).trans_lt hε)).1
    linarith
  have hu : ∑ q : Units97, u q = 0 := by
    simp only [u, sum_sub_distrib, ← mul_sum, sum_primeDivisionFrequency97 b hx,
      sum_const, card_univ, ZMod.card_units, nsmul_eq_mul]
    norm_num
  have he (q : Units97) : V q - 96 * s / D =
      (96 * s) * B / D ^ 2 * u q + (96 * s) * B ^ 2 / D ^ 2 * (u q ^ 2 / (D - B * u q)) := by
    dsimp only [V]
    rw [primeDivisionNoiseFloor97_eq_div (by omega : 0 < m) (hp q)]
    exact noise_floor_expansion _ _ _ _ hD' (hden q)
  calc
    _ = (∑ q, (V q - 96 * s / D)) / 96 := by
      rw [sum_sub_distrib, sum_const, card_univ, ZMod.card_units, nsmul_eq_mul]
      norm_num
      ring
    _ = _ := by
      simp only [he, sum_add_distrib, ← mul_sum, hu, mul_zero, zero_add]
      ring

/-- The quadratic remainder is nonnegative and controlled by the worst relative error. -/
theorem average_primeDivisionNoiseFloor97_sub_bounds {m : ℕ} (hm : 96 ≤ m)
    (b : Units97) {x : ℝ} (hx : 2 ≤ x) {s : ℝ} (hs : 0 ≤ s)
    (hε : primeDivisionRelativeError97 b x < 1)
    (hD : ((m : ℝ) - 1) * primeDivisionRelativeError97 b x ≤ ((m : ℝ) - 95) / 2) :
    let excess := (∑ q : Units97, primeDivisionNoiseFloor97 m (primeDivisionFrequency97 b q x) s)
      / 96 - 96 * s / ((m : ℝ) - 95)
    0 ≤ excess ∧
      excess ≤ (192 * s * ((m : ℝ) - 1) ^ 2 / ((m : ℝ) - 95) ^ 3) *
        primeDivisionRelativeError97 b x ^ 2 := by
  dsimp only
  rw [average_primeDivisionNoiseFloor97_sub_eq hm b hx s hε hD]
  let D := (m : ℝ) - 95
  let B := (m : ℝ) - 1
  let ε := primeDivisionRelativeError97 b x
  let u (q : Units97) := 96 * primeDivisionFrequency97 b q x - 1
  change 0 ≤ s * B ^ 2 / D ^ 2 * ∑ q, u q ^ 2 / (D - B * u q) ∧
    s * B ^ 2 / D ^ 2 * ∑ q, u q ^ 2 / (D - B * u q) ≤ (192 * s * B ^ 2 / D ^ 3) * ε ^ 2
  have hm' : (96 : ℝ) ≤ m := by exact_mod_cast hm
  have hD' : 0 < D := by dsimp [D]; linarith
  have hB : 0 ≤ B := by dsimp [B]; linarith
  have hden (q : Units97) : D / 2 ≤ D - B * u q := by
    have hb := mul_le_mul_of_nonneg_left
      ((le_abs_self (u q)).trans (abs_primeDivisionFrequency97_le b q x)) hB
    change B * ε ≤ D / 2 at hD
    linarith only [hb, hD]
  refine ⟨mul_nonneg (by positivity) (sum_nonneg fun q _ => div_nonneg (sq_nonneg _)
    ((by positivity : 0 ≤ D / 2).trans (hden q))), ?_⟩
  have hsq (q : Units97) : u q ^ 2 ≤ ε ^ 2 := by
    rw [← sq_abs]
    exact (sq_le_sq₀ (abs_nonneg _) ((abs_nonneg _).trans (abs_primeDivisionFrequency97_le b q x))).mpr
      (abs_primeDivisionFrequency97_le b q x)
  calc
    _ ≤ (s * B ^ 2 / D ^ 2) * ∑ _q : Units97, ε ^ 2 / (D / 2) := by
      refine mul_le_mul_of_nonneg_left (sum_le_sum fun q _ => ?_) (by positivity)
      exact (div_le_div_of_nonneg_right (hsq q) (by linarith only [hden q, hD'])).trans
        (div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) (hden q))
    _ = _ := by
      rw [sum_const, card_univ, ZMod.card_units, nsmul_eq_mul]
      field_simp
      ring

/-- GRH gives a uniform fourth-logarithmic-power error for the average floor. -/
theorem eventually_average_primeDivisionNoiseFloor97_sub_bounds_of_grh
    (grh : DirichletLZerosOnLine) {m : ℕ} (hm : 96 ≤ m) {s : ℝ} (hs : 0 ≤ s) :
    ∃ C > 0, ∀ᶠ x : ℝ in atTop, ∀ b : Units97,
      let excess := (∑ q : Units97, primeDivisionNoiseFloor97 m (primeDivisionFrequency97 b q x) s)
        / 96 - 96 * s / ((m : ℝ) - 95)
      0 ≤ excess ∧ excess ≤ C * (Real.log x ^ 4 / x) := by
  obtain ⟨C, hC, hRate⟩ := eventually_sq_primeDivisionRelativeError97_le_of_grh grh
  let D := (m : ℝ) - 95
  let B := (m : ℝ) - 1
  let K := 192 * s * B ^ 2 / D ^ 3
  have hm' : (96 : ℝ) ≤ m := by exact_mod_cast hm
  have hD : 0 < D := by dsimp [D]; linarith
  have hB : 0 < B := by dsimp [B]; linarith
  have hK : 0 ≤ K := by dsimp [K]; positivity
  refine ⟨K * C + 1, by positivity, ?_⟩
  filter_upwards [hRate, eventually_ge_atTop (2 : ℝ),
    eventually_primeDivisionRelativeError97_lt_of_grh grh (show (0 : ℝ) < 1 by norm_num),
    eventually_primeDivisionRelativeError97_lt_of_grh grh (div_pos (show 0 < D / 2 by positivity) hB)]
    with x hRate hx hOne hHalf b
  have hHalf' : B * primeDivisionRelativeError97 b x ≤ D / 2 :=
    ((lt_div_iff₀ hB).mp (hHalf b)).le.trans_eq' (mul_comm _ _)
  obtain ⟨hlo, hhi⟩ := average_primeDivisionNoiseFloor97_sub_bounds hm b hx hs (hOne b) hHalf'
  refine ⟨hlo, hhi.trans ?_⟩
  exact (mul_le_mul_of_nonneg_left (hRate b) hK).trans
    (by rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right (by linarith) (by positivity))

example := primeDivisionNoiseFloor97_eq_div (m := 96) (by decide) (p := 1 / 96) (by norm_num) 1

example := eventually_average_primeDivisionNoiseFloor97_sub_bounds_of_grh
  Transformer.GRH.LFunction_eq_zero_re (m := 96) (by decide) (s := 1) (by norm_num)

end Transformer.Grokking.FiniteRecovery
