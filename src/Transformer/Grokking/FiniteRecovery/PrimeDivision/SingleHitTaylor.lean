module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.SGDRecoveryExponent
import Transformer.GRH

/-!
# The second-order correction to the exact recovery rate

The binomial polynomial has zero linear coefficient when expressed
in the relative deviation from 1/96. Its quadratic coefficient
determines the rate at the class with largest absolute deviation.
-/

@[expose] public section

open Filter Finset

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ

private noncomputable def singleHitCoeff (i : ℕ) : ℝ :=
  (Nat.choose 95 i : ℝ) * (-1 / 95 : ℝ) ^ i

private noncomputable def singleHitRemainder (u : ℝ) : ℝ :=
  ∑ i ∈ range 93, singleHitCoeff (3 + i) * u ^ i

private theorem singleHit_binomial (u : ℝ) :
    (1 - u / 95) ^ 95 = 1 - u + (47 / 95) * u ^ 2 + u ^ 3 * singleHitRemainder u := by
  have hpoly : (1 - u / 95) ^ 95 = ∑ i ∈ range 96, singleHitCoeff i * u ^ i := by
    rw [show 1 - u / 95 = (-1 / 95 : ℝ) * u + 1 by ring, add_pow]
    apply sum_congr rfl
    intro i _
    rw [one_pow, mul_one, mul_pow, singleHitCoeff]
    ring
  have hsmall : (∑ i ∈ range 3, singleHitCoeff i * u ^ i) =
      1 - u + (47 / 95) * u ^ 2 := by
    rw [show (3 : ℕ) = 2 + 1 by decide, sum_range_succ,
      show (2 : ℕ) = 1 + 1 by decide, sum_range_succ, sum_range_one]
    norm_num [singleHitCoeff, Nat.choose_one_right, show Nat.choose 95 2 = 4465 by decide]
    ring
  rw [hpoly, show (96 : ℕ) = 3 + 93 by decide, sum_range_add, hsmall, singleHitRemainder, mul_sum]
  congr 1
  apply sum_congr rfl
  intro i _
  rw [pow_add]
  ring

/-- The loss of one-hit probability has quadratic coefficient (48/95)(95/96)^95. -/
theorem primeDivisionSingleHit97_cubic_remainder :
    ∃ C > 0, ∀ p : ℝ, |96 * p - 1| ≤ 1 →
      |(95 / 96 : ℝ) ^ 95 - primeDivisionSingleHit97 p -
        ((48 / 95) * (95 / 96 : ℝ) ^ 95) * (96 * p - 1) ^ 2| ≤ C * |96 * p - 1| ^ 3 := by
  let r : ℝ := (95 / 96 : ℝ) ^ 95
  let B := ∑ i ∈ range 93, |singleHitCoeff (3 + i)|
  have hr : 0 < r := by dsimp [r]; positivity
  have hB : 0 ≤ B := sum_nonneg fun _ _ => abs_nonneg _
  refine ⟨r * (47 / 95 + 2 * B), by positivity, ?_⟩
  intro p hp
  let u := 96 * p - 1
  change |r - primeDivisionSingleHit97 p - ((48 / 95) * r) * u ^ 2| ≤
    r * (47 / 95 + 2 * B) * |u| ^ 3
  have hf : primeDivisionSingleHit97 p = r * ((1 + u) * (1 - u / 95) ^ 95) := by
    have h₁ : 96 * p = 1 + u := by dsimp [u]; ring
    have h₂ : 1 - p = (95 / 96 : ℝ) * (1 - u / 95) := by dsimp [u]; ring
    rw [primeDivisionSingleHit97, h₂, mul_pow, h₁]
    change (1 + u) * (r * (1 - u / 95) ^ 95) = _
    ring
  have he : r - primeDivisionSingleHit97 p - ((48 / 95) * r) * u ^ 2 =
      -(r * u ^ 3 * (47 / 95 + (1 + u) * singleHitRemainder u)) := by
    rw [hf, singleHit_binomial]
    ring
  have hR : |singleHitRemainder u| ≤ B := by
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
    rw [abs_mul, abs_pow]
    exact mul_le_of_le_one_right (abs_nonneg _) (pow_le_one₀ (abs_nonneg _) hp)
  have hu₁ : |1 + u| ≤ 2 := by
    have h := abs_add_le (1 : ℝ) u
    rw [abs_one] at h
    linarith only [h, hp]
  rw [he, abs_neg, abs_mul, abs_mul, abs_of_pos hr, abs_pow]
  calc
    _ ≤ (r * |u| ^ 3) * (47 / 95 + 2 * B) := by
      refine mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans ?_) (by positivity)
      rw [abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 47 / 95), abs_mul]
      have hb := mul_le_mul hu₁ hR (abs_nonneg (singleHitRemainder u)) (by norm_num : (0 : ℝ) ≤ 2)
      linarith only [hb]
    _ = _ := by ring

/-- The exact rate has a cubic remainder in the largest relative deviation. -/
theorem primeDivisionRecoveryExponent97_cubic_remainder :
    ∃ C > 0, ∀ (p : Units97 → ℝ) (ε : ℝ), ε ≤ 1 →
      (∀ q, |96 * p q - 1| ≤ ε) → (∃ q, |96 * p q - 1| = ε) →
      |primeDivisionRecoveryExponent97 p -
        (1 - (95 / 96 : ℝ) ^ 95 + ((48 / 95) * (95 / 96 : ℝ) ^ 95) * ε ^ 2)| ≤ C * ε ^ 3 := by
  obtain ⟨C, hC, h⟩ := primeDivisionSingleHit97_cubic_remainder
  refine ⟨C, hC, ?_⟩
  intro p ε hε hBound hMax
  let r : ℝ := (95 / 96 : ℝ) ^ 95
  let A := (48 / 95) * r
  let u (q : Units97) := 96 * p q - 1
  let v (q : Units97) := 1 - primeDivisionSingleHit97 (p q)
  let z := primeDivisionRecoveryExponent97 p
  have hA : 0 ≤ A := by dsimp [A, r]; positivity
  have hLoc (q : Units97) : |v q - (1 - r + A * u q ^ 2)| ≤ C * |u q| ^ 3 := by
    have hEq : v q - (1 - r + A * u q ^ 2) =
        r - primeDivisionSingleHit97 (p q) - A * u q ^ 2 := by dsimp [v]; ring
    rw [hEq]
    exact h _ ((hBound q).trans hε)
  change |z - (1 - r + A * ε ^ 2)| ≤ C * ε ^ 3
  rw [abs_le]
  constructor
  · obtain ⟨q, hq⟩ := hMax
    have hLo := (abs_le.mp (hLoc q)).1
    change |u q| = ε at hq
    rw [← sq_abs (u q), hq] at hLo
    have hz : v q ≤ z := Finset.le_sup' (f := v) (Finset.mem_univ q)
    linarith only [hLo, hz]
  · obtain ⟨q, _, hq⟩ := Finset.exists_mem_eq_sup' (s := (univ : Finset Units97)) univ_nonempty v
    change z = v q at hq
    have hs (n : ℕ) : |u q| ^ n ≤ ε ^ n := pow_le_pow_left₀ (abs_nonneg _) (hBound q) n
    have hu₂ : u q ^ 2 ≤ ε ^ 2 := by rw [← sq_abs]; exact hs 2
    have h₂ := mul_le_mul_of_nonneg_left hu₂ hA
    have h₃ := mul_le_mul_of_nonneg_left (hs 3) hC.le
    linarith only [(abs_le.mp (hLoc q)).2, h₂, h₃, hq]

/-- GRH brings all fixed-denominator prime laws into the cubic expansion. -/
theorem eventually_primeDivisionRecoveryExponent97_cubic_remainder_of_grh
    (grh : DirichletLZerosOnLine) :
    ∃ C > 0, ∀ᶠ x : ℝ in atTop, ∀ b : Units97,
      let e := primeDivisionRelativeError97 b x
      |primeDivisionRecoveryExponent97 (fun q => primeDivisionFrequency97 b q x) -
        (1 - (95 / 96 : ℝ) ^ 95 + ((48 / 95) * (95 / 96 : ℝ) ^ 95) * e ^ 2)| ≤ C * e ^ 3 := by
  obtain ⟨C, hC, h⟩ := primeDivisionRecoveryExponent97_cubic_remainder
  refine ⟨C, hC, ?_⟩
  filter_upwards [eventually_primeDivisionRelativeError97_lt_of_grh grh (show (0 : ℝ) < 1 by norm_num)]
    with x hx b
  refine h _ _ (hx b).le (fun q => abs_primeDivisionFrequency97_le b q x) ?_
  obtain ⟨q, _, hq⟩ := Finset.exists_mem_eq_sup' (s := (univ : Finset Units97)) univ_nonempty
    (fun q => |96 * primeDivisionFrequency97 b q x - 1|)
  exact ⟨q, hq.symm⟩

example := eventually_primeDivisionRecoveryExponent97_cubic_remainder_of_grh
  Transformer.GRH.LFunction_eq_zero_re

end Transformer.Grokking.FiniteRecovery
