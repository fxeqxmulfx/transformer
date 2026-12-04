module

public import Transformer.Quartet.Section3_EdenFalse
public import Transformer.Quartet.Section3_EdenVectorCore

/-!
# Which component does MS-EDEN recover?

Algorithm 1 of Quartet II (arXiv:2601.22813v2, §3.3) holds the FP4 codes
fixed when it rounds the corrected FP8 scale. Corollary 3.1 claims recovery
of the whole input vector after averaging over rotations and scale rounding.
The following identity holds for the original algorithm at a fixed rotation.
When the EDEN denominator is nonzero and the corrected scale is in range,
the error averaged over rounding is perpendicular to the rotated input group.
-/

@[expose] public section

open MeasureTheory

namespace Transformer.Quartet

variable {k : ℕ}

section Projection

variable (s : ℝ) (x : Fin (2 ^ k) → Fin 16 → ℝ)
  (ε : Fin (2 ^ k) → Fin 16 → Bool) (i : Fin (2 ^ k))

local notation "y" => rht k ε x

/-- At a fixed rotation, Algorithm 1 with an in-range corrected scale has
conditional mean equal to the RTN vector times the scalar in §3.3. -/
theorem integral_msEden_of_scale_mem
    (hscale : edenScale s y i * groupScaleRTN s y i ∈ Set.Icc (0 : ℝ) 448) (j : Fin 16) :
    (∫ u in edenCoinCube k, msEden k s x ε u i j) = edenScale s y i * qRTN s y i j := by
  let z := edenScale s y i * groupScaleRTN s y i
  let code := rtn fp4 (y i j / (groupScaleRTN s y i * tensorScaleRTN s y))
  have h0 : (0 : ℝ) ∈ fp8 := ⟨by norm_num, 0, 0, by norm_num⟩
  have h448 : (448 : ℝ) ∈ fp8 := ⟨by norm_num, 14, 5, by norm_num⟩
  change (∫ u in edenCoinCube k, code * sr fp8 z (u i) * tensorScaleRTN s y) = _
  rw [integral_mul_const, integral_const_mul, edenCoinCube, integral_pi_eval,
    integral_sr fp8_finite ⟨0, h0, hscale.1⟩ ⟨448, h448, hscale.2⟩]
  unfold qRTN
  dsimp [code, z]
  ring

/-- The component of the mean along the rotated input group is exact.
The EDEN factor of §3.3 cancels its denominator in this scalar product. -/
theorem msEden_group_projection
    (hscale : edenScale s y i * groupScaleRTN s y i ∈ Set.Icc (0 : ℝ) 448)
    (hden : (∑ j, y i j * qRTN s y i j) ≠ 0) :
    (∑ j, y i j * (∫ u in edenCoinCube k, msEden k s x ε u i j)) =
      ∑ j, y i j * y i j := by
  simp_rw [integral_msEden_of_scale_mem s x ε i hscale, mul_left_comm (y i _)]
  rw [← Finset.mul_sum, edenScale, div_mul_cancel₀ _ hden]

/-- At a fixed rotation with a nonzero EDEN denominator and an in-range
scale, Algorithm 1 recovers the entire group in expectation exactly when
the rotated input lies on the line through its dequantized RTN vector.
This gives the equality condition behind §3.3, Corollary 3.1 at that seed. -/
theorem msEden_group_mean_eq_iff
    (hscale : edenScale s y i * groupScaleRTN s y i ∈ Set.Icc (0 : ℝ) 448)
    (hden : (∑ j, y i j * qRTN s y i j) ≠ 0) :
    (∀ j, (∫ u in edenCoinCube k, msEden k s x ε u i j) = y i j) ↔
      ∃ c : ℝ, ∀ j, y i j = c * qRTN s y i j := by
  simp_rw [integral_msEden_of_scale_mem s x ε i hscale]
  constructor
  · intro h
    exact ⟨edenScale s y i, fun j => (h j).symm⟩
  · rintro ⟨c, hc⟩ j
    have hnum : (∑ b, y i b * y i b) = c * ∑ b, y i b * qRTN s y i b := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun b _ => by
        calc
          y i b * y i b = y i b * (c * qRTN s y i b) := congrArg (y i b * ·) (hc b)
          _ = c * (y i b * qRTN s y i b) := mul_left_comm ..
    have hfactor : edenScale s y i = c := by
      rw [edenScale, hnum, mul_div_cancel_right₀ _ hden]
    exact hfactor ▸ (hc j).symm

end Projection

/-- A flat rotated group at `s = 6` satisfies both hypotheses of the §3.3
projection identity. The RTN entries are exact and the corrected scale is 256. -/
example :
    let y := rht 0 (fun _ _ => false) edenWitness
    edenScale 6 y 0 * groupScaleRTN 6 y 0 ∈ Set.Icc (0 : ℝ) 448 ∧
      (∑ j, y 0 j * qRTN 6 y 0 j) ≠ 0 := by
  let a : ℝ := 1 / 4
  have hrot : rht 0 (fun _ _ => false) edenWitness = twoValued 0 a a := by
    rw [rht_edenWitness]
    funext i j
    simp [twoValued, a]
  have ha : |a| ≤ a := by norm_num [a]
  have heq : |a| = a ∨ |a| = a := Or.inl (by norm_num [a])
  have hg := groupScaleRTN_twoValued (s := 6) (by norm_num) (by norm_num [a] : 0 < a)
    ha ha heq (0 : Fin (2 ^ 0))
  have hq (j : Fin 16) : qRTN 6 (twoValued 0 a a) 0 j = a := by
    rw [qRTN_twoValued (by norm_num) (by norm_num [a] : 0 < a) ha ha heq]
    norm_num [twoValued, a, rtn_self (by norm_num [fp4] : (6 : ℝ) ∈ fp4)]
  dsimp only
  rw [hrot, hg]
  simp_rw [edenScale, hq]
  norm_num [twoValued, a]

end Transformer.Quartet
