module

public import Transformer.Rotate90.CapriMicro.DivisionMatchingLoss
public import Transformer.Grokking.FlatSpectrum.NuclearBounds

/-!
# Columnwise nuclear excess for the division probe

Source: `review/flat_spectrum.md`, *A columnwise bound on the nuclear
excess*. A sum of single-column matrices bounds the nuclear residual by
the sum of its column lengths. An observed matching supplies the lower
bound on completion cost via the real phase alignment of its entries.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Matrix Grokking.FlatSpectrum

/-- Phase error bounds on all entries and signed phase deficit bounds on
one observed matching suffice for both strict spectral budgets. -/
theorem divisionStrictSpectralFeatureBounds_of_columns (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token)
    (hrow : ∀ b, r b ≠ 0) (hseen : ∀ b, (r b, b) ∈ observed)
    (X : Matrix Token (Fin 96) ℂ) (E : Token → Fin 96 → ℝ) (D : Fin 96 → ℝ)
    (hE : ∀ a b, ‖X a b - divisionTargetFeature χ a b‖ ≤ E a b)
    (hD : ∀ b, 0 ≤ D b ∧
      1 - (star (divisionTargetFeature χ (r b) b) * X (r b) b).re ≤ D b)
    (hbudget : columnLengthSum E + ∑ b, D b < 1) :
    X ∈ divisionStrictSpectralFeatureBounds observed χ := by
  let K := divisionTargetFeature χ
  have hsq (a b) : ‖X a b - K a b‖ ^ 2 ≤ E a b ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) (hE a b) 2
  have hlength : columnLengthSum E < 1 :=
    (le_add_of_nonneg_right (sum_nonneg fun b _ => (hD b).1)).trans_lt hbudget
  refine ⟨?_, ⟨_, hbudget, ?_⟩⟩
  · change (∑ c ∈ observed, ‖X c.1 c.2 - K c.1 c.2‖ ^ 2) < 1
    calc
      _ ≤ ∑ c ∈ observed, E c.1 c.2 ^ 2 := sum_le_sum fun c _ => hsq c.1 c.2
      _ ≤ ∑ c : Token × Fin 96, E c.1 c.2 ^ 2 :=
        sum_le_sum_of_subset_of_nonneg (subset_univ _) fun c _ _ => sq_nonneg _
      _ ≤ columnLengthSum E ^ 2 := by
        rw [Fintype.sum_prod_type]
        exact sum_sq_le_columnLengthSum_sq E
      _ < 1 := by
        have hnn : 0 ≤ columnLengthSum E := sum_nonneg fun _ _ => Real.sqrt_nonneg _
        simpa using pow_lt_pow_left₀ hlength hnn (by decide : 2 ≠ 0)
  · intro Y hY
    have hupper := nuclearNorm_add_le K (X - K)
    rw [add_sub_cancel, nuclearNorm_divisionTargetFeature] at hupper
    have hres := nuclearNorm_le_columnLengthSum (X - K) E hE
    have hlow (b : Fin 96) : 1 - D b ≤ (star (K (r b) b) * Y (r b) b).re := by
      rw [hY (r b, b) (hseen b)]
      linarith only [(hD b).2]
    have hs := sum_le_sum (s := univ) (fun b _ => hlow b)
    simp only [sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
      Nat.cast_ofNat, mul_one] at hs
    have hlower := hs.trans (matched_phase_sum_le_nuclearNorm r (fun b => K (r b) b)
      (fun b => divisionTargetFeature_norm χ (hrow b) b) Y)
    change nuclearNorm X ≤ nuclearNorm Y + (columnLengthSum E + ∑ b, D b)
    linarith only [hupper, hres, hlower]

example (χ : MulChar (ZMod 97) ℂ) :
    divisionTargetFeature χ ∈ divisionStrictSpectralFeatureBounds
      (univ.image (fun b : Fin 96 => (b.succ, b))) χ := by
  apply divisionStrictSpectralFeatureBounds_of_columns χ _ (Fin.succEmb 96)
    (fun b => Fin.succ_ne_zero b) (fun b => mem_image_of_mem _ (mem_univ b))
    _ (fun _ _ => 0) (fun _ => 0)
  · simp
  · intro b
    have hu := divisionTargetFeature_norm χ (Fin.succ_ne_zero b) b
    change 0 ≤ (0 : ℝ) ∧
      1 - (star (divisionTargetFeature χ b.succ b) * divisionTargetFeature χ b.succ b).re ≤ 0
    rw [Complex.star_def, Complex.conj_mul', hu]
    norm_num
  · simp [columnLengthSum]

end Transformer.Rotate90.CapriMicro
