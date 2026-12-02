module

public import Transformer.Rotate90.CapriMicro.DivisionMatchingLoss

/-!
# Centering the division phase table at its matched magnitude

Sources: `review/flat_spectrum.md`, *Theorem G for moduli one* and
*Minibatch AdamW on the same split*. Every completion has nuclear
norm at least the sum of the observed matching's magnitudes. Fit the
common scale of the ideal phase table to this sum. The fitted table
has exactly that nuclear norm, so only the residual enters the
upper bound on the nuclear excess.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Matrix Grokking.FlatSpectrum

/-- The common magnitude inferred from one observed entry per column. -/
noncomputable def divisionMatchingScale (r : Fin 96 ↪ Token) (X : Matrix Token (Fin 96) ℂ) : ℝ :=
  (∑ b, ‖X (r b) b‖) / 96

/-- The phase residual after removing the calibrated rank-one table. -/
noncomputable def divisionCenteredResidual (χ : MulChar (ZMod 97) ℂ) (r : Fin 96 ↪ Token)
    (X : Matrix Token (Fin 96) ℂ) : Matrix Token (Fin 96) ℂ :=
  X - divisionMatchingScale r X • divisionTargetFeature χ

/-- A scaled rank-one reference and a lower bound on a competing
completion give an upper bound on the spectral excess. -/
theorem division_nuclearGap_le_of_scale (χ : MulChar (ZMod 97) ℂ)
    (X Y : Matrix Token (Fin 96) ℂ) {ρ : ℝ} (hn : 0 ≤ ρ)
    (hcost : 96 * ρ ≤ nuclearNorm Y) :
    nuclearNorm X ≤ nuclearNorm Y + √(96 * frobeniusSq (X - ρ • divisionTargetFeature χ)) := by
  let K := ρ • divisionTargetFeature χ
  have hl : nuclearNorm K ≤ nuclearNorm Y := by
    rw [nuclearNorm_real_smul hn, nuclearNorm_divisionTargetFeature, mul_comm]
    exact hcost
  have hu := nuclearNorm_add_le K (X - K)
  rw [add_sub_cancel] at hu
  exact hu.trans (add_le_add hl (division_nuclearNorm_le_sqrt_frobenius _))

/-- An observed matching bounds the minimum completion cost from below,
and a rank-one table with the same cost isolates the residual. -/
theorem division_nuclearGap_le_centered (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token)
    (hseen : ∀ b, (r b, b) ∈ observed) (X Y : Matrix Token (Fin 96) ℂ)
    (hY : ∀ cell ∈ observed, Y cell.1 cell.2 = X cell.1 cell.2) :
    nuclearNorm X ≤ nuclearNorm Y + √(96 * frobeniusSq (divisionCenteredResidual χ r X)) := by
  have hr : 0 ≤ divisionMatchingScale r X :=
    div_nonneg (sum_nonneg fun _ _ => norm_nonneg _) (by norm_num)
  apply division_nuclearGap_le_of_scale χ X Y hr
  have hm : (∑ b, ‖Y (r b) b‖) = ∑ b, ‖X (r b) b‖ :=
    sum_congr rfl fun b _ => congrArg norm (hY (r b, b) (hseen b))
  have hcost : 96 * divisionMatchingScale r X = ∑ b, ‖X (r b) b‖ := by
    unfold divisionMatchingScale
    ring
  rw [hcost, ← hm]
  exact matched_norm_sum_le_nuclearNorm r Y

/-- For a common scalar multiple of the ideal phase code, matching
calibration recovers the actual magnitude exactly. -/
theorem divisionMatchingScale_scaled_target (χ : MulChar (ZMod 97) ℂ) (r : Fin 96 ↪ Token)
    (hrow : ∀ b, r b ≠ 0) {ρ : ℝ} (hρ : 0 ≤ ρ) :
    divisionMatchingScale r (ρ • divisionTargetFeature χ) = ρ := by
  unfold divisionMatchingScale
  have hs : (∑ b, ‖(ρ • divisionTargetFeature χ) (r b) b‖) = ∑ _ : Fin 96, ρ := by
    apply sum_congr rfl
    intro b _
    rw [Matrix.smul_apply, norm_smul, Real.norm_of_nonneg hρ, divisionTargetFeature_norm χ (hrow b),
      mul_one]
  rw [hs]
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_ofNat]
  ring

private theorem norm_target_le_one (χ : MulChar (ZMod 97) ℂ) (a : Token) (b : Fin 96) :
    ‖divisionTargetFeature χ a b‖ ≤ 1 :=
  DirichletCharacter.norm_le_one χ _

private theorem norm_sub_target_le {χ : MulChar (ZMod 97) ℂ} {ρ : ℝ}
    {X : Matrix Token (Fin 96) ℂ} (hρ : |ρ - 1| ≤ 1 / 100)
    (a : Token) (b : Fin 96) :
    ‖X a b - divisionTargetFeature χ a b‖ ≤ ‖(X - ρ • divisionTargetFeature χ) a b‖ + 1 / 100 := by
  let K := divisionTargetFeature χ a b
  have he : X a b - K = (X - ρ • divisionTargetFeature χ) a b + (ρ - 1) • K := by
    simp only [Matrix.sub_apply, Matrix.smul_apply, Complex.real_smul,
      Complex.ofReal_sub, Complex.ofReal_one, K]
    ring
  rw [he]
  refine (norm_add_le ..).trans (add_le_add_right ?_ _)
  rw [norm_smul, Real.norm_eq_abs]
  exact (mul_le_mul_of_nonneg_left (norm_target_le_one χ a b) (abs_nonneg _)).trans
    (by simpa only [mul_one] using hρ)

/-- A small centered residual and calibration within one percent of unit
scale also satisfy the code budget on any mask of at most 4,656 cells. -/
theorem division_codeError_lt_one_of_scale (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (X : Matrix Token (Fin 96) ℂ) {ρ : ℝ}
    (hcard : observed.card ≤ 4656) (hρ : |ρ - 1| ≤ 1 / 100)
    (hR : frobeniusSq (X - ρ • divisionTargetFeature χ) < 1 / 96) :
    (∑ cell ∈ observed, ‖X cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2) < 1 := by
  let R := X - ρ • divisionTargetFeature χ
  have hs (a : Token) (b : Fin 96) :
      ‖X a b - divisionTargetFeature χ a b‖ ^ 2 ≤ 2 * ‖R a b‖ ^ 2 + 2 * (1 / 100 : ℝ) ^ 2 :=
    (pow_le_pow_left₀ (norm_nonneg _) (norm_sub_target_le hρ a b) 2).trans
      (by nlinarith only [sq_nonneg (‖R a b‖ - 1 / 100)])
  have hm := sum_le_sum (s := observed) fun cell _ => hs cell.1 cell.2
  rw [sum_add_distrib, ← mul_sum, sum_const, nsmul_eq_mul] at hm
  have hpart : (∑ cell ∈ observed, ‖R cell.1 cell.2‖ ^ 2) ≤ frobeniusSq R := by
    have hfull : (∑ cell ∈ observed, ‖R cell.1 cell.2‖ ^ 2) ≤
        ∑ cell : Token × Fin 96, ‖R cell.1 cell.2‖ ^ 2 :=
      sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => sq_nonneg _)
    simpa only [frobeniusSq, Fintype.sum_prod_type] using hfull
  have hn : (observed.card : ℝ) ≤ 4656 := by exact_mod_cast hcard
  linarith only [hm, hpart, hR, hn]

/-- Apply the general scale estimate to the calibrated matching magnitude. -/
theorem division_codeError_lt_one_of_centered (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token) (X : Matrix Token (Fin 96) ℂ)
    (hcard : observed.card ≤ 4656) (hρ : |divisionMatchingScale r X - 1| ≤ 1 / 100)
    (hR : frobeniusSq (divisionCenteredResidual χ r X) < 1 / 96) :
    (∑ cell ∈ observed, ‖X cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2) < 1 :=
  division_codeError_lt_one_of_scale χ observed X hcard hρ hR

/-- Common attenuation can leave zero nuclear excess even when every
nonzero target magnitude changes. -/
theorem division_scaled_target_nuclear_min (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token)
    (hrow : ∀ b, r b ≠ 0) (hseen : ∀ b, (r b, b) ∈ observed)
    {ρ : ℝ} (hρ : 0 ≤ ρ) (Y : Matrix Token (Fin 96) ℂ)
    (hY : ∀ cell ∈ observed, Y cell.1 cell.2 = (ρ • divisionTargetFeature χ) cell.1 cell.2) :
    nuclearNorm (ρ • divisionTargetFeature χ) ≤ nuclearNorm Y := by
  have h := division_nuclearGap_le_centered χ observed r hseen _ Y hY
  simpa only [divisionCenteredResidual, divisionMatchingScale_scaled_target χ r hrow hρ,
    sub_self, frobeniusSq, Matrix.zero_apply, norm_zero, zero_pow (by decide : 2 ≠ 0),
    sum_const_zero, mul_zero, Real.sqrt_zero, add_zero] using h

example (χ : MulChar (ZMod 97) ℂ) :
    nuclearNorm ((99 / 100 : ℝ) • divisionTargetFeature χ) ≤
      nuclearNorm ((99 / 100 : ℝ) • divisionTargetFeature χ) := by
  let r : Fin 96 ↪ Token := ⟨Fin.succ, Fin.succ_injective _⟩
  let entries : Finset (Token × Fin 96) := univ.image (fun b : Fin 96 => (r b, b))
  apply division_scaled_target_nuclear_min χ entries r (ρ := 99 / 100)
  · intro b
    change b.succ ≠ (0 : Fin 97)
    exact Fin.succ_ne_zero b
  · intro b
    change (r b, b) ∈ univ.image (fun j : Fin 96 => (r j, j))
    exact mem_image_of_mem _ (mem_univ b)
  · norm_num
  · intro cell _
    rfl

end Transformer.Rotate90.CapriMicro
