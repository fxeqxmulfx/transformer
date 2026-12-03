module

public import Transformer.Rotate90.CapriMicro.DivisionSeedNormalRecovery
public import Transformer.Grokking.FlatSpectrum.Training.Scope.TangentRecovery

/-!
# Phase error away from the observations

Source: `review/flat_spectrum.md`, *From the observed block to every nonzero answer*.
Normalize the target phases on the nonzero block. The checked split
certificate controls its additive errors from the masked fit. This
gives an entrywise phase bound when the centered nuclear error is small.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Matrix Grokking.FlatSpectrum Grokking.FlatSpectrum.Training
open Grokking.FlatSpectrum.Training.Scope (norm_entry_le_of_masked_error_and_normal)

/-- The common nonzero phase error bound from a training error radius
and a bound on the centered nuclear component. -/
noncomputable def divisionNonzeroPhaseErrorBound (ρ ν : ℝ) : ℝ :=
  ν + √(14 / 99 : ℝ) * (ρ + ν)

set_option maxRecDepth 4096 in
/-- The exact seed's regular observation certificate transfers a bound
on the masked training error and normal component to every nonzero
numerator, including the held-out cells. -/
theorem divisionSeed_nonzeroPhase_error_le {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table)
    (χ : MulChar (ZMod 97) ℂ) (X : Matrix Token (Fin 96) ℂ) {ρ ν : ℝ} (hρ : 0 ≤ ρ)
    (hfit : (∑ cell ∈ divisionObserved table,
        ‖X cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2) ≤ ρ ^ 2)
    (hnormal : nuclearNorm ((1 - meanProj (Fin 96)) * divisionPhaseNormalizedNonzeroBlock χ X *
      (1 - meanProj (Fin 96))) ≤ ν) (a b : Fin 96) :
    ‖X a.succ b - divisionTargetFeature χ a.succ b‖ ≤ divisionNonzeroPhaseErrorBound ρ ν := by
  classical
  let K := divisionTargetFeature χ
  let F := divisionPhaseNormalizedNonzeroBlock χ X
  let H := F - onesMatrix (Fin 96)
  let Q := meanProj (Fin 96)
  let Ω := divisionObserved table
  let seen : Set (Fin 96 × Fin 96) := {cell | (cell.1.succ, cell.2) ∈ Ω}
  let E := mask (Ω : Set (Token × Fin 96)) (X - K)
  have hK (i j : Fin 96) : star (K i.succ j) * K i.succ j = 1 := by
    rw [Complex.star_def, Complex.conj_mul', divisionTargetFeature_norm χ (Fin.succ_ne_zero i)]
    norm_num
  have hH (i j : Fin 96) : H i j = star (K i.succ j) * (X i.succ j - K i.succ j) := by
    change star (K i.succ j) * X i.succ j - 1 = _
    rw [mul_sub, hK]
  have hmasked : mask seen H = divisionPhaseNormalizedNonzeroBlock χ E := by
    apply Matrix.ext
    intro i j
    simp only [divisionPhaseNormalizedNonzeroBlock, E, mask, of_apply, mem_coe]
    by_cases h : (i.succ, j) ∈ Ω
    · rw [ite_eq_left (show (i, j) ∈ seen from h), ite_eq_left h, hH, Matrix.sub_apply]
    · rw [ite_eq_right (show (i, j) ∉ seen from h), ite_eq_right h, mul_zero]
  have hseenFit : frobeniusSq (mask seen H) ≤ ρ ^ 2 := by
    rw [hmasked]
    apply (frobeniusSq_divisionPhaseNormalizedNonzeroBlock_le χ E).trans
    exact (frobeniusSq_division_observed_mask Ω (X - K)).le.trans hfit
  have hnormalH : nuclearNorm ((1 - Q) * H * (1 - Q)) ≤ ν := by
    have hJ : (1 - Q) * onesMatrix (Fin 96) = 0 := by
      rw [Matrix.sub_mul, Matrix.one_mul, meanProj_mul_onesMatrix, sub_self]
    have he : (1 - Q) * H * (1 - Q) = (1 - Q) * F * (1 - Q) := by
      change (1 - Q) * (F - onesMatrix (Fin 96)) * (1 - Q) = _
      rw [Matrix.mul_sub (1 - Q) F (onesMatrix (Fin 96)), hJ, sub_zero]
    rw [he]
    exact hnormal
  obtain ⟨Y, hsupp, hrow, hcol, hcontract, _, hentries⟩ :=
    divisionSeed_nonzeroBlock_regular_certificate hseed htable
  have hreal (i j : Fin 96) : ((Y i j).re : ℂ) = Y i j := by
    rcases hentries i j with h | h <;> rw [h] <;> norm_num
  have hentry (i j : Fin 96) : (Y i j).re ≤ (33 : ℝ)⁻¹ := by
    rcases hentries i j with h | h <;> rw [h] <;> norm_num
  have h := norm_entry_le_of_masked_error_and_normal (Ω := seen) hreal hsupp hrow hcol
    (d := 33) (κ := 4 / 7) (by norm_num) (by norm_num) (by norm_num) hentry
    (by convert hcontract using 2; norm_num) H hρ hseenFit hnormalH a b
  rw [hH, norm_mul, norm_star, divisionTargetFeature_norm χ (Fin.succ_ne_zero a), one_mul] at h
  rw [divisionNonzeroPhaseErrorBound]
  convert h using 2; norm_num

example {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder 17 = some table)
    (χ : MulChar (ZMod 97) ℂ) (a b : Fin 96) :
    ‖divisionTargetFeature χ a.succ b - divisionTargetFeature χ a.succ b‖ ≤
      divisionNonzeroPhaseErrorBound 0 0 := by
  have he : divisionPhaseNormalizedNonzeroBlock χ (divisionTargetFeature χ) = onesMatrix (Fin 96) := by
    ext i j
    simp only [divisionPhaseNormalizedNonzeroBlock, onesMatrix, of_apply]
    rw [Complex.star_def, Complex.conj_mul', divisionTargetFeature_norm χ (Fin.succ_ne_zero i)]
    norm_num
  apply divisionSeed_nonzeroPhase_error_le (Or.inr rfl) htable χ _ le_rfl
  · simp
  · rw [he, Matrix.sub_mul, Matrix.one_mul, meanProj_mul_onesMatrix, sub_self, Matrix.zero_mul,
      nuclearNorm_zero]

end Transformer.Rotate90.CapriMicro
