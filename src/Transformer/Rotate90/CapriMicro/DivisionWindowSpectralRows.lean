module

public import Transformer.Rotate90.CapriMicro.DivisionWindowControlFeasibility
public import Transformer.Rotate90.CapriMicro.DivisionSupportedSpectralInward

/-!
# Exact spectral rows for a controlled AdamW exit

Source: `review/flat_spectrum.md`, *Explicit rows for the controlled-exit test*.
An active training budget gives one row. At an active nuclear-cap
witness, the rows give its differences from the tight full dual face.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Set Matrix Grokking.FlatSpectrum
open Grokking.FlatSpectrum.Training
open Grokking.FlatSpectrum.Training.Scope

private noncomputable def errorSlopeMap (observed : Finset (Token × Fin 96))
    (K X : Matrix Token (Fin 96) ℂ) : Matrix Token (Fin 96) ℂ →ₗ[ℝ] ℝ where
  toFun U := observedErrorSlope observed K X U
  map_add' U V := by
    unfold observedErrorSlope
    simp only [Matrix.add_apply, mul_add, Complex.add_re, sum_add_distrib]
  map_smul' t U := by
    change observedErrorSlope observed K X (t • U) = t * observedErrorSlope observed K X U
    unfold observedErrorSlope
    rw [mul_sum]
    refine sum_congr rfl fun p _ => ?_
    rw [Matrix.smul_apply, Complex.real_smul, mul_left_comm, Complex.re_ofReal_mul]
    ring

private noncomputable def pairingMap (Z : Matrix Token (Fin 96) ℂ) :
    Matrix Token (Fin 96) ℂ →ₗ[ℝ] ℝ where
  toFun := pairing Z
  map_add' U V := pairing_add_right Z U V
  map_smul' t U := pairing_smul_right t Z U

/-- For fixed table derivatives, the observed-error row and the supported
nuclear witness rows are present precisely at active bounds. -/
noncomputable def divisionWindowSpectralRows {k : ℕ} (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) (Z : Matrix Token (Fin 96) ℂ)
    (L : (DivisionWindowControl k → ℝ) →ₗ[ℝ] Matrix Token (Fin 96) ℂ) :
    Set (DivisionWindowControl k → ℝ) := by
  classical
  let X := divisionFeature χ w
  let K := divisionTargetFeature χ
  let V (j : DivisionWindowControl k) := L (Pi.single j 1)
  exact (if observedSquaredError observed K X = 1
    then {fun j => -observedErrorSlope observed K X (V j)} else ∅) ∪
    (if nuclearNorm X - pairing Z X = 1
    then (fun W j => pairing Z (V j) - pairing W (V j)) '' nuclearCompletionDualFace univ X else ∅)

theorem isCompact_divisionWindowSpectralRows {k : ℕ} (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) (Z : Matrix Token (Fin 96) ℂ)
    (L : (DivisionWindowControl k → ℝ) →ₗ[ℝ] Matrix Token (Fin 96) ℂ) :
    IsCompact (divisionWindowSpectralRows χ observed w Z L) := by
  classical
  unfold divisionWindowSpectralRows
  apply IsCompact.union
  · split_ifs
    · exact isCompact_singleton
    · exact isCompact_empty
  · split_ifs
    · exact (isCompact_nuclearCompletionDualFace _ _).image
        (continuous_pi fun j => continuous_const.sub (continuous_pairing continuous_id continuous_const))
    · exact isCompact_empty

/-- Positive spectral rows give inward motion for the exact budgets,
using the chosen supported witness. The supplied table derivative need
only agree with the native tangent for this control vector. -/
theorem divisionWindowSpectralRows_inward {k : ℕ} (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w u : Weights 8 16 4)
    (Z : Matrix Token (Fin 96) ℂ) (hZ : Z ∈ nuclearCompletionDualSet (↑observed : Set (Token × Fin 96)))
    (L : (DivisionWindowControl k → ℝ) →ₗ[ℝ] Matrix Token (Fin 96) ℂ)
    (a : DivisionWindowControl k → ℝ)
    (hL : L a = Matrix.of (divisionPhaseRightTangent χ w u))
    (hfit : observedSquaredError observed (divisionTargetFeature χ) (divisionFeature χ w) ≤ 1)
    (hcap : nuclearNorm (divisionFeature χ w) - pairing Z (divisionFeature χ w) ≤ 1)
    (hrows : ∀ x ∈ divisionWindowSpectralRows χ observed w Z L, 0 < ∑ j, a j * x j) :
    HasDivisionInwardSpectralBudgets χ observed w u := by
  classical
  apply HasDivisionInwardCompletionWitness.inwardSpectralBudgets (Z := Z)
  let X := divisionFeature χ w
  let K := divisionTargetFeature χ
  let U := divisionPhaseRightTangent χ w u
  refine ⟨hZ, hfit, ?_, hcap, ?_⟩
  · change observedSquaredError observed K X = 1 → observedErrorSlope observed K X U < 0
    intro hactive
    let score := (-errorSlopeMap observed K X).comp L
    have hmem : (fun j => score (Pi.single j 1)) ∈ divisionWindowSpectralRows χ observed w Z L := by
      apply Or.inl
      change (fun j => -observedErrorSlope observed K X (L (Pi.single j 1))) ∈
        (if observedSquaredError observed K X = 1 then
          {fun j => -observedErrorSlope observed K X (L (Pi.single j 1))} else ∅)
      rw [ite_eq_left hactive]
      exact mem_singleton _
    have h := hrows _ hmem
    rw [← divisionWindowControl_row_apply] at h
    change 0 < -observedErrorSlope observed K X (L a) at h
    rw [hL] at h
    exact neg_pos.mp h
  · change nuclearNorm X - pairing Z X = 1 →
      ∀ W ∈ nuclearCompletionDualFace univ X, pairing W U < pairing Z U
    intro hactive W hW
    let score := (pairingMap Z - pairingMap W).comp L
    have hmem : (fun j => score (Pi.single j 1)) ∈ divisionWindowSpectralRows χ observed w Z L := by
      apply Or.inr
      change (fun j => pairing Z (L (Pi.single j 1)) - pairing W (L (Pi.single j 1))) ∈
        (if nuclearNorm X - pairing Z X = 1 then
          (fun V j => pairing Z (L (Pi.single j 1)) - pairing V (L (Pi.single j 1))) ''
            nuclearCompletionDualFace univ X else ∅)
      rw [ite_eq_left hactive]
      exact mem_image_of_mem _ hW
    have h := hrows _ hmem
    rw [← divisionWindowControl_row_apply] at h
    change 0 < pairing Z (L a) - pairing W (L a) at h
    rw [hL] at h
    exact sub_pos.mp h

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  isCompact_divisionWindowSpectralRows (k := 1) χ Finset.univ w 0 0

end Transformer.Rotate90.CapriMicro
