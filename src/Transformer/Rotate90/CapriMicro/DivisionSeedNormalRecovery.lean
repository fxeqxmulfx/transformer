module

public import Transformer.Rotate90.CapriMicro.DivisionRegularMask
public import Transformer.Rotate90.CapriMicro.DivisionMatchingLoss
public import Transformer.Grokking.FlatSpectrum.Training.Scope.SupportedNormal
public import Transformer.Grokking.FlatSpectrum.TwoDiagonals

/-!
# A quantitative normal error bound on the exact division splits

Source: `review/flat_spectrum.md`, *Strict nuclear completion certificates on the two splits*.
Remove the target phase and zero row. The signed certificate alignment
costs only the observed error times the certificate's Frobenius norm,
with a separate term for the noise in the objective upper bound.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Matrix Grokking.FlatSpectrum Grokking.FlatSpectrum.Training
open Grokking.FlatSpectrum.Training.Scope (pairing_add_normal_le_nuclearNorm)

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- Read the nonzero block in coordinates where the ideal division
phase is one. The phase change is entrywise multiplication by its conjugate. -/
noncomputable def divisionPhaseNormalizedNonzeroBlock (χ : MulChar (ZMod 97) ℂ)
    (X : Matrix Token (Fin 96) ℂ) : Matrix (Fin 96) (Fin 96) ℂ :=
  Matrix.of fun a b => star (divisionTargetFeature χ a.succ b) * X a.succ b

/-- Removing the zero row and normalizing the nonzero phases does not
increase the nuclear norm. -/
theorem nuclearNorm_divisionPhaseNormalizedNonzeroBlock_le (χ : MulChar (ZMod 97) ℂ)
    (X : Matrix Token (Fin 96) ℂ) :
    nuclearNorm (divisionPhaseNormalizedNonzeroBlock χ X) ≤ nuclearNorm X := by
  let select : Matrix (Fin 96) Token ℂ := Matrix.of fun a j => if j = a.succ then 1 else 0
  let A (i : Fin 96) := star (χ (i.succ.val : ZMod 97))
  let B (j : Fin 96) := star (χ ((divisionDenominator j).val : ZMod 97)⁻¹)
  have hnonzero (i : Fin 96) : (i.succ.val : ZMod 97) ≠ 0 := by
    intro h
    have hv := congrArg ZMod.val h
    rw [ZMod.val_natCast_of_lt i.succ.isLt, ZMod.val_zero] at hv
    exact Fin.succ_ne_zero i (Fin.ext hv)
  have ha (i : Fin 96) : ‖A i‖ = 1 := by
    exact (norm_star _).trans (norm_mulChar_eq_one χ (hnonzero i))
  have hb (j : Fin 96) : ‖B j‖ = 1 := by
    exact (norm_star _).trans (norm_mulChar_eq_one χ (inv_ne_zero (hnonzero j)))
  have hs : IsContraction select := by
    rw [isContraction_iff_sum_norm_sq_le]
    intro v
    simp only [select, mulVec, dotProduct, of_apply, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, ite_true]
    rw [Fin.sum_univ_succ]
    exact le_add_of_nonneg_left (sq_nonneg _)
  have he : divisionPhaseNormalizedNonzeroBlock χ X = diagonal A * (select * X) * diagonal B := by
    ext i j
    rw [mul_diagonal, diagonal_mul, divisionPhaseNormalizedNonzeroBlock, of_apply,
      divisionTargetFeature_eq_vecMulVec, vecMulVec_apply, star_mul']
    simp only [select, Matrix.mul_apply, of_apply, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, ite_true]
    dsimp only [A, B]
    ring
  rw [he, nuclearNorm_diagonal_mul_mul_diagonal ha hb]
  simpa only [Matrix.mul_one] using nuclearNorm_mul_mul_le hs isContraction_one X

/-- Removing the zero row and normalizing the nonzero phases does not
increase the squared Frobenius norm. -/
theorem frobeniusSq_divisionPhaseNormalizedNonzeroBlock_le (χ : MulChar (ZMod 97) ℂ)
    (X : Matrix Token (Fin 96) ℂ) :
    frobeniusSq (divisionPhaseNormalizedNonzeroBlock χ X) ≤ frobeniusSq X := by
  simp only [frobeniusSq, divisionPhaseNormalizedNonzeroBlock, of_apply, norm_mul, norm_star,
    divisionTargetFeature_norm χ (Fin.succ_ne_zero _), one_mul]
  rw [Fin.sum_univ_succ]
  exact le_add_of_nonneg_left (sum_nonneg fun _ _ => sq_nonneg _)

/-- The observed residual norm is the sum over the actual observed cells. -/
theorem frobeniusSq_division_observed_mask (Ω : Finset (Token × Fin 96)) (E : Matrix Token (Fin 96) ℂ) :
    frobeniusSq (Training.mask (Ω : Set (Token × Fin 96)) E) = ∑ cell ∈ Ω, ‖E cell.1 cell.2‖ ^ 2 := by
  classical
  have he (cell : Token × Fin 96) :
      ‖Training.mask (Ω : Set (Token × Fin 96)) E cell.1 cell.2‖ ^ 2 =
        if cell ∈ Ω then ‖E cell.1 cell.2‖ ^ 2 else 0 := by
    simp only [Training.mask, of_apply, mem_coe]
    split_ifs <;> simp
  unfold frobeniusSq
  rw [← sum_product (univ : Finset Token) (univ : Finset (Fin 96))
    (fun cell => ‖Training.mask (Ω : Set (Token × Fin 96)) E cell.1 cell.2‖ ^ 2),
    univ_product_univ]
  simp only [he, ← sum_filter, filter_mem_eq_inter, univ_inter]

set_option maxRecDepth 4096 in
/-- Both unit budgets bound the normal component of the calibrated
nonzero block. The bound also retains the actual training error radius
`ρ` and nuclear excess allowance `η` when either is smaller. -/
theorem divisionSeed_centered_nuclearNorm_le_of_budgets {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table)
    (χ : MulChar (ZMod 97) ℂ) (X : Matrix Token (Fin 96) ℂ) {ρ η : ℝ} (hρ : 0 ≤ ρ) :
    let K := divisionTargetFeature χ
    let Ω := divisionObserved table
    (∑ cell ∈ Ω, ‖X cell.1 cell.2 - K cell.1 cell.2‖ ^ 2) ≤ ρ ^ 2 →
    (∀ Y : Matrix Token (Fin 96) ℂ, (∀ cell ∈ Ω, Y cell.1 cell.2 = X cell.1 cell.2) →
      nuclearNorm X ≤ nuclearNorm Y + η) →
    let P := 1 - meanProj (Fin 96)
    nuclearNorm (P * divisionPhaseNormalizedNonzeroBlock χ X * P) ≤
      (7 / 3) * (η + (√(96 : ℝ) + √(96 / 33 : ℝ)) * ρ) := by
  classical
  dsimp only
  let K := divisionTargetFeature χ
  let Ω := divisionObserved table
  intro hfit hmin
  let E := Training.mask (Ω : Set (Token × Fin 96)) (X - K)
  let F := divisionPhaseNormalizedNonzeroBlock χ X
  let D := divisionPhaseNormalizedNonzeroBlock χ E
  let P := 1 - meanProj (Fin 96)
  have hE : frobeniusSq E ≤ ρ ^ 2 := by
    change frobeniusSq (Training.mask (Ω : Set (Token × Fin 96)) (X - K)) ≤ _
    rw [frobeniusSq_division_observed_mask]
    exact hfit
  have hEn : nuclearNorm E ≤ √(96 : ℝ) * ρ := by
    refine (division_nuclearNorm_le_sqrt_frobenius E).trans ?_
    calc
      √(96 * frobeniusSq E) ≤ √(96 * ρ ^ 2) :=
        Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left hE (by norm_num))
      _ = _ := by rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 96), Real.sqrt_sq hρ]
  have hmatch (cell : Token × Fin 96) (hc : cell ∈ Ω) :
      (K + E) cell.1 cell.2 = X cell.1 cell.2 := by
    simp only [E, Training.mask, of_apply, Matrix.add_apply, Matrix.sub_apply, mem_coe, ite_eq_left hc]
    ring
  have hupper : nuclearNorm F ≤ 96 + √(96 : ℝ) * ρ + η := by
    apply (nuclearNorm_divisionPhaseNormalizedNonzeroBlock_le χ X).trans
    apply (hmin (K + E) hmatch).trans
    exact add_le_add_left ((nuclearNorm_add_le K E).trans
      (add_le_add (nuclearNorm_divisionTargetFeature χ).le hEn)) _
  obtain ⟨Y, hsupp, hrow, hcol, hcontract, hY⟩ := divisionSeed_nonzeroBlock_strict_certificate hseed htable
  have he (a b : Fin 96) (h : (a.succ, b) ∈ Ω) : F a b = (onesMatrix (Fin 96) + D) a b := by
    simp only [F, D, divisionPhaseNormalizedNonzeroBlock, Matrix.add_apply, onesMatrix, of_apply,
      E, Training.mask, mem_coe, ite_eq_left h, Matrix.sub_apply, mul_sub]
    have ht : star (K a.succ b) * K a.succ b = 1 := by
      rw [Complex.star_def, Complex.conj_mul', divisionTargetFeature_norm χ (Fin.succ_ne_zero a)]
      norm_num
    change _ = 1 + (star (K a.succ b) * X a.succ b - star (K a.succ b) * K a.succ b)
    rw [ht]
    ring
  have hpass : pairing Y F = pairing Y (onesMatrix (Fin 96)) + pairing Y D := by
    rw [← pairing_add_right]
    simp only [pairing, trace_conjTranspose_mul]
    congr 1
    refine sum_congr rfl fun a _ => sum_congr rfl fun b _ => ?_
    by_cases h : (a.succ, b) ∈ Ω
    · rw [he a b h]
    · rw [hsupp a b h, star_zero, zero_mul, zero_mul]
  have hbase : pairing Y (onesMatrix (Fin 96)) = 96 := by
    simp only [pairing, trace_conjTranspose_mul, onesMatrix, of_apply, mul_one, Complex.star_def,
      ← map_sum, hrow, map_one, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    norm_num
  have hnoise : |pairing Y D| ≤ √(96 / 33 : ℝ) * ρ := by
    apply abs_pairing_le (by positivity)
    rw [hY, mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 96 / 33)]
    exact mul_le_mul_of_nonneg_left
      ((frobeniusSq_divisionPhaseNormalizedNonzeroBlock_le χ E).trans hE) (by norm_num)
  have hd := pairing_add_normal_le_nuclearNorm hrow hcol (r := 4 / 7)
    (by norm_num) (by norm_num) (by convert hcontract using 2; norm_num) F
  rw [hpass, hbase] at hd
  change nuclearNorm (P * F * P) ≤ _
  linarith only [hupper, hd, (abs_le.mp hnoise).1]

example {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder 17 = some table)
    (χ : MulChar (ZMod 97) ℂ) :
    let P := 1 - meanProj (Fin 96)
    nuclearNorm (P * divisionPhaseNormalizedNonzeroBlock χ (divisionTargetFeature χ) * P) ≤
      (7 / 3 : ℝ) * 96 := by
  have h := divisionSeed_centered_nuclearNorm_le_of_budgets (Or.inr rfl) htable χ
    (divisionTargetFeature χ) (ρ := 0) (η := 96) le_rfl
    (by simp only [sub_self, norm_zero, zero_pow two_ne_zero, sum_const_zero, le_rfl])
    (fun Y _ => by rw [nuclearNorm_divisionTargetFeature]; linarith [nuclearNorm_nonneg Y])
  simpa only [mul_zero, add_zero] using h

end Transformer.Rotate90.CapriMicro
