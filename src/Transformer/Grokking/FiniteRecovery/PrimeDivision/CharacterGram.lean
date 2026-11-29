module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.FrequencyEstimate
public import Transformer.Grokking.FlatSpectrum.ProductCharacters
public import Mathlib.LinearAlgebra.Matrix.Charpoly.Eigs
import Transformer.GRH

/-!
# The character Gram matrix of prime division samples

The character bank of `FlatSpectrum.FeatureCodes.PoweredDivision` is sampled
at each prime numerator with nonzero residue. Character orthogonality gives
the full characteristic polynomial, including multiplicities. The frequency
bound from GRH then gives the spectral interval.
-/

public section

open Filter Finset Matrix

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

local notation "Units97" => (ZMod 97)ˣ
local notation "Characters97" => MulChar (ZMod 97) ℂ

/-- The matrix with one row per prime numerator and one column per character. -/
@[expose] noncomputable def primeDivisionCharacterMatrix97 (b : Units97) (x : ℝ) :
    Matrix (primeUnitNumerators97 x) Characters97 ℂ :=
  fun a χ => χ (primeUnitQuotient97 b a)

/-- The sample Gram matrix with normalization by the number of unit prime numerators. -/
@[expose] noncomputable def primeDivisionCharacterGram97 (b : Units97) (x : ℝ) :
    Matrix Characters97 Characters97 ℂ :=
  ((↑((primeUnitNumerators97 x).card) : ℂ)⁻¹) •
    ((primeDivisionCharacterMatrix97 b x)ᴴ * primeDivisionCharacterMatrix97 b x)

@[expose] def characterTable97 : Matrix Units97 Characters97 ℂ := fun q χ => χ q

/-- Character Gram formed with one real weight for each unit residue. -/
@[expose] noncomputable def characterFrequencyGram97 (w : Units97 → ℝ) :
    Matrix Characters97 Characters97 ℂ :=
  characterTable97ᴴ * (Matrix.diagonal fun q => (w q : ℂ)) * characterTable97

theorem characterFrequencyGram97_apply (w : Units97 → ℝ) (χ η : Characters97) :
    characterFrequencyGram97 w χ η = ∑ q : Units97, star (χ q) * (w q : ℂ) * η q := by
  rw [characterFrequencyGram97, Matrix.mul_apply]
  simp only [Matrix.mul_diagonal,
    Matrix.conjTranspose_apply, characterTable97]

/-- The character table has orthogonal rows of squared norm 96. -/
theorem characterTable97_mul_conjTranspose :
    characterTable97 * characterTable97ᴴ = Matrix.diagonal (fun _ : Units97 => (96 : ℂ)) := by
  ext s t
  rw [Matrix.mul_apply, Matrix.diagonal_apply]
  have h := FlatSpectrum.sum_star_mulChar_mul (p := 97) t.ne_zero (s : ZMod 97)
  have he : (s : ZMod 97) = (t : ZMod 97) ↔ s = t := Units.ext_iff.symm
  simp only [characterTable97, Matrix.conjTranspose_apply, he] at h ⊢
  rw [show ((97 : ℕ) : ℂ) - 1 = 96 by norm_num] at h
  simpa only [mul_comm] using h

private theorem primeDivisionCharacterGram97_eq (b : Units97) (x : ℝ) :
    primeDivisionCharacterGram97 b x = characterFrequencyGram97 (fun q => primeDivisionFrequency97 b q x) := by
  ext χ η
  rw [primeDivisionCharacterGram97, Matrix.smul_apply, Matrix.mul_apply, characterFrequencyGram97_apply]
  simp only [smul_eq_mul, Matrix.conjTranspose_apply, primeDivisionCharacterMatrix97]
  rw [sum_primeUnitQuotient97 b x (fun q => star (χ q) * η q), Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro q _
  simp only [nsmul_eq_mul, primeDivisionFrequency97, Complex.ofReal_div, Complex.ofReal_natCast]
  ring

/-- The characteristic polynomial of a weighted character Gram, with multiplicities. -/
theorem characterFrequencyGram97_charpoly (w : Units97 → ℝ) :
    (characterFrequencyGram97 w).charpoly =
      ∏ q : Units97, (Polynomial.X - Polynomial.C (↑(96 * w q) : ℂ)) := by
  classical
  let D : Matrix Units97 Units97 ℂ := Matrix.diagonal (fun q => (w q : ℂ))
  let A := characterTable97ᴴ * D
  have hc : Fintype.card Units97 = Fintype.card Characters97 := by
    rw [ZMod.card_units, FlatSpectrum.card_mulChar]
  have he : characterTable97 * A = Matrix.diagonal
      (fun q : Units97 => (↑(96 * w q) : ℂ)) := by
    dsimp [A, D]
    rw [← Matrix.mul_assoc, characterTable97_mul_conjTranspose, Matrix.diagonal_mul_diagonal]
    simp only [Complex.ofReal_mul, Complex.ofReal_ofNat]
  rw [characterFrequencyGram97]
  change (A * characterTable97).charpoly = _
  rw [Matrix.charpoly_mul_comm_of_le A characterTable97 hc.le, ← hc, Nat.sub_self,
    pow_zero, one_mul, he, Matrix.charpoly_diagonal]

/-- These class weights are exactly the possible eigenvalues of the weighted character Gram. -/
theorem mem_spectrum_characterFrequencyGram97_iff (w : Units97 → ℝ) (z : ℂ) :
    z ∈ spectrum ℂ (characterFrequencyGram97 w) ↔ ∃ q : Units97, z = (↑(96 * w q) : ℂ) := by
  rw [Matrix.mem_spectrum_iff_isRoot_charpoly, characterFrequencyGram97_charpoly]
  simp only [Polynomial.IsRoot, Polynomial.eval_prod, Polynomial.eval_sub, Polynomial.eval_X,
    Polynomial.eval_C, Finset.prod_eq_zero_iff, Finset.mem_univ, true_and, sub_eq_zero]

/-- The eigenvalue multiset of the empirical character Gram consists of the weights `96 p_X(q)`. -/
theorem primeDivisionCharacterGram97_charpoly (b : Units97) (x : ℝ) :
    (primeDivisionCharacterGram97 b x).charpoly =
      ∏ q : Units97, (Polynomial.X - Polynomial.C (↑(96 * primeDivisionFrequency97 b q x) : ℂ)) := by
  rw [primeDivisionCharacterGram97_eq, characterFrequencyGram97_charpoly]

/-- Each spectral value is the relative frequency of a unit quotient, scaled by 96. -/
theorem mem_spectrum_primeDivisionCharacterGram97_iff (b : Units97) (x : ℝ) (z : ℂ) :
    z ∈ spectrum ℂ (primeDivisionCharacterGram97 b x) ↔
      ∃ q : Units97, z = (↑(96 * primeDivisionFrequency97 b q x) : ℂ) := by
  rw [primeDivisionCharacterGram97_eq, mem_spectrum_characterFrequencyGram97_iff]

/-- The full multiplicative character bank interpolates any complex label on the units. -/
theorem exists_unitCharacterCoefficients97 (label : Units97 → ℂ) :
    ∃ w : Characters97 → ℂ, ∀ q : Units97, (∑ χ : Characters97, χ q * w χ) = label q := by
  let w := (96 : ℂ)⁻¹ • (characterTable97ᴴ *ᵥ label)
  have hw : characterTable97 *ᵥ w = label := by
    dsimp [w]
    rw [Matrix.mulVec_smul, Matrix.mulVec_mulVec, characterTable97_mul_conjTranspose]
    funext q
    rw [Pi.smul_apply, Matrix.mulVec_diagonal, smul_eq_mul, ← mul_assoc,
      inv_mul_cancel₀ (by norm_num : (96 : ℂ) ≠ 0), one_mul]
  refine ⟨w, fun q => ?_⟩
  simpa only [Matrix.mulVec, dotProduct, characterTable97] using congrFun hw q

/-- GRH places the eigenvalues of the prime-sample character Gram matrix in a real band
centered at one, with half-width `O(log² x / √x)` uniformly in the denominator. -/
theorem eventually_primeDivisionCharacterGram97_spectrum_le_of_grh (grh : DirichletLZerosOnLine) :
    ∃ C > 0, ∀ᶠ x : ℝ in atTop, ∀ b : Units97, ∀ z ∈ spectrum ℂ (primeDivisionCharacterGram97 b x),
      z.im = 0 ∧ |z.re - 1| ≤ C * (Real.log x ^ 2 / Real.sqrt x) := by
  obtain ⟨C, hC, h⟩ := eventually_primeDivisionRelativeError97_le_of_grh grh
  refine ⟨C, hC, h.mono fun x hx b z hz => ?_⟩
  obtain ⟨q, rfl⟩ := (mem_spectrum_primeDivisionCharacterGram97_iff b x z).mp hz
  simp only [Complex.ofReal_im, Complex.ofReal_re, true_and]
  exact (abs_primeDivisionFrequency97_le b q x).trans (hx b)

example := primeDivisionCharacterGram97_charpoly 1 1000
example := mem_spectrum_primeDivisionCharacterGram97_iff 1 1000 1
example := eventually_primeDivisionCharacterGram97_spectrum_le_of_grh
  Transformer.GRH.LFunction_eq_zero_re

end Transformer.Grokking.FiniteRecovery
