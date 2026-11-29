module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.CharacterGram

/-!
# The character Gram of a finite batch

Each occurrence in the batch contributes a row, including repeated residues.
Its normalized Gram is the character-frequency Gram for the batch counts,
so its spectrum is read from these frequencies with multiplicities.
-/

public section

open Finset Matrix

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩
local notation "Units97" => (ZMod 97)ˣ
local notation "Characters97" => MulChar (ZMod 97) ℂ

/-- The empirical frequency of a quotient in a batch with `m` take indices. -/
@[expose] noncomputable def primeDivisionBatchFrequency97 {m : ℕ} (batch : Fin m → Units97)
    (q : Units97) : ℝ :=
  ((Finset.univ.filter fun i => batch i = q).card : ℝ) / m

/-- The normalized character Gram of the batch, weighted by the empirical frequencies. -/
@[expose] noncomputable def primeDivisionBatchGram97 {m : ℕ} (batch : Fin m → Units97) :
    Matrix Characters97 Characters97 ℂ :=
  characterFrequencyGram97 (primeDivisionBatchFrequency97 batch)

theorem primeDivisionBatchFrequency97_eq_sum {m : ℕ} (batch : Fin m → Units97) (q : Units97) :
    primeDivisionBatchFrequency97 batch q =
      (∑ i : Fin m, if batch i = q then (1 : ℝ) else 0) / m := by
  rw [primeDivisionBatchFrequency97, Finset.card_eq_sum_ones, Nat.cast_sum, Finset.sum_filter]
  simp only [Nat.cast_one]

/-- The character design matrix, with one row for each draw. -/
@[expose] def primeDivisionBatchCharacterMatrix97 {m : ℕ} (batch : Fin m → Units97) :
    Matrix (Fin m) Characters97 ℂ := fun i χ => χ (batch i)

/-- Counting duplicate rows gives the same matrix as weighting by the quotient frequencies. -/
theorem primeDivisionBatchGram97_eq_gram {m : ℕ} (batch : Fin m → Units97) :
    primeDivisionBatchGram97 batch =
      let V := primeDivisionBatchCharacterMatrix97 batch
      ((m : ℂ)⁻¹) • (Vᴴ * V) := by
  ext χ η
  let V := primeDivisionBatchCharacterMatrix97 batch
  change primeDivisionBatchGram97 batch χ η = (((m : ℂ)⁻¹) • (Vᴴ * V)) χ η
  rw [primeDivisionBatchGram97, characterFrequencyGram97_apply, Matrix.smul_apply, Matrix.mul_apply]
  simp only [Matrix.conjTranspose_apply, smul_eq_mul]
  dsimp [V, primeDivisionBatchCharacterMatrix97]
  rw [← Finset.sum_fiberwise' Finset.univ batch (fun q => (starRingEnd ℂ) (χ q) * η q), Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro q _
  simp only [primeDivisionBatchFrequency97, Complex.ofReal_div, Complex.ofReal_natCast,
    Finset.sum_const, nsmul_eq_mul]
  ring

/-- Any uniform error bound on the normalized batch frequencies bounds every Gram eigenvalue. -/
theorem primeDivisionBatchGram97_spectrum_le {m : ℕ} (batch : Fin m → Units97) {E : ℝ}
    (h : ∀ q, |96 * primeDivisionBatchFrequency97 batch q - 1| ≤ E)
    (z : ℂ) (hz : z ∈ spectrum ℂ (primeDivisionBatchGram97 batch)) :
    z.im = 0 ∧ |z.re - 1| ≤ E := by
  rw [primeDivisionBatchGram97, mem_spectrum_characterFrequencyGram97_iff] at hz
  obtain ⟨q, rfl⟩ := hz
  exact ⟨Complex.ofReal_im _, by simpa only [Complex.ofReal_re] using h q⟩

/-- Uniform deviations from the prime frequencies enlarge the population
spectral interval by at most the specified deviation radius. -/
theorem primeDivisionBatchGram97_spectrum_le_of_deviation (b : Units97) (x : ℝ)
    {m : ℕ} (batch : Fin m → Units97) {δ : ℝ}
    (h : ∀ q, |96 * (primeDivisionBatchFrequency97 batch q - primeDivisionFrequency97 b q x)| ≤ δ)
    (z : ℂ) (hz : z ∈ spectrum ℂ (primeDivisionBatchGram97 batch)) :
    z.im = 0 ∧ |z.re - 1| ≤ primeDivisionRelativeError97 b x + δ := by
  refine primeDivisionBatchGram97_spectrum_le batch (fun q => ?_) z hz
  rw [show 96 * primeDivisionBatchFrequency97 batch q - 1 =
    (96 * primeDivisionFrequency97 b q x - 1) +
      96 * (primeDivisionBatchFrequency97 batch q - primeDivisionFrequency97 b q x) by ring]
  exact (abs_add_le _ _).trans (add_le_add (abs_primeDivisionFrequency97_le b q x) (h q))

example := primeDivisionBatchGram97_eq_gram (m := 1) (fun _ => 1)
example := primeDivisionBatchFrequency97_eq_sum (m := 1) (fun _ => 1) 1

end Transformer.Grokking.FiniteRecovery
