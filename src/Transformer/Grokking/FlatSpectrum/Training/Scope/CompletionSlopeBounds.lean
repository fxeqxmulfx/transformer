module

public import Transformer.Grokking.FlatSpectrum.Training.Scope.CompletionSlope

/-!
# Robust slopes of the exact nuclear excess

Source: `review/flat_spectrum.md`, *Finite histories for exact right slopes*.
Each support slope is nonexpansive in the nuclear norm of the tangent.
The excess, which subtracts two support slopes, has a factor of two.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training.Scope

open Matrix Set Filter

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- The maximum tangent pairing over the tight supported contractions. -/
noncomputable def nuclearCompletionSlope (Ω : Set (m × n)) (X U : Matrix m n ℂ) : ℝ :=
  sSup ((fun Z => pairing Z U) '' nuclearCompletionDualFace Ω X)

theorem nuclearCompletionSlope_isGreatest (Ω : Set (m × n)) (X U : Matrix m n ℂ) :
    IsGreatest ((fun Z => pairing Z U) '' nuclearCompletionDualFace Ω X)
      (nuclearCompletionSlope Ω X U) := by
  obtain ⟨Z, hZ, hmax⟩ := (isCompact_nuclearCompletionDualFace Ω X).exists_isMaxOn
    (nuclearCompletionDualFace_nonempty Ω X) (continuous_pairing continuous_id continuous_const).continuousOn
  have h : IsGreatest ((fun Z => pairing Z U) '' nuclearCompletionDualFace Ω X) (pairing Z U) := by
    refine ⟨mem_image_of_mem _ hZ, ?_⟩
    rintro _ ⟨W, hW, rfl⟩
    exact hmax hW
  rwa [nuclearCompletionSlope, h.csSup_eq]

private theorem nuclearCompletionSlope_sub_le (Ω : Set (m × n)) (X U V : Matrix m n ℂ) :
    nuclearCompletionSlope Ω X U - nuclearCompletionSlope Ω X V ≤ nuclearNorm (U - V) := by
  obtain ⟨Z, hZ, hz⟩ := (nuclearCompletionSlope_isGreatest Ω X U).1
  have hv := (nuclearCompletionSlope_isGreatest Ω X V).2 (mem_image_of_mem _ hZ)
  calc
    _ ≤ pairing Z U - pairing Z V := by rw [← hz]; exact sub_le_sub_left hv _
    _ = pairing Z (U - V) := (pairing_sub_right _ _ _).symm
    _ ≤ _ := (Complex.re_le_norm _).trans (norm_trace_le_nuclearNorm hZ.1.1 _)

/-- The exact right slope of the nuclear excess as a function of the
table tangent, without a rank assumption on the table. -/
noncomputable def nuclearExcessSlope (Ω : Set (m × n)) (X U : Matrix m n ℂ) : ℝ :=
  nuclearCompletionSlope univ X U - nuclearCompletionSlope Ω X U

/-- A tangent error of nuclear norm at most r changes the excess
slope by at most twice r, including when the tight faces have ties. -/
theorem abs_nuclearExcessSlope_sub_le (Ω : Set (m × n)) (X U V : Matrix m n ℂ) :
    |nuclearExcessSlope Ω X U - nuclearExcessSlope Ω X V| ≤ 2 * nuclearNorm (U - V) := by
  have hswap : nuclearNorm (V - U) = nuclearNorm (U - V) := by
    rw [← neg_sub U V, ← neg_one_smul ℝ (U - V), nuclearNorm_real_smul_eq_abs]
    simp only [abs_neg, abs_one, one_mul]
  have h₁ := nuclearCompletionSlope_sub_le Set.univ X U V
  have h₂ := nuclearCompletionSlope_sub_le Ω X V U
  have h₃ := nuclearCompletionSlope_sub_le Set.univ X V U
  have h₄ := nuclearCompletionSlope_sub_le Ω X U V
  rw [hswap] at h₂ h₃
  unfold nuclearExcessSlope
  exact abs_le.mpr ⟨by linarith only [h₃, h₄], by linarith only [h₁, h₂]⟩

/-- This slope is the derivative along the supplied table curve. -/
theorem hasDerivWithinAt_nuclearExcess_with_slope (Ω : Set (m × n))
    {X : ℝ → Matrix m n ℂ} {U : Matrix m n ℂ}
    (hX : ∀ i j, HasDerivWithinAt (fun t => X t i j) (U i j) (Ioi 0) 0) :
    HasDerivWithinAt (fun t => nuclearNorm (X t) - nuclearCompletionCost Ω (X t))
      (nuclearExcessSlope Ω (X 0) U) (Ioi 0) 0 := by
  obtain ⟨f, r, hf, hr, hd⟩ := hasDerivWithinAt_nuclearCompletionExcess Ω hX
  simpa only [nuclearExcessSlope, nuclearCompletionSlope, hf.csSup_eq, hr.csSup_eq] using hd

example (X U V : Matrix (Fin 2) (Fin 2) ℂ) :=
  abs_nuclearExcessSlope_sub_le (∅ : Set (Fin 2 × Fin 2)) X U V

end Transformer.Grokking.FlatSpectrum.Training.Scope
