module

public import Transformer.Quartet.Section3_EdenGemm
public import Transformer.Quartet.Section4_Witness

/-!
# Mosaic NVFP4: the Four Over Six operand of a backward GEMM

Agrusa et al., arXiv:2610.24343v1, §3 and §4.1, Table 1. A quantized layer
uses one-dimensional Four Over Six for X, W, Xᵀ and Wᵀ. In Dgrad the saved
forward weight is dequantized, transposed, rotated, then requantized. The
following single 128-entry contraction tile has an exactly preserved W operand
at both casts. The proofs apply to nearest-even hardware: on this operand
every evaluated cast has a unique nearest value (including saturation).
-/

@[expose] public section

namespace Transformer.MosaicNVFP4

open Quartet

abbrev Tile := Fin (2^3) → Fin 16 → ℝ

/-- Nominal cap-four or cap-six block scaling, using the common NVFP4 tensor
decode scale (Appendix B of NVIDIA '25, as used in the Table 1 comparison).
The grid implementation breaks nearest ties down; the witness avoids ties. -/
noncomputable def candidate (tensorPeak groupPeak cap x : ℝ) : ℝ :=
  let tensor := tensorPeak / 2688
  let localScale := tensor * rtn fp8 (groupPeak / (cap * tensor))
  localScale * rtn fp4 (x / localScale)

/-- Groupwise minimum of the two deterministic squared reconstruction errors,
§3. Ties choose cap four, as in the experiment. -/
noncomputable def fourSix (x : Tile) (i : Fin (2^3)) (j : Fin 16) : ℝ :=
  let cast := fun cap l => candidate (absMax x) (groupAbsMax x i) cap (x i l)
  let loss := fun cap => ∑ l : Fin 16, (cast cap l - x i l)^2
  if loss 4 ≤ loss 6 then cast 4 j else cast 6 j

private theorem zero_code : rtn fp4 0 = 0 := rtn_self (by norm_num [fp4])
private theorem saturate_scale : rtn fp8 672 = 448 := by
  apply rtn_of_forall_le
  · exact ⟨by norm_num, 14, 5, by norm_num⟩
  · intro v hv
    exact (le_abs_self v).trans hv.1
  · norm_num

/-- At equal positive group and tensor peaks, either cap gives the same
decode scale peak/6. It exactly represents both signed peaks. -/
private theorem candidate_peak {p cap x : ℝ} (hp : 0 < p) (hc : cap = 4 ∨ cap = 6)
    (hx : |x| = p) : candidate p p cap x = x := by
  have scale : rtn fp8 (p / (cap * (p / 2688))) = 448 := by
    rcases hc with rfl | rfl
    · rw [show p / (4 * (p / 2688)) = 672 by field_simp; ring]
      exact saturate_scale
    · rw [show p / (6 * (p / 2688)) = 448 by field_simp; ring]
      exact rtn_fp8_448
  simp only [candidate]
  rw [scale, show p / 2688 * 448 = p / 6 by ring]
  rcases le_or_gt 0 x with h | h
  · rw [abs_of_nonneg h] at hx
    rw [hx, show p / (p / 6) = 6 by field_simp, rtn_fp4_six (by norm_num)]
    ring
  · rw [abs_of_neg h] at hx
    have he : x = -p := by linarith
    rw [he, show -p / (p / 6) = -6 by field_simp, rtn_self (by norm_num [fp4] : (-6 : ℝ) ∈ fp4)]
    ring

example : (0 : ℝ) < 1 ∧ ((4 : ℝ) = 4 ∨ (4 : ℝ) = 6) ∧ |(-1 : ℝ)| = 1 := by norm_num

/-- §3: a binary forward weight is preserved, including its zero groups.
This works in any layout of the zero and one entries. -/
theorem fourSix_binary (x : Tile) (h : ∀ i j, x i j = 0 ∨ x i j = 1) : fourSix x = x := by
  funext i j
  rcases h i j with z | o
  · simp [fourSix, candidate, z, zero_code]
  · have upper : absMax x ≤ 1 := by
      apply Finset.sup'_le
      intro q _
      rcases h q.1 q.2 with hq | hq <;> simp [hq]
    have group : groupAbsMax x i = 1 := le_antisymm ((groupAbsMax_le_absMax x i).trans upper)
      (by simpa [o] using abs_le_groupAbsMax x i j)
    have peak : absMax x = 1 := le_antisymm upper (by simpa [group] using groupAbsMax_le_absMax x i)
    simp only [fourSix, peak, group]
    split <;> apply candidate_peak (by norm_num) (by norm_num) (by simp [o])

/-- A realizable binary forward weight for the §4.1 single-tile calculation. -/
theorem unit_binary : ∀ i j, edenUnitOne 3 i j = 0 ∨ edenUnitOne 3 i j = 1 := by
  intro i j
  by_cases h₀ : i = 0 ∧ j = 0 <;> by_cases h₁ : i = 0 ∧ j = 1 <;> simp [edenUnitOne, twoSupport, h₀, h₁]

/-- The rotated unit weight has constant absolute value 1/√128. Both cap
choices are exact again, so the actual Table 1 backward weight is H W. -/
theorem rotated_unit_exact (ε : Fin (2^3) → Fin 16 → Bool) :
    fourSix (rht 3 ε (edenUnitOne 3)) = rht 3 ε (edenUnitOne 3) := by
  let p : ℝ := 1 / Real.sqrt (2^(3+4) : ℝ)
  have pos : 0 < p := by dsimp [p]; positivity
  have mag : ∀ i j, |rht 3 ε (edenUnitOne 3) i j| = p := by
    intro i j
    rw [edenUnitOne, rht_twoSupport]
    by_cases h : (j : ℕ) % 2 = 0 <;> cases ε 0 1 <;>
      simp [h, p, abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
  have group (i) : groupAbsMax (rht 3 ε (edenUnitOne 3)) i = p := by simp [groupAbsMax, mag]
  have peak : absMax (rht 3 ε (edenUnitOne 3)) = p := by
    refine le_antisymm (Finset.sup'_le _ _ fun q _ => (mag q.1 q.2).le) ?_
    simpa only [group] using groupAbsMax_le_absMax (rht 3 ε (edenUnitOne 3)) 0
  funext i j
  simp only [fourSix, group, peak]
  split <;> apply candidate_peak pos (by norm_num) (mag i j)

end Transformer.MosaicNVFP4
