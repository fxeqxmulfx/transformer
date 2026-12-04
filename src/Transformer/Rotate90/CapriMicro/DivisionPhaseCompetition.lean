module

public import Transformer.Rotate90.CapriMicro.DivisionProbeDeficit
public import Transformer.Rotate90.CapriMicro.DivisionCharacter
public import Mathlib.Analysis.Convex.Jensen
public import Mathlib.Analysis.Convex.SpecificFunctions.Basic

/-!
# Softmax competition weighted by character phase

Source: `review/flat_spectrum.md`, *Necessary logit contrasts for phase concentration*.
The real phase deficit is a weighted sum of softmax probabilities.
The weights are nonnegative and their totals are fixed by the character.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset CapriMini
open Landscape.Neural (sum_exp_pos)

/-- One minus the real phase alignment of a token with the target. -/
noncomputable def divisionPhaseLossWeight (χ : MulChar (ZMod 97) ℂ) (target q : Token) : ℝ :=
  1 - (star (divisionProbeCode χ target).1 * (divisionProbeCode χ q).1).re

/-- Phase-loss weight on the nonzero classes, assigning no weight to the zero class. -/
noncomputable def divisionPhaseCompetitionWeight (χ : MulChar (ZMod 97) ℂ)
    (target q : Token) : ℝ :=
  (divisionProbeCode χ q).2 - (star (divisionProbeCode χ target).1 * (divisionProbeCode χ q).1).re

theorem divisionPhaseLossWeight_nonneg (χ : MulChar (ZMod 97) ℂ) (target q : Token) :
    0 ≤ divisionPhaseLossWeight χ target q := by
  let t := (divisionProbeCode χ target).1
  let u := (divisionProbeCode χ q).1
  have ht : ‖t‖ ≤ 1 := DirichletCharacter.norm_le_one χ _
  have hu : ‖u‖ ≤ 1 := DirichletCharacter.norm_le_one χ _
  have hn : ‖star t * u‖ ≤ 1 := by
    rw [norm_mul, Complex.star_def, Complex.norm_conj]
    exact (mul_le_mul ht hu (norm_nonneg _) zero_le_one).trans_eq (by norm_num)
  exact sub_nonneg.mpr ((le_abs_self _).trans ((Complex.abs_re_le_norm _).trans hn))

theorem divisionPhaseCompetitionWeight_nonneg (χ : MulChar (ZMod 97) ℂ) (target q : Token) :
    0 ≤ divisionPhaseCompetitionWeight χ target q := by
  by_cases hq : q = 0
  · simp only [hq, divisionPhaseCompetitionWeight, divisionProbeCode_zero, mul_zero,
      Complex.zero_re, sub_zero, le_rfl]
  · unfold divisionPhaseCompetitionWeight
    rw [divisionProbeCode_nonzero_snd χ hq]
    exact divisionPhaseLossWeight_nonneg χ target q

private theorem probe_code_summed_alignment (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1) (target : Token) :
    (∑ j, (star (divisionProbeCode χ target).1 * (divisionProbeCode χ j).1).re) = 0 := by
  rw [← Complex.coe_reAddGroupHom, ← map_sum, Complex.coe_reAddGroupHom, ← mul_sum]
  change (star (divisionProbeCode χ target).1 * ∑ j : Token, χ (j.val : ZMod 97)).re = 0
  rw [division_character_sum_zero χ hχ, mul_zero, Complex.zero_re]

theorem divisionPhaseLossWeight_sum (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1) (target : Token) :
    ∑ q, divisionPhaseLossWeight χ target q = 97 := by
  simp only [divisionPhaseLossWeight, sum_sub_distrib, probe_code_summed_alignment χ hχ,
    sub_zero, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  norm_num

theorem divisionPhaseCompetitionWeight_sum (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1) (target : Token) :
    ∑ q, divisionPhaseCompetitionWeight χ target q = 96 := by
  have he (q : Token) : (divisionProbeCode χ q).2 = 1 - if q = 0 then 1 else 0 := by
    by_cases hq : q = 0
    · simp [hq, divisionProbeCode_zero]
    · simp only [divisionProbeCode_nonzero_snd χ hq, ite_eq_right hq, sub_zero]
  simp only [divisionPhaseCompetitionWeight, sum_sub_distrib, probe_code_summed_alignment χ hχ,
    sub_zero, he, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
    sum_ite_eq', mem_univ, ite_true]
  norm_num

/-- The phase deficit among nonzero labels is the softmax expectation
of the competition weights. -/
theorem divisionPhaseCompetition_expectation (χ : MulChar (ZMod 97) ℂ) (target : Token)
    (w : Weights 8 16 4) (cell : Token × Fin 96) :
    let x := divisionProbePair χ w cell
    let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
    x.2 - (star (divisionProbeCode χ target).1 * x.1).re =
      ∑ q, softmaxValue z q * divisionPhaseCompetitionWeight χ target q := by
  let u := (divisionProbeCode χ target).1
  let f := divisionProbeLinear (-u) 1
  have hf (x : ℂ × ℝ) : f x = x.2 - (star u * x.1).re := by
    rw [show f x = (star (-u) * x.1).re + 1 * x.2 from divisionProbeLinear_apply _ _ _,
      star_neg, neg_mul, Complex.neg_re, one_mul]
    ring
  have h := congrArg f (divisionProbePair_eq_sum χ w cell)
  rw [map_sum] at h
  simp only [map_smul, smul_eq_mul] at h
  simp only [hf] at h
  exact h

/-- The total phase deficit assigns unit weight to the zero class. -/
theorem divisionPhaseLoss_expectation (χ : MulChar (ZMod 97) ℂ) (target : Token)
    (w : Weights 8 16 4) (cell : Token × Fin 96) :
    let x := divisionProbePair χ w cell
    let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
    1 - (star (divisionProbeCode χ target).1 * x.1).re =
      ∑ q, softmaxValue z q * divisionPhaseLossWeight χ target q := by
  let u := (divisionProbeCode χ target).1
  let f := divisionProbeLinear u 0
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  have hf (x : ℂ × ℝ) : f x = (star u * x.1).re := by
    simpa only [zero_mul, add_zero] using divisionProbeLinear_apply u 0 x
  have h := congrArg f (divisionProbePair_eq_sum χ w cell)
  rw [map_sum] at h
  simp only [map_smul, smul_eq_mul] at h
  simp only [hf] at h
  have hp : ∑ q, softmaxValue z q = 1 := by
    simp only [softmaxValue, ← sum_div, div_self (sum_exp_pos z 0).ne']
  change 1 - (star u * (divisionProbePair χ w cell).1).re = _
  rw [h]
  simp only [divisionPhaseLossWeight, mul_sub, sum_sub_distrib, mul_one]
  rw [hp]

/-- Jensen's inequality in the normalization used for the phase weights and row averages. -/
theorem exp_normalized_weighted_mean_le {Q : Type*} (s : Finset Q) (c z : Q → ℝ) {mass : ℝ}
    (hm : 0 < mass) (hc : ∀ q ∈ s, 0 ≤ c q) (hs : ∑ q ∈ s, c q = mass) :
    Real.exp ((∑ q ∈ s, c q * z q) / mass) ≤ (∑ q ∈ s, c q * Real.exp (z q)) / mass := by
  have h := convexOn_exp.map_sum_le (t := s) (w := fun q => c q / mass) (p := z)
    (fun q hq => div_nonneg (hc q hq) hm.le) (by rw [← sum_div, hs, div_self hm.ne'])
    (fun _ _ => Set.mem_univ _)
  simpa only [smul_eq_mul, div_mul_eq_mul_div, ← sum_div] using h

example (q : Token) := divisionPhaseCompetitionWeight_nonneg 1 0 q

example (z : Token → ℝ) : Real.exp ((∑ q, z q) / 97) ≤ (∑ q, Real.exp (z q)) / 97 := by
  simpa only [one_mul] using exp_normalized_weighted_mean_le (univ : Finset Token) (fun _ => 1)
    z (by norm_num : (0 : ℝ) < 97) (fun _ _ => zero_le_one) (by norm_num)

end Transformer.Rotate90.CapriMicro
