module

public import Transformer.Rotate90.CapriMicro.DivisionProbeHull
public import Mathlib.Analysis.Convex.SpecificFunctions.Basic

/-!
# Relative exponential sums for the native signed certificate

Source: `review/flat_spectrum.md`, *Signed recovery in relative logits*.
An affine support has the same sign on the softmax probes and on their
unnormalized sum after subtracting the correct logit. Nonnegative
coefficients on wrong classes give comparison and convexity estimates.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset
open CapriMini (softmaxValue)
open Landscape.Neural (sum_exp_pos)

/-- The weighted sum of exponentials of the wrong logits relative to
the correct logit. The affine function contributes its negative value
on each wrong code. -/
noncomputable def divisionWrongClassExponentialSum (χ : MulChar (ZMod 97) ℂ)
    (f : (ℂ × ℝ) →L[ℝ] ℝ) (offset : ℝ) (z : Token → ℝ) (correct : Token) : ℝ :=
  ∑ q ∈ univ.erase correct, -(f (divisionProbeCode χ q) + offset) *
    Real.exp (z q - z correct)

/-- The affine score on the native probes is the correct probability
times the correct code score minus the relative exponential sum.
Source: `review/flat_spectrum.md`, *Signed recovery in relative logits*. -/
theorem divisionProbeAffine_eq_relativeExponentialSum (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (cell : Token × Fin 96)
    (f : (ℂ × ℝ) →L[ℝ] ℝ) (offset : ℝ) (correct : Token) :
    let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
    f (divisionProbePair χ w cell) + offset =
      softmaxValue z correct * (f (divisionProbeCode χ correct) + offset -
        divisionWrongClassExponentialSum χ f offset z correct) := by
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  let p := softmaxValue z
  let score (q : Token) := f (divisionProbeCode χ q) + offset
  change f (divisionProbePair χ w cell) + offset =
    p correct * (score correct - divisionWrongClassExponentialSum χ f offset z correct)
  have hsum : ∑ q, p q = 1 := by
    simp only [p, softmaxValue, ← sum_div, div_self (sum_exp_pos z correct).ne']
  have hw (q : Token) : p correct * Real.exp (z q - z correct) = p q := by
    dsimp only [p, softmaxValue]
    rw [Real.exp_sub]
    field_simp [Real.exp_ne_zero (z correct)]
  have hscore : f (divisionProbePair χ w cell) + offset = ∑ q, p q * score q := by
    rw [divisionProbePair_eq_sum, map_sum]
    simp only [map_smul, smul_eq_mul]
    change (∑ q, p q * f (divisionProbeCode χ q)) + offset = ∑ q, p q * score q
    simp only [score, mul_add, sum_add_distrib, ← sum_mul, hsum, one_mul]
  rw [hscore, ← sum_erase_add _ _ (mem_univ correct)]
  simp only [divisionWrongClassExponentialSum, neg_mul, sum_neg_distrib, sub_neg_eq_add, mul_add,
    mul_sum, mul_left_comm (p correct), hw]
  rw [add_comm]
  apply congrArg (fun t : ℝ => p correct * score correct + t)
  apply sum_congr rfl
  intro q _
  exact mul_comm _ _

/-- The sign of a native affine probe score can be checked in relative
logits by a strict comparison with its correct-code value. Source:
`review/flat_spectrum.md`, *Signed recovery in relative logits*. -/
theorem divisionProbeAffine_pos_iff_relativeExponentialSum (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (cell : Token × Fin 96)
    (f : (ℂ × ℝ) →L[ℝ] ℝ) (offset : ℝ) (correct : Token) :
    let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
    0 < f (divisionProbePair χ w cell) + offset ↔
      divisionWrongClassExponentialSum χ f offset z correct < f (divisionProbeCode χ correct) + offset := by
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  have hp : 0 < softmaxValue z correct := div_pos (Real.exp_pos _) (sum_exp_pos z correct)
  rw [divisionProbeAffine_eq_relativeExponentialSum χ w cell f offset correct]
  exact (mul_pos_iff_of_pos_left hp).trans sub_pos

/-- If the wrong relative logits increase by at most `increase`, the
wrong-class sum increases by at most its exponential factor. For
`increase = 0` this proves monotonicity under improving logit gaps.
Source: `review/flat_spectrum.md`, *Signed recovery in relative logits*. -/
theorem divisionWrongClassExponentialSum_le_exp_mul (χ : MulChar (ZMod 97) ℂ)
    (f : (ℂ × ℝ) →L[ℝ] ℝ) (offset : ℝ) (correct : Token) {z next : Token → ℝ}
    (hsign : ∀ q ≠ correct, f (divisionProbeCode χ q) + offset ≤ 0) {increase : ℝ}
    (hgap : ∀ q ≠ correct, next q - next correct ≤ z q - z correct + increase) :
    divisionWrongClassExponentialSum χ f offset next correct ≤
      Real.exp increase * divisionWrongClassExponentialSum χ f offset z correct := by
  unfold divisionWrongClassExponentialSum
  rw [mul_sum]
  apply sum_le_sum
  intro q hq
  have hwrong := (mem_erase.mp hq).1
  have hexp := Real.exp_le_exp.mpr (hgap q hwrong)
  rw [Real.exp_add] at hexp
  exact (mul_le_mul_of_nonneg_left hexp (neg_nonneg.mpr (hsign q hwrong))).trans_eq (by ring)

/-- The normalized logit contrast has an explicit slack bound before
taking a logarithm. Source: `review/flat_spectrum.md`,
*Signed recovery in relative logits*. -/
theorem division_exp_gap_le_one_sub_affine_slack (χ : MulChar (ZMod 97) ℂ)
    (f : (ℂ × ℝ) →L[ℝ] ℝ) (offset : ℝ) (z : Token → ℝ) {correct wrong : Token}
    (hw : wrong ≠ correct)
    (hcode : ∀ q, f (divisionProbeCode χ q) + offset ≤
      if q = correct then 1 else if q = wrong then -1 else 0) :
    Real.exp (z wrong - z correct) ≤ 1 - (f (divisionProbeCode χ correct) + offset -
      divisionWrongClassExponentialSum χ f offset z correct) := by
  have hcorrect := hcode correct
  simp only [ite_true] at hcorrect
  have hwrong : Real.exp (z wrong - z correct) ≤
      -(f (divisionProbeCode χ wrong) + offset) * Real.exp (z wrong - z correct) := by
    have h := hcode wrong
    simp only [ite_eq_right hw, ite_true] at h
    exact (one_mul _).symm.trans_le
      (mul_le_mul_of_nonneg_right (by linarith only [h]) (Real.exp_pos _).le)
  have hsum : Real.exp (z wrong - z correct) ≤
      divisionWrongClassExponentialSum χ f offset z correct := by
    apply hwrong.trans
    apply single_le_sum _ (mem_erase.mpr ⟨hw, mem_univ _⟩)
    intro q hq
    have h := hcode q
    simp only [ite_eq_right (mem_erase.mp hq).1] at h
    have hn : (if q = wrong then (-1 : ℝ) else 0) ≤ 0 := by split <;> norm_num
    exact mul_nonneg (neg_nonneg.mpr (h.trans hn)) (Real.exp_pos _).le
  linarith only [hsum, hcorrect]

/-- A strict relative exponential budget with nonnegative wrong-code
weights is convex in the logits. Source: `review/flat_spectrum.md`,
*Signed recovery in relative logits*. -/
theorem convex_divisionWrongClassExponentialSum_lt (χ : MulChar (ZMod 97) ℂ)
    (f : (ℂ × ℝ) →L[ℝ] ℝ) (offset : ℝ) (correct : Token) (bound : ℝ)
    (hsign : ∀ q ≠ correct, f (divisionProbeCode χ q) + offset ≤ 0) :
    Convex ℝ {z | divisionWrongClassExponentialSum χ f offset z correct < bound} := by
  refine convex_iff_forall_pos.mpr ?_
  intro x hx y hy a b ha hb hab
  let s := divisionWrongClassExponentialSum χ f offset
  change s (a • x + b • y) correct < bound
  change s x correct < bound at hx
  change s y correct < bound at hy
  have hs : s (a • x + b • y) correct ≤ a * s x correct + b * s y correct := by
    unfold s divisionWrongClassExponentialSum
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    apply sum_le_sum
    intro q hq
    let c := -(f (divisionProbeCode χ q) + offset)
    have he := convexOn_exp.2 (Set.mem_univ (x q - x correct))
      (Set.mem_univ (y q - y correct)) ha.le hb.le hab
    simp only [smul_eq_mul] at he
    have heq : (a • x + b • y) q - (a • x + b • y) correct =
        a * (x q - x correct) + b * (y q - y correct) := by
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      ring
    rw [heq]
    exact (mul_le_mul_of_nonneg_left he (neg_nonneg.mpr (hsign q (mem_erase.mp hq).1))).trans_eq
      (by ring)
  have heq := congrArg (fun c : ℝ => c * bound) hab
  exact hs.trans_lt (by linarith only [mul_lt_mul_of_pos_left hx ha, mul_lt_mul_of_pos_left hy hb, heq])

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) (cell : Token × Fin 96)
    (f : (ℂ × ℝ) →L[ℝ] ℝ) (offset : ℝ) :=
  divisionProbeAffine_pos_iff_relativeExponentialSum χ w cell f offset 0

example (χ : MulChar (ZMod 97) ℂ) (z : Token → ℝ) :=
  divisionWrongClassExponentialSum_le_exp_mul χ 0 0 (0 : Token) (z := z) (next := z)
    (fun _ _ => by simp) (increase := 0) (fun _ _ => by simp)

example (χ : MulChar (ZMod 97) ℂ) (z : Token → ℝ) :=
  division_exp_gap_le_one_sub_affine_slack χ 0 (-1) z
    (correct := 0) (wrong := 1) (by decide) (by intro q; split_ifs <;> norm_num)

example (χ : MulChar (ZMod 97) ℂ) :
    Convex ℝ {z | divisionWrongClassExponentialSum χ 0 (-1) z 0 < 1} :=
  convex_divisionWrongClassExponentialSum_lt χ 0 (-1) 0 1 (fun _ _ => by simp)

end Transformer.Rotate90.CapriMicro
