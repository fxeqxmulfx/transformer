module

public import Transformer.Rotate90.CapriMicro.DivisionCenteredContinuation
public import Transformer.Rotate90.CapriMicro.DivisionCharacter

/-!
# An explicit separation between the phase and squared-loss criteria

Source: the same softmax character readout as in `review/flat_spectrum.md`,
*Minibatch AdamW on the same split*. At the level of logit tables, a
uniform background probability contributes zero to the expectation of a
nontrivial character. A fixed correct-label bonus then produces an
attenuated copy of the ideal rank-one table, despite positive row losses.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Matrix Grokking.FlatSpectrum
open CapriMini (softmaxValue)
open Landscape.Neural (crossEntropy)

/-- All answers start with unit exponential weight. The specified label
receives the additional positive weight. -/
noncomputable def divisionLabelBonusLogits (bonus : ℝ) (label q : Token) : ℝ :=
  if q = label then Real.log (1 + bonus) else 0

private theorem exp_divisionLabelBonusLogits {bonus : ℝ} (hb : 0 ≤ bonus) (label q : Token) :
    Real.exp (divisionLabelBonusLogits bonus label q) = 1 + if q = label then bonus else 0 := by
  by_cases h : q = label
  · simp only [divisionLabelBonusLogits, ite_eq_left h, Real.exp_log (by linarith only [hb] : 0 < 1 + bonus)]
  · simp [divisionLabelBonusLogits, h]

private theorem sum_exp_divisionLabelBonusLogits {bonus : ℝ} (hb : 0 ≤ bonus) (label : Token) :
    ∑ q : Token, Real.exp (divisionLabelBonusLogits bonus label q) = 97 + bonus := by
  simp only [exp_divisionLabelBonusLogits hb, sum_add_distrib, sum_ite_eq', mem_univ, ite_true,
    sum_const, nsmul_eq_mul, card_univ, Fintype.card_fin, Nat.cast_ofNat, mul_one]

/-- Each probe separates into the uniform background and the contribution
of the label bonus. Source: `review/flat_spectrum.md`, *A correct argmax
can miss signed recovery*. -/
theorem divisionLabelBonus_probe {bonus : ℝ} (hb : 0 ≤ bonus) (label : Token) (a : Token → ℂ) :
    ∑ q, softmaxValue (divisionLabelBonusLogits bonus label) q • a q =
      (1 / (97 + bonus) : ℝ) • (∑ q, a q) + (bonus / (97 + bonus)) • a label := by
  have hsoft (q : Token) : softmaxValue (divisionLabelBonusLogits bonus label) q =
      1 / (97 + bonus) + if q = label then bonus / (97 + bonus) else 0 := by
    rw [softmaxValue, sum_exp_divisionLabelBonusLogits hb, exp_divisionLabelBonusLogits hb]
    rw [add_div]
    split_ifs <;> simp
  simp only [hsoft, add_smul, sum_add_distrib, ← smul_sum, add_right_inj]
  apply (sum_eq_single label ?_ ?_).trans
  · rw [ite_eq_left rfl]
  · intro q _ hq
    rw [ite_eq_right hq, zero_smul]
  · simp

example := divisionLabelBonus_probe (by norm_num : (0 : ℝ) ≤ 1) 1 (fun _ => (1 : ℂ))

/-- A full table of logits can pass the centered phase criterion with
positive margins while failing the previous full squared-loss bound.
This witness is a logit table. -/
theorem division_centeredCriterion_separates_squaredLoss (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (r : Fin 96 ↪ Token) (hrow : ∀ b, r b ≠ 0) :
    ∃ z : Token → Fin 96 → Token → ℝ,
      let X : Matrix Token (Fin 96) ℂ := fun a b => ∑ q : Token,
        softmaxValue (z a b) q • χ (q.val : ZMod 97)
      |divisionMatchingScale r X - 1| ≤ 1 / 100 ∧
      frobeniusSq (divisionCenteredResidual χ r X) < 1 / 96 ∧
      (∀ a b q, q ≠ division97Label a (divisionDenominator b) →
        0 < z a b (division97Label a (divisionDenominator b)) - z a b q) ∧
      (∀ a b, crossEntropy (z a b) (division97Label a (divisionDenominator b)) ≤ 1 / 4) ∧
      9 / 10 < ∑ cell : Token × Fin 96,
        crossEntropy (z cell.1 cell.2) (division97Label cell.1 (divisionDenominator cell.2)) ^ 2 := by
  let score := divisionLabelBonusLogits 9603
  let label (a : Token) (b : Fin 96) := division97Label a (divisionDenominator b)
  let z (a : Token) (b : Fin 96) := score (label a b)
  let X : Matrix Token (Fin 96) ℂ := fun a b =>
    ∑ q : Token, softmaxValue (z a b) q • χ (q.val : ZMod 97)
  have hsum (y : Token) : ∑ q : Token, Real.exp (score y q) = 9700 := by
    simpa only [score, show (97 : ℝ) + 9603 = 9700 by norm_num] using
      sum_exp_divisionLabelBonusLogits (by norm_num : (0 : ℝ) ≤ 9603) y
  have hX : X = (99 / 100 : ℝ) • divisionTargetFeature χ := by
    ext a b
    change (∑ q : Token, softmaxValue (score (label a b)) q • χ (q.val : ZMod 97)) =
      (99 / 100 : ℝ) • χ ((label a b).val : ZMod 97)
    change (∑ q : Token, softmaxValue (divisionLabelBonusLogits 9603 (label a b)) q •
      χ (q.val : ZMod 97)) = _
    rw [divisionLabelBonus_probe (by norm_num), division_character_sum_zero χ hχ,
      smul_zero, zero_add, show (9603 : ℝ) / (97 + 9603) = 99 / 100 by norm_num]
  have hcal : divisionMatchingScale r X = 99 / 100 := by
    rw [hX, divisionMatchingScale_scaled_target χ r hrow (by norm_num)]
  have hR : divisionCenteredResidual χ r X = 0 := by
    rw [divisionCenteredResidual, hcal, hX, sub_self]
  have hL (y : Token) : 96 / 9700 ≤ crossEntropy (score y) y := by
    have hlog := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 9604 / 9700)
    rw [Real.log_div (by norm_num : (9604 : ℝ) ≠ 0) (by norm_num : (9700 : ℝ) ≠ 0)] at hlog
    rw [crossEntropy, hsum]
    simp only [score, divisionLabelBonusLogits, ite_true, show (1 : ℝ) + 9603 = 9604 by norm_num]
    linarith only [hlog]
  refine ⟨z, ?_⟩
  change |divisionMatchingScale r X - 1| ≤ 1 / 100 ∧ _ ∧ _ ∧ _ ∧ _
  refine ⟨by rw [hcal]; norm_num, ?_, ?_, ?_, ?_⟩
  · rw [hR]
    simp only [frobeniusSq, Matrix.zero_apply, norm_zero, zero_pow (by decide : 2 ≠ 0), sum_const_zero]
    norm_num
  · intro a b q hq
    have he : q ≠ label a b := hq
    change 0 < score (label a b) (label a b) - score (label a b) q
    simpa only [score, divisionLabelBonusLogits, ite_true, ite_eq_right he, sub_zero,
      show (1 : ℝ) + 9603 = 9604 by norm_num] using
      Real.log_pos (by norm_num : (1 : ℝ) < 9604)
  · intro a b
    change crossEntropy (score (label a b)) (label a b) ≤ 1 / 4
    rw [crossEntropy, hsum]
    simp only [score, divisionLabelBonusLogits, ite_true, show (1 : ℝ) + 9603 = 9604 by norm_num]
    have hlog := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 9700 / 9604)
    rw [Real.log_div (by norm_num : (9700 : ℝ) ≠ 0) (by norm_num : (9604 : ℝ) ≠ 0)] at hlog
    linarith only [hlog]
  · have hsumSq : (∑ _ : Token × Fin 96, (96 / 9700 : ℝ) ^ 2) ≤
        ∑ cell : Token × Fin 96, crossEntropy (z cell.1 cell.2) (label cell.1 cell.2) ^ 2 := by
      refine sum_le_sum fun cell _ => pow_le_pow_left₀ (by norm_num) ?_ 2
      exact hL (label cell.1 cell.2)
    simp only [sum_const, nsmul_eq_mul, card_univ, Fintype.card_prod, Fintype.card_fin,
      Nat.cast_mul, Nat.cast_ofNat] at hsumSq
    exact lt_of_lt_of_le (by norm_num) hsumSq

end Transformer.Rotate90.CapriMicro
