module

public import Transformer.Rotate90.CapriMicro.DivisionLossBounds
public import Transformer.Rotate90.CapriMicro.DivisionAdamWPrefixMargin

/-!
# Affine character probes bound the native division margin

Source: `review/flat_spectrum.md`, *Rank-one recovery certificate at an AdamW limit*.
An affine lower bound checked on each token extends to the native softmax
distribution. In particular, the phase projection helps distinguish a zero
answer from one likely nonzero competitor.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset
open CapriMini (softmaxValue)
open Landscape.Neural (sum_exp_pos)

private theorem divisionFeature_project (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (cell : Token × Fin 96) (d : ℂ) :
    (d * divisionFeature χ w cell.1 cell.2).re =
      ∑ q : Token, softmaxValue (CapriNorm.logits w cell.1 (divisionDenominator cell.2)) q *
        (d * χ (q.val : ZMod 97)).re := by
  rw [divisionFeature, mul_sum]
  rw [← Complex.coe_reAddGroupHom, map_sum]
  simp only [Complex.coe_reAddGroupHom, Complex.real_smul]
  apply sum_congr rfl
  intro q _
  rw [mul_left_comm, Complex.re_ofReal_mul]

/-- An affine lower support for the correct-minus-competitor contrast
on individual tokens also bounds the native probability contrast. -/
theorem division_softmax_gap_ge_affine_probe (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (cell : Token × Fin 96) (correct wrong : Token)
    (hne : wrong ≠ correct) (d : ℂ) (s b : ℝ)
    (h : ∀ q : Token,
      (star d * χ (q.val : ZMod 97)).re + s * ((1 : MulChar (ZMod 97) ℂ) (q.val : ZMod 97)).re + b ≤
        if q = correct then 1 else if q = wrong then -1 else 0) :
    (star d * divisionFeature χ w cell.1 cell.2).re + s * (divisionFeature 1 w cell.1 cell.2).re + b ≤
      softmaxValue (CapriNorm.logits w cell.1 (divisionDenominator cell.2)) correct -
        softmaxValue (CapriNorm.logits w cell.1 (divisionDenominator cell.2)) wrong := by
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  let p := softmaxValue z
  have hp (q : Token) : 0 ≤ p q :=
    (div_pos (Real.exp_pos _) (sum_exp_pos z q)).le
  have hsum : ∑ q, p q = 1 := by
    simp only [p, softmaxValue, ← sum_div, div_self (sum_exp_pos z correct).ne']
  have hcontrast (q : Token) :
      (if q = correct then (1 : ℝ) else if q = wrong then -1 else 0) =
        (if q = correct then 1 else 0) - (if q = wrong then 1 else 0) := by
    by_cases hc : q = correct <;> by_cases hw : q = wrong
    · exact (hne (hw.symm.trans hc)).elim
    · simp only [ite_eq_left hc, ite_eq_right hw, sub_zero]
    · simp only [ite_eq_right hc, ite_eq_left hw, zero_sub]
    · simp only [ite_eq_right hc, ite_eq_right hw, sub_zero]
  calc
    _ = ∑ q, p q * ((star d * χ (q.val : ZMod 97)).re +
        s * ((1 : MulChar (ZMod 97) ℂ) (q.val : ZMod 97)).re + b) := by
      rw [divisionFeature_project χ w cell (star d)]
      have hprincipal := divisionFeature_project 1 w cell 1
      simp only [one_mul] at hprincipal
      rw [hprincipal]
      change (∑ q, p q * _) + s * (∑ q, p q * _) + b = _
      simp only [mul_add, sum_add_distrib, ← sum_mul, mul_left_comm (p _) s, ← mul_sum, hsum, one_mul]
    _ ≤ ∑ q, p q * (if q = correct then 1 else if q = wrong then -1 else 0) :=
      sum_le_sum fun q _ => mul_le_mul_of_nonneg_left (h q) (hp q)
    _ = p correct - p wrong := by
      simp only [hcontrast, mul_sub, sum_sub_distrib, mul_ite, mul_one, mul_zero,
        sum_ite_eq', mem_univ, ite_true]

example (w : Weights 8 16 4) (cell : Token × Fin 96) :=
  division_softmax_gap_ge_affine_probe 1 w cell 0 1 (by decide) 0 0 (-1)
    (by intro q; split_ifs <;> simp)

/-- The affine supports and signed errors of the rank-one recovery certificate. -/
def HasDivisionAffineFeatureRecovery (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (phase nonzero : Matrix Token (Fin 96) ℂ) : Prop :=
    ∀ cell : Token × Fin 96, cell ∉ observed →
      let correct := division97Label cell.1 (divisionDenominator cell.2)
      ∀ wrong : Token, wrong ≠ correct →
        ∃ (direction : ℂ) (nonzeroScale offset : ℝ),
          (∀ q : Token,
            (star direction * χ (q.val : ZMod 97)).re +
                nonzeroScale * ((1 : MulChar (ZMod 97) ℂ) (q.val : ZMod 97)).re + offset ≤
              if q = correct then 1 else if q = wrong then -1 else 0) ∧
          (star direction * (divisionTargetFeature χ cell.1 cell.2 -
              phase cell.1 cell.2)).re +
              nonzeroScale * (divisionTargetFeature 1 cell.1 cell.2 -
                nonzero cell.1 cell.2).re <
            (star direction * divisionTargetFeature χ cell.1 cell.2).re +
              nonzeroScale * (divisionTargetFeature 1 cell.1 cell.2).re + offset

/-- Signed phase-and-principal recovery read from a division logit table. -/
def HasDivisionAffineLogitRecovery (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (z : Token → Fin 96 → Token → ℝ) : Prop :=
  HasDivisionAffineFeatureRecovery χ observed (divisionFeatureOfLogits χ z) (divisionFeatureOfLogits 1 z)

/-- Signed phase-and-principal recovery for the native division model. -/
def HasDivisionAffineRecovery (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) : Prop :=
  HasDivisionAffineFeatureRecovery χ observed (divisionFeature χ w) (divisionFeature 1 w)

/-- The signed recovery condition in the rank-one certificate
supplies a common strictly positive native held-out logit margin. -/
theorem division_heldoutMargin_of_affine_recovery (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4)
    (h : HasDivisionAffineRecovery χ observed w) :
    ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  apply division_heldoutMargin_of_pos_gaps observed w
  intro cell hc wrong hwrong
  let correct := division97Label cell.1 (divisionDenominator cell.2)
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  obtain ⟨d, s, b, htoken, herror⟩ := h cell hc wrong hwrong
  rw [mul_sub, Complex.sub_re, Complex.sub_re, mul_sub] at herror
  have hpositive : 0 < (star d * divisionFeature χ w cell.1 cell.2).re +
      s * (divisionFeature 1 w cell.1 cell.2).re + b := by linarith only [herror]
  have hgap := hpositive.trans_le
    (division_softmax_gap_ge_affine_probe χ w cell correct wrong hwrong d s b htoken)
  have hp : softmaxValue z wrong < softmaxValue z correct := sub_pos.mp hgap
  rw [softmaxValue, softmaxValue, div_lt_div_iff_of_pos_right (sum_exp_pos z correct),
    Real.exp_lt_exp] at hp
  exact sub_pos.mpr hp

example (w : Weights 8 16 4) : ∃ margin > 0, HasDivisionHeldoutMarginOn univ w margin := by
  apply division_heldoutMargin_of_affine_recovery 1 univ w
  intro cell hc
  simp only [Finset.mem_univ, not_true_eq_false] at hc

/-- For a zero answer, the principal probe is the total nonzero
probability. Adding the phase projection bounds the mass at a particular
nonzero competitor even when the total nonzero mass exceeds one half. -/
theorem division_zero_softmax_gap_ge_phase_bound (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (cell : Token × Fin 96) (wrong : Token) (hwrong : wrong ≠ 0) :
    1 - 3 / 2 * (divisionFeature 1 w cell.1 cell.2).re -
        (star (χ (wrong.val : ZMod 97)) * divisionFeature χ w cell.1 cell.2).re / 2 ≤
      softmaxValue (CapriNorm.logits w cell.1 (divisionDenominator cell.2)) 0 -
        softmaxValue (CapriNorm.logits w cell.1 (divisionDenominator cell.2)) wrong := by
  let : Fact (Nat.Prime 97) := ⟨by decide⟩
  let code := χ (wrong.val : ZMod 97)
  let d := ((-(1 / 2 : ℝ) : ℝ) : ℂ) * code
  have hcast {q : Token} (hq : q ≠ 0) : (q.val : ZMod 97) ≠ 0 := by
    intro hz
    have hv := congrArg ZMod.val hz
    rw [ZMod.val_natCast_of_lt q.isLt, ZMod.val_zero] at hv
    exact hq (Fin.ext hv)
  have hnorm : ‖code‖ = 1 :=
    DirichletCharacter.unit_norm_eq_one χ (Units.mk0 _ (hcast hwrong))
  have hself : (star code * code).re = 1 := by
    have h := Complex.sq_norm code
    rw [hnorm, one_pow, Complex.normSq_apply] at h
    simp only [Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im]
    nlinarith only [h]
  have hproject (x : ℂ) : (star d * x).re = -(star code * x).re / 2 := by
    have he : star (((-(1 / 2 : ℝ) : ℝ) : ℂ)) = ((-(1 / 2 : ℝ) : ℝ) : ℂ) := by simp
    dsimp only [d]
    rw [star_mul, he, mul_comm (star code), mul_assoc, Complex.re_ofReal_mul]
    ring
  have htoken (q : Token) :
      (star d * χ (q.val : ZMod 97)).re - 3 / 2 * ((1 : MulChar (ZMod 97) ℂ) (q.val : ZMod 97)).re + 1 ≤
        if q = 0 then 1 else if q = wrong then -1 else 0 := by
    by_cases hzero : q = 0
    · rw [hzero]
      simp [MulChar.map_zero]
    · rw [hproject, MulChar.one_apply (isUnit_iff_ne_zero.mpr (hcast hzero)), Complex.one_re,
        ite_eq_right hzero]
      by_cases hq : q = wrong
      · rw [ite_eq_left hq, hq]
        change -(star code * code).re / 2 - 3 / 2 * 1 + 1 ≤ -1
        rw [hself]
        norm_num
      · rw [ite_eq_right hq]
        have hnorm_le : ‖star code * χ (q.val : ZMod 97)‖ ≤ 1 := by
          rw [norm_mul, Complex.star_def, Complex.norm_conj, hnorm, one_mul]
          exact DirichletCharacter.norm_le_one χ _
        have hre : -1 ≤ (star code * χ (q.val : ZMod 97)).re := by
          have ha := (Complex.abs_re_le_norm _).trans hnorm_le
          exact (abs_le.mp ha).1
        linarith only [hre]
  have h := division_softmax_gap_ge_affine_probe χ w cell 0 wrong hwrong d (-3 / 2) 1
    (fun q => by simpa only [sub_eq_add_neg, neg_div, neg_mul] using htoken q)
  rw [hproject] at h
  linarith only [h]

example := division_zero_softmax_gap_ge_phase_bound 1 (0 : Weights 8 16 4) (0, 0) 1 (by decide)

end Transformer.Rotate90.CapriMicro
