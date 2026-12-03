module

public import Transformer.Rotate90.CapriMicro.DivisionAffineLogitSums
public import Transformer.Rotate90.CapriMicro.DivisionZeroEdgeOdds

/-!
# Logit inequalities for signed division recovery

Source: `review/flat_spectrum.md`, *Signed recovery in relative logits*.
The three nonzero-label comparisons use fixed nonnegative weights on
exponentials of wrong logits relative to the correct score. For every
label, increases in the correct-minus-wrong gaps preserve an existing
signed certificate at the new native weights.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset
open scoped ComplexConjugate

/-- The exponential sum for one of the three affine coordinate
comparisons against a nonzero correct answer. -/
noncomputable def divisionCoordinateExponentialSum (χ : MulChar (ZMod 97) ℂ)
    (correct : Token) (j : Fin 3) (z : Token → ℝ) : ℝ :=
  let u := (divisionProbeCode χ correct).1
  divisionWrongClassExponentialSum χ (divisionApexCoordinate u - divisionFaceLinear u j)
    (-divisionFaceOffset j) z correct

private theorem divisionCoordinateAffine_apply (u : ℂ) (j : Fin 3) (x : ℂ × ℝ) :
    (divisionApexCoordinate u - divisionFaceLinear u j) x + (-divisionFaceOffset j) =
      divisionApexCoordinate u x - divisionFaceCoordinate u j x := by
  simp only [sub_apply, divisionFaceCoordinate]
  ring

/-- At a native row with a nonzero correct code, the corresponding
coordinate comparison is exactly the condition that a weighted sum of
wrong exponentials be below one. Source: `review/flat_spectrum.md`,
*Signed recovery in relative logits*. -/
theorem divisionCoordinateExponentialSum_lt_one_iff (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (cell : Token × Fin 96) {correct : Token} (hc : correct ≠ 0) (j : Fin 3) :
    let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
    let u := (divisionProbeCode χ correct).1
    let x := divisionProbePair χ w cell
    divisionCoordinateExponentialSum χ correct j z < 1 ↔
      divisionFaceCoordinate u j x < divisionApexCoordinate u x := by
  let u := (divisionProbeCode χ correct).1
  have ht := divisionProbeAffine_pos_iff_relativeExponentialSum χ w cell
    (divisionApexCoordinate u - divisionFaceLinear u j) (-divisionFaceOffset j) correct
  obtain ⟨hA, hF⟩ := divisionCoordinates_at_correct χ hc
  have hscore : divisionApexCoordinate u (divisionProbeCode χ correct) -
      divisionFaceCoordinate u j (divisionProbeCode χ correct) = 1 := by
    rw [show divisionApexCoordinate u (divisionProbeCode χ correct) = 1 from hA,
      show divisionFaceCoordinate u j (divisionProbeCode χ correct) = 0 from hF j, sub_zero]
  simpa only [divisionCoordinateExponentialSum, divisionCoordinateAffine_apply, hscore, sub_pos]
    using ht.symm

/-- These fixed nonzero-label comparison sums grow by at most the
exponential of a bound on the increase in the relative logits.
Source: `review/flat_spectrum.md`, *Signed recovery in relative logits*. -/
theorem divisionCoordinateExponentialSum_le_exp_mul (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) {correct : Token}
    (hc : correct ≠ 0) (j : Fin 3) {z next : Token → ℝ} {increase : ℝ}
    (hgap : ∀ q ≠ correct, next q - next correct ≤ z q - z correct + increase) :
    divisionCoordinateExponentialSum χ correct j next ≤
      Real.exp increase * divisionCoordinateExponentialSum χ correct j z := by
  apply divisionWrongClassExponentialSum_le_exp_mul _ _ _ _ _ hgap
  intro q hq
  rw [divisionCoordinateAffine_apply]
  obtain ⟨hA, hF⟩ := divisionCode_coordinate_bounds χ hfive hc q
  exact sub_nonpos.mpr ((hA hq).trans (hF j))

/-- The complete signed native recovery condition uses three relative
exponential sums below one on a nonzero row and a translated polygon
test on a zero row. Source: `review/flat_spectrum.md`,
*Signed recovery in relative logits*. -/
theorem division_affineRecovery_iff_logit_sums (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    HasDivisionAffineRecovery χ observed w ↔
      ∀ cell ∉ observed, let correct := division97Label cell.1 (divisionDenominator cell.2)
        let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
        if correct = 0 then
          let Z := divisionZeroRelativePhase χ z
          let M := divisionZeroRelativeMass z
          ∃ wrong : Token, wrong ≠ 0 ∧
            (∀ other : Token, other ≠ 0 →
              (conj (divisionProbeCode χ other).1 * Z).re ≤
                (conj (divisionProbeCode χ wrong).1 * Z).re) ∧
            ¬(1 ≤ M ∧ ∃ t ∈ divisionNonzeroPhaseHull χ,
              Z = (divisionProbeCode χ wrong).1 + (M - 1) • t)
        else ∀ j, divisionCoordinateExponentialSum χ correct j z < 1 := by
  rw [division_affineRecovery_iff_phase_coordinates χ hfive]
  apply forall_congr'
  intro cell
  apply imp_congr_right
  intro _
  dsimp only
  split
  · rename_i hzero
    rw [hzero]
    exact division_zero_avoids_hulls_iff_relativeLogits χ w cell
  · rename_i hc
    exact forall_congr' fun j => (divisionCoordinateExponentialSum_lt_one_iff χ w cell hc j).symm

/-- The exact relative-logit test lets each zero comparison use its own edge. -/
theorem division_affineRecovery_iff_edgeLogitSums (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    HasDivisionAffineRecovery χ observed w ↔
      ∀ cell ∉ observed, let correct := division97Label cell.1 (divisionDenominator cell.2)
        let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
        if correct = 0 then
          divisionZeroRelativeMass z < 1 ∨ ∀ wrong : Token, wrong ≠ 0 →
            ∃ edge : Token, edge ≠ 0 ∧ ∃ f : Bool,
              divisionZeroEdgeOddsSum χ edge f z < divisionPhaseEdgeDeficit χ edge f wrong
        else ∀ j, divisionCoordinateExponentialSum χ correct j z < 1 := by
  classical
  rw [division_affineRecovery_iff_phase_coordinates χ hfive]
  apply forall_congr'
  intro cell
  apply imp_congr_right
  intro _
  dsimp only
  split
  · rename_i hzero
    have h := forall_congr' fun wrong : Token => imp_congr_right fun hw : wrong ≠ 0 =>
      division_zero_avoids_hull_iff_edgeOdds χ hχ hfive w cell hw
    rw [hzero, h]
    by_cases hm : divisionZeroRelativeMass (CapriNorm.logits w cell.1 (divisionDenominator cell.2)) < 1
    · simp only [hm, true_or, implies_true]
    · simp only [hm, false_or]
  · rename_i hc
    exact forall_congr' fun j => (divisionCoordinateExponentialSum_lt_one_iff χ w cell hc j).symm

/-- A signed certificate from `review/flat_spectrum.md` persists between
two native states when every held-out correct-minus-wrong logit gap
increases or stays fixed. The same affine functions work at both states.
This includes the zero numerator. -/
theorem division_affineRecovery_of_relative_logit_le (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) {w next : Weights 8 16 4}
    (hold : HasDivisionAffineRecovery χ observed w)
    (hgap : ∀ cell ∉ observed,
      let correct := division97Label cell.1 (divisionDenominator cell.2)
      let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
      let z' := CapriNorm.logits next cell.1 (divisionDenominator cell.2)
      ∀ q ≠ correct, z' q - z' correct ≤ z q - z correct) :
    HasDivisionAffineRecovery χ observed next := by
  intro cell hcell
  dsimp only
  intro wrong hw
  let correct := division97Label cell.1 (divisionDenominator cell.2)
  obtain ⟨d, s, offset, hcode, herror⟩ := hold cell hcell wrong hw
  let f := divisionProbeLinear d s
  have hpositive : 0 < f (divisionProbePair χ w cell) + offset := by
    dsimp only [f]
    rw [divisionProbeLinear_apply, divisionProbePair]
    rw [mul_sub, Complex.sub_re, Complex.sub_re, mul_sub] at herror
    linarith only [herror]
  have hnonpos (q : Token) (hq : q ≠ correct) :
      f (divisionProbeCode χ q) + offset ≤ 0 := by
    have hi := hcode q
    change _ ≤ if q = correct then 1 else if q = wrong then -1 else 0 at hi
    rw [ite_eq_right hq] at hi
    dsimp only [f]
    rw [divisionProbeLinear_apply, divisionProbeCode]
    exact hi.trans (by split <;> norm_num)
  have hs := divisionWrongClassExponentialSum_le_exp_mul χ f offset correct
    (z := CapriNorm.logits w cell.1 (divisionDenominator cell.2))
    (next := CapriNorm.logits next cell.1 (divisionDenominator cell.2))
    hnonpos (increase := 0) (fun q hq => by simpa only [add_zero] using hgap cell hcell q hq)
  rw [Real.exp_zero, one_mul] at hs
  have hn := (divisionProbeAffine_pos_iff_relativeExponentialSum χ w cell f offset correct).mp hpositive
  have hp := (divisionProbeAffine_pos_iff_relativeExponentialSum χ next cell f offset correct).mpr
    (hs.trans_lt hn)
  refine ⟨d, s, offset, hcode, ?_⟩
  dsimp only [f] at hp
  rw [divisionProbeLinear_apply, divisionProbePair] at hp
  rw [mul_sub, Complex.sub_re, Complex.sub_re, mul_sub]
  linarith only [hp]

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) (cell : Token × Fin 96) :=
  divisionCoordinateExponentialSum_lt_one_iff χ w cell (correct := 1) (by decide) 0

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4)
    (h : HasDivisionAffineRecovery χ ∅ w) :
    HasDivisionAffineRecovery χ ∅ w :=
  division_affineRecovery_of_relative_logit_le χ ∅ h (fun _ _ _ _ => le_rfl)

example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) (w : Weights 8 16 4) :=
  division_affineRecovery_iff_logit_sums χ hfive univ w

example (χ : MulChar (ZMod 97) ℂ) (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) (w : Weights 8 16 4) :=
  division_affineRecovery_iff_edgeLogitSums χ hχ hfive univ w

end Transformer.Rotate90.CapriMicro
