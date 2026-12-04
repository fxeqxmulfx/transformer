module

public import Transformer.Rotate90.CapriMicro.DivisionPhaseCompetition
public import Transformer.Rotate90.CapriMicro.DivisionCoordinateRecovery
public import Mathlib.Analysis.Real.Pi.Bounds
public import Mathlib.Analysis.Complex.ExponentialBounds

/-!
# Native logit contrast required by signed division recovery

Source: `review/flat_spectrum.md`, *Necessary logit contrasts for phase concentration*.
The strict signed recovery test bounds the exponential sum of the wrong
logit differences. The phase-weighted mean of the correct-minus-wrong
logit differences must exceed ten at every held-out nonzero answer.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset CapriMini
open Landscape.Neural (sum_exp_pos)

private theorem recovery_phase_threshold :
    2 * (1 - divisionPhaseCap) / 96 < Real.exp (-10) := by
  rw [Real.exp_neg, ← one_div, lt_div_iff₀ (Real.exp_pos _)]
  let x := Real.pi / 96
  have hx : 0 ≤ x := div_nonneg Real.pi_pos.le (by norm_num)
  have hsin := Real.abs_sin_le_abs (x := x)
  rw [abs_of_nonneg hx] at hsin
  have hs : Real.sin x ^ 2 ≤ x ^ 2 := sq_le_sq.mpr (by rwa [abs_of_nonneg hx])
  have hδ : 2 * (1 - divisionPhaseCap) ≤ 4 * x ^ 2 := by
    rw [show divisionPhaseCap = Real.cos (2 * x) by simp only [divisionPhaseCap, x, mul_div_assoc],
      Real.cos_two_mul]
    nlinarith only [hs, Real.sin_sq_add_cos_sq x]
  have hπ : x ≤ (3.15 : ℝ) / 96 :=
    div_le_div_of_nonneg_right Real.pi_lt_d2.le (by norm_num)
  have hδ' : 2 * (1 - divisionPhaseCap) ≤ 4 * ((3.15 : ℝ) / 96) ^ 2 :=
    hδ.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hx hπ 2) (by norm_num))
  have he : Real.exp 10 ≤ (2.7182818286 : ℝ) ^ (10 : ℕ) := by
    rw [show Real.exp 10 = Real.exp 1 ^ (10 : ℕ) by simp [← Real.exp_natCast_mul]]
    exact pow_le_pow_left₀ (Real.exp_pos _).le Real.exp_one_lt_d9.le _
  calc
    2 * (1 - divisionPhaseCap) / 96 * Real.exp 10
        ≤ 4 * ((3.15 : ℝ) / 96) ^ 2 / 96 * (2.7182818286 : ℝ) ^ (10 : ℕ) :=
      mul_le_mul (div_le_div_of_nonneg_right hδ' (by norm_num)) he (Real.exp_pos _).le (by norm_num)
    _ < 1 := by norm_num

private theorem division_apex_le_correct_probability (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    {correct : Token} (hc : correct ≠ 0) (w : Weights 8 16 4) (cell : Token × Fin 96) :
    let u := (divisionProbeCode χ correct).1
    let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
    divisionApexCoordinate u (divisionProbePair χ w cell) ≤ softmaxValue z correct := by
  let u := (divisionProbeCode χ correct).1
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  change divisionApexCoordinate u (divisionProbePair χ w cell) ≤ softmaxValue z correct
  rw [divisionProbePair_eq_sum, map_sum]
  simp only [map_smul, smul_eq_mul]
  calc
    _ ≤ ∑ q, if q = correct then softmaxValue z correct else 0 := by
      apply sum_le_sum
      intro q _
      by_cases hq : q = correct
      · subst q
        rw [ite_eq_left rfl, (divisionCoordinates_at_correct χ hc).1, mul_one]
      · rw [ite_eq_right hq]
        exact mul_nonpos_of_nonneg_of_nonpos
          (div_nonneg (Real.exp_pos _).le (sum_exp_pos z q).le)
          ((divisionCode_coordinate_bounds χ hfive hc q).1 hq)
    _ = _ := by simp

/-- Signed affine recovery requires a strict phase-weighted native logit
contrast greater than ten on every held-out nonzero answer. -/
theorem division_recovery_phase_weighted_logit_gap (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4)
    (hrec : HasDivisionAffineRecovery χ observed w)
    (cell : Token × Fin 96) (hcell : cell ∉ observed)
    (hc : division97Label cell.1 (divisionDenominator cell.2) ≠ 0) :
    let correct := division97Label cell.1 (divisionDenominator cell.2)
    let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
    10 < (∑ q, divisionPhaseCompetitionWeight χ correct q * (z correct - z q)) / 96 := by
  let correct := division97Label cell.1 (divisionDenominator cell.2)
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  let p := softmaxValue z
  let d := divisionPhaseCompetitionWeight χ correct
  let u := (divisionProbeCode χ correct).1
  let x := divisionProbePair χ w cell
  let A := divisionApexCoordinate u x
  let δ := 1 - divisionPhaseCap
  have hδ : 0 < δ := sub_pos.mpr divisionPhaseCap_lt_one
  have hphase := (division_affineRecovery_iff_phase_coordinates χ hfive observed w).mp hrec cell hcell
  simp only [ite_eq_right hc] at hphase
  have hg := ((division_phase_coordinates_iff u x).mp hphase).2
  have hA : A ≤ p correct := division_apex_le_correct_probability χ hfive hc w cell
  have hM : x.2 - A < 2 * p correct := by
    linarith only [hg, hA, div_nonneg (abs_nonneg (star u * x.1).im) divisionPhaseSine_pos.le]
  have hid : x.2 - (star u * x.1).re = δ * (x.2 - A) := by
    have ha := (eq_div_iff hδ.ne').mp (divisionApexCoordinate_apply u x)
    change A * δ = _ at ha
    dsimp only [δ] at ha ⊢
    linarith only [ha]
  have hsum : ∑ q, p q * d q < 2 * δ * p correct := by
    rw [← divisionPhaseCompetition_expectation χ correct w cell]
    change x.2 - (star u * x.1).re < _
    rw [hid, show 2 * δ * p correct = δ * (2 * p correct) by ring]
    exact mul_lt_mul_of_pos_left hM hδ
  have hp : 0 < p correct := div_pos (Real.exp_pos _) (sum_exp_pos z correct)
  have hmul (q : Token) : p correct * (d q * Real.exp (z q - z correct)) = p q * d q := by
    dsimp only [p, softmaxValue]
    rw [Real.exp_sub]
    field_simp [Real.exp_ne_zero (z correct)]
  have hexp : ∑ q, d q * Real.exp (z q - z correct) < 2 * δ := by
    apply lt_of_mul_lt_mul_left _ hp.le
    rw [mul_sum, mul_comm (p correct) (2 * δ)]
    simpa only [hmul] using hsum
  have hj := exp_normalized_weighted_mean_le univ d (fun q => z q - z correct)
    (by norm_num : (0 : ℝ) < 96) (fun q _ => divisionPhaseCompetitionWeight_nonneg χ correct q)
    (divisionPhaseCompetitionWeight_sum χ hχ correct)
  have hneg : -((∑ q, d q * (z correct - z q)) / 96) =
      (∑ q, d q * (z q - z correct)) / 96 := by
    rw [← neg_div, ← sum_neg_distrib]
    congr 1
    apply sum_congr rfl
    intro q _
    ring
  have h := hj.trans_lt ((div_lt_div_of_pos_right hexp (by norm_num)).trans recovery_phase_threshold)
  rw [← hneg] at h
  have hlog := Real.exp_lt_exp.mp h
  change 10 < (∑ q, d q * (z correct - z q)) / 96
  linarith only [hlog]

example (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) (hrec : HasDivisionAffineRecovery χ ∅ w) :=
  division_recovery_phase_weighted_logit_gap χ hχ hfive ∅ w hrec (1, 0)
    (notMem_empty _) (by
      let : Fact (Nat.Prime 97) := ⟨by decide⟩
      change (1 : ZMod 97) / 1 ≠ 0
      rw [div_one]
      decide)

end Transformer.Rotate90.CapriMicro
