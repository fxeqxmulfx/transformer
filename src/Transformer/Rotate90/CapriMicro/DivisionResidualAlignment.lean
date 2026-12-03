module

public import Transformer.Rotate90.CapriMicro.DivisionResidualOdds
public import Transformer.Rotate90.CapriMicro.DivisionPhaseCompetition

/-!
# Signed phase alignment from a forward prefix

Source: `review/flat_spectrum.md`, *A columnwise bound on the nuclear
excess*. An observed matching can use the radial deficit from unit
phase. The deficit of a competing code is bounded by its phase distance
and can be smaller when the competing phase is close to the target.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset
open CapriMini (softmaxValue)
open Landscape.Neural (sum_exp_pos)

/-- An upper estimate for the real projection of the code error onto
the correct phase. -/
noncomputable def divisionResidualAlignmentUpper (χ : MulChar (ZMod 97) ℂ)
    (first : ℕ) (eps : ℝ) (w : Weights 8 16 4) (cell : Token × Fin 96) : ℝ :=
  let b := divisionDenominator cell.2
  let y := division97Label cell.1 b
  divisionResidualOddsUpper first eps w cell.1 b y (divisionPhaseLossWeight χ y)

private theorem phaseWeight_le_distance (χ : MulChar (ZMod 97) ℂ) (y q : Token) (hq : q ≠ y) :
    divisionPhaseLossWeight χ y q ≤
      ‖(divisionProbeCode χ q).1 - (divisionProbeCode χ y).1‖ := by
  by_cases hy : y = 0
  · subst y
    simp [divisionPhaseLossWeight, divisionProbeCode_zero χ, divisionProbeCode_nonzero_norm χ hq]
  · let u := (divisionProbeCode χ y).1
    let v := (divisionProbeCode χ q).1
    have hu : ‖u‖ = 1 := divisionProbeCode_nonzero_norm χ hy
    have hself : star u * u = 1 := by
      rw [Complex.star_def, Complex.conj_mul', hu]
      norm_num
    have h := Complex.re_le_norm (star u * (u - v))
    rw [norm_mul, norm_star, hu, one_mul, norm_sub_rev, mul_sub, hself, Complex.sub_re,
      Complex.one_re] at h
    exact h

/-- A prefix bounds the loss of alignment of the native softmax phase
with the correct nonzero phase. Zero is included among the competing
codes. -/
theorem division_residualAlignment_le_upper (χ : MulChar (ZMod 97) ℂ)
    (first : ℕ) {eps : ℝ} (heps : 0 < eps) (w : Weights 8 16 4) (cell : Token × Fin 96)
    (hy : cell.1 ≠ 0) :
    let K := divisionTargetFeature χ cell.1 cell.2
    let X := divisionFeatureOfLogits χ (divisionLogitTable eps w) cell.1 cell.2
    0 ≤ divisionResidualAlignmentUpper χ first eps w cell ∧
      1 - (star K * X).re ≤ divisionResidualAlignmentUpper χ first eps w cell := by
  let K := divisionTargetFeature χ cell.1 cell.2
  let X := divisionFeatureOfLogits χ (divisionLogitTable eps w) cell.1 cell.2
  let b := divisionDenominator cell.2
  let y := division97Label cell.1 b
  let z := capriLogits eps w cell.1 b
  let d := divisionPhaseLossWeight χ y
  have hk : ‖K‖ = 1 := divisionTargetFeature_norm χ hy cell.2
  have hy₀ : y ≠ 0 := by
    intro hzero
    have he : K = 0 := by
      change (divisionProbeCode χ y).1 = 0
      rw [hzero, divisionProbeCode_zero]
    rw [he, norm_zero] at hk
    exact zero_ne_one hk
  have hd (q : Token) : 0 ≤ d q := divisionPhaseLossWeight_nonneg χ y q
  have hself : d y = 0 := by
    dsimp only [d, divisionPhaseLossWeight]
    rw [Complex.star_def, Complex.conj_mul', divisionProbeCode_nonzero_norm χ hy₀]
    norm_num
  let v : Weights 8 16 4 := fun i => Real.sqrt (CapriMini.epsilon / eps) * w i
  have ht : divisionLogitTable eps w = fun a b => CapriNorm.logits v a (divisionDenominator b) :=
    divisionLogitTable_eq_scaled_native heps w
  have hz : capriLogits eps w = CapriNorm.logits v := capriLogits_eq_native_scale heps w
  have hproj : 1 - (star K * X).re = ∑ q, softmaxValue z q * d q := by
    dsimp only [X, z]
    rw [ht, divisionFeatureOfLogits_native, hz]
    exact divisionPhaseLoss_expectation χ y v cell
  rw [← sum_erase_add _ _ (mem_univ y), hself, mul_zero, add_zero] at hproj
  have hden : Real.exp (z y) ≤ ∑ q, Real.exp (z q) :=
    single_le_sum (fun q _ => (Real.exp_pos (z q)).le) (mem_univ y)
  have hprob (q : Token) : softmaxValue z q ≤ Real.exp (z q - z y) := by
    rw [softmaxValue, Real.exp_sub]
    exact div_le_div_of_nonneg_left (Real.exp_pos _).le (Real.exp_pos _) hden
  have hupper := (divisionResidualOdds_bounds first heps w cell.1 b y d (fun q _ => hd q)).2
  constructor
  · exact (sum_nonneg fun q _ => mul_nonneg (hd q) (Real.exp_pos _).le).trans hupper
  · rw [hproj]
    exact (sum_le_sum fun q _ => (mul_le_mul_of_nonneg_right (hprob q) (hd q)).trans_eq
      (mul_comm _ _)).trans hupper

/-- Every signed alignment bound is at most the bound that uses the
absolute phase distances with the same prefix. -/
theorem division_residualAlignmentUpper_le_distance (χ : MulChar (ZMod 97) ℂ)
    (first : ℕ) (eps : ℝ) (w : Weights 8 16 4) (cell : Token × Fin 96) :
    divisionResidualAlignmentUpper χ first eps w cell ≤
      let b := divisionDenominator cell.2
      let y := division97Label cell.1 b
      divisionResidualOddsUpper first eps w cell.1 b y (fun q =>
        ‖(divisionProbeCode χ q).1 - (divisionProbeCode χ y).1‖) := by
  unfold divisionResidualAlignmentUpper divisionResidualOddsUpper residualExponentialUpper
  exact sum_le_sum fun q hq => mul_le_mul_of_nonneg_right (phaseWeight_le_distance χ _ q (mem_erase.mp hq).1)
    (Real.exp_pos _).le

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  division_residualAlignment_le_upper χ 4 (eps := 1) zero_lt_one w ((1 : Token), (0 : Fin 96))
    (by decide)

end Transformer.Rotate90.CapriMicro
