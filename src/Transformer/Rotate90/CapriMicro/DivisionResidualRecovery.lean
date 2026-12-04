module

public import Transformer.Rotate90.CapriMicro.DivisionResidualOdds
public import Transformer.Rotate90.CapriMicro.DivisionRecoveryLogitSums

/-!
# Signed recovery tests from the tied table

Source: `review/flat_spectrum.md`, *Testing signed recovery from the tied
rows*. A lower bound reaching one rules out a nonzero-answer comparison.
Upper bounds below one supply the three nonzero comparisons and can
also certify the zero answer by controlling the total wrong mass.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

/-- A wrong class's exponential weight in one of the three nonzero-answer
comparisons. This also weights the zero code when the correct class is nonzero. -/
noncomputable def divisionCoordinateOddsWeight (χ : MulChar (ZMod 97) ℂ)
    (correct : Token) (j : Fin 3) (q : Token) : ℝ :=
  let u := (divisionProbeCode χ correct).1
  let x := divisionProbeCode χ q
  divisionFaceCoordinate u j x - divisionApexCoordinate u x

theorem divisionCoordinateOddsWeight_nonneg (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    {correct : Token} (hc : correct ≠ 0) (j : Fin 3) {q : Token} (hq : q ≠ correct) :
    0 ≤ divisionCoordinateOddsWeight χ correct j q := by
  obtain ⟨ha, hf⟩ := divisionCode_coordinate_bounds χ hfive hc q
  exact sub_nonneg.mpr ((ha hq).trans (hf j))

theorem divisionCoordinateExponentialSum_eq_weighted (χ : MulChar (ZMod 97) ℂ)
    (correct : Token) (j : Fin 3) (z : Token → ℝ) :
    divisionCoordinateExponentialSum χ correct j z =
      ∑ q ∈ univ.erase correct, divisionCoordinateOddsWeight χ correct j q * Real.exp (z q - z correct) := by
  unfold divisionCoordinateExponentialSum divisionWrongClassExponentialSum
  apply sum_congr rfl
  intro q _
  simp only [divisionCoordinateOddsWeight, sub_apply, divisionFaceCoordinate]
  ring

/-- A necessary condition for positive signed recovery at a nonzero
held-out answer. The lower bound uses the prefix and normalized readout
and the radius for the remaining blocks. -/
theorem division_residualOdds_lower_lt_one_of_affineRecovery (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) (first : ℕ) {eps : ℝ} (heps : 0 < eps)
    (observed : Finset (Token × Fin 96))
    (hrec : HasDivisionAffineLogitRecovery χ observed (divisionLogitTable eps w))
    (cell : Token × Fin 96) (hcell : cell ∉ observed)
    (hc : division97Label cell.1 (divisionDenominator cell.2) ≠ 0) (j : Fin 3) :
    let b := divisionDenominator cell.2
    let y := division97Label cell.1 b
    divisionResidualOddsLower first eps w cell.1 b y (divisionCoordinateOddsWeight χ y j) < 1 := by
  let v : Weights 8 16 4 := fun i => Real.sqrt (CapriMini.epsilon / eps) * w i
  let b := divisionDenominator cell.2
  let y := division97Label cell.1 b
  have hz : capriLogits eps w = CapriNorm.logits v := capriLogits_eq_native_scale heps w
  have ht : divisionLogitTable eps w = fun a b => CapriNorm.logits v a (divisionDenominator b) :=
    divisionLogitTable_eq_scaled_native heps w
  rw [ht] at hrec
  have h := (division_affineRecovery_iff_logit_sums χ hfive observed v).mp hrec cell hcell
  simp only [ite_eq_right hc] at h
  have hlo := (divisionResidualOdds_bounds first heps w cell.1 b y (divisionCoordinateOddsWeight χ y j)
    (fun _ hq => divisionCoordinateOddsWeight_nonneg χ hfive hc j hq)).1
  rw [hz] at hlo
  exact hlo.trans_lt ((divisionCoordinateExponentialSum_eq_weighted χ y j _).symm ▸ h j)

/-- Sufficient signed recovery bounds from a forward prefix. On a zero row,
the sum of all wrong odds below one implies that every comparison hull
is avoided. Nonzero rows use their three exact weighted comparisons. -/
theorem division_affineLogitRecovery_of_residualOddsUpper (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) (first : ℕ) {eps : ℝ} (heps : 0 < eps)
    (observed : Finset (Token × Fin 96))
    (hupper : ∀ cell ∉ observed, let b := divisionDenominator cell.2
      let y := division97Label cell.1 b
      if y = 0 then divisionResidualOddsUpper first eps w cell.1 b y (fun _ => 1) < 1
      else ∀ j, divisionResidualOddsUpper first eps w cell.1 b y (divisionCoordinateOddsWeight χ y j) < 1) :
    HasDivisionAffineLogitRecovery χ observed (divisionLogitTable eps w) := by
  let v : Weights 8 16 4 := fun i => Real.sqrt (CapriMini.epsilon / eps) * w i
  have hz : capriLogits eps w = CapriNorm.logits v := capriLogits_eq_native_scale heps w
  have ht : divisionLogitTable eps w = fun a b => CapriNorm.logits v a (divisionDenominator b) :=
    divisionLogitTable_eq_scaled_native heps w
  rw [ht]
  change HasDivisionAffineRecovery χ observed v
  apply (division_affineRecovery_iff_phase_coordinates χ hfive observed v).mpr
  intro cell hcell
  let b := divisionDenominator cell.2
  have h := hupper cell hcell
  dsimp only at h ⊢
  by_cases hc : division97Label cell.1 (divisionDenominator cell.2) = 0
  · simp only [hc, ite_true] at h ⊢
    have hle := (divisionResidualOdds_bounds first heps w cell.1 b 0 (fun _ => 1)
      (fun _ _ => zero_le_one)).2
    have hM : divisionZeroRelativeMass (CapriNorm.logits v cell.1 b) < 1 := by
      simpa only [hz, divisionZeroRelativeMass, one_mul] using hle.trans_lt h
    intro wrong hwrong hblocked
    exact (not_le_of_gt hM)
      ((division_zero_comparisonHull_iff_relativeLogits χ v cell hwrong).mp hblocked).1
  · simp only [ite_eq_right hc] at h ⊢
    intro j
    let y := division97Label cell.1 b
    apply (divisionCoordinateExponentialSum_lt_one_iff χ v cell hc j).mp
    rw [divisionCoordinateExponentialSum_eq_weighted]
    have hle := (divisionResidualOdds_bounds first heps w cell.1 b y (divisionCoordinateOddsWeight χ y j)
      (fun _ hq => divisionCoordinateOddsWeight_nonneg χ hfive hc j hq)).2
    rw [hz] at hle
    exact hle.trans_lt (h j)

/-- A sufficient signed certificate from the forward prefix, using
the edge deficits when a zero row has too much total wrong mass. -/
def HasDivisionResidualEdgeOddsUpper (χ : MulChar (ZMod 97) ℂ) (first : ℕ)
    (eps : ℝ) (w : Weights 8 16 4) (observed : Finset (Token × Fin 96)) : Prop :=
  ∀ cell ∉ observed, let b := divisionDenominator cell.2
    let y := division97Label cell.1 b
    if y = 0 then
      divisionResidualOddsUpper first eps w cell.1 b 0 (fun _ => 1) < 1 ∨
        ∀ wrong : Token, wrong ≠ 0 → ∃ edge : Token, edge ≠ 0 ∧ ∃ f : Bool,
          divisionResidualOddsUpper first eps w cell.1 b 0 (divisionPhaseEdgeDeficit χ edge f) <
            divisionPhaseEdgeDeficit χ edge f wrong
    else ∀ j, divisionResidualOddsUpper first eps w cell.1 b y (divisionCoordinateOddsWeight χ y j) < 1

/-- Edge deficits are nonnegative odds weights, so forward-prefix
upper bounds certify zero comparisons as well as the three
nonzero-answer comparisons. -/
theorem division_affineLogitRecovery_of_residualEdgeOddsUpper (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) (first : ℕ) {eps : ℝ} (heps : 0 < eps)
    (observed : Finset (Token × Fin 96)) (hupper : HasDivisionResidualEdgeOddsUpper χ first eps w observed) :
    HasDivisionAffineLogitRecovery χ observed (divisionLogitTable eps w) := by
  let v : Weights 8 16 4 := fun i => Real.sqrt (CapriMini.epsilon / eps) * w i
  have hz : capriLogits eps w = CapriNorm.logits v := capriLogits_eq_native_scale heps w
  rw [divisionLogitTable_eq_scaled_native heps w]
  change HasDivisionAffineRecovery χ observed v
  apply (division_affineRecovery_iff_edgeLogitSums χ hχ hfive observed v).mpr
  intro cell hcell
  let b := divisionDenominator cell.2
  let y := division97Label cell.1 b
  have h := hupper cell hcell
  dsimp only at h ⊢
  by_cases hc : division97Label cell.1 (divisionDenominator cell.2) = 0
  · simp only [hc, ite_true] at h ⊢
    rcases h with hmass | hedge
    · apply Or.inl
      have hb := (divisionResidualOdds_bounds first heps w cell.1 b 0 (fun _ => 1)
        (fun _ _ => zero_le_one)).2
      simpa only [hz, divisionZeroRelativeMass, one_mul] using hb.trans_lt hmass
    · apply Or.inr
      intro wrong hw
      obtain ⟨edge, he, f, hl⟩ := hedge wrong hw
      refine ⟨edge, he, f, ?_⟩
      have hb := (divisionResidualOdds_bounds first heps w cell.1 b 0 (divisionPhaseEdgeDeficit χ edge f)
        (fun _ hq => divisionPhaseEdgeDeficit_nonneg χ hfive he hq f)).2
      simpa only [hz, divisionZeroEdgeOddsSum] using hb.trans_lt hl
  · simp only [ite_eq_right hc] at h ⊢
    intro j
    rw [divisionCoordinateExponentialSum_eq_weighted]
    have hb := (divisionResidualOdds_bounds first heps w cell.1 b y (divisionCoordinateOddsWeight χ y j)
      (fun _ hq => divisionCoordinateOddsWeight_nonneg χ hfive hc j hq)).2
    rw [hz] at hb
    exact hb.trans_lt (h j)

example (χ : MulChar (ZMod 97) ℂ) (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) (w : Weights 8 16 4) :
    HasDivisionAffineLogitRecovery χ univ (divisionLogitTable 1 w) :=
  division_affineLogitRecovery_of_residualEdgeOddsUpper χ hχ hfive w 4 zero_lt_one univ
    (by
      intro cell hc
      simp only [Finset.mem_univ, not_true_eq_false] at hc)

end Transformer.Rotate90.CapriMicro
