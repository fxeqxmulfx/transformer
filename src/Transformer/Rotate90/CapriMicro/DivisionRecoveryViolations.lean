module

public import Transformer.Rotate90.CapriMicro.DivisionLimitViolations
public import Transformer.Rotate90.CapriMicro.DivisionResidualRecovery

/-!
# Exact held-out recovery violations

Source: `review/flat_spectrum.md`, *Choosing an active recovery witness*.
Use three odds scores on each nonzero-answer row. In a zero-answer
comparison the score is the minimum over the mass and edge witnesses.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

/-- The mass witness or a supporting edge of the nonzero phase polygon. -/
abbrev DivisionZeroOddsWitness := Option ({q : Token // q ≠ 0} × Bool)

/-- The violation for one fixed witness of a zero-answer comparison. -/
noncomputable def divisionZeroWitnessViolation (χ : MulChar (ZMod 97) ℂ)
    (wrong : Token) (witness : DivisionZeroOddsWitness) (z : Token → ℝ) : ℝ :=
  match witness with
  | none => divisionZeroRelativeMass z - 1
  | some (edge, f) => divisionZeroEdgeOddsSum χ edge.val f z - divisionPhaseEdgeDeficit χ edge.val f wrong

/-- A zero-answer comparison passes when any of its witnesses passes. -/
noncomputable def divisionZeroOddsViolation (χ : MulChar (ZMod 97) ℂ)
    (wrong : Token) (z : Token → ℝ) : ℝ :=
  univ.inf' univ_nonempty fun witness : DivisionZeroOddsWitness => divisionZeroWitnessViolation χ wrong witness z

theorem divisionZeroOddsViolation_lt_zero_iff (χ : MulChar (ZMod 97) ℂ)
    (wrong : Token) (z : Token → ℝ) :
    divisionZeroOddsViolation χ wrong z < 0 ↔
      divisionZeroRelativeMass z < 1 ∨ ∃ edge : Token, edge ≠ 0 ∧ ∃ f : Bool,
        divisionZeroEdgeOddsSum χ edge f z < divisionPhaseEdgeDeficit χ edge f wrong := by
  rw [divisionZeroOddsViolation, Finset.inf'_lt_iff]
  constructor
  · rintro ⟨witness, _, hw⟩
    cases witness with
    | none => exact Or.inl (sub_neg.mp hw)
    | some edge => exact Or.inr ⟨edge.1.val, edge.1.property, edge.2, sub_neg.mp hw⟩
  · rintro (hm | ⟨edge, he, f, hs⟩)
    · exact ⟨none, by simp only [mem_univ], sub_neg.mpr hm⟩
    · exact ⟨some (⟨edge, he⟩, f), by simp only [mem_univ], sub_neg.mpr hs⟩

/-- A held-out test is one coordinate score on a nonzero row or one
correct-versus-wrong comparison on a zero row. -/
abbrev DivisionSignedOddsTest (observed : Finset (Token × Fin 96)) :=
  {p : (Token × Fin 96) × Fin 3 //
    p.1 ∉ observed ∧ division97Label p.1.1 (divisionDenominator p.1.2) ≠ 0} ⊕
  {p : (Token × Fin 96) × Token //
    p.1 ∉ observed ∧ division97Label p.1.1 (divisionDenominator p.1.2) = 0 ∧ p.2 ≠ 0}

/-- The signed violations of the native model, with an independently
chosen witness for each zero comparison. -/
noncomputable def divisionSignedOddsViolation (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (i : DivisionSignedOddsTest observed)
    (w : Weights 8 16 4) : ℝ :=
  match i with
  | .inl ⟨(cell, j), _⟩ =>
    let b := divisionDenominator cell.2
    let y := division97Label cell.1 b
    divisionCoordinateExponentialSum χ y j (CapriNorm.logits w cell.1 b) - 1
  | .inr ⟨(cell, wrong), _⟩ =>
    divisionZeroOddsViolation χ wrong (CapriNorm.logits w cell.1 (divisionDenominator cell.2))

private theorem continuous_weighted_relativeOdds (a b correct : Token) (weight : Token → ℝ) :
    Continuous (fun w : Weights 8 16 4 => ∑ q ∈ univ.erase correct,
      weight q * Real.exp (CapriNorm.logits w a b q - CapriNorm.logits w a b correct)) := by
  exact continuous_finsetSum _ fun q _ =>
    continuous_const.mul (Real.continuous_exp.comp
      ((CapriNorm.continuous_logits a b q).sub (CapriNorm.continuous_logits a b correct)))

theorem continuous_divisionZeroWitnessViolation (χ : MulChar (ZMod 97) ℂ) (a b wrong : Token)
    (witness : DivisionZeroOddsWitness) :
    Continuous (fun w : Weights 8 16 4 => divisionZeroWitnessViolation χ wrong witness (CapriNorm.logits w a b)) := by
  cases witness with
  | none =>
    simpa only [divisionZeroWitnessViolation, divisionZeroRelativeMass, one_mul] using
      (continuous_weighted_relativeOdds a b 0 (fun _ => 1)).fun_sub (continuous_const (y := (1 : ℝ)))
  | some edge =>
    exact (continuous_weighted_relativeOdds a b 0 (divisionPhaseEdgeDeficit χ edge.1.val edge.2)).fun_sub
      (continuous_const (y := divisionPhaseEdgeDeficit χ edge.1.val edge.2 wrong))

theorem continuous_divisionSignedOddsViolation (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (i : DivisionSignedOddsTest observed) :
    Continuous (divisionSignedOddsViolation χ observed i) := by
  rcases i with ⟨⟨cell, j⟩, hc⟩ | ⟨⟨cell, wrong⟩, hc⟩
  · let b := divisionDenominator cell.2
    let y := division97Label cell.1 b
    change Continuous (fun w =>
      divisionCoordinateExponentialSum χ y j (CapriNorm.logits w cell.1 b) - 1)
    simp_rw [divisionCoordinateExponentialSum_eq_weighted]
    exact (continuous_weighted_relativeOdds cell.1 b y (divisionCoordinateOddsWeight χ y j)).fun_sub
      (continuous_const (y := (1 : ℝ)))
  · change Continuous (fun w =>
      divisionZeroOddsViolation χ wrong (CapriNorm.logits w cell.1 (divisionDenominator cell.2)))
    unfold divisionZeroOddsViolation
    exact Continuous.finset_inf'_apply univ_nonempty fun witness _ =>
      continuous_divisionZeroWitnessViolation χ cell.1 (divisionDenominator cell.2) wrong witness

/-- The signed violations are exact, including when a zero row needs
different supporting edges for different wrong classes. -/
theorem division_affineRecovery_iff_signedOddsViolations (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ) (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    HasDivisionAffineRecovery χ observed w ↔ ∀ i, divisionSignedOddsViolation χ observed i w < 0 := by
  rw [division_affineRecovery_iff_edgeLogitSums χ hχ hfive]
  constructor
  · intro h i
    rcases i with ⟨⟨cell, j⟩, hc, hnonzero⟩ | ⟨⟨cell, wrong⟩, hc, hzero, hwrong⟩
    · have hcell := h cell hc
      simp only [ite_eq_right hnonzero] at hcell
      exact sub_neg.mpr (hcell j)
    · have hcell := h cell hc
      simp only [hzero, ite_true] at hcell
      apply (divisionZeroOddsViolation_lt_zero_iff χ wrong _).mpr
      exact hcell.elim Or.inl fun he => Or.inr (he wrong hwrong)
  · intro h cell hc
    dsimp only
    split
    · rename_i hzero
      let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
      by_cases hm : divisionZeroRelativeMass z < 1
      · exact Or.inl hm
      · apply Or.inr
        intro wrong hwrong
        have hp := h (.inr ⟨(cell, wrong), hc, hzero, hwrong⟩)
        exact ((divisionZeroOddsViolation_lt_zero_iff χ wrong z).mp hp).resolve_left hm
    · rename_i hnonzero
      intro j
      exact sub_neg.mp (h (.inl ⟨(cell, j), hc, hnonzero⟩))

/-- A single strict sublevel combines the exact recovery test with
both spectral budgets. The same weights have the native margin. -/
theorem divisionRecovery_of_signedOddsLimitViolations (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ) (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (radius : ℝ) (w : Weights 8 16 4)
    (h : ∀ i, divisionLimitViolation χ observed radius (divisionSignedOddsViolation χ observed) i w < 0) :
    w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  have hspec := divisionStrictSpectralBounds_of_limitViolation χ observed radius _ w h
  have hrec := (division_affineRecovery_iff_signedOddsViolations χ hχ hfive observed w).mpr
    fun i => h (.inr i)
  exact ⟨hspec, hrec, division_heldoutMargin_of_affine_recovery χ observed w hrec⟩

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) :=
  division_affineRecovery_iff_signedOddsViolations χ hχ hfive univ w

end Transformer.Rotate90.CapriMicro
