module

public import Transformer.Rotate90.CapriMicro.DivisionWorstScoreDescent
public import Transformer.Rotate90.CapriMicro.DivisionProbeHull
public import Transformer.Rotate90.CapriMicro.DivisionAdamWStability
public import Transformer.Grokking.FlatSpectrum.Training.Scope.CompletionDescent

/-!
# Native violations for the two division limit goals

Source: `review/flat_spectrum.md`, *Descent of the worst violation*.
The two spectral violations use the actual phase code error and the
minimum cost of completing the current observations. The remaining
scores can ask for native margins or for fixed signed supports. A
radius score makes the starting sublevel compact.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Set Grokking.FlatSpectrum
open Grokking.FlatSpectrum.Training.Scope (nuclearCompletionCost nuclearCompletionCost_le
  exists_nuclearCompletionCost continuous_nuclearCompletionCost continuous_nuclearNorm
  observedSquaredError nuclearCompletionExcess)
open Grokking.FiniteRecovery (exists_affineContrast_iff)

/-- Indices of the held-out correct-versus-wrong contrasts. -/
abbrev DivisionHeldoutComparison (observed : Finset (Token × Fin 96)) :=
  {p : (Token × Fin 96) × Token //
    p.1 ∉ observed ∧ p.2 ≠ division97Label p.1.1 (divisionDenominator p.1.2)}

/-- The spectral and radius violations together with the user's
chosen held-out comparison scores. Negative values pass the tests. -/
noncomputable def divisionLimitViolation {I : Type*} (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (radius : ℝ) (comparison : I → Weights 8 16 4 → ℝ)
    (i : Fin 3 ⊕ I) (w : Weights 8 16 4) : ℝ :=
  let X := divisionFeature χ w
  Sum.elim ![
    observedSquaredError observed (divisionTargetFeature χ) X - 1,
    nuclearCompletionExcess (↑observed) X - 1,
    ‖w‖ - radius] (fun j => comparison j w) i

/-- The spectral and radius violations are continuous, so continuous
comparison scores give a continuous joint family of tests. -/
theorem continuous_divisionLimitViolation {I : Type*} (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (radius : ℝ) (comparison : I → Weights 8 16 4 → ℝ)
    (hc : ∀ i, Continuous (comparison i)) (i : Fin 3 ⊕ I) :
    Continuous (divisionLimitViolation χ observed radius comparison i) := by
  have hf := continuous_divisionFeature χ
  rcases i with i | i
  · fin_cases i
    · have hsum : Continuous (fun w : Weights 8 16 4 => ∑ cell ∈ observed,
          ‖divisionFeature χ w cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2) :=
        continuous_finsetSum _ fun cell _ =>
          ((((continuous_apply cell.2).comp (continuous_apply cell.1)).comp hf).sub
            continuous_const).norm.pow 2
      exact hsum.sub continuous_const
    · exact ((continuous_nuclearNorm.comp hf).sub
        ((continuous_nuclearCompletionCost _).comp hf)).sub continuous_const
    · exact continuous_norm.sub continuous_const
  · exact hc i

/-- The radius test puts every joint sublevel in a compact closed ball. -/
theorem isCompact_divisionLimitViolation_sublevel {I : Type*} [Fintype I]
    (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96)) (radius level : ℝ)
    (comparison : I → Weights 8 16 4 → ℝ) (hc : ∀ i, Continuous (comparison i)) :
    IsCompact {w | divisionWorstViolation (divisionLimitViolation χ observed radius comparison) w ≤ level} := by
  let f := divisionWorstViolation (divisionLimitViolation χ observed radius comparison)
  have hf : Continuous f := continuous_divisionWorstViolation _ (continuous_divisionLimitViolation χ observed radius comparison hc)
  refine (isCompact_closedBall (0 : Weights 8 16 4) (radius + level)).of_isClosed_subset
    (isClosed_le hf continuous_const) ?_
  intro w hw
  rw [Metric.mem_closedBall, dist_zero_right]
  have h : ‖w‖ - radius ≤ f w := Finset.le_sup'
    (fun i => divisionLimitViolation χ observed radius comparison i w) (mem_univ (Sum.inl 2))
  have hlevel : f w ≤ level := hw
  linarith only [h, hlevel]

/-- The uniform strict spectral budgets are equivalent to the observed
squared error and the minimum-completion excess both being below one. -/
theorem divisionStrictSpectralBounds_iff_exact (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    let X := divisionFeature χ w
    w ∈ divisionStrictSpectralBounds observed χ ↔
      observedSquaredError observed (divisionTargetFeature χ) X < 1 ∧
      nuclearCompletionExcess (↑observed) X < 1 := by
  let X := divisionFeature χ w
  constructor
  · rintro ⟨hcode, budget, hbudget, hcompletion⟩
    obtain ⟨Y, hY, he⟩ := exists_nuclearCompletionCost (↑observed : Set (Token × Fin 96)) X
    have h := hcompletion Y hY
    change nuclearNorm X ≤ nuclearNorm Y + budget at h
    refine ⟨hcode, ?_⟩
    change nuclearNorm X - nuclearCompletionCost (↑observed) X < 1
    linarith only [h, he, hbudget]
  · rintro ⟨hcode, hgap⟩
    refine ⟨hcode, nuclearCompletionExcess (↑observed) X, hgap, ?_⟩
    intro Y hY
    change nuclearNorm X ≤ nuclearNorm Y + (nuclearNorm X - nuclearCompletionCost (↑observed) X)
    linarith only [nuclearCompletionCost_le (↑observed) X Y hY]

/-- The two negative spectral violations imply both strict spectral budgets. -/
theorem divisionStrictSpectralBounds_of_limitViolation {I : Type*} (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (radius : ℝ) (comparison : I → Weights 8 16 4 → ℝ)
    (w : Weights 8 16 4) (h : ∀ i, divisionLimitViolation χ observed radius comparison i w < 0) :
    w ∈ divisionStrictSpectralBounds observed χ := by
  have hcode := h (.inl 0)
  have hgap := h (.inl 1)
  exact (divisionStrictSpectralBounds_iff_exact χ observed w).mpr ⟨lt_of_sub_neg hcode, lt_of_sub_neg hgap⟩

/-- The margin versions of the comparison scores are negative native
correct-minus-wrong gaps. -/
noncomputable def divisionMarginViolation (observed : Finset (Token × Fin 96))
    (p : DivisionHeldoutComparison observed) (w : Weights 8 16 4) : ℝ :=
  -divisionCorrectLogitGap w p.1.1 p.1.2

/-- Native gap scores are continuous in the packed weights. -/
theorem continuous_divisionMarginViolation (observed : Finset (Token × Fin 96))
    (p : DivisionHeldoutComparison observed) : Continuous (divisionMarginViolation observed p) := by
  exact ((CapriNorm.continuous_logits _ _ _).sub (CapriNorm.continuous_logits _ _ _)).neg

/-- A common limit passing the native margin and spectral scores meets
all strict bounds of the first division limit goal. -/
theorem divisionStrictBounds_of_marginViolations (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (radius : ℝ) (w : Weights 8 16 4)
    (h : ∀ i, divisionLimitViolation χ observed radius (divisionMarginViolation observed) i w < 0) :
    w ∈ divisionStrictBounds observed χ := by
  have hspec := divisionStrictSpectralBounds_of_limitViolation χ observed radius _ w h
  refine ⟨hspec.1, hspec.2, division_heldoutMargin_of_pos_gaps observed w ?_⟩
  intro cell hcell wrong hwrong
  exact neg_lt_zero.mp (h (.inr ⟨(cell, wrong), hcell, hwrong⟩))

/-- The signed versions of the comparison scores are negatives of the
chosen affine supports evaluated on the two probes. -/
noncomputable def divisionAffineViolation (χ : MulChar (ZMod 97) ℂ)
    {observed : Finset (Token × Fin 96)}
    (support : DivisionHeldoutComparison observed → (ℂ × ℝ) →L[ℝ] ℝ)
    (offset : DivisionHeldoutComparison observed → ℝ)
    (p : DivisionHeldoutComparison observed) (w : Weights 8 16 4) : ℝ :=
  -(support p (divisionProbePair χ w p.1.1) + offset p)

/-- A fixed signed support yields a continuous violation score. -/
theorem continuous_divisionAffineViolation (χ : MulChar (ZMod 97) ℂ)
    {observed : Finset (Token × Fin 96)}
    (support : DivisionHeldoutComparison observed → (ℂ × ℝ) →L[ℝ] ℝ)
    (offset : DivisionHeldoutComparison observed → ℝ) (p : DivisionHeldoutComparison observed) :
    Continuous (divisionAffineViolation χ support offset p) := by
  have hχ : Continuous (fun w => divisionFeature χ w p.1.1.1 p.1.1.2) :=
    ((continuous_apply _).comp (continuous_apply _)).comp (continuous_divisionFeature χ)
  have h₁ : Continuous (fun w => (divisionFeature 1 w p.1.1.1 p.1.1.2).re) :=
    Complex.reCLM.continuous.comp (((continuous_apply _).comp (continuous_apply _)).comp
      (continuous_divisionFeature 1))
  exact (((support p).continuous.comp (hχ.prodMk h₁)).add_const (offset p)).neg

/-- A common limit passing the signed and spectral scores has the full
two-probe certificate, including comparisons with zero correct. -/
theorem divisionRecovery_of_affineViolations (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (radius : ℝ) (w : Weights 8 16 4)
    (support : DivisionHeldoutComparison observed → (ℂ × ℝ) →L[ℝ] ℝ)
    (offset : DivisionHeldoutComparison observed → ℝ)
    (hlegal : ∀ p q, support p (divisionProbeCode χ q) + offset p ≤
      if q = division97Label p.1.1.1 (divisionDenominator p.1.1.2) then 1 else
        if q = p.1.2 then -1 else 0)
    (h : ∀ i, divisionLimitViolation χ observed radius (divisionAffineViolation χ support offset) i w < 0) :
    w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  have hspec := divisionStrictSpectralBounds_of_limitViolation χ observed radius _ w h
  have hrec : HasDivisionAffineRecovery χ observed w := by
    rw [division_affineRecovery_iff_avoids_comparisonHulls]
    intro cell hcell
    dsimp only
    intro wrong hwrong
    let p : DivisionHeldoutComparison observed := ⟨(cell, wrong), hcell, hwrong⟩
    apply (exists_affineContrast_iff (divisionProbeCode χ) _ _ hwrong
      (divisionProbePair_mem_convexHull χ w cell)).mp
    exact ⟨support p, offset p, hlegal p, neg_lt_zero.mp (h (.inr p))⟩
  exact ⟨hspec, hrec, division_heldoutMargin_of_affine_recovery χ observed w hrec⟩

example (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96)) :=
  isCompact_divisionLimitViolation_sublevel χ observed 100 2
    (fun (_ : Unit) _ => (-1 : ℝ)) (fun _ => continuous_const)

end Transformer.Rotate90.CapriMicro
