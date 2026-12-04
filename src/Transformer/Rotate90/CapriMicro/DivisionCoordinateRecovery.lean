module

public import Transformer.Rotate90.CapriMicro.DivisionCoordinateRepresentation
public import Transformer.Rotate90.CapriMicro.DivisionNeighborHull
public import Transformer.Grokking.FiniteRecovery.AffineCoordinates

/-!
# Exact scalar recovery tests for nonzero answers

Source: `review/flat_spectrum.md`, *Scalar recovery tests for nonzero answers*.
The weight of the correct code must strictly exceed each of the three
weights on the opposite face. These inequalities use the signed imaginary
phase as well as the real phase alignment and the principal probe.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Set
open Grokking.FiniteRecovery (comparisonHull weight_lt_apex_of_avoids_comparisonHull
  avoids_comparisonHull_of_coordinate_gap)

private theorem coordinate_competitor_ne {correct : Token} (hc : correct ≠ 0) (j : Fin 3) :
    divisionCoordinateCompetitor correct j ≠ correct := by
  fin_cases j
  · exact (divisionPhaseNeighbor_ne hc true).2
  · exact (divisionPhaseNeighbor_ne hc false).2
  · exact hc.symm

/-- On the feasible probe region, each of the three comparison hulls
is exactly the closed half-space cut out by the corresponding coordinate gap. -/
theorem division_avoids_comparisonHull_iff_coordinate (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) {correct : Token}
    (hc : correct ≠ 0) {x : ℂ × ℝ} (hx : x ∈ convexHull ℝ (range (divisionProbeCode χ)))
    (j : Fin 3) :
    let u := (divisionProbeCode χ correct).1
    x ∉ comparisonHull (divisionProbeCode χ) correct (divisionCoordinateCompetitor correct j) ↔
      divisionFaceCoordinate u j x < divisionApexCoordinate u x := by
  let u := (divisionProbeCode χ correct).1
  refine ⟨?_, ?_⟩
  · intro h
    obtain ⟨hsum, hrep⟩ := divisionProbe_coordinate_representation χ hfive hc x
    refine weight_lt_apex_of_avoids_comparisonHull _ _ _ (coordinate_competitor_ne hc)
      hx _ _ (fun k => ?_) hsum hrep j h
    suffices h : -divisionFaceOffset k ≤ divisionFaceLinear u k x by
      change 0 ≤ divisionFaceLinear u k x + divisionFaceOffset k
      linarith only [h]
    apply convexHull_min _ (convex_halfSpace_ge (divisionFaceLinear u k).toLinearMap.isLinear _) hx
    rintro _ ⟨q, rfl⟩
    have hh := (divisionCode_coordinate_bounds χ hfive hc q).2 k
    unfold divisionFaceCoordinate at hh
    change -divisionFaceOffset k ≤ divisionFaceLinear u k (divisionProbeCode χ q)
    linarith only [hh]
  · intro h
    obtain ⟨ha, hf⟩ := divisionCoordinates_at_correct χ hc
    obtain ⟨ha', hf'⟩ := divisionCoordinates_at_competitor χ hfive hc j
    exact avoids_comparisonHull_of_coordinate_gap _ _ _ (divisionApexCoordinate u)
      (divisionFaceLinear u j) (divisionFaceOffset j) ha (hf j) ha' hf'
      (fun q hq => let h := divisionCode_coordinate_bounds χ hfive hc q; ⟨h.1 hq, h.2 j⟩) h

/-- The nonzero-answer part of the native signed recovery certificate
is exactly three affine scalar inequalities per held-out row. Zero-answer
rows retain their original comparison hulls. -/
theorem division_affineRecovery_iff_phase_coordinates (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    HasDivisionAffineRecovery χ observed w ↔
      ∀ cell ∉ observed, let correct := division97Label cell.1 (divisionDenominator cell.2)
        let x := divisionProbePair χ w cell
        if correct = 0 then
          ∀ wrong, wrong ≠ correct → x ∉ comparisonHull (divisionProbeCode χ) correct wrong
        else
          let u := (divisionProbeCode χ correct).1
          ∀ j, divisionFaceCoordinate u j x < divisionApexCoordinate u x := by
  rw [division_affineRecovery_iff_neighbor_hulls χ hfive]
  apply forall_congr'
  intro cell
  apply imp_congr_right
  intro _
  dsimp only
  split
  · rfl
  · rename_i hc
    have he (j : Fin 3) := division_avoids_comparisonHull_iff_coordinate χ hfive hc
      (divisionProbePair_mem_convexHull χ w cell) j
    constructor
    · rintro ⟨h₀, hnear⟩ j
      apply (he j).mp
      fin_cases j
      · exact hnear true
      · exact hnear false
      · exact h₀
    · intro h
      refine ⟨(he 2).mpr (h 2), ?_⟩
      intro forward
      cases forward
      · exact (he 1).mpr (h 1)
      · exact (he 0).mpr (h 0)
/-- The two neighbor comparisons combine using the absolute imaginary
phase, leaving two scalar tests for nonzero-label recovery. -/
theorem division_phase_coordinates_iff (u : ℂ) (x : ℂ × ℝ) :
    (∀ j, divisionFaceCoordinate u j x < divisionApexCoordinate u x) ↔
      1 - x.2 < divisionApexCoordinate u x ∧
      x.2 + |(star u * x.1).im| / divisionPhaseSine < 3 * divisionApexCoordinate u x := by
  let A := divisionApexCoordinate u x
  let b := (star u * x.1).im / divisionPhaseSine
  obtain ⟨hp, hn, hz⟩ := divisionFaceCoordinate_apply u x
  change divisionFaceCoordinate u 0 x = (x.2 - A + b) / 2 at hp
  change divisionFaceCoordinate u 1 x = (x.2 - A - b) / 2 at hn
  have hb : |b| = |(star u * x.1).im| / divisionPhaseSine := by
    simp only [b, abs_div, abs_of_pos divisionPhaseSine_pos]
  rw [← hb]
  constructor
  · intro h
    have h₀ := h 0
    have h₁ := h 1
    have h₂ := h 2
    rw [hp] at h₀
    rw [hn] at h₁
    rw [hz] at h₂
    change (x.2 - A + b) / 2 < A at h₀
    change (x.2 - A - b) / 2 < A at h₁
    refine ⟨h₂, ?_⟩
    rcases le_total 0 b with hpos | hneg
    · rw [abs_of_nonneg hpos]
      linarith only [h₀]
    · rw [abs_of_nonpos hneg]
      linarith only [h₁]
  · rintro ⟨hzero, hphase⟩ j
    change x.2 + |b| < 3 * A at hphase
    fin_cases j
    · change divisionFaceCoordinate u 0 x < A
      rw [hp]
      linarith only [hphase, le_abs_self b]
    · change divisionFaceCoordinate u 1 x < A
      rw [hn]
      linarith only [hphase, neg_le_abs b]
    · change divisionFaceCoordinate u 2 x < A
      rwa [hz]


example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) (cell : Token × Fin 96) :=
  division_avoids_comparisonHull_iff_coordinate χ hfive (correct := 1) (by decide)
    (divisionProbePair_mem_convexHull χ w cell) 0

example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) :=
  division_affineRecovery_iff_phase_coordinates χ hfive ∅ w

end Transformer.Rotate90.CapriMicro
