module

public import Transformer.Rotate90.CapriMicro.DivisionProbeNeighbors
public import Transformer.Grokking.FiniteRecovery.UnitDiskCut

/-!
# Reduction to adjacent phase competitors

Source: `review/flat_spectrum.md`, *Adjacent phase competitors*.
For a nonzero correct answer, the midpoint of a remote competitor lies
in the convex hull of the noncorrect codes. Thus only the two neighbors
and the zero competitor need separate hull tests.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Set
open Grokking.FiniteRecovery (comparisonHull unitDisk_midpoint_mem_cut)

private theorem divisionComparisonHull_remote (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (correct wrong : Token) (hc : correct ≠ 0) (hw : wrong ≠ 0) (hne : wrong ≠ correct)
    (hremote : ∀ forward, wrong ≠ divisionPhaseNeighbor correct forward) :
    comparisonHull (divisionProbeCode χ) correct wrong =
      convexHull ℝ (divisionProbeCode χ '' {q | q ≠ correct}) := by
  let C := convexHull ℝ (divisionProbeCode χ '' {q | q ≠ correct})
  let plane : Set ℂ := {z | (z, 1) ∈ C}
  have hC : Convex ℝ C := convex_convexHull ℝ _
  have hplane : Convex ℝ plane := by
    intro z hz z' hz' a b ha hb hab
    have he : a • (z, (1 : ℝ)) + b • (z', (1 : ℝ)) = (a • z + b • z', 1) := by
      apply Prod.ext
      · rfl
      · change a * 1 + b * 1 = 1
        simpa only [mul_one] using hab
    change (a • z + b • z', 1) ∈ C
    rw [← he]
    exact hC hz hz' ha hb hab
  have hcode (q : Token) (hq : q ≠ correct) : divisionProbeCode χ q ∈ C :=
    subset_convexHull ℝ _ ⟨q, hq, rfl⟩
  let u := (divisionProbeCode χ correct).1
  let v := (divisionProbeCode χ wrong).1
  have hside (forward : Bool) :
      u * (⟨divisionPhaseCap, if forward then divisionPhaseSine else -divisionPhaseSine⟩ : ℂ) ∈
        plane := by
    have hnb := divisionPhaseNeighbor_ne hc forward
    change (u * _, 1) ∈ C
    have hpair :
        (u * (⟨divisionPhaseCap, if forward then divisionPhaseSine else -divisionPhaseSine⟩ : ℂ), 1) =
          divisionProbeCode χ (divisionPhaseNeighbor correct forward) :=
      Prod.ext (divisionProbeCode_neighbor_phase χ hfive correct forward).symm
        (divisionProbeCode_nonzero_snd χ hnb.1).symm
    rw [hpair]
    exact hcode _ hnb.2
  have hvin : v ∈ plane := by
    change (v, 1) ∈ C
    have hp : (v, (1 : ℝ)) = divisionProbeCode χ wrong :=
      Prod.ext rfl (divisionProbeCode_nonzero_snd χ hw).symm
    rw [hp]
    exact hcode wrong hne
  have hmid₁ := unitDisk_midpoint_mem_cut plane hplane
    (divisionProbeCode_nonzero_norm χ hc) (divisionProbeCode_nonzero_norm χ hw).le
    divisionPhaseCap_lt_one divisionPhaseSine_pos divisionPhaseCap_sq_add_sine_sq
    (divisionProbeCode_alignment_le_remote χ hfive correct wrong hc hw hne hremote)
    (hside true) (hside false) hvin
  have hmid : (1 / 2 : ℝ) • (divisionProbeCode χ correct + divisionProbeCode χ wrong) ∈ C := by
    have hp : (1 / 2 : ℝ) • (divisionProbeCode χ correct + divisionProbeCode χ wrong) =
        ((1 / 2 : ℝ) • (u + v), 1) := by
      apply Prod.ext
      · rfl
      · change (1 / 2 : ℝ) * ((divisionProbeCode χ correct).2 + (divisionProbeCode χ wrong).2) = 1
        rw [divisionProbeCode_nonzero_snd χ hc, divisionProbeCode_nonzero_snd χ hw]
        norm_num
    rw [hp]
    exact hmid₁
  unfold comparisonHull
  apply le_antisymm
  · apply convexHull_min _ hC
    intro z hz
    rcases mem_insert_iff.mp hz with rfl | hz
    · exact hmid
    · exact subset_convexHull ℝ _ hz
  · exact convexHull_mono (subset_insert _ _)

/-- For a nonzero correct label, avoiding every comparison hull is
equivalent to avoiding the zero hull and the two adjacent hulls. -/
theorem division_avoids_comparisonHulls_iff_neighbors (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (correct : Token) (hc : correct ≠ 0) (x : ℂ × ℝ) :
    (∀ wrong, wrong ≠ correct → x ∉ comparisonHull (divisionProbeCode χ) correct wrong) ↔
      x ∉ comparisonHull (divisionProbeCode χ) correct 0 ∧
      ∀ forward, x ∉ comparisonHull (divisionProbeCode χ) correct (divisionPhaseNeighbor correct forward) := by
  constructor
  · intro h
    exact ⟨h 0 hc.symm, fun forward => h _ (divisionPhaseNeighbor_ne hc forward).2⟩
  · intro h wrong hne
    by_cases hw : wrong = 0
    · rw [hw]
      exact h.1
    by_cases hnear : ∃ forward, wrong = divisionPhaseNeighbor correct forward
    · obtain ⟨forward, rfl⟩ := hnear
      exact h.2 forward
    have hremote (forward : Bool) : wrong ≠ divisionPhaseNeighbor correct forward :=
      fun he => hnear ⟨forward, he⟩
    rw [divisionComparisonHull_remote χ hfive correct wrong hc hw hne hremote]
    have hsub : convexHull ℝ (divisionProbeCode χ '' {q | q ≠ correct}) ⊆
        comparisonHull (divisionProbeCode χ) correct (divisionPhaseNeighbor correct true) :=
      convexHull_mono (subset_insert _ _)
    exact fun hx => h.2 true (hsub hx)

/-- A native #260 certificate needs only three hull tests at each
nonzero held-out label. Zero labels retain all of their comparisons. -/
theorem division_affineRecovery_iff_neighbor_hulls (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    HasDivisionAffineRecovery χ observed w ↔
      ∀ cell ∉ observed, let correct := division97Label cell.1 (divisionDenominator cell.2)
        let x := divisionProbePair χ w cell
        if correct = 0 then
          ∀ wrong, wrong ≠ correct → x ∉ comparisonHull (divisionProbeCode χ) correct wrong
        else
          x ∉ comparisonHull (divisionProbeCode χ) correct 0 ∧
          ∀ forward, x ∉ comparisonHull (divisionProbeCode χ) correct (divisionPhaseNeighbor correct forward) := by
  rw [division_affineRecovery_iff_avoids_comparisonHulls]
  apply forall_congr'
  intro cell
  apply imp_congr_right
  intro _
  dsimp only
  by_cases hzero : division97Label cell.1 (divisionDenominator cell.2) = 0
  · rw [ite_eq_left hzero]
  · rw [ite_eq_right hzero]
    exact division_avoids_comparisonHulls_iff_neighbors χ hfive _ hzero _

example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) (x : ℂ × ℝ) :=
  division_avoids_comparisonHulls_iff_neighbors χ hfive (1 : Token) (by decide) x

example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) :
    comparisonHull (divisionProbeCode χ) 1 2 =
      convexHull ℝ (divisionProbeCode χ '' {q | q ≠ 1}) :=
  divisionComparisonHull_remote χ hfive 1 2 (by decide) (by decide) (by decide)
    (by intro forward; cases forward <;> decide)

end Transformer.Rotate90.CapriMicro
