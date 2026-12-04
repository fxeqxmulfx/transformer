module

public import Transformer.Grokking.AdamW.CompactPhaseFeasibility
public import Transformer.Rotate90.CapriMicro.DivisionNuclearSlope

/-!
# A compact dual test for the nuclear phase slope

Source: `review/flat_spectrum.md`, *Dual feasibility for the exact nuclear slope*.
Fix a tight observed contraction. Its comparison with each tight
full contraction gives a row of phase slopes. The compact dual test
checks all those comparisons and any finite family of other scores.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Set Matrix Grokking.AdamW
open Grokking.FlatSpectrum.Training
open Grokking.FlatSpectrum.Training.Scope
open scoped Topology

/-- Phase slopes for the other tests and for the comparisons of one
tight observed contraction with the tight full contractions. -/
noncomputable def divisionNuclearPhaseSlopeRows {I : Type*} (X : Matrix Token (Fin 96) ℂ)
    (Z : Matrix Token (Fin 96) ℂ) {p : ℕ} (V : Fin p → Matrix Token (Fin 96) ℂ)
    (other : I → Fin p → ℝ) : Set (Fin p → ℝ) :=
  Set.range other ∪
    (fun W j => pairing Z (V j) - pairing W (V j)) '' nuclearCompletionDualFace Set.univ X

theorem isCompact_divisionNuclearPhaseSlopeRows {I : Type*} [Finite I]
    (X Z : Matrix Token (Fin 96) ℂ) {p : ℕ} (V : Fin p → Matrix Token (Fin 96) ℂ)
    (other : I → Fin p → ℝ) : IsCompact (divisionNuclearPhaseSlopeRows X Z V other) := by
  exact (finite_range other).isCompact.union ((isCompact_nuclearCompletionDualFace _ X).image
    (continuous_pi fun j => continuous_const.sub (continuous_pairing continuous_id continuous_const)))

private theorem pairing_phase_sum (A : Matrix Token (Fin 96) ℂ)
    (L : Weights 8 16 4 →ₗ[ℝ] Matrix Token (Fin 96) ℂ)
    {p : ℕ} (V : Fin p → Weights 8 16 4) (a : Fin p → ℝ) :
    pairing A (L (∑ j, a j • V j)) = ∑ j, a j * pairing A (L (V j)) := by
  let P : Matrix Token (Fin 96) ℂ →ₗ[ℝ] ℝ :=
    { toFun := pairing A
      map_add' := fun B C => pairing_add_right A B C
      map_smul' := fun t B => pairing_smul_right t A B }
  change P (L (∑ j, a j • V j)) = ∑ j, a j * P (L (V j))
  simp only [map_sum, map_smul, smul_eq_mul]

/-- For a fixed observed witness and a linear phase-table tangent,
the compact alternative is exact. The finite scores and every full
contraction must improve along the same nonnegative phase mixture. -/
theorem divisionNuclearPhaseMixture_iff_disjoint {I : Type*} [Finite I]
    (w : Weights 8 16 4) (X Z : Matrix Token (Fin 96) ℂ)
    {p : ℕ} (batch : ℕ → List (Fin 9312))
    (L : Weights 8 16 4 →ₗ[ℝ] Matrix Token (Fin 96) ℂ)
    (derivative : I → Weights 8 16 4 →L[ℝ] ℝ) :
    let v := divisionFrozenPhaseVelocity w p batch
    let rows := divisionNuclearPhaseSlopeRows X Z (fun j => L (v j)) (fun i j => derivative i (v j))
    (∃ a : Fin p → ℝ, (∀ j, 0 ≤ a j) ∧
      let u := ∑ j, a j • v j
      (∀ i, 0 < derivative i u) ∧
      ∀ W ∈ nuclearCompletionDualFace Set.univ X, pairing W (L u) < pairing Z (L u)) ↔
      Disjoint (convexHull ℝ rows) {x | ∀ j, x j ≤ 0} := by
  dsimp only
  let v := divisionFrozenPhaseVelocity w p batch
  let rows := divisionNuclearPhaseSlopeRows X Z (fun j => L (v j)) (fun i j => derivative i (v j))
  have hc : IsCompact rows := isCompact_divisionNuclearPhaseSlopeRows X Z _ _
  rw [← exists_positive_phase_mixture_iff_disjoint_convexHull hc]
  have hfinite (a : Fin p → ℝ) (i : I) :
      derivative i (∑ j, a j • v j) = ∑ j, a j * derivative i (v j) := by
    simp only [map_sum, map_smul, smul_eq_mul]
  have hnuclear (a : Fin p → ℝ) (W : Matrix Token (Fin 96) ℂ) :
      pairing Z (L (∑ j, a j • v j)) - pairing W (L (∑ j, a j • v j)) =
        ∑ j, a j * (pairing Z (L (v j)) - pairing W (L (v j))) := by
    rw [pairing_phase_sum Z, pairing_phase_sum W, ← sum_sub_distrib]
    exact sum_congr rfl fun j _ => (mul_sub _ _ _).symm
  constructor
  · rintro ⟨a, ha, hother, hnuc⟩
    refine ⟨a, ha, fun x hx => ?_⟩
    rcases hx with ⟨i, rfl⟩ | ⟨W, hW, rfl⟩
    · rw [← hfinite]
      exact hother i
    · rw [← hnuclear]
      exact sub_pos.mpr (hnuc W hW)
  · rintro ⟨a, ha, hscore⟩
    refine ⟨a, ha, ?_, ?_⟩
    · intro i
      rw [hfinite]
      exact hscore _ (Or.inl (mem_range_self i))
    · intro W hW
      apply sub_pos.mp
      rw [hnuclear]
      exact hscore _ (Or.inr (mem_image_of_mem _ hW))

/-- A passing compact dual test gives a mixed phase path with a
negative right derivative of the exact nuclear score. The linear
tangent need only agree on directions that satisfy the other tests. -/
theorem exists_divisionMixedPhasePlan_of_nuclear_dual {I : Type*} [Finite I]
    (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96)) (radius : ℝ)
    {K : Type*} (comparison : K → Weights 8 16 4 → ℝ)
    (w : Weights 8 16 4) {p : ℕ} (batch : ℕ → List (Fin 9312))
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (L : Weights 8 16 4 →ₗ[ℝ] Matrix Token (Fin 96) ℂ)
    (derivative : I → Weights 8 16 4 →L[ℝ] ℝ)
    (hlinear : ∀ u, (∀ i, 0 < derivative i u) →
      Matrix.of (divisionPhaseRightTangent χ w u) = L u)
    (Z : Matrix Token (Fin 96) ℂ)
    (hZ : Z ∈ nuclearCompletionDualFace (↑observed) (divisionFeature χ w))
    (hsep : Disjoint (convexHull ℝ (divisionNuclearPhaseSlopeRows (divisionFeature χ w) Z
      (fun j => L (divisionFrozenPhaseVelocity w p batch j))
      (fun i j => derivative i (divisionFrozenPhaseVelocity w p batch j)))) {x | ∀ j, x j ≤ 0}) :
    ∃ plan : List (Fin p × ℝ), (∀ step ∈ plan, 0 < step.2) ∧
      (∀ i, 0 < derivative i (divisionMixedPhaseVelocity w batch plan)) ∧
      ∃ d < 0, HasDerivWithinAt
        (fun t => divisionLimitViolation χ observed radius comparison (.inl 1)
          (divisionMixedPhaseWeights w batch plan t)) d (Ioi 0) 0 := by
  obtain ⟨a, ha, hother, hnuc⟩ :=
    (divisionNuclearPhaseMixture_iff_disjoint w (divisionFeature χ w) Z batch L derivative).mpr hsep
  obtain ⟨plan, hplan, hmix⟩ := exists_divisionMixedPhasePlan_of_nonneg w batch a ha
  have hd (i : I) : 0 < derivative i (divisionMixedPhaseVelocity w batch plan) := by
    rw [hmix]
    exact hother i
  refine ⟨plan, hplan, hd, ?_⟩
  let path := divisionMixedPhaseWeights w batch plan
  let u := divisionMixedPhaseVelocity w batch plan
  have h0 : path 0 = w := divisionMixedPhaseWeights_zero w batch plan
  have ht (i : _) : HasDerivWithinAt (fun t => path t i) (u i) (Ioi 0) 0 :=
    (hasDerivAt_divisionMixedPhaseWeights w batch plan hgrad i).hasDerivWithinAt
  obtain ⟨f, g, hf, hg, hSlope⟩ :=
    hasDerivWithinAt_divisionNuclearViolation χ observed radius comparison ht
  rw [h0] at hf hg
  obtain ⟨W, hW, hpair⟩ := hf.1
  have hlt := hnuc W hW
  rw [← hmix, ← hlinear u hd] at hlt
  have hfg : f < g := by
    rw [← hpair]
    exact hlt.trans_le (hg.2 (mem_image_of_mem _ hZ))
  exact ⟨f - g, sub_neg.mpr hfg, hSlope⟩

end Transformer.Rotate90.CapriMicro
