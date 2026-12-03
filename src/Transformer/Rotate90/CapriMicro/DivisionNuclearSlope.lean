module

public import Transformer.Rotate90.CapriMicro.DivisionLimitViolations
public import Transformer.Rotate90.CapriMicro.DivisionObservableTangent
public import Transformer.Grokking.FlatSpectrum.Training.Scope.CompletionSlope

/-!
# The right tangent of the exact division nuclear violation

Source: `review/flat_spectrum.md`, *Right slopes of the nuclear
budgets*. The native phase curve has a right tangent even at opening
ReLUs. The nuclear violation's derivative is the difference of the best
tangent pairings on the two tight dual faces of its phase table.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Set Finset Filter
open Grokking.FlatSpectrum.Training (pairing)
open Grokking.FlatSpectrum.Training.Scope
  (nuclearCompletionDualFace hasDerivWithinAt_nuclearCompletionExcess)
open scoped Topology

/-- The exact nuclear violation has a right slope along any native
weight curve with a right tangent, without a rank or uniqueness
hypothesis on the phase table or on its minimum completion. -/
theorem hasDerivWithinAt_divisionNuclearViolation {I : Type*}
    (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96))
    (radius : ℝ) (comparison : I → Weights 8 16 4 → ℝ)
    {weights : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => weights t i) (u i) (Ioi 0) 0) :
    let X := divisionFeature χ (weights 0)
    let U := divisionPhaseRightTangent χ (weights 0) u
    ∃ full restricted,
      IsGreatest ((fun Z => pairing Z U) '' nuclearCompletionDualFace Set.univ X) full ∧
      IsGreatest ((fun Z => pairing Z U) '' nuclearCompletionDualFace (↑observed) X) restricted ∧
      HasDerivWithinAt (fun t => divisionLimitViolation χ observed radius comparison (.inl 1) (weights t))
        (full - restricted) (Ioi 0) 0 := by
  obtain ⟨full, restricted, hf, hr, hd⟩ := hasDerivWithinAt_nuclearCompletionExcess (↑observed)
    (fun a b => hasDerivWithinAt_divisionFeature_right χ hw a b)
  exact ⟨full, restricted, hf, hr, hd.sub_const 1⟩

/-- One tight observed contraction whose tangent pairing exceeds all
tight full-mask pairings certifies a decrease of the exact nuclear
violation along the given curve. -/
theorem eventually_divisionNuclearViolation_lt_of_dual_faces {I : Type*}
    (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96))
    (radius : ℝ) (comparison : I → Weights 8 16 4 → ℝ)
    {weights : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => weights t i) (u i) (Ioi 0) 0) :
    let X := divisionFeature χ (weights 0)
    let U := divisionPhaseRightTangent χ (weights 0) u
    (∃ Z ∈ nuclearCompletionDualFace (↑observed) X,
      ∀ W ∈ nuclearCompletionDualFace Set.univ X, pairing W U < pairing Z U) →
    ∀ᶠ t in 𝓝[>] (0 : ℝ),
      divisionLimitViolation χ observed radius comparison (.inl 1) (weights t) <
        divisionLimitViolation χ observed radius comparison (.inl 1) (weights 0) := by
  dsimp only
  rintro ⟨Z, hZ, hgt⟩
  obtain ⟨full, restricted, hfull, hrestricted, hslope⟩ :=
    hasDerivWithinAt_divisionNuclearViolation χ observed radius comparison hw
  obtain ⟨W, hW, he⟩ := hfull.1
  have hlt : full < restricted := by
    rw [← he]
    exact (hgt W hW).trans_le (hrestricted.2 (mem_image_of_mem _ hZ))
  let score (t : ℝ) := divisionLimitViolation χ observed radius comparison (.inl 1) (weights t)
  have h := eventually_pos_of_right_tangent (hslope.const_sub (score 0))
    (by change 0 ≤ score 0 - score 0; rw [sub_self])
    (fun _ => neg_pos.mpr (sub_neg.mpr hlt))
  exact h.mono fun _ ht => sub_pos.mp ht

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  hasDerivWithinAt_divisionNuclearViolation χ univ 1
    (fun (_ : Unit) _ => 0) (weights := fun _ => w) (u := fun _ => 0)
    (fun i => hasDerivWithinAt_const _ _ (w i))

end Transformer.Rotate90.CapriMicro
