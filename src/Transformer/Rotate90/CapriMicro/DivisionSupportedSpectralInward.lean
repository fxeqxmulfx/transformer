module

public import Transformer.Rotate90.CapriMicro.DivisionNuclearSlope

/-!
# Fixed-witness spectral bounds along controlled exits

Source: `review/flat_spectrum.md`, *Fixed supported witnesses at controlled exits*.
A supported contraction gives a one-sided estimate of the minimum
completion cost along the whole phase curve. A suitable fixed witness
exists whenever the exact inward spectral tests hold.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Set Grokking.FlatSpectrum Grokking.FlatSpectrum.Training
open Grokking.FlatSpectrum.Training.Scope

/-- The actual observations and a fixed dual witness certify the
spectral budgets, with the witness tested against the full tight face
only when its upper bound is active. -/
noncomputable def HasDivisionInwardCompletionWitness (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (Z : Matrix Token (Fin 96) ℂ) (w u : Weights 8 16 4) : Prop :=
  let X := divisionFeature χ w
  let U := divisionPhaseRightTangent χ w u
  let K := divisionTargetFeature χ
  Z ∈ nuclearCompletionDualSet (↑observed : Set (Token × Fin 96)) ∧
    observedSquaredError observed K X ≤ 1 ∧
    (observedSquaredError observed K X = 1 → observedErrorSlope observed K X U < 0) ∧
    nuclearNorm X - pairing Z X ≤ 1 ∧
    (nuclearNorm X - pairing Z X = 1 →
      ∀ W ∈ nuclearCompletionDualFace Set.univ X, pairing W U < pairing Z U)

/-- A supported certificate with a passing upper bound on excess, and
an inward slope if the upper bound is tight, gives the exact inward test. -/
theorem HasDivisionInwardCompletionWitness.inwardSpectralBudgets
    {χ : MulChar (ZMod 97) ℂ} {observed : Finset (Token × Fin 96)}
    {Z : Matrix Token (Fin 96) ℂ} {w u : Weights 8 16 4}
    (h : HasDivisionInwardCompletionWitness χ observed Z w u) :
    HasDivisionInwardSpectralBudgets χ observed w u := by
  let X := divisionFeature χ w
  let Ω : Set (Token × Fin 96) := ↑observed
  obtain ⟨hZ, herror, hactiveError, hbound, htangent⟩ := h
  have hcost := pairing_le_nuclearCompletionCost Ω hZ X
  have hg : nuclearCompletionExcess Ω X ≤ 1 := by
    change nuclearNorm X - nuclearCompletionCost Ω X ≤ 1
    linarith only [hcost, hbound]
  refine ⟨herror, hg, hactiveError, ?_⟩
  intro he
  change nuclearNorm X - nuclearCompletionCost Ω X = 1 at he
  have hpair : pairing Z X = nuclearCompletionCost Ω X := by linarith only [hcost, hbound, he]
  have ha : nuclearNorm X - pairing Z X = 1 := by rw [hpair, he]
  exact ⟨Z, ⟨hZ, hpair⟩, htangent ha⟩

/-- Choosing a single supported witness incurs no loss in the exact
strict inward test. With spectral slack any tight witness works. At a
tight budget choose one that pairs most strongly with the tangent. -/
theorem hasDivisionInwardSpectralBudgets_iff_exists_completionWitness (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w u : Weights 8 16 4) :
    HasDivisionInwardSpectralBudgets χ observed w u ↔
      ∃ Z, HasDivisionInwardCompletionWitness χ observed Z w u := by
  let X := divisionFeature χ w
  let Ω : Set (Token × Fin 96) := ↑observed
  constructor
  · rintro ⟨herror, hgap, hactiveError, hactiveGap⟩
    have hweak : nuclearNorm X - nuclearCompletionCost Ω X ≤ 1 := hgap
    by_cases he : nuclearCompletionExcess Ω X = 1
    · obtain ⟨Z, ⟨hZ, hpair⟩, hbeats⟩ := hactiveGap he
      refine ⟨Z, hZ, herror, hactiveError, ?_, fun _ => hbeats⟩
      change nuclearNorm X - pairing Z X ≤ 1
      have he' : pairing Z X = nuclearCompletionCost Ω X := hpair
      rw [he']
      exact hweak
    · obtain ⟨Z, hZ, hpair⟩ := nuclearCompletionDualFace_nonempty Ω X
      have hpair' : pairing Z X = nuclearCompletionCost Ω X := hpair
      have hstrict : nuclearNorm X - pairing Z X < 1 := by
        rw [hpair']
        exact lt_of_le_of_ne hweak he
      exact ⟨Z, hZ, herror, hactiveError, hstrict.le, fun ha => (hstrict.ne ha).elim⟩
  · rintro ⟨Z, hZ⟩
    exact hZ.inwardSpectralBudgets

/-- At a strict spectral checkpoint all directions satisfy the spectral
part of the inward test. -/
theorem hasDivisionInwardSpectralBudgets_of_strict (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) {w : Weights 8 16 4}
    (hw : w ∈ divisionStrictSpectralBounds observed χ) (u : Weights 8 16 4) :
    HasDivisionInwardSpectralBudgets χ observed w u := by
  obtain ⟨he, hn⟩ := (divisionStrictSpectralBounds_iff_exact χ observed w).mp hw
  exact ⟨he.le, hn.le, fun ha => (he.ne ha).elim, fun ha => (hn.ne ha).elim⟩

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  hasDivisionInwardSpectralBudgets_iff_exists_completionWitness χ Finset.univ w 0

end Transformer.Rotate90.CapriMicro
