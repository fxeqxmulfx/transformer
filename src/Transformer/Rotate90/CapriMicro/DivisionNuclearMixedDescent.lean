module

public import Transformer.Rotate90.CapriMicro.DivisionNuclearPhaseDual
public import Transformer.Rotate90.CapriMicro.DivisionBoundedDescent

/-!
# Bounded phase descent by the compact dual test

Source: `review/flat_spectrum.md`, *Dual feasibility for the exact nuclear slope*.
A separator supplies one positive plan. The plan descends in the exact
nuclear score and the other active scores in the same weight ball.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Set
open Grokking.FlatSpectrum.Training.Scope (nuclearCompletionDualFace)
open scoped Topology

/-- With linear tests for the other maximal scores and a compatible
linear table tangent, compact dual feasibility gives a bounded phase
step that lowers the exact worst violation. -/
theorem divisionFrozenPhasePath_exists_bounded_worst_lt_of_nuclear_dual
    (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96))
    {I : Type*} [Fintype I] (comparison : I → Weights 8 16 4 → ℝ)
    (hc : ∀ i, Continuous (comparison i))
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    {w : Weights 8 16 4} (hw : w ∈ R) {p : ℕ} (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    {B : ℝ} (hB : 170 ≤ B) (hnorm : ‖w‖ ≤ B)
    (L : Weights 8 16 4 →ₗ[ℝ] Matrix Token (Fin 96) ℂ)
    (Z : Matrix Token (Fin 96) ℂ)
    (hZ : Z ∈ nuclearCompletionDualFace (↑observed) (divisionFeature χ w)) :
    let score := divisionLimitViolation χ observed (B + 1) comparison
    let worst := divisionWorstViolation score
    let Active := {i : Fin 3 ⊕ I // score i w = worst w ∧ i ≠ .inl 1 ∧ i ≠ .inl 2}
    0 ≤ worst w →
    ∀ derivative : Active → Weights 8 16 4 →L[ℝ] ℝ,
      (∀ u, (∀ i, 0 < derivative i u) → Matrix.of (divisionPhaseRightTangent χ w u) = L u) →
      (∀ (i : Active) {path : ℝ → Weights 8 16 4} {u : Weights 8 16 4},
        path 0 = w → (∀ j, HasDerivWithinAt (fun t => path t j) (u j) (Ioi 0) 0) →
        0 < derivative i u →
          ∃ d < 0, HasDerivWithinAt (fun t => score i.val (path t)) d (Ioi 0) 0) →
      Disjoint (convexHull ℝ (divisionNuclearPhaseSlopeRows (divisionFeature χ w) Z
        (fun j => L (divisionFrozenPhaseVelocity w p batch j))
        (fun i j => derivative i (divisionFrozenPhaseVelocity w p batch j)))) {x | ∀ j, x j ≤ 0} →
      ∃ v, DivisionFrozenPhasePath R p batch w v ∧ ‖v‖ ≤ B ∧ worst v < worst w := by
  classical
  dsimp only
  intro hbad derivative hlinear hother hsep
  let score := divisionLimitViolation χ observed (B + 1) comparison
  obtain ⟨plan, hplan, hpos, hnuc⟩ :=
    exists_divisionMixedPhasePlan_of_nuclear_dual χ observed (B + 1) comparison w batch hgrad L derivative
      hlinear Z hZ hsep
  have hscore := continuous_divisionLimitViolation χ observed (B + 1) comparison hc
  apply divisionFrozenPhasePath_exists_bounded_worst_lt_of_mixed_right_slopes hR hw hp hperiod hgrad
    score (fun i => (hscore i).continuousAt) plan hplan hB hnorm
  intro i hi
  by_cases h1 : i = Sum.inl 1
  · subst i
    exact hnuc
  by_cases h2 : i = Sum.inl 2
  · subst i
    have hz : 0 ≤ score (Sum.inl 2) w := by rwa [hi]
    change 0 ≤ ‖w‖ - (B + 1) at hz
    exact False.elim (by linarith only [hz, hnorm])
  · let a : {i : Fin 3 ⊕ I // score i w = divisionWorstViolation score w ∧ i ≠ .inl 1 ∧ i ≠ .inl 2} :=
      ⟨i, hi, h1, h2⟩
    exact hother a (divisionMixedPhaseWeights_zero w batch plan)
      (fun j => (hasDerivAt_divisionMixedPhaseWeights w batch plan hgrad j).hasDerivWithinAt) (hpos a)

end Transformer.Rotate90.CapriMicro
