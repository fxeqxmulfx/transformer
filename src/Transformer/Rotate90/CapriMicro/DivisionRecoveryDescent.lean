module

public import Transformer.Rotate90.CapriMicro.DivisionRecoverySlope
public import Transformer.Rotate90.CapriMicro.DivisionNuclearSlope

/-!
# Compact descent for the exact signed recovery test

Source: `review/flat_spectrum.md`, *Choosing an active recovery witness*.
For each maximal violation a single descending right slope suffices.
A zero-answer comparison can use any witness attaining its own minimum.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Set
open Grokking.FlatSpectrum (nuclearNorm)
open scoped Topology

/-- A positive phase mixture lowers the worst score when it lowers
each maximal spectral, radius and signed score. For a zero comparison
it suffices to lower one of the witnesses at its minimum. -/
theorem divisionFrozenPhasePath_exists_signedOdds_descent
    (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96)) (radius : ℝ)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    {w : Weights 8 16 4} (hw : w ∈ R) {p : ℕ} (batch : ℕ → List (Fin 9312))
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (plan : List (Fin p × ℝ)) (hplan : ∀ step ∈ plan, 0 < step.2) :
    let score := divisionLimitViolation χ observed radius (divisionSignedOddsViolation χ observed)
    let worst := divisionWorstViolation score
    let path := divisionMixedPhaseWeights w batch plan
    let u := divisionMixedPhaseVelocity w batch plan
    (∀ k : Fin 3, score (.inl k) w = worst w →
      ∃ d < 0, HasDerivWithinAt (fun t => score (.inl k) (path t)) d (Ioi 0) 0) →
    (∀ j : DivisionSignedOddsTest observed, score (.inr j) w = worst w →
      DivisionSignedOddsInward χ observed j w u) →
    ∃ v, DivisionFrozenPhasePath R p batch w v ∧ worst v < worst w := by
  dsimp only
  intro hother hsigned
  let score := divisionLimitViolation χ observed radius (divisionSignedOddsViolation χ observed)
  let path := divisionMixedPhaseWeights w batch plan
  have h0 : path 0 = w := divisionMixedPhaseWeights_zero _ _ _
  have ht (j : _) : HasDerivWithinAt (fun t => path t j)
      (divisionMixedPhaseVelocity w batch plan j) (Ioi 0) 0 :=
    (hasDerivAt_divisionMixedPhaseWeights w batch plan hgrad j).hasDerivWithinAt
  have hcont := continuous_divisionLimitViolation χ observed radius (divisionSignedOddsViolation χ observed)
    (continuous_divisionSignedOddsViolation χ observed)
  apply divisionFrozenPhasePath_exists_worst_lt_of_mixed_right_slopes hR hw batch hgrad score
    (fun i => (hcont i).continuousAt) plan hplan
  intro i hi
  rcases i with k | j
  · exact hother k hi
  · have hin := hsigned j hi
    exact hasDerivWithinAt_divisionSignedOddsViolation_of_inward χ observed j
      (weights := path) (u := divisionMixedPhaseVelocity w batch plan) ht (by rwa [h0])

/-- Approximating one common table tangent suffices for both spectral
tests in the same phase mixture that improves the signed comparisons. -/
theorem exists_divisionFrozenPhasePath_signedOdds_descent_tolerance
    (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96)) (radius : ℝ)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    {w : Weights 8 16 4} (hw : w ∈ R) {p : ℕ} (batch : ℕ → List (Fin 9312))
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w) :
    let score := divisionLimitViolation χ observed radius (divisionSignedOddsViolation χ observed)
    let worst := divisionWorstViolation score
    0 ≤ worst w →
    ∃ (D : Matrix Token (Fin 96) ℂ) (ε : ℝ), 0 < ε ∧
      ∀ plan : List (Fin p × ℝ), (∀ step ∈ plan, 0 < step.2) →
        let path := divisionMixedPhaseWeights w batch plan
        let u := divisionMixedPhaseVelocity w batch plan
        nuclearNorm (Matrix.of (divisionPhaseRightTangent χ w u) - D) < ε →
        (score (.inl 2) w = worst w →
          ∃ d < 0, HasDerivWithinAt (fun t => score (.inl 2) (path t)) d (Ioi 0) 0) →
        (∀ j : DivisionSignedOddsTest observed, score (.inr j) w = worst w →
          DivisionSignedOddsInward χ observed j w u) →
        ∃ v, DivisionFrozenPhasePath R p batch w v ∧ worst v < worst w := by
  dsimp only
  intro hbad
  obtain ⟨D, ε, hε, hD⟩ := exists_divisionSpectralSlope_descent χ observed radius
    (divisionSignedOddsViolation χ observed) w
  refine ⟨D, ε, hε, fun plan hpos => ?_⟩
  intro hnear hrad hsigned
  let path := divisionMixedPhaseWeights w batch plan
  have h0 : path 0 = w := divisionMixedPhaseWeights_zero _ _ _
  have ht (j : _) : HasDerivWithinAt (fun t => path t j)
      (divisionMixedPhaseVelocity w batch plan j) (Ioi 0) 0 :=
    (hasDerivAt_divisionMixedPhaseWeights w batch plan hgrad j).hasDerivWithinAt
  refine divisionFrozenPhasePath_exists_signedOdds_descent χ observed radius hR hw batch hgrad plan hpos
    ?_ hsigned
  intro k hk
  have hn : 0 ≤ divisionLimitViolation χ observed radius (divisionSignedOddsViolation χ observed)
      (.inl k) w := by rwa [hk]
  fin_cases k
  · exact hD h0 ht hnear 0 hn
  · exact hD h0 ht hnear 1 hn
  · exact hrad hk

/-- One mixed descent test on the reachable starting sublevel suffices
for both spectral budgets and the exact signed recovery certificate
at one limit of the seed's continuation. -/
theorem division_adamW_limit_of_signedOdds_descent {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (χ : MulChar (ZMod 97) ℂ) (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) (radius : ℝ) :
    let observed := divisionObserved (old anchor).table
    let score := divisionLimitViolation χ observed radius (divisionSignedOddsViolation χ observed)
    let worst := divisionWorstViolation score
    (∀ v ∈ closure {v | DivisionFrozenPhasePath R p batch (old anchor).weights v},
      0 ≤ worst v → worst v ≤ worst (old anchor).weights →
      v ∈ R ∧ ∃ plan : List (Fin p × ℝ), (∀ step ∈ plan, 0 < step.2) ∧
        (∀ k : Fin 3, score (.inl k) v = worst v →
          ∃ d < 0,
            HasDerivWithinAt (fun t => score (.inl k) (divisionMixedPhaseWeights v batch plan t)) d (Ioi 0) 0) ∧
        (∀ j : DivisionSignedOddsTest observed, score (.inr j) v = worst v →
          DivisionSignedOddsInward χ observed j v (divisionMixedPhaseVelocity v batch plan))) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  dsimp only
  intro hplan
  let observed := divisionObserved (old anchor).table
  let comparison := divisionSignedOddsViolation χ observed
  let score := divisionLimitViolation χ observed radius comparison
  let worst := divisionWorstViolation score
  have hc := continuous_divisionSignedOddsViolation χ observed
  have hcont : Continuous worst :=
    continuous_divisionWorstViolation score (continuous_divisionLimitViolation χ observed radius comparison hc)
  have hcompact : IsCompact {w | worst w ≤ worst (old anchor).weights} :=
    isCompact_divisionLimitViolation_sublevel χ observed radius _ comparison hc
  have hstep (v : Weights 8 16 4)
      (hv : v ∈ closure {v | DivisionFrozenPhasePath R p batch (old anchor).weights v})
      (hbad : 0 ≤ worst v) (hlevel : worst v ≤ worst (old anchor).weights) :
      ∃ w, DivisionFrozenPhasePath R p batch v w ∧ worst w < worst v := by
    obtain ⟨hvr, plan, hpos, hother, hsigned⟩ := hplan v hv hbad hlevel
    exact divisionFrozenPhasePath_exists_signedOdds_descent χ observed radius hR hvr batch
      (hgrad v hvr) plan hpos hother hsigned
  obtain ⟨rate, state, w, hagree, hpos, hzero, hpath, hlim, htable, hpass⟩ :=
    divisionContinuation_limit_mem_of_compact_descent hold hpositive hp hperiod hbatch hR hgrad
      worst hcont hcompact hstep
  refine ⟨rate, state, w, hagree, hpos, hzero, hpath, hlim, htable, ?_⟩
  apply divisionRecovery_of_signedOddsLimitViolations χ hχ hfive observed radius w
  exact fun i => (Finset.sup'_lt_iff _).mp hpass i (by simp only [Finset.mem_univ])

end Transformer.Rotate90.CapriMicro
