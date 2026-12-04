module

public import Transformer.Rotate90.CapriMicro.DivisionBoundedDescent
public import Transformer.Rotate90.CapriMicro.DivisionComparisonSlopeError
public import Transformer.Rotate90.CapriMicro.DivisionMixedPhaseWindow
public import Transformer.Rotate90.CapriMicro.DivisionSpectralSlopeError

/-!
# Bounded descent certified by finite phase windows

Source: `review/flat_spectrum.md`, *Finite histories for exact right slopes*.
One finite mixed window supplies all slope tests with their error
allowances at the same base weights. The resulting descent applies
to the native continuation and preserves its seed's data.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Set
open scoped Topology

/-- A reference velocity and coordinatewise errors give negative right
slopes for the active violations whose tests pass with slack. -/
theorem divisionMixedPhase_right_slopes_of_reference
    (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96)) (radius : ℝ)
    {I : Type*} [Fintype I] (comparison : I → Weights 8 16 4 → ℝ)
    (check : I → Weights 8 16 4 → Weights 8 16 4 → Weights 8 16 4 → Prop)
    (hcheck : ∀ i {path : ℝ → Weights 8 16 4} {u v e : Weights 8 16 4},
      (∀ k, HasDerivWithinAt (fun t => path t k) (u k) (Ioi 0) 0) →
      (∀ k, |u k - v k| ≤ e k) → check i (path 0) v e →
      ∃ d < 0, HasDerivWithinAt (fun t => comparison i (path t)) d (Ioi 0) 0)
    (w : Weights 8 16 4) {p : ℕ} {batch : ℕ → List (Fin 9312)}
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (plan : List (Fin p × ℝ)) (v e : Weights 8 16 4)
    (hu : ∀ j, |divisionMixedPhaseVelocity w batch plan j - v j| ≤ e j) :
    let score := divisionLimitViolation χ observed radius comparison
    let worst := divisionWorstViolation score
    (∀ k : Fin 2, score (.inl k.castSucc) w = worst w →
      divisionSpectralSlope χ observed k w v + divisionSpectralSlopeError χ observed k w e < 0) →
    (∀ i, score (.inr i) w = worst w → check i w v e) →
    ∀ i, i ≠ Sum.inl 2 → score i w = worst w →
      ∃ d < 0, HasDerivWithinAt (fun t => score i (divisionMixedPhaseWeights w batch plan t)) d (Ioi 0) 0 := by
  dsimp only
  intro hspec hcmp i hi hmax
  let path := divisionMixedPhaseWeights w batch plan
  let u := divisionMixedPhaseVelocity w batch plan
  have h0 : path 0 = w := divisionMixedPhaseWeights_zero w batch plan
  have ht (j : _) : HasDerivWithinAt (fun t => path t j) (u j) (Ioi 0) 0 :=
    (hasDerivAt_divisionMixedPhaseWeights w batch plan hgrad j).hasDerivWithinAt
  rcases i with k | j
  · have hk : k ≠ Fin.last 2 := fun he => hi (congrArg Sum.inl he)
    let j := k.castPred hk
    have he : j.castSucc = k := Fin.castSucc_castPred k hk
    have hlt := hspec j (by rw [he]; exact hmax)
    have herr := divisionSpectralSlope_sub_le χ observed j w u v e hu
    have hneg : divisionSpectralSlope χ observed j w u < 0 := by linarith only [hlt, herr]
    have hd := hasDerivWithinAt_divisionSpectralSlope χ observed radius comparison j ht
    rw [h0, he] at hd
    exact ⟨_, hneg, hd⟩
  · apply hcheck j (path := path) ht hu
    rw [h0]
    exact hcmp j hmax

/-- Finite windows give negative right slopes for every tested maximal
violation, including native logit gaps or signed odds witnesses. -/
theorem divisionMixedPhaseWindow_right_slopes
    (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96)) (radius : ℝ)
    {I : Type*} [Fintype I] (comparison : I → Weights 8 16 4 → ℝ)
    (check : I → Weights 8 16 4 → Weights 8 16 4 → Weights 8 16 4 → Prop)
    (hcheck : ∀ i {path : ℝ → Weights 8 16 4} {u v e : Weights 8 16 4},
      (∀ k, HasDerivWithinAt (fun t => path t k) (u k) (Ioi 0) 0) →
      (∀ k, |u k - v k| ≤ e k) → check i (path 0) v e →
      ∃ d < 0, HasDerivWithinAt (fun t => comparison i (path t)) d (Ioi 0) 0)
    (w : Weights 8 16 4) {p : ℕ} (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (plan : List (Fin p × ℝ)) (hplan : ∀ step ∈ plan, 0 ≤ step.2)
    {G : ℝ} (hG : ∀ k t, |divisionBatchGradient CapriMini.epsilon w (batch t) k| ≤ G)
    (length : ℕ) :
    let score := divisionLimitViolation χ observed radius comparison
    let worst := divisionWorstViolation score
    let v := divisionMixedPhaseWindowVelocity w batch plan length
    let e : Weights 8 16 4 := fun _ => divisionMixedPhaseWindowError plan G length
    (∀ k : Fin 2, score (.inl k.castSucc) w = worst w →
      divisionSpectralSlope χ observed k w v + divisionSpectralSlopeError χ observed k w e < 0) →
    (∀ i, score (.inr i) w = worst w → check i w v e) →
    ∀ i, i ≠ Sum.inl 2 → score i w = worst w →
      ∃ d < 0, HasDerivWithinAt (fun t => score i (divisionMixedPhaseWeights w batch plan t)) d (Ioi 0) 0 :=
  divisionMixedPhase_right_slopes_of_reference χ observed radius comparison check hcheck w hgrad plan
    (divisionMixedPhaseWindowVelocity w batch plan length) (fun _ => divisionMixedPhaseWindowError plan G length)
    (abs_divisionMixedPhaseVelocity_sub_window w hp hperiod plan hplan hG length)

/-- If the bounded reachable sublevel admits strict window estimates
at its bad points, a positive native continuation has one limit with
all spectral and comparison scores strict. -/
theorem divisionContinuation_limit_mem_of_bounded_window_descent {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (χ : MulChar (ZMod 97) ℂ) {I : Type*} [Fintype I] (comparison : I → Weights 8 16 4 → ℝ)
    (hcomparison : ∀ i, Continuous (comparison i))
    (check : I → Weights 8 16 4 → Weights 8 16 4 → Weights 8 16 4 → Prop)
    (hcheck : ∀ i {path : ℝ → Weights 8 16 4} {u v e : Weights 8 16 4},
      (∀ k, HasDerivWithinAt (fun t => path t k) (u k) (Ioi 0) 0) →
      (∀ k, |u k - v k| ≤ e k) → check i (path 0) v e →
      ∃ d < 0, HasDerivWithinAt (fun t => comparison i (path t)) d (Ioi 0) 0)
    {B : ℝ} (hB : 170 ≤ B) (hstart : ‖(old anchor).weights‖ ≤ B) :
    let observed := divisionObserved (old anchor).table
    let score := divisionLimitViolation χ observed (B + 1) comparison
    let worst := divisionWorstViolation score
    (∀ w ∈ closure {v | DivisionFrozenPhasePath R p batch (old anchor).weights v},
      ‖w‖ ≤ B → 0 ≤ worst w → worst w ≤ worst (old anchor).weights →
      w ∈ R ∧ ∃ (plan : List (Fin p × ℝ)) (length : ℕ) (G : ℝ),
        (∀ step ∈ plan, 0 < step.2) ∧
        (∀ k t, |divisionBatchGradient CapriMini.epsilon w (batch t) k| ≤ G) ∧
        let v := divisionMixedPhaseWindowVelocity w batch plan length
        let e : Weights 8 16 4 := fun _ => divisionMixedPhaseWindowError plan G length
        (∀ k : Fin 2, score (.inl k.castSucc) w = worst w →
          divisionSpectralSlope χ observed k w v + divisionSpectralSlopeError χ observed k w e < 0) ∧
        (∀ i, score (.inr i) w = worst w → check i w v e)) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧ ∀ i, score i w < 0 := by
  dsimp only
  intro hdescent
  apply divisionContinuation_limit_mem_of_bounded_violation_descent hold hpositive hp hperiod hbatch
    hR hgrad χ comparison hcomparison hB hstart
  intro w hw hn hbad hlevel
  obtain ⟨hwR, plan, length, G, hplan, hG, hspec, hcmp⟩ := hdescent w hw hn hbad hlevel
  refine ⟨hwR, plan, hplan, ?_⟩
  exact divisionMixedPhaseWindow_right_slopes χ (divisionObserved (old anchor).table) (B + 1)
    comparison check hcheck w hp hperiod (hgrad w hwR) plan (fun s hs => (hplan s hs).le) hG length
    hspec hcmp

end Transformer.Rotate90.CapriMicro
