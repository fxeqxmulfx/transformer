module

public import Transformer.Rotate90.CapriMicro.DivisionPhaseRays

/-!
# Signed AdamW directions from a finite window exit

Source: `review/flat_spectrum.md`, *Retaining the buffers at a finite window exit*.
The first near-cancellation supplies a limiting state at a known continuation
index. Its actual next batch and residual moments determine the direction of
a second large step.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

variable {seed : UInt32} {oldRate : ℕ → ℝ} {anchor : ℕ} {s : DivisionAdamWState}
variable {path jump : ℝ → ℕ → DivisionAdamWState}

/-- The full next-update direction converges at the finite exit from
the expanded window. Only the native gradient of the next scheduled
batch needs to be continuous there. -/
theorem divisionExpandedExit_direction_tendsto
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionExpandedRates oldRate anchor δ) t seed =
      some (path δ t))
    (k : ℕ) (κ : ℝ)
    (hjump : ∀ δ t,
      divisionAdamWContinuation (divisionExpandedExitRates oldRate anchor k κ δ) t seed = some (jump δ t))
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0) a b) :
    let n := anchor + 1 + k + 1
    let target := divisionExpandedExitState (path 0 (anchor + 1)) (path 0 n)
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0) k κ
    ContinuousAt (fun w => divisionBatchGradient CapriMini.epsilon w (divisionContinuationSample target n).2)
      target.weights →
    Tendsto (fun δ => divisionReciprocalRateWeights (jump δ n).weights
      (divisionNativeDirection (jump δ n) n) 0) (𝓝[>] (0 : ℝ))
      (𝓝 (divisionReciprocalRateWeights target.weights (divisionNativeDirection target n) 0)) := by
  let n := anchor + 1 + k + 1
  let target := divisionExpandedExitState (path 0 (anchor + 1)) (path 0 n)
    (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0) k κ
  dsimp only
  intro hgrad
  obtain ⟨hw, hbuffer⟩ := divisionExpandedExit_tendsto hs hpath k κ hjump hreg
  have hsample (δ : ℝ) : divisionContinuationSample (jump δ n) n = divisionContinuationSample target n :=
    (divisionContinuation_sampler_independent (hjump δ) (hpath 0) n).2.2
  have hclock (δ : ℝ) (i : Coordinate 8 16 4) :
      ((jump δ n).optimizer i).clock = (target.optimizer i).clock := by
    change ((jump δ n).optimizer i).clock = ((path 0 n).optimizer i).clock
    rw [divisionContinuation_clock_eq (hjump δ), divisionContinuation_clock_eq (hpath 0)]
  have hg : Tendsto (fun δ => divisionContinuationGradient (jump δ n) n) (𝓝[>] (0 : ℝ))
      (𝓝 (divisionContinuationGradient target n)) := by
    apply (hgrad.tendsto.comp hw).congr'
    exact Eventually.of_forall fun δ => by
      simp only [Function.comp_apply, divisionContinuationGradient, hsample]
      rfl
  apply tendsto_pi_nhds.mpr
  intro i
  have hd : Tendsto (fun δ => divisionNativeDirection (jump δ n) n i) (𝓝[>] (0 : ℝ))
      (𝓝 (divisionNativeDirection target n i)) :=
    (tendsto_divisionBufferDirection (hbuffer i).1 (hbuffer i).2 (tendsto_pi_nhds.mp hg i)
      ((target.optimizer i).clock)).congr'
      (Eventually.of_forall fun δ => by
        simp only [divisionNativeDirection, hclock]
        rfl)
  simpa only [divisionReciprocalRateWeights, zero_mul, sub_zero] using
    ((tendsto_pi_nhds.mp hw i).div_const 100).add hd

/-- A second large-rate direction is available from the finite exit.
If one of its signed multiples belongs to an open target, a positive
native continuation converges inside that target. The first window
uses its specified length and the second launch uses the very next
scheduled batch. -/
theorem divisionContinuation_limit_mem_of_finite_exit_ray
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpositive : ∀ t < anchor, 0 < oldRate t)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionExpandedRates oldRate anchor δ) t seed =
      some (path δ t))
    (k : ℕ) (κ : ℝ)
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0) a b)
    (scale : ℝ) {S : Set (Weights 8 16 4)} (hS : IsOpen S) :
    let n := anchor + 1 + k + 1
    let target := divisionExpandedExitState (path 0 (anchor + 1)) (path 0 n)
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0) k κ
    let v := divisionReciprocalRateWeights target.weights (divisionNativeDirection target n) 0
    ContinuousAt (fun w => divisionBatchGradient CapriMini.epsilon w (divisionContinuationSample target n).2)
      target.weights →
    (∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular v a b) →
    (fun i => scale * v i) ∈ S →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧
      Tendsto rate atTop (𝓝 0) ∧ (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ w ∈ S := by
  let n := anchor + 1 + k + 1
  let firstRate := divisionExpandedExitRates oldRate anchor k κ
  choose first hfirst using fun (δ : ℝ) t => divisionAdamWContinuation_total (firstRate δ) t seed
  dsimp only
  intro hgrad hv hmem
  have hlim := divisionExpandedExit_direction_tendsto hs hpath k κ hfirst hreg hgrad
  let V := {v : Weights 8 16 4 | ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
    ZeroEpsilonRegular v a b} ∩ (fun v : Weights 8 16 4 => scale • v) ⁻¹' S
  have hV : IsOpen V := isOpen_divisionRegularDirection.inter (hS.preimage (continuous_id.const_smul scale))
  have hnear := hlim.eventually_mem (hV.mem_nhds ⟨hv, hmem⟩)
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨δ, ⟨hcloseReg, hcloseMem⟩, hpref, hpos⟩ :=
    (hnear.and (divisionExpandedExitRates_eventually hpositive k κ)).exists
  obtain ⟨rate, state, w, hkeep, hrate, hzero, hrun, hw, hwS⟩ :=
    divisionContinuation_limit_mem_of_scaled_large_direction (hfirst δ n) (fun t _ => hpos t)
      hcloseReg scale hS hcloseMem
  exact ⟨rate, state, w, fun t ht => (hkeep t (by dsimp [n]; omega)).trans (hpref t ht),
    hrate, hzero, hrun, hw, hwS⟩

example {initial : DivisionAdamWState} (hs : divisionAdamWRun 2000 17 = some initial)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights initial.weights (divisionNativeDirection initial 0) 0) a b) :=
  divisionExpandedExit_direction_tendsto (oldRate := fun _ => 1) (anchor := 0)
    hs (fun δ t => (divisionAdamWContinuation_total (divisionExpandedRates (fun _ => 1) 0 δ) t 17).choose_spec)
    0 1
    (fun δ t => (divisionAdamWContinuation_total (divisionExpandedExitRates (fun _ => 1) 0 0 1 δ) t 17).choose_spec)
    (fun _ _ slot _ => hreg slot)

example {initial : DivisionAdamWState} (hs : divisionAdamWRun 2000 11 = some initial)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights initial.weights (divisionNativeDirection initial 0) 0) a b) :=
  divisionContinuation_limit_mem_of_finite_exit_ray (oldRate := fun _ => 1) (anchor := 0)
    hs (fun _ _ => zero_lt_one)
    (fun δ t => (divisionAdamWContinuation_total (divisionExpandedRates (fun _ => 1) 0 δ) t 11).choose_spec)
    0 1 (fun _ _ slot _ => hreg slot) (-1) (S := univ) isOpen_univ

end Transformer.Rotate90.CapriMicro
