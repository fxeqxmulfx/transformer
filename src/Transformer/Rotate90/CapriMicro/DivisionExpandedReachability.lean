module

public import Transformer.Rotate90.CapriMicro.DivisionExpandedExit
public import Transformer.Rotate90.CapriMicro.DivisionLargeRateRecovery

/-!
# Choosing the scale of the large-rate direction

Source: `review/flat_spectrum.md`, *Choosing the scale of the large-rate
direction*. A finite window at large weight scale lets the retained
moments shrink. A final rate near 100 can leave any prescribed multiple
of the large-rate direction in the limit of this construction.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology

/-- If the rescaled direction is regular, every open neighborhood of
any multiple of it contains a limit of a native positive continuation.
There is one large step followed by finitely many rate-one updates, a
near-cancellation step, and a vanishing positive tail. -/
theorem divisionContinuation_limit_mem_of_scaled_large_direction
    {seed : UInt32} {oldRate : ℕ → ℝ} {anchor : ℕ} {s : DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpositive : ∀ t < anchor, 0 < oldRate t)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0) a b)
    (κ : ℝ) {S : Set (Weights 8 16 4)} (hS : IsOpen S)
    (hmem : (fun i => κ * divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0 i) ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧
      Tendsto rate atTop (𝓝 0) ∧ (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ w ∈ S := by
  choose path hpath using fun (δ : ℝ) t =>
    divisionAdamWContinuation_total (divisionExpandedRates oldRate anchor δ) t seed
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  let d := divisionExpandedDirectionLimit (path 0 (anchor + 1))
  let point (k : ℕ) : Weights 8 16 4 := fun i => κ * v i - 100 * d k i
  have hd := divisionExpandedDirectionLimit_tendsto_zero (path 0 (anchor + 1))
  have hline : Tendsto point atTop (𝓝 (fun i => κ * v i)) := by
    apply tendsto_pi_nhds.mpr
    intro i
    simpa only [point, Pi.zero_apply, mul_zero, sub_zero] using
      (tendsto_const_nhds (x := κ * v i)).sub ((tendsto_pi_nhds.mp hd i).const_mul (100 : ℝ))
  obtain ⟨k, hk⟩ := (hline.eventually_mem (hS.mem_nhds hmem)).exists
  let n := anchor + 1 + k + 1
  let rates := divisionExpandedExitRates oldRate anchor k κ
  choose jump hjump using fun (δ : ℝ) t => divisionAdamWContinuation_total (rates δ) t seed
  have hhit : Tendsto (fun δ => (jump δ n).weights) (𝓝[>] (0 : ℝ)) (𝓝 (point k)) :=
    (divisionExpandedExit_tendsto hs hpath k κ hjump (fun _ _ slot _ => hreg slot)).1
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨δ, htarget, hprefix, hrate⟩ := ((hhit.eventually_mem (hS.mem_nhds hk)).and
    (divisionExpandedExitRates_eventually hpositive k κ)).exists
  obtain ⟨rate, state, w, hagree, hrun, _, _, hp, hzero, hlim, hw⟩ :=
    division_adamW_limit_mem_of_reached_open hS (hjump δ n) (fun t _ => hrate t) htarget
  exact ⟨rate, state, w, fun t ht => (hagree t (by dsimp [n]; omega)).trans (hprefix t ht),
    hp, hzero, hrun, hlim, hw⟩

/-- A positive choice of RMS epsilon on the large-rate direction can
supply both spectral budgets and all signed comparisons at one native
limit. Each seed uses its own state after the original 2,000 updates. -/
theorem division_adamW_limit_of_scaled_large_rate_checkpoint
    {seed : UInt32} {s : DivisionAdamWState}
    (hs : divisionAdamWRun 2000 seed = some s) (χ : MulChar (ZMod 97) ℂ)
    {eps : ℝ} (heps : 0 < eps)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) a b)
    (hcert : divisionLogitTable eps
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) ∈
      divisionStrictRecoveryLogitRegion χ (divisionObserved s.table)) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  let observed := divisionObserved s.table
  let S := divisionLogitTable CapriMini.epsilon ⁻¹' divisionStrictRecoveryLogitRegion χ observed
  have hS : IsOpen S := (isOpen_divisionStrictRecoveryLogitRegion χ observed).preimage
    continuous_divisionLogitTable_native
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
  let κ := Real.sqrt (CapriMini.epsilon / eps)
  have hscale : divisionLogitTable CapriMini.epsilon (fun i => κ * v i) = divisionLogitTable eps v := by
    funext a b
    unfold divisionLogitTable
    rw [capriLogits_epsilon, capriLogits_eq_native_scale heps v]
  have hgood : (fun i => κ * v i) ∈ S := by
    change divisionLogitTable CapriMini.epsilon (fun i => κ * v i) ∈
      divisionStrictRecoveryLogitRegion χ observed
    rwa [hscale]
  obtain ⟨rate, state, w, _, hpos, hzero, hrun, hlim, hw⟩ :=
    divisionContinuation_limit_mem_of_scaled_large_direction (oldRate := fun _ => 0) (anchor := 0)
      hs (fun _ ht => (Nat.not_lt_zero _ ht).elim) hreg κ hS hgood
  have hstate : state 0 = s := Option.some.inj ((hrun 0).symm.trans hs)
  obtain ⟨hspec, hrec⟩ := hw
  change w ∈ divisionStrictSpectralBounds observed χ at hspec
  change HasDivisionAffineRecovery χ observed w at hrec
  exact ⟨rate, state, w, hpos, hzero, hrun, hlim, by
    rw [hstate]
    exact ⟨hspec, hrec, division_heldoutMargin_of_affine_recovery χ observed w hrec⟩⟩

example {s : DivisionAdamWState} (hs : divisionAdamWRun 2000 11 = some s)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) a b) :=
  divisionContinuation_limit_mem_of_scaled_large_direction (oldRate := fun _ => 1) (anchor := 0)
    hs (fun _ _ => zero_lt_one) hreg 1 isOpen_univ (Set.mem_univ _)

end Transformer.Rotate90.CapriMicro
