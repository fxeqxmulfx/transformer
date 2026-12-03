module

public import Transformer.Rotate90.CapriMicro.DivisionExpandedReachability
public import Transformer.Rotate90.CapriMicro.DivisionCycleSteering
public import Transformer.Rotate90.CapriMicro.ZeroEpsilonRegularOpen

/-!
# Signed lines from selected AdamW phases

Source: `review/flat_spectrum.md`, *Composing selected-phase large updates*.
The closure of weights reachable by positive native rates is stable under
taking signed multiples of regular directions from a selected phase.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- Weights reached after the given positive prefix by finitely many more
positive native updates from the same seed. -/
def divisionReachedWeights (seed : UInt32) (prefixRate : ℕ → ℝ) (anchor : ℕ) :
    Set (Weights 8 16 4) :=
  {w | ∃ (rate : ℕ → ℝ) (n : ℕ) (s : DivisionAdamWState),
    anchor ≤ n ∧ (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t < n, 0 < rate t) ∧
    divisionAdamWContinuation rate n seed = some s ∧ s.weights = w}

/-- At regular weights in the reached closure, a positive frozen phase
step stays in the reached closure with the same fixed prefix and split. -/
theorem closure_divisionReachedWeights_frozen_step {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ v ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun u => divisionBatchGradient CapriMini.epsilon u b) v)
    {w : Weights 8 16 4} (hw : w ∈ R) (hreach : w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (phase : ℕ) {jump : ℝ} (hjump : 0 < jump) :
    divisionFrozenPhaseStep w p batch phase jump ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  let step (u : Weights 8 16 4) := divisionFrozenPhaseStep u p batch phase jump
  apply mem_closure_iff_nhds.mpr
  intro T hT
  obtain ⟨U, hUT, hU, hwU⟩ := mem_nhds_iff.mp hT
  have hc := continuousAt_divisionFrozenPhaseStep w p batch phase jump (fun t => hgrad w hw (batch t))
  have hnear : R ∩ step ⁻¹' U ∈ 𝓝 w := inter_mem (hR.mem_nhds hw) (hc.preimage_mem_nhds (hU.mem_nhds hwU))
  obtain ⟨v, ⟨hvR, hvU⟩, rate, m, s, hm, hpref, hpos, hrun, rfl⟩ := mem_closure_iff_nhds.mp hreach _ hnear
  choose state hstate using fun t => divisionAdamWContinuation_total rate t seed
  have he : state m = s := Option.some.inj ((hstate m).symm.trans hrun)
  have hbatch' : (fun t => (divisionContinuationSample (state t) t).2) =ᶠ[atTop] batch := by
    filter_upwards [hbatch] with t ht
    exact (congrArg Prod.snd (divisionContinuation_sampler_independent hstate href t).2.2).trans ht
  obtain ⟨nextRate, next, n, hn, _, hprefix, _, hnextPos, hnext, hmem⟩ :=
    divisionContinuation_reaches_open_of_frozen_phase hstate hpos hp hperiod hbatch'
      (fun b => he.symm ▸ hgrad _ hvR b) phase hjump hU (he.symm ▸ hvU)
  exact ⟨next.weights, hUT hmem, nextRate, n + 1, next, by omega,
    fun t ht => (hprefix t (ht.trans_le hm)).trans (hpref t ht), fun t _ => hnextPos t, hnext, rfl⟩

/-- The finitely many strict zero-epsilon gate conditions persist in an open set. -/
theorem isOpen_divisionRegularDirection :
    IsOpen {v : Weights 8 16 4 | ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular v a b} := by
  rw [show {v : Weights 8 16 4 | ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular v a b} = ⋂ slot : Fin 9312, {v : Weights 8 16 4 |
        ZeroEpsilonRegular v (Reference.operands slot).1 (Reference.operands slot).2} by
    ext v
    simp only [mem_ofPred_eq, mem_iInter]]
  exact isOpen_iInter_of_finite fun slot => isOpen_zeroEpsilonRegular _ _

/-- A selected phase at any point in the reached closure yields a whole
signed line in the same closure when the direction is regular at zero RMS
epsilon. The direction is the current weight minus the unit-rate frozen
phase step, so it includes decoupled decay. The phase selection and large
updates use the same native sampler and clock. -/
theorem closure_divisionReachedWeights_smul_frozen_direction {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ v ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun u => divisionBatchGradient CapriMini.epsilon u b) v)
    {w : Weights 8 16 4} (hw : w ∈ R) (hreach : w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (phase : ℕ) (κ : ℝ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (w - divisionFrozenPhaseStep w p batch phase 1) a b) :
    κ • (w - divisionFrozenPhaseStep w p batch phase 1) ∈
      closure (divisionReachedWeights seed prefixRate anchor) := by
  let direction (v : Weights 8 16 4) := v - divisionFrozenPhaseStep v p batch phase 1
  apply mem_closure_iff_nhds.mpr
  intro T hT
  obtain ⟨U, hUT, hU, hκU⟩ := mem_nhds_iff.mp hT
  let regular := {v : Weights 8 16 4 | ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
    ZeroEpsilonRegular v a b}
  let V := regular ∩ (fun v : Weights 8 16 4 => κ • v) ⁻¹' U
  have hScale : Continuous (fun v : Weights 8 16 4 => κ • v) := continuous_id.const_smul κ
  have hV : IsOpen V := isOpen_divisionRegularDirection.inter (hU.preimage hScale)
  have hf : ContinuousAt direction w := continuousAt_id.sub
    (continuousAt_divisionFrozenPhaseStep w p batch phase 1 fun t => hgrad w hw (batch t))
  have hnear : R ∩ direction ⁻¹' V ∈ 𝓝 w :=
    inter_mem (hR.mem_nhds hw) (hf.preimage_mem_nhds (hV.mem_nhds ⟨hreg, hκU⟩))
  obtain ⟨v, ⟨hvR, hvV⟩, rate, m, s, hm, hpref, hpos, hrun, rfl⟩ :=
    mem_closure_iff_nhds.mp hreach _ hnear
  choose state hstate using fun t => divisionAdamWContinuation_total rate t seed
  have he : state m = s := Option.some.inj ((hstate m).symm.trans hrun)
  have hbatch' : (fun t => (divisionContinuationSample (state t) t).2) =ᶠ[atTop] batch := by
    filter_upwards [hbatch] with t ht
    exact (congrArg Prod.snd (divisionContinuation_sampler_independent hstate href t).2.2).trans ht
  let diff (pair : Weights 8 16 4 × Weights 8 16 4) := pair.1 - pair.2
  have hPair : IsOpen (diff ⁻¹' V) := hV.preimage (continuous_fst.sub continuous_snd)
  have hPairMem : ((state m).weights, divisionFrozenPhaseStep (state m).weights p batch phase 1) ∈
      diff ⁻¹' V := by rw [he]; exact hvV
  obtain ⟨firstRate, before, after, n, hn, _, hagree, hunit, hfirst, hbefore, hafter, hdiff⟩ :=
    divisionContinuation_reaches_open_pair_of_frozen_phase hstate hpos hp hperiod hbatch'
      (fun b => he.symm ▸ hgrad _ hvR b) phase zero_lt_one hPair hPairMem
  choose first hpath using fun t => divisionAdamWContinuation_total firstRate t seed
  have hdiffEq : diff (before.weights, after.weights) =
      divisionReciprocalRateWeights before.weights (divisionNativeDirection before n) 0 := by
    have hb := Option.some.inj ((hpath n).symm.trans hbefore)
    have ha := Option.some.inj ((hpath (n + 1)).symm.trans hafter)
    funext i
    change before.weights i - after.weights i = _
    rw [← ha, divisionAdamW_weight_succ hpath, hunit, hb]
    unfold divisionReciprocalRateWeights
    ring
  have hV' : divisionReciprocalRateWeights before.weights (divisionNativeDirection before n) 0 ∈ V :=
    hdiffEq ▸ hdiff
  have hscaled : (fun i => κ * divisionReciprocalRateWeights before.weights
      (divisionNativeDirection before n) 0 i) ∈ U := hV'.2
  obtain ⟨lastRate, last, limit, hlastPrefix, hlastPos, _, hlast, hlim, hlimit⟩ :=
    divisionContinuation_limit_mem_of_scaled_large_direction hbefore (fun t _ => hfirst t)
      hV'.1 κ hU hscaled
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp (hlim.eventually_mem (hU.mem_nhds hlimit))
  let k := max cut n
  have hk : anchor ≤ k := hm.trans (hn.trans (le_max_right _ _))
  refine ⟨(last k).weights, hUT (hcut k (le_max_left _ _)),
    lastRate, k, last k, hk, ?_, fun t _ => hlastPos t, hlast k, rfl⟩
  intro t ht
  exact (hlastPrefix t (ht.trans_le (hm.trans hn))).trans
    ((hagree t (ht.trans_le hm)).trans (hpref t ht))

/-- An open target met by the reached closure admits a single native limit
in that target. Every rate of the retained prefix is preserved. -/
theorem divisionContinuation_limit_mem_of_closure_reached {seed : UInt32}
    {prefixRate : ℕ → ℝ} {anchor : ℕ} {S : Set (Weights 8 16 4)} (hS : IsOpen S)
    (h : (S ∩ closure (divisionReachedWeights seed prefixRate anchor)).Nonempty) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ w ∈ S := by
  obtain ⟨w, hw, hreach⟩ := h
  obtain ⟨v, hv, firstRate, n, s, hn, hprefix, hpos, hs, rfl⟩ :=
    mem_closure_iff_nhds.mp hreach _ (hS.mem_nhds hw)
  obtain ⟨rate, state, limit, hagree, hrun, _, _, hrate, hzero, hlim, hmem⟩ :=
    division_adamW_limit_mem_of_reached_open hS hs hpos hv
  exact ⟨rate, state, limit, fun t ht => (hagree t (ht.trans_le hn)).trans (hprefix t ht),
    hrate, hzero, hrun, hlim, hmem⟩

example (w : Weights 8 16 4) : ContinuousAt (fun v => divisionFrozenPhaseStep v 1 (fun _ => []) 0 1) w :=
  continuousAt_divisionFrozenPhaseStep w 1 (fun _ => []) 0 1
    (fun _ => continuousAt_divisionBatchGradient [] (by simp [divisionBatchNonzeroPreactivations]))

example {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t 11 = some (old t))
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun w => divisionBatchGradient CapriMini.epsilon w b) (old 0).weights) :
    ∃ (rate : ℕ → ℝ) (before next : DivisionAdamWState) (n : ℕ),
      rate n = 1 ∧ (∀ t, 0 < rate t) ∧ divisionAdamWContinuation rate n 11 = some before ∧
      divisionAdamWContinuation rate (n + 1) 11 = some next := by
  obtain ⟨p, batch, hp, hperiod, hbatch⟩ := divisionContinuation_batch_eventually_periodic hold
  obtain ⟨rate, before, next, n, _, _, _, hjump, hpos, hbefore, hnext, _⟩ :=
    divisionContinuation_reaches_open_pair_of_frozen_phase hold (anchor := 0)
      (fun t ht => (Nat.not_lt_zero t ht).elim) hp hperiod hbatch hgrad 0
      (show (0 : ℝ) < 1 from zero_lt_one) isOpen_univ (mem_univ _)
  exact ⟨rate, before, next, n, hjump, hpos, hbefore, hnext⟩

example {χ : MulChar (ZMod 97) ℂ} {s : DivisionAdamWState} (hs : divisionAdamWRun 2000 17 = some s)
    (h : (divisionStrictBounds (divisionObserved s.table) χ ∩
      closure (divisionReachedWeights 17 (fun _ => 1) 0)).Nonempty) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t 17 = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  obtain ⟨rate, state, w, _, hpos, hzero, hstate, hlim, hw⟩ :=
    divisionContinuation_limit_mem_of_closure_reached (isOpen_divisionStrictBounds _ _) h
  have hseed : state 0 = s := Option.some.inj ((hstate 0).symm.trans hs)
  exact ⟨rate, state, w, hpos, hzero, hstate, hlim, by rwa [hseed]⟩

end Transformer.Rotate90.CapriMicro
