module

public import Transformer.Rotate90.CapriMicro.DivisionCycleWarmup

/-!
# Entry into a contracting native cycle from a nearby checkpoint

Source: `review/flat_spectrum.md`, *Warming the retained buffers before attraction*.
A strictly interior weight checkpoint suffices for entry into a contracting
cycle. Both retained buffers can warm at small positive rates, and the
bias clock grows along these actual updates.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Grokking.AdamW
open scoped Topology

private theorem exists_buffer_tolerance (B budget : ℝ) (hbudget : 0 < budget) :
    ∃ tolerance : ℝ, 0 < tolerance ∧ ∃ cut : ℕ, ∀ t ≥ cut,
      100 * divisionCycleDirectionError B ((98 / 100 : ℝ) ^ (2001 + t)) tolerance tolerance < budget := by
  let error (e : ℝ) := 100 * divisionCycleDirectionError B 0 e e
  have herror : ContinuousAt error 0 := by
    unfold error divisionCycleDirectionError
    fun_prop
  have hzero : error 0 < budget := by
    simpa only [error, divisionCycleDirectionError, zero_mul, zero_add, sub_zero, zero_div,
      Real.sqrt_zero, mul_zero] using hbudget
  obtain ⟨δ, hδ, hnear⟩ := Metric.eventually_nhds_iff.mp
    (herror.eventually_lt continuousAt_const hzero)
  let e := δ / 2
  have he : 0 < e := div_pos hδ (by norm_num)
  have he' : dist e 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_pos he]
    dsimp only [e]
    linarith only [hδ]
  let capError (b : ℝ) := 100 * divisionCycleDirectionError B b e e
  have hc : ContinuousAt capError 0 := by
    unfold capError divisionCycleDirectionError
    fun_prop (disch := norm_num)
  have htime : Tendsto (fun t : ℕ => 2001 + t) atTop atTop :=
    (tendsto_add_atTop_nat 2001).congr (fun t => Nat.add_comm t 2001)
  have hbias : Tendsto (fun t : ℕ => (98 / 100 : ℝ) ^ (2001 + t)) atTop (𝓝 0) :=
    (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)).comp htime
  exact ⟨e, he, eventually_atTop.mp ((hc.tendsto.comp hbias).eventually_lt_const (hnear he'))⟩

/-- From any reached interior checkpoint, there is a strictly positive
vanishing continuation that converges to the center of a contracting
cycle. The preperiod and buffer warm-up are realized by actual scheduled
updates, with arbitrarily small rates for the finite waits. -/
theorem divisionContinuation_exists_weighted_tail_of_near_checkpoint_of_averaged_step {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (center : Weights 8 16 4) {radius padding B q maxGain : ℝ}
    (hpadding : 0 < padding) (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) (hq : 0 ≤ q) (hq' : q < 1) (hmaxGain : 0 < maxGain)
    (hstart : dist (baseline anchor).weights center < radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + padding) →
      v ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ modulus (dist w v))
    (hcontract : AveragedStepContracts (divisionCycleWeightedTargetAt anchor p batch effective)
      center (Metric.closedBall center (radius + padding)) q maxGain) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) := by
  have hrad : 0 < radius := dist_nonneg.trans_lt hstart
  obtain ⟨tolerance, htol, clockCut, hclear⟩ :=
    exists_buffer_tolerance B ((1 - q) * radius) (mul_pos (sub_pos.mpr hq') hrad)
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp hbatch
  let late := anchor + cut * p
  obtain ⟨lateRate, lateState, hlRate, hlPos, hlPath, hlState, hlNear⟩ :=
    divisionContinuation_exists_near_at hbaseline anchor (cut * p) hbefore center hstart
  have hlate : anchor ≤ late := Nat.le_add_right _ _
  have hcycle : cut ≤ late := (Nat.le_mul_of_pos_right cut hp).trans (Nat.le_add_left _ _)
  have hbatchLate (t : ℕ) (ht : late ≤ t) : (divisionContinuationSample (lateState t) t).2 = batch t :=
    (congrArg Prod.snd (divisionContinuation_sampler_independent hlPath hbaseline t).2.2).trans
      (hcut t (hcycle.trans ht))
  have hsubset : Metric.closedBall center radius ⊆ Metric.closedBall center (radius + padding) :=
    Metric.closedBall_subset_closedBall (le_add_of_nonneg_right hpadding.le)
  obtain ⟨cycles, warmRate, warmState, hcycles, hwRate, hwPos, hwPath, hwState, hwNear, hwBuffers⟩ :=
    divisionContinuation_exists_warmed_cycle_entry_of_modulus hlPath late clockCut (fun t _ => hlPos t)
      hp batch hbatchLate center htol modulus hmod hlNear
      (fun i t w hw => hB i t w (hsubset hw))
      (fun i t w v hw hv => hL i t w v (hsubset hw) (hsubset hv))
  let entry := late + cycles * p
  have hentry : late ≤ entry := Nat.le_add_right _ _
  have hclock : clockCut ≤ entry :=
    (hcycles.trans (Nat.le_mul_of_pos_right cycles hp)).trans (Nat.le_add_left _ _)
  have hbatchWarm (t : ℕ) (ht : entry ≤ t) : (divisionContinuationSample (warmState t) t).2 = batch t :=
    (congrArg Prod.snd (divisionContinuation_sampler_independent hwPath hlPath t).2.2).trans
      (hbatchLate t (hentry.trans ht))
  have hphase : entry = anchor + (cut + cycles) * p := by
    dsimp only [entry, late]
    rw [Nat.add_mul, Nat.add_assoc]
  have hc : AveragedStepContracts (divisionCycleWeightedTargetAt entry p batch effective)
      center (Metric.closedBall center (radius + padding)) q maxGain := by
    intro w hw a ha
    rw [hphase, divisionCycleWeightedTargetAt_add_mul anchor (cut + cycles) p hp hperiod]
    exact hcontract w hw a ha
  obtain ⟨rate, s, hrate, hpos, hzero, hs, hsame, _, hlim⟩ :=
    divisionContinuation_exists_weighted_tail_of_averaged_step_entry hwPath entry (fun t _ => hwPos t)
      hp effective herate hepos batch hperiod hbatchWarm center hpadding modulus hmod hq hq' hmaxGain
      htol htol hwNear.le hwBuffers (hclear entry hclock) hB hL hc
  refine ⟨rate, s, ?_, hpos, hzero, hs, ?_, hlim⟩
  · intro t ht
    exact (hrate t (ht.trans_le (hlate.trans hentry))).trans
      ((hwRate t (ht.trans_le hlate)).trans (hlRate t ht))
  · intro t ht
    exact (hsame t (ht.trans (hlate.trans hentry))).trans
      ((hwState t (ht.trans hlate)).trans (hlState t ht))

/-- The nearby-checkpoint theorem for a contractive target map and a general
gradient modulus. -/
theorem divisionContinuation_exists_weighted_tail_of_near_checkpoint_of_modulus {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (center : Weights 8 16 4) {radius padding B q : ℝ}
    (hpadding : 0 < padding) (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) (hq : 0 ≤ q) (hq' : q < 1)
    (hstart : dist (baseline anchor).weights center < radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + padding) →
      v ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ modulus (dist w v))
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + padding),
      dist (divisionCycleWeightedTargetAt anchor p batch effective w) center ≤ q * dist w center) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) :=
  divisionContinuation_exists_weighted_tail_of_near_checkpoint_of_averaged_step hbaseline anchor
    hbefore hp effective herate hepos batch hperiod hbatch center hpadding modulus hmod
    hq hq' zero_lt_one hstart hB hL (AveragedStepContracts.of_target_bound hcontract)

/-- The nearby-checkpoint theorem with a linear gradient modulus. -/
theorem divisionContinuation_exists_weighted_tail_of_near_checkpoint {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (center : Weights 8 16 4) {radius padding L q : ℝ}
    (hpadding : 0 < padding) (hL₀ : 0 ≤ L) (hq : 0 ≤ q) (hq' : q < 1)
    (hstart : dist (baseline anchor).weights center < radius)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + padding) →
      v ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ L * dist w v)
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + padding),
      dist (divisionCycleWeightedTargetAt anchor p batch effective w) center ≤ q * dist w center) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) := by
  have hrad : 0 < radius := dist_nonneg.trans_lt hstart
  let U := Metric.closedBall center (radius + padding)
  have hcenter : center ∈ U := Metric.mem_closedBall.mpr (by rw [dist_self]; positivity)
  let value (j : Coordinate 8 16 4 × Fin p) := |divisionCycleGradient center batch j.1 j.2|
  obtain ⟨bound, hbound⟩ := (Set.finite_range value).bddAbove
  let B := bound + L * (radius + padding)
  have hbase (i : Coordinate 8 16 4) (t : ℕ) : |divisionCycleGradient center batch i t| ≤ bound := by
    have he : batch (t % p + (t / p) * p) = batch (t % p) := hperiod.nat_mul (t / p) (t % p)
    rw [Nat.mul_comm (t / p) p, Nat.mod_add_div] at he
    rw [divisionCycleGradient, he]
    exact hbound (Set.mem_range_self (f := value) (i, ⟨t % p, Nat.mod_lt _ hp⟩))
  have hB (i : Coordinate 8 16 4) (t : ℕ) (w : Weights 8 16 4) (hw : w ∈ U) :
      |divisionCycleGradient w batch i t| ≤ B := by
    calc
      _ ≤ |divisionCycleGradient w batch i t - divisionCycleGradient center batch i t| +
          |divisionCycleGradient center batch i t| := by
        simpa only [sub_zero] using abs_sub_le (divisionCycleGradient w batch i t)
          (divisionCycleGradient center batch i t) 0
      _ ≤ L * dist w center + bound := add_le_add (hL i t w center hw hcenter) (hbase i t)
      _ ≤ _ := by
        dsimp only [B]
        rw [add_comm bound]
        exact add_le_add (mul_le_mul_of_nonneg_left (Metric.mem_closedBall.mp hw) hL₀) le_rfl
  exact divisionContinuation_exists_weighted_tail_of_near_checkpoint_of_modulus hbaseline anchor
    hbefore hp effective herate hepos batch hperiod hbatch center hpadding (fun d => L * d)
    (IsDivisionCycleModulus.linear hL₀) hq hq' hstart hB hL hcontract

end Transformer.Rotate90.CapriMicro
