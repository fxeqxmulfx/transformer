module

public import Transformer.Rotate90.CapriMicro.DivisionCycleWarmup

/-!
# Entry into a native cycle with a candidate-centered tracking ball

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

/-- From a reached interior checkpoint, warm the retained buffers
within the candidate's budget and construct a positive vanishing
continuation to the attracting point. -/
theorem divisionContinuation_exists_weighted_tail_of_near_checkpoint_with_defect {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (center limit : Weights 8 16 4) {radius padding B q maxGain defect : ℝ}
    (hpadding : 0 < padding) (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) (hq : 0 ≤ q) (hq' : q < 1) (hmaxGain : 0 < maxGain)
    (hstart : dist (baseline anchor).weights center < radius)
    (hroom : defect < (1 - q) * radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + padding) →
      v ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ modulus (dist w v))
    (htrap : AveragedStepContractsWithDefect (divisionCycleWeightedTargetAt anchor p batch effective)
      center (Metric.closedBall center (radius + padding)) q maxGain defect)
    (hcontract : AveragedStepContracts (divisionCycleWeightedTargetAt anchor p batch effective)
      limit (Metric.closedBall center (radius + padding)) q maxGain) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 limit) := by
  obtain ⟨tolerance, htol, clockCut, hclear⟩ :=
    exists_buffer_tolerance B ((1 - q) * radius - defect) (sub_pos.mpr hroom)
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
  have htarget : divisionCycleWeightedTargetAt entry p batch effective =
      divisionCycleWeightedTargetAt anchor p batch effective := by
    rw [hphase]
    exact funext (divisionCycleWeightedTargetAt_add_mul anchor (cut + cycles) p hp hperiod effective)
  obtain ⟨rate, s, hrate, hpos, hzero, hs, hsame, _, hlim⟩ :=
    divisionContinuation_exists_weighted_tail_of_defect_entry hwPath entry (fun t _ => hwPos t)
      hp effective herate hepos batch hperiod hbatchWarm center limit hpadding modulus hmod hq hq' hmaxGain
      htol htol hwNear.le hwBuffers (lt_sub_iff_add_lt.mp (hclear entry hclock)) hB hL
      (htarget.symm ▸ htrap) (htarget.symm ▸ hcontract)
  refine ⟨rate, s, ?_, hpos, hzero, hs, ?_, hlim⟩
  · intro t ht
    exact (hrate t (ht.trans_le (hlate.trans hentry))).trans
      ((hwRate t (ht.trans_le hlate)).trans (hlRate t ht))
  · intro t ht
    exact (hsame t (ht.trans (hlate.trans hentry))).trans
      ((hwState t (ht.trans hlate)).trans (hlState t ht))

end Transformer.Rotate90.CapriMicro
