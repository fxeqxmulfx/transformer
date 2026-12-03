module

public import Transformer.Rotate90.CapriMicro.DivisionCycleTrapping
public import Transformer.Rotate90.CapriMicro.DivisionSamplerIndependence

/-!
# A contracting tail after a reached native checkpoint

Source: `review/flat_spectrum.md`, *Changing rates at a reached native checkpoint*.
The finite prefix remains part of the original seed's history. When
the entry buffers leave strict room in the contraction budget, a small
positive choice of the new rate scale fits the finite-entry inequalities.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset
open scoped Topology

/-- Replace only the rates at and after the entry checkpoint. The
optimizer state agrees with the original continuation up to entry. -/
theorem divisionContinuation_periodic_splice {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t) {initial : ℝ} (hi : 0 < initial)
    {p : ℕ} (hp : 0 < p) {effective : ℕ → ℝ} (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) :
    let native (t : ℕ) := if t < anchor then oldRate t else divisionNativeRate initial effective (t - anchor)
    ∃ s : ℕ → DivisionAdamWState,
      (∀ t, divisionAdamWContinuation native t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      (∀ t, native (anchor + t) = divisionNativeRate initial effective t) ∧
      (∀ t, 0 < native t) ∧ Tendsto native atTop (𝓝 0) := by
  let native (t : ℕ) := if t < anchor then oldRate t else divisionNativeRate initial effective (t - anchor)
  choose s hs using fun t => divisionAdamWContinuation_total native t seed
  have ht (t : ℕ) : native (anchor + t) = divisionNativeRate initial effective t := by simp [native]
  refine ⟨s, hs, ?_, ht, ?_, ?_⟩
  · intro t hle
    apply Option.some.inj
    rw [← hs t, divisionAdamWContinuation_eq_of_rates t
      (fun k hk => ite_eq_left (hk.trans_le hle)) seed, hbaseline]
  · intro t
    dsimp only [native]
    split
    · exact hbefore t ‹t < anchor›
    · exact (divisionNativeRate_pos_lt hi hepos _).1
  · apply (tendsto_add_atTop_iff_nat anchor).mp
    exact (divisionNativeRate_periodic hi hp herate hepos).2.congr
      (fun t => (ht t).symm.trans (congrArg native (Nat.add_comm anchor t)))

private theorem exists_small_cycle_step (p : ℕ) (B L cap : ℝ) {em ev padding budget : ℝ}
    (hem : 0 < em) (hev : 0 < ev) (hpadding : 0 < padding)
    (hbudget : 100 * divisionCycleDirectionError B cap em ev < budget) :
    ∃ step : ℝ, 0 < step ∧ (p : ℝ) * step ≤ padding ∧
      L * step ≤ em / 10 ∧ 2 * B * (L * step) ≤ ev / 50 ∧
      100 * divisionCycleDirectionError B cap (em + L * ((p : ℝ) * step))
        (ev + 2 * B * (L * ((p : ℝ) * step))) ≤ budget := by
  let error (d : ℝ) := 100 * divisionCycleDirectionError B cap (em + L * ((p : ℝ) * d))
    (ev + 2 * B * (L * ((p : ℝ) * d)))
  have herror : ContinuousAt error 0 := by
    unfold error divisionCycleDirectionError
    fun_prop
  have h0 : error 0 < budget := by simpa only [error, mul_zero, add_zero] using hbudget
  have hlinear (k limit : ℝ) (hlimit : 0 < limit) : ∀ᶠ d : ℝ in 𝓝 0, k * d < limit := by
    have hc : ContinuousAt (fun d : ℝ => k * d) 0 := by fun_prop
    have hzero : k * (0 : ℝ) < limit := by rwa [mul_zero]
    exact hc.eventually_lt continuousAt_const hzero
  have h₁ := hlinear (p : ℝ) padding hpadding
  have h₂ := hlinear L (em / 10) (div_pos hem (by norm_num))
  have h₃ : ∀ᶠ d : ℝ in 𝓝 0, 2 * B * (L * d) < ev / 50 :=
    (hlinear (2 * B * L) (ev / 50) (div_pos hev (by norm_num))).mono fun d hd => by
      rwa [mul_assoc] at hd
  have h : ∀ᶠ d : ℝ in 𝓝 0, (p : ℝ) * d < padding ∧ L * d < em / 10 ∧
      2 * B * (L * d) < ev / 50 ∧ error d < budget :=
    h₁.and (h₂.and (h₃.and (herror.eventually_lt continuousAt_const h0)))
  obtain ⟨ε, hε, hnear⟩ := Metric.eventually_nhds_iff.mp h
  have hε' : 0 < ε / 2 := by positivity
  have hd : dist (ε / 2) 0 < ε := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hε']
    linarith only [hε]
  obtain ⟨hpad, hm, hv, herr⟩ := hnear hd
  exact ⟨ε / 2, hε', hpad.le, hm.le, hv.le, herr.le⟩

/-- A reached state with strict buffer clearance admits a positive,
vanishing tail that converges to the candidate. Existence of the step
bound and rate scale follows from strict clearance and positive space
around the entry ball. All hypotheses about the batches refer to the
baseline continuation, whose scheduled batches the splice inherits. -/
theorem divisionContinuation_exists_weighted_tail_of_entry {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : ∀ t ≥ anchor, (divisionContinuationSample (baseline t) t).2 = batch t)
    (center : Weights 8 16 4) {radius padding B L em ev q : ℝ}
    (hpadding : 0 < padding) (hL₀ : 0 ≤ L) (hq : 0 ≤ q) (hq' : q < 1)
    (hem : 0 < em) (hev : 0 < ev)
    (hstart : dist (baseline anchor).weights center ≤ radius)
    (hbuffers : DivisionCycleBuffersClose (baseline anchor) p batch anchor em ev)
    (hclear : 100 * divisionCycleDirectionError B ((98 / 100 : ℝ) ^ (2001 + anchor)) em ev <
      (1 - q) * radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + padding) →
      v ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ L * dist w v)
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + padding),
      dist (divisionCycleWeightedTargetAt anchor p batch effective w) center ≤ q * dist w center) :
    ∃ (native : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, native t = oldRate t) ∧ (∀ t, 0 < native t) ∧ Tendsto native atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation native t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      (∀ t ≥ anchor, (s t).weights ∈ Metric.closedBall center (radius + padding)) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) := by
  let cap := (98 / 100 : ℝ) ^ (2001 + anchor)
  obtain ⟨step, hstep, hpad, hm, hv, herr⟩ :=
    exists_small_cycle_step p B L cap hem hev hpadding hclear
  let M := ∑ r ∈ range p, effective r
  let C := max ‖(baseline anchor).weights‖ (170 : ℝ) / 100 + 17 / 10
  have hM : 0 < M := sum_pos (fun r _ => hepos r) (nonempty_range_iff.mpr hp.ne')
  have hC : 0 < C := by
    have hmax : 0 ≤ max ‖(baseline anchor).weights‖ (170 : ℝ) := (norm_nonneg _).trans (le_max_left _ _)
    dsimp only [C]
    positivity
  let a := min 1 (step / C)
  have ha : 0 < a := lt_min zero_lt_one (div_pos hstep hC)
  let initial := a / M
  have hi : 0 < initial := div_pos ha hM
  let native (t : ℕ) := if t < anchor then oldRate t else divisionNativeRate initial effective (t - anchor)
  obtain ⟨s, hs, hsame, htail, hpos, hzero⟩ :=
    divisionContinuation_periodic_splice hbaseline anchor hbefore hi hp herate hepos
  have hentry : s anchor = baseline anchor := hsame anchor le_rfl
  have hrcap : divisionDecayScale initial effective 1 * M ≤ a :=
    (mul_le_mul_of_nonneg_right (divisionDecayScale_le_initial hi (fun t => (hepos t).le) 1) hM.le).trans_eq
      (div_mul_cancel₀ a hM.ne')
  have hrate : divisionDecayScale initial effective 1 * M ≤ 1 ∧
      (max ‖(s anchor).weights‖ (170 : ℝ) / 100 + 17 / 10) * (divisionDecayScale initial effective 1 * M) ≤ step := by
    rw [hentry]
    refine ⟨hrcap.trans (min_le_left _ _), (mul_le_mul_of_nonneg_left hrcap hC.le).trans ?_⟩
    rw [mul_comm C]
    exact (le_div_iff₀ hC).mp (min_le_right _ _)
  have hsubset : Metric.closedBall center (radius + (p : ℝ) * step) ⊆
      Metric.closedBall center (radius + padding) :=
    Metric.closedBall_subset_closedBall (add_le_add le_rfl hpad)
  have hb (t : ℕ) (ht : anchor ≤ t) : (divisionContinuationSample (s t) t).2 = batch t :=
    (congrArg Prod.snd (divisionContinuation_sampler_independent hs hbaseline t).2.2).trans (hbatch t ht)
  obtain ⟨hreside, hlim⟩ := divisionContinuation_tendsto_of_cycle_entry_from hi hepos hs anchor htail
    (fun t => (hpos t).le) hp herate batch hperiod hb center hstep.le hL₀ hq hq'
    (hentry.symm ▸ hstart) (hentry.symm ▸ hbuffers) hrate hm hv herr
    (fun i t w hw => hB i t w (hsubset hw))
    (fun i t w v hw hv => hL i t w v (hsubset hw) (hsubset hv))
    (fun w hw => hcontract w (hsubset hw))
  exact ⟨native, s, fun _ ht => ite_eq_left ht, hpos, hzero, hs, hsame,
    fun t ht => hsubset (hreside t ht), hlim⟩

example (seed : UInt32) :=
  divisionContinuation_periodic_splice
    (fun t => (divisionAdamWContinuation_total (fun _ => 1) t seed).choose_spec)
    3 (fun _ _ => zero_lt_one) (initial := 1) zero_lt_one
    (p := 10) (by decide) (effective := fun _ => 1) (fun _ => rfl) (fun _ => zero_lt_one)

end Transformer.Rotate90.CapriMicro
