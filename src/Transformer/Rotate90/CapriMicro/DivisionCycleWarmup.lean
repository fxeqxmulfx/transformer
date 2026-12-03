module

public import Transformer.Rotate90.CapriMicro.DivisionCycleBufferInterval
public import Transformer.Rotate90.CapriMicro.DivisionSlowTail

/-!
# Warming both retained buffers with arbitrarily small positive rates

Source: `review/flat_spectrum.md`, *Warming the retained buffers before attraction*.
First choose the number of periods needed to damp the inherited mismatch.
Then choose the rate small enough to keep all these updates inside the
weight ball and to bound the error from motion of the periodic reference.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology

private theorem warmup_step_exists (length : ℕ) {B tolerance gap : ℝ}
    (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus)
    (htol : 0 < tolerance) (hgap : 0 < gap) :
    ∃ step : ℝ, 0 < step ∧ (length : ℝ) * step < gap ∧
      modulus step ≤ (tolerance / 2) / 10 ∧ 2 * B * modulus step ≤ (tolerance / 2) / 50 := by
  have hl : ContinuousAt (fun d : ℝ => (length : ℝ) * d) 0 := by fun_prop
  have hv : ContinuousAt (fun d : ℝ => 2 * B * modulus d) 0 :=
    hmod.continuousAt_zero.const_mul (2 * B)
  have hlen : ∀ᶠ d : ℝ in 𝓝 0, (length : ℝ) * d < gap :=
    hl.eventually_lt continuousAt_const (by rwa [mul_zero])
  have hm : ∀ᶠ d : ℝ in 𝓝 0, modulus d < (tolerance / 2) / 10 :=
    hmod.continuousAt_zero.eventually_lt continuousAt_const (by rw [hmod.value_zero]; positivity)
  have hvar : ∀ᶠ d : ℝ in 𝓝 0, 2 * B * modulus d < (tolerance / 2) / 50 :=
    hv.eventually_lt continuousAt_const (by rw [hmod.value_zero, mul_zero]; positivity)
  obtain ⟨δ, hδ, hd⟩ := Metric.eventually_nhds_iff.mp (hlen.and (hm.and hvar))
  have hstep : 0 < δ / 2 := by positivity
  obtain ⟨hs, hm', hv'⟩ := hd (show dist (δ / 2) 0 < δ by
    rw [Real.dist_eq, sub_zero, abs_of_pos hstep]
    linarith only [hδ])
  exact ⟨δ / 2, hstep, hs, hm'.le, hv'.le⟩

/-- From a reached point strictly inside the weight ball, sufficiently
small positive rates produce a later checkpoint with any prescribed
positive raw buffer tolerance. The wait is a whole number of cycles. -/
theorem divisionContinuation_exists_warmed_cycle_entry_of_modulus {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor minCycles : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (batch : ℕ → List (Fin 9312))
    (hbatch : ∀ t ≥ anchor, (divisionContinuationSample (baseline t) t).2 = batch t)
    (center : Weights 8 16 4) {radius B tolerance : ℝ} (htol : 0 < tolerance) (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus)
    (hstart : dist (baseline anchor).weights center < radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center radius → |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center radius → v ∈ Metric.closedBall center radius →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ modulus (dist w v)) :
    ∃ (cycles : ℕ) (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      minCycles ≤ cycles ∧ (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      dist (s (anchor + cycles * p)).weights center < radius ∧
      DivisionCycleBuffersClose (s (anchor + cycles * p)) p batch (anchor + cycles * p)
        tolerance tolerance := by
  obtain ⟨initial, _, hinit⟩ := divisionCycleBuffersClose_exists_bound (baseline anchor) p batch anchor
  have hB₀ : 0 ≤ B :=
    (abs_nonneg _).trans (hB (.inl (0, (0, 0))) 0 _ (Metric.mem_closedBall.mpr hstart.le))
  have hT (b : ℝ) (hb : 0 ≤ b) (hb' : b < 1) :
      Tendsto (fun n : ℕ => b ^ (n * p) * initial) atTop (𝓝 0) := by
    simpa only [Function.comp_apply, id_eq, zero_mul] using
      ((tendsto_pow_atTop_nhds_zero_of_lt_one hb hb').comp (tendsto_id.atTop_mul_const' hp)).mul_const initial
  have hhalf : 0 < tolerance / 2 := by positivity
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp
    (((hT (9 / 10) (by norm_num) (by norm_num)).eventually_lt_const hhalf).and
      ((hT (98 / 100) (by norm_num) (by norm_num)).eventually_lt_const hhalf))
  let cycles := max minCycles cut
  let length := cycles * p
  obtain ⟨hmend, hvend⟩ := hcut cycles (le_max_right _ _)
  obtain ⟨step, hstep, hspace, hm, hv⟩ :=
    warmup_step_exists length (B := B) modulus hmod htol (sub_pos.mpr hstart)
  obtain ⟨rate, s, heq, hpos, _, hs, hsame, hmove⟩ :=
    divisionContinuation_exists_slow_tail hbaseline anchor hbefore hstep
  have hnear (k : ℕ) (hk : k ≤ length) : dist (s (anchor + k)).weights center < radius := by
    have hcast : (k : ℝ) ≤ length := by exact_mod_cast hk
    have hspan := dist_add_le_of_cycle_steps (fun t => (s t).weights) anchor length step
      (fun r _ => hmove _ (Nat.le_add_right anchor r)) k hk
    have hdist := hspan.trans (mul_le_mul_of_nonneg_right hcast hstep.le)
    have ht := dist_triangle (s (anchor + k)).weights (s anchor).weights center
    rw [hsame anchor le_rfl] at ht hdist
    linarith only [ht, hdist, hspace]
  have hnext (k : ℕ) (hk : k < length) :
      (s (anchor + k + 1)).weights ∈ Metric.closedBall center radius := by
    rw [Nat.add_assoc]
    exact Metric.mem_closedBall.mpr (hnear (k + 1) (by omega)).le
  have hhere (k : ℕ) (hk : k < length) :
      (s (anchor + k)).weights ∈ Metric.closedBall center radius :=
    Metric.mem_closedBall.mpr (hnear k hk.le).le
  have hdiff (k : ℕ) (hk : k < length) (i : Coordinate 8 16 4) (t : ℕ) :
      |divisionCycleGradient (s (anchor + k)).weights batch i t -
        divisionCycleGradient (s (anchor + k + 1)).weights batch i t| ≤ modulus step :=
    (hL i t _ _ (hhere k hk) (hnext k hk)).trans
      (hmod.monotone (hmove _ (Nat.le_add_right anchor k)))
  have hb (k : ℕ) : (divisionContinuationSample (s (anchor + k)) (anchor + k)).2 = batch (anchor + k) :=
    (congrArg Prod.snd (divisionContinuation_sampler_independent hs hbaseline (anchor + k)).2.2).trans
      (hbatch _ (Nat.le_add_right anchor k))
  have hb0 : DivisionCycleBuffersClose (s anchor) p batch anchor initial initial := by
    rw [hsame anchor le_rfl]
    exact hinit
  have hclose := divisionCycleBuffersClose_on_interval hs hp anchor length (fun k _ => hb k)
    hhalf.le hhalf.le hb0
    (fun k hk i t => (hdiff k hk i t).trans hm)
    (fun k hk i t => (abs_sq_sub_le_of_bounds (hB i t _ (hhere k hk)) (hB i t _ (hnext k hk))).trans
      ((mul_le_mul_of_nonneg_left (hdiff k hk i t) (by positivity)).trans hv))
    length le_rfl
  exact ⟨cycles, rate, s, le_max_left _ _, heq, hpos, hs, hsame, hnear length le_rfl,
    hclose.mono (by linarith only [hmend]) (by linarith only [hvend])⟩

/-- Warm-up with a linear gradient modulus. -/
theorem divisionContinuation_exists_warmed_cycle_entry {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor minCycles : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (batch : ℕ → List (Fin 9312))
    (hbatch : ∀ t ≥ anchor, (divisionContinuationSample (baseline t) t).2 = batch t)
    (center : Weights 8 16 4) {radius B L tolerance : ℝ} (htol : 0 < tolerance) (hL₀ : 0 ≤ L)
    (hstart : dist (baseline anchor).weights center < radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center radius → |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center radius → v ∈ Metric.closedBall center radius →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ L * dist w v) :
    ∃ (cycles : ℕ) (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      minCycles ≤ cycles ∧ (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      dist (s (anchor + cycles * p)).weights center < radius ∧
      DivisionCycleBuffersClose (s (anchor + cycles * p)) p batch (anchor + cycles * p)
        tolerance tolerance := by

  exact divisionContinuation_exists_warmed_cycle_entry_of_modulus hbaseline anchor minCycles hbefore
    hp batch hbatch center htol (fun d => L * d) (IsDivisionCycleModulus.linear hL₀) hstart hB hL

end Transformer.Rotate90.CapriMicro
