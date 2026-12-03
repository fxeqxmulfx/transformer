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

private theorem warmup_step_exists (length : ℕ) {B L tolerance gap : ℝ}
    (hB : 0 ≤ B) (hL : 0 ≤ L) (htol : 0 < tolerance) (hgap : 0 < gap) :
    ∃ step : ℝ, 0 < step ∧ (length : ℝ) * step < gap ∧
      L * step ≤ (tolerance / 2) / 10 ∧ 2 * B * (L * step) ≤ (tolerance / 2) / 50 := by
  let total := 1 + (length : ℝ) + L + 2 * B * L
  let a := min (gap / 2) (tolerance / 100)
  have ht : 0 < total := by dsimp only [total]; positivity
  have ha : 0 < a := lt_min (by positivity) (by positivity)
  let step := a / total
  have hstep : 0 < step := div_pos ha ht
  have hrest : 0 ≤ 2 * B * L := by positivity
  have hmul (k : ℝ) (hk : k ≤ total) : k * step ≤ a :=
    (mul_le_mul_of_nonneg_right hk hstep.le).trans_eq (by
      dsimp only [step]
      rw [← mul_div_assoc, mul_comm total, mul_div_cancel_right₀ _ ht.ne'])
  have htolcap : a ≤ tolerance / 100 := min_le_right _ _
  refine ⟨step, hstep, ?_, ?_, ?_⟩
  · have hn : (length : ℝ) ≤ total := by dsimp only [total]; linarith only [hL, hrest]
    exact ((hmul _ hn).trans (min_le_left _ _)).trans_lt (by linarith only [hgap])
  · have hl : L ≤ total := by dsimp only [total]; linarith only [Nat.cast_nonneg (α := ℝ) length, hrest]
    exact ((hmul _ hl).trans htolcap).trans (by linarith only [htol])
  · have hb : 2 * B * L ≤ total := by dsimp only [total]; linarith only [Nat.cast_nonneg (α := ℝ) length, hL]
    rw [← mul_assoc]
    exact ((hmul _ hb).trans htolcap).trans (by linarith)

/-- From a reached point strictly inside the weight ball, sufficiently
small positive rates produce a later checkpoint with any prescribed
positive raw buffer tolerance. The wait is a whole number of cycles. -/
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
    warmup_step_exists length hB₀ hL₀ htol (sub_pos.mpr hstart)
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
        divisionCycleGradient (s (anchor + k + 1)).weights batch i t| ≤ L * step :=
    (hL i t _ _ (hhere k hk) (hnext k hk)).trans
      (mul_le_mul_of_nonneg_left (hmove _ (Nat.le_add_right anchor k)) hL₀)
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

end Transformer.Rotate90.CapriMicro
