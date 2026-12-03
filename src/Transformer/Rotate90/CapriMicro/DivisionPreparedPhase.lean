module

public import Transformer.Rotate90.CapriMicro.DivisionCycleSteering
public import Transformer.Rotate90.CapriMicro.DivisionPhaseRays
public import Transformer.Grokking.AdamW.PeriodicSmallGradient

/-!
# Approximating both periodic buffers on a native continuation

Source: `review/flat_spectrum.md`, *Preparing a late signed-window anchor*.
A long wait near fixed weights brings the two raw buffers close to
the periodic buffers before a selected phase. The approximation is
realized by positive rates on the original seed and sampler.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Grokking.AdamW
open scoped Topology

/-- The weights and both uncorrected buffers of an actual state. -/
def divisionWeightBuffers (s : DivisionAdamWState) : Weights 8 16 4 × Weights 8 16 4 × Weights 8 16 4 :=
  (s.weights, fun i => (s.optimizer i).moment, fun i => (s.optimizer i).variance)

/-- At fixed weights the pre-update moments of a periodic batch stream. -/
noncomputable def divisionPeriodicWeightBuffers (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (r : ℕ) : Weights 8 16 4 × Weights 8 16 4 × Weights 8 16 4 :=
  (w, fun i => periodicMoment (9 / 10) p (fun t => divisionBatchGradient CapriMini.epsilon w (batch t) i) r,
    fun i => periodicMoment (98 / 100) p (fun t => divisionBatchGradient CapriMini.epsilon w (batch t) i ^ 2) r)

/-- Both raw moments track their pre-update periodic values at each
selected phase when the weights and the recurring gradients converge. -/
theorem divisionContinuation_weightBuffers_tendsto_phase {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {w : Weights 8 16 4} (hw : Tendsto (fun t => (s t).weights) atTop (𝓝 w))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (hgrad : ∀ r < p, ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v (batch r)) w)
    (r : ℕ) :
    Tendsto (fun k => divisionWeightBuffers (s (k * p + r))) atTop
      (𝓝 (divisionPeriodicWeightBuffers w p batch r)) := by
  have ht : Tendsto (fun k : ℕ => k * p + r) atTop atTop :=
    tendsto_atTop_mono (fun _ => Nat.le_add_right _ _) (tendsto_id.atTop_mul_const' hp)
  refine (hw.comp ht).prodMk_nhds ((tendsto_pi_nhds.mpr fun i => ?_).prodMk_nhds
    (tendsto_pi_nhds.mpr fun i => ?_))
  · have hin := tendsto_division_batch_power_difference hw hp hperiod hbatch hgrad i 1
    have hf := hperiod.comp (fun b => divisionBatchGradient CapriMini.epsilon w b i)
    have h := momentAt_tendsto_phase (9 / 10) p _ _ ((s 0).optimizer i).moment hp
      (by norm_num) (by norm_num) hf (by simpa only [pow_one, Function.comp_apply] using hin) r
    exact h.congr fun k => (divisionContinuation_moment_history hpath i (k * p + r)).1.symm
  · have hin := tendsto_division_batch_power_difference hw hp hperiod hbatch hgrad i 2
    have hf := hperiod.comp (fun b => divisionBatchGradient CapriMini.epsilon w b i ^ 2)
    have h := momentAt_tendsto_phase (98 / 100) p _ _ ((s 0).optimizer i).variance hp
      (by norm_num) (by norm_num) hf (by simpa only [Function.comp_apply] using hin) r
    exact h.congr fun k => (divisionContinuation_moment_history hpath i (k * p + r)).2.1.symm

/-- The periodic target for the two buffers depends continuously on the
fixed weights at every point of continuity of the native gradients. -/
theorem continuousAt_divisionPeriodicWeightBuffers {w : Weights 8 16 4} (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (r : ℕ)
    (hgrad : ∀ b, ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v b) w) :
    ContinuousAt (fun v => divisionPeriodicWeightBuffers v p batch r) w := by
  refine continuousAt_id.prodMk ((continuousAt_pi.mpr fun i => ?_).prodMk (continuousAt_pi.mpr fun i => ?_))
  · exact tendsto_periodicMoment (9 / 10) p r (fun j => (continuousAt_pi.mp (hgrad (batch j)) i).tendsto)
  · exact tendsto_periodicMoment (98 / 100) p r (fun j => ((continuousAt_pi.mp (hgrad (batch j)) i).pow 2).tendsto)

/-- Starting at an actual checkpoint, a finite positive wait reaches
any neighborhood of the periodic buffers on the specified phase,
arbitrarily far along the same sampler. -/
theorem divisionContinuation_reaches_open_phaseBuffers {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    (hgrad : ∀ b, ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v b) (old anchor).weights)
    (phase lower : ℕ)
    {S : Set (Weights 8 16 4 × Weights 8 16 4 × Weights 8 16 4)} (hS : IsOpen S)
    (hmem : divisionPeriodicWeightBuffers (old anchor).weights p batch phase ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : DivisionAdamWState) (n : ℕ),
      lower ≤ n ∧ (∃ k, n = k * p + phase) ∧ (∀ t < anchor, rate t = oldRate t) ∧
      (∀ t, 0 < rate t) ∧ divisionAdamWContinuation rate n seed = some state ∧ divisionWeightBuffers state ∈ S := by
  let rates (x : ℝ) (t : ℕ) := if t < anchor then oldRate t else x
  choose path hpath using fun x t => divisionAdamWContinuation_total (rates x) t seed
  have hanchor : path 0 anchor = old anchor :=
    Option.some.inj ((hpath 0 anchor).symm.trans
      ((divisionAdamWContinuation_eq_of_rates anchor (fun t ht => ite_eq_left ht) seed).trans (hold anchor)))
  have hfixed (t : ℕ) (ht : anchor ≤ t) : (path 0 t).weights = (old anchor).weights := by
    rw [divisionContinuation_weights_eq_of_zero_tail (hpath 0)
      (fun k hk => ite_eq_right (Nat.not_lt.mpr hk)) t ht, hanchor]
  have hw := tendsto_nhds_of_eventually_eq (eventually_atTop.mpr ⟨anchor, hfixed⟩)
  have hb : (fun t => (divisionContinuationSample (path 0 t) t).2) =ᶠ[atTop] batch := by
    filter_upwards [hbatch] with t ht
    exact (congrArg Prod.snd (divisionContinuation_sampler_independent (hpath 0) hold t).2.2).trans ht
  have hlimit := divisionContinuation_weightBuffers_tendsto_phase (hpath 0) hw hp hperiod hb
    (fun r _ => hgrad (batch r)) phase
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp (hlimit.eventually_mem (hS.mem_nhds hmem))
  let k := max lower cut
  let n := k * p + phase
  have hkn : k ≤ n := (Nat.le_mul_of_pos_right k hp).trans (Nat.le_add_right _ _)
  have hcont := (divisionAdamW_continuation_continuousAt_after hpath anchor
    (fun x t ht => by simp only [rates, ite_eq_left ht]) n
    (fun t _ => by
      by_cases ht : t < anchor
      · simp only [rates, ht, ite_true, continuousAt_const]
      · simp only [rates, ht, ite_false]
        exact continuousAt_id)
    (fun t _ hta _ b _ => by rw [hfixed t hta.le]; exact hgrad b)).2
  have htuple : ContinuousAt (fun x => divisionWeightBuffers (path x n)) 0 :=
    hcont.1.prodMk ((continuousAt_pi.mpr hcont.2.1).prodMk (continuousAt_pi.mpr hcont.2.2))
  obtain ⟨radius, hr, hnear⟩ := Metric.eventually_nhds_iff_ball.mp
    (htuple.eventually_mem (hS.mem_nhds (hcut k (le_max_right _ _))))
  have he : 0 < radius / 2 := by positivity
  refine ⟨rates (radius / 2), path (radius / 2) n, n, (le_max_left _ _).trans hkn, ⟨k, rfl⟩,
    fun t ht => ite_eq_left ht, fun t => ?_, hpath _ _, hnear (radius / 2) ?_⟩
  · by_cases ht : t < anchor
    · simpa only [rates, ht, ite_true] using hpositive t ht
    · simpa only [rates, ht, ite_false] using he
  · rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_pos he]
    linarith only [hr]

/-- Open buffer targets at a regular point in the reached closure
can be met by an actual prefix with the same fixed initial rates. -/
theorem divisionReached_approximates_phaseBuffers {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ v ∈ R, ∀ b, ContinuousAt (fun u => divisionBatchGradient CapriMini.epsilon u b) v)
    {w : Weights 8 16 4} (hw : w ∈ R) (hreach : w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (phase lower : ℕ) {S : Set (Weights 8 16 4 × Weights 8 16 4 × Weights 8 16 4)} (hS : IsOpen S)
    (hmem : divisionPeriodicWeightBuffers w p batch phase ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : DivisionAdamWState) (n : ℕ),
      lower ≤ n ∧ (∃ k, n = k * p + phase) ∧ (∀ t < anchor, rate t = prefixRate t) ∧
      (∀ t, 0 < rate t) ∧ divisionAdamWContinuation rate n seed = some state ∧ divisionWeightBuffers state ∈ S := by
  let target := R ∩ (fun v => divisionPeriodicWeightBuffers v p batch phase) ⁻¹' S
  have hnear : target ∈ 𝓝 w := inter_mem (hR.mem_nhds hw)
    ((continuousAt_divisionPeriodicWeightBuffers p batch phase (hgrad w hw)).preimage_mem_nhds (hS.mem_nhds hmem))
  obtain ⟨v, ⟨hvR, hvS⟩, oldRate, m, s, hm, hpref, hpos, hstate, rfl⟩ := mem_closure_iff_nhds.mp hreach _ hnear
  choose old hold using fun t => divisionAdamWContinuation_total oldRate t seed
  have he : old m = s := Option.some.inj ((hold m).symm.trans hstate)
  have hb : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch := by
    filter_upwards [hbatch] with t ht
    exact (congrArg Prod.snd (divisionContinuation_sampler_independent hold href t).2.2).trans ht
  obtain ⟨rate, state, n, hn, hphase, hprior, hpositive, hrun, hmem'⟩ :=
    divisionContinuation_reaches_open_phaseBuffers hold hpos hp hperiod hb
      (he.symm ▸ hgrad s.weights hvR) phase lower hS (he.symm ▸ hvS)
  exact ⟨rate, state, n, hn, hphase, fun t ht => (hprior t (ht.trans_le hm)).trans (hpref t ht),
    hpositive, hrun, hmem'⟩

end Transformer.Rotate90.CapriMicro
