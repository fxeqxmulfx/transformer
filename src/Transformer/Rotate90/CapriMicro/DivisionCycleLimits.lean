module

public import Transformer.Rotate90.CapriMicro.DivisionBatchCycle
public import Transformer.Rotate90.CapriMicro.DivisionAdamWGateContinuity
public import Transformer.Rotate90.CapriMicro.DivisionDecayAverage
public import Transformer.Grokking.AdamW.PeriodicDirection

/-!
# Necessary AdamW balance on the native batch cycle

Source: `review/flat_spectrum.md`, *The periodic sampler and a necessary AdamW limit equation*.
A convergent harmonic continuation with continuous batch gradients must
balance decay against the mean of the periodic AdamW directions at its
limiting weights.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Grokking.AdamW
open scoped Topology

/-- The periodic adaptive direction evaluated using the frozen candidate
weights and the actual eventual batch cycle. -/
noncomputable def divisionFrozenCycleDirection (w : Weights 8 16 4)
    (p : ℕ) (batch : ℕ → List (Fin 9312)) (i : Coordinate 8 16 4) : ℕ → ℝ :=
  periodicDirection (9 / 10) (98 / 100) (1 / 100000000) p
    (fun t => divisionBatchGradient CapriMini.epsilon w (batch t) i)

private theorem value_at_mod {K : Type*} {f : ℕ → K} {p : ℕ} (h : Function.Periodic f p) (n : ℕ) :
    f (n % p) = f n := by
  have he := h.nat_mul (n / p) (n % p)
  change f (n % p + (n / p) * p) = f (n % p) at he
  rw [Nat.mul_comm (n / p) p, Nat.mod_add_div] at he
  exact he.symm

/-- Recurring native gradients and their powers track the frozen batch cycle. -/
theorem tendsto_division_batch_power_difference {s : ℕ → DivisionAdamWState} {w : Weights 8 16 4}
    (hw : Tendsto (fun t => (s t).weights) atTop (𝓝 w))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (hgrad : ∀ r < p, ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v (batch r)) w)
    (i : Coordinate 8 16 4) (power : ℕ) :
    Tendsto (fun t => divisionContinuationGradient (s t) t i ^ power -
      divisionBatchGradient CapriMini.epsilon w (batch t) i ^ power) atTop (𝓝 0) := by
  let G (r : ℕ) (v : Weights 8 16 4) := divisionBatchGradient CapriMini.epsilon v (batch r) i ^ power
  have href (r : ℕ) (hr : r < p) :
      Tendsto (fun t => G r (s t).weights - G r w) atTop (𝓝 0) := by
    have hg : ContinuousAt (G r) w := (continuousAt_pi.mp (hgrad r hr) i).pow power
    simpa only [Function.comp_apply, sub_self] using (hg.tendsto.comp hw).sub_const (G r w)
  apply Metric.tendsto_atTop.mpr
  intro e he
  have ht (j : Fin p) : ∀ᶠ t in atTop, dist (G j (s t).weights - G j w) 0 < e := by
    obtain ⟨n, hn⟩ := Metric.tendsto_atTop.mp (href j j.isLt) e he
    exact eventually_atTop.mpr ⟨n, hn⟩
  obtain ⟨n, hn⟩ := eventually_atTop.mp ((eventually_all.mpr ht).and hbatch)
  refine ⟨n, ?_⟩
  intro t ht
  obtain ⟨hall, heq⟩ := hn t ht
  have hmod := value_at_mod hperiod t
  have he' := hall ⟨t % p, Nat.mod_lt _ hp⟩
  change dist (G (t % p) (s t).weights - G (t % p) w) 0 < e at he'
  simp only [G, hmod, divisionContinuationGradient, heq] at he' ⊢
  exact he'

/-- The continuation advances the two original buffers and the original clock. -/
theorem divisionContinuation_moment_history {rate : ℕ → ℝ} {seed : UInt32} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (i : Coordinate 8 16 4) (t : ℕ) :
    let input (k : ℕ) := divisionContinuationGradient (s k) k i
    let x := (s t).optimizer i
    let z := (s 0).optimizer i
    x.moment = momentAt (9 / 10) input z.moment t ∧
      x.variance = momentAt (98 / 100) (fun k => input k ^ 2) z.variance t ∧ x.clock = z.clock + t := by
  dsimp only
  induction t with
  | zero => simp only [momentAt, Nat.add_zero, and_self]
  | succ t ih =>
    rw [divisionContinuation_optimizer hpath t]
    simp only [scalarNativeStep, momentAt, ih.1, ih.2.1, ih.2.2, Nat.add_assoc, and_self]

/-- At convergent weights, each phase of the actual batch cycle has
its own limiting adaptive direction. The finite history retains the two
starting buffers and the original bias clock. -/
theorem divisionContinuation_direction_tendsto_phase {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {w : Weights 8 16 4} (hw : Tendsto (fun t => (s t).weights) atTop (𝓝 w))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (hgrad : ∀ r < p, ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v (batch r)) w)
    (i : Coordinate 8 16 4) (r : ℕ) :
    Tendsto (fun n => divisionNativeDirection (s (n * p + r)) (n * p + r) i) atTop
      (𝓝 (divisionFrozenCycleDirection w p batch i r)) := by
  let d (t : ℕ) := divisionNativeDirection (s t) t i
  let g (t : ℕ) := divisionContinuationGradient (s t) t i
  let ref (t : ℕ) := divisionBatchGradient CapriMini.epsilon w (batch t) i
  have hinput : Tendsto (fun t => g t - ref t) atTop (𝓝 0) := by
    simpa only [pow_one] using tendsto_division_batch_power_difference hw hp hperiod hbatch hgrad i 1
  have hsq : Tendsto (fun t => g t ^ 2 - ref t ^ 2) atTop (𝓝 0) :=
    tendsto_division_batch_power_difference hw hp hperiod hbatch hgrad i 2
  have hclock : Tendsto (fun t => ((s (t + 1)).optimizer i).clock) atTop atTop := by
    apply (tendsto_add_atTop_nat (((s 0).optimizer i).clock + 1)).congr
    intro t
    rw [(divisionContinuation_moment_history hpath i (t + 1)).2.2]
    omega
  have href : Function.Periodic ref p :=
    hperiod.comp (fun b => divisionBatchGradient CapriMini.epsilon w b i)
  have h := direction_tendsto_phase (9 / 10) (98 / 100) (1 / 100000000) p
    ((s 0).optimizer i).moment ((s 0).optimizer i).variance
    (fun t => ((s (t + 1)).optimizer i).clock) g ref hp (by norm_num) (by norm_num)
    (by norm_num) hclock href hinput hsq r
  apply h.congr
  intro n
  let k := n * p + r
  have hplus := divisionContinuation_moment_history hpath i (k + 1)
  change (momentAt (9 / 10) g _ (k + 1) / _) /
    (Real.sqrt (momentAt (98 / 100) (fun t => g t ^ 2) _ (k + 1) / _) + _) = d k
  rw [← hplus.1, ← hplus.2.1, divisionContinuation_optimizer hpath k]
  rfl

/-- If weights converge under a positive constant effective rate, they
satisfy the periodic direction balance whenever the batch gradients of
the actual cycle are continuous at the limit. -/
theorem divisionAdamW_limit_balance_on_cycle {initial step : ℝ} (hi : 0 < initial) (hs : 0 < step)
    {seed : UInt32} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation (divisionNativeRate initial (fun _ => step)) t seed =
      some (s t))
    {w : Weights 8 16 4} (hw : Tendsto (fun t => (s t).weights) atTop (𝓝 w))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (hgrad : ∀ r < p, ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v (batch r)) w)
    (i : Coordinate 8 16 4) :
    w i / 100 + (∑ r ∈ range p, divisionFrozenCycleDirection w p batch i r) / p = 0 := by
  let d (t : ℕ) := divisionNativeDirection (s t) t i
  have hmean := tendsto_mean_at_period_multiples d (divisionFrozenCycleDirection w p batch i)
    (fun r _ => divisionContinuation_direction_tendsto_phase hpath hw hp hperiod hbatch hgrad i r)
  have ht := (divisionAdamW_tendsto_iff_direction_average hi (fun _ => hs.le) hpath
    (divisionEffectiveRate_const_sum_tendsto hs) w).mp hw i
  have hnorm (t : ℕ) : (∑ k ∈ range t, step * d k) / (∑ _ ∈ range t, step) =
      (∑ k ∈ range t, d k) / (t : ℝ) := by
    rw [← mul_sum, sum_const, card_range, nsmul_eq_mul, mul_comm (t : ℝ), mul_div_mul_left _ _ hs.ne']
  change Tendsto (fun t => (∑ k ∈ range t, step * d k) / (∑ _ ∈ range t, step)) _ _ at ht
  simp only [hnorm] at ht
  have hmean' := ht.comp (tendsto_id.atTop_mul_const' hp)
  have he := tendsto_nhds_unique hmean hmean'
  linarith only [he]

example (w : Weights 8 16 4) (batch : ℕ → List (Fin 9312)) (i : Coordinate 8 16 4) :
    divisionFrozenCycleDirection w 1 batch i 0 =
      periodicDirection (9 / 10) (98 / 100) (1 / 100000000) 1
        (fun t => divisionBatchGradient CapriMini.epsilon w (batch t) i) 0 := rfl

/-- Stable pullbacks on the actual tail suffice for gradient continuity
at each phase of the eventual native cycle. -/
theorem division_cycle_gradients_continuous {s : ℕ → DivisionAdamWState} {w : Weights 8 16 4}
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (hgrad : ∀ᶠ t in atTop, divisionBatchReLUPullbacksStable w (divisionContinuationSample (s t) t).2)
    (r : ℕ) : ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v (batch r)) w := by
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp (hbatch.and hgrad)
  let t := r + cut * p
  have ht : cut ≤ t := (Nat.le_mul_of_pos_right cut hp).trans (Nat.le_add_left _ _)
  obtain ⟨hb, hg⟩ := hcut t ht
  have he : (divisionContinuationSample (s t) t).2 = batch r := hb.trans (hperiod.nat_mul cut r)
  apply continuousAt_divisionBatchGradient_of_stable_relu
  rwa [← he]

/-- Along a constant-effective-rate continuation of either seed, stable
ReLU pullbacks at a weight limit imply the balance equation on that
seed's eventual batch cycle. -/
theorem divisionAdamW_limit_balance {initial step : ℝ} (hi : 0 < initial) (hs : 0 < step)
    {seed : UInt32} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation (divisionNativeRate initial (fun _ => step)) t seed =
      some (s t))
    {w : Weights 8 16 4} (hw : Tendsto (fun t => (s t).weights) atTop (𝓝 w))
    (hgrad : ∀ t, divisionBatchReLUPullbacksStable w (divisionContinuationSample (s t) t).2) :
    ∃ (p : ℕ) (batch : ℕ → List (Fin 9312)),
      0 < p ∧ Function.Periodic batch p ∧
      (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch ∧
      ∀ i, w i / 100 + (∑ r ∈ range p, divisionFrozenCycleDirection w p batch i r) / p = 0 := by
  obtain ⟨p, batch, hp, hperiod, hbatch⟩ := divisionContinuation_batch_eventually_periodic hpath
  exact ⟨p, batch, hp, hperiod, hbatch, divisionAdamW_limit_balance_on_cycle hi hs hpath hw hp hperiod
    hbatch (fun r _ => division_cycle_gradients_continuous hp hperiod hbatch (Eventually.of_forall hgrad) r)⟩

example (w : Weights 8 16 4) (seed : UInt32)
    (hw : Tendsto (fun t => (divisionAdamWContinuation_total
      (divisionNativeRate 1 (fun _ => 1 / 5)) t seed).choose.weights) atTop (𝓝 w))
    (hgrad : ∀ t, divisionBatchReLUPullbacksStable w (divisionContinuationSample
      (divisionAdamWContinuation_total (divisionNativeRate 1 (fun _ => 1 / 5)) t seed).choose t).2) :=
  divisionAdamW_limit_balance zero_lt_one (by norm_num)
    (fun t => (divisionAdamWContinuation_total _ t seed).choose_spec) hw hgrad

end Transformer.Rotate90.CapriMicro
