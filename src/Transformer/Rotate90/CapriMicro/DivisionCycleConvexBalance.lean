module

public import Transformer.Rotate90.CapriMicro.DivisionCycleLimits
public import Transformer.Grokking.AdamW.ScheduledHull

/-!
# Rate-independent balance on the periodic sampler

Source: `review/flat_spectrum.md`, *Rate-independent balance on the periodic sampler*.
At a regular weight limit, the native AdamW targets approach finitely
many phase targets. For every vanishing nonnegative native schedule of
infinite total rate, the common weight limit is a convex combination
of the targets of the exact seed's eventual batch cycle.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Grokking.AdamW
open scoped Topology

/-- The fixed point of decay combined with the frozen adaptive direction
at one phase of the native sampler. -/
noncomputable def divisionCyclePhaseTarget (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (r : Fin p) : Weights 8 16 4 :=
  fun i => -100 * divisionFrozenCycleDirection w p batch i r

private theorem division_direction_tends_to_phase_target {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {w : Weights 8 16 4} (hw : Tendsto (fun t => (s t).weights) atTop (𝓝 w))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (hgrad : ∀ r < p, ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v (batch r)) w) :
    Tendsto (fun t => ‖(fun i => -100 * divisionNativeDirection (s t) t i) -
      divisionCyclePhaseTarget w p batch ⟨t % p, Nat.mod_lt _ hp⟩‖) atTop (𝓝 0) := by
  let target := divisionCyclePhaseTarget w p batch
  let actual (t : ℕ) : Weights 8 16 4 := fun i => -100 * divisionNativeDirection (s t) t i
  have hphase (r : Fin p) : Tendsto (fun n => ‖actual (n * p + r.val) - target r‖) atTop (𝓝 0) := by
    have hv : Tendsto (fun n => actual (n * p + r.val)) atTop (𝓝 (target r)) := by
      apply tendsto_pi_nhds.mpr
      intro i
      exact (divisionContinuation_direction_tendsto_phase hpath hw hp hperiod hbatch hgrad i r).const_mul (-100)
    simpa only [sub_self, norm_zero] using (hv.sub_const (target r)).norm
  apply Metric.tendsto_atTop.mpr
  intro ε hε
  have hclose (r : Fin p) : ∀ᶠ n in atTop, ‖actual (n * p + r.val) - target r‖ < ε :=
    (hphase r).eventually_lt_const hε
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp (eventually_all.mpr hclose)
  refine ⟨cut * p, fun t ht => ?_⟩
  have he := hcut (t / p) ((Nat.le_div_iff_mul_le hp).mpr ht) ⟨t % p, Nat.mod_lt _ hp⟩
  change ‖actual ((t / p) * p + t % p) - target ⟨t % p, Nat.mod_lt _ hp⟩‖ < ε at he
  rw [Nat.mul_comm (t / p), Nat.add_comm, Nat.mod_add_div] at he
  change dist ‖actual t - target ⟨t % p, Nat.mod_lt _ hp⟩‖ 0 < ε
  rwa [Real.dist_eq, sub_zero, abs_of_nonneg (norm_nonneg _)]

/-- Every weight limit with continuous cycle gradients and infinite total
native learning rate is in the convex hull of the phase targets evaluated
at that same limit. All coordinates share the same convex coefficients. -/
theorem divisionAdamW_limit_mem_cycle_convexHull {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (hpos : ∀ t, 0 ≤ rate t) (hrate : Tendsto rate atTop (𝓝 0)) (hmass : ¬ Summable rate)
    {w : Weights 8 16 4} (hw : Tendsto (fun t => (s t).weights) atTop (𝓝 w))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (hgrad : ∀ r < p, ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v (batch r)) w) :
    w ∈ convexHull ℝ (range (divisionCyclePhaseTarget w p batch)) := by
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp (hrate.eventually_lt_const (by norm_num : (0 : ℝ) < 100))
  let gain (t : ℕ) := rate (t + cut) / 100
  let x (t : ℕ) := (s (t + cut)).weights
  let actual (t : ℕ) : Weights 8 16 4 := fun i => -100 * divisionNativeDirection (s (t + cut)) (t + cut) i
  let target (t : ℕ) := divisionCyclePhaseTarget w p batch ⟨(t + cut) % p, Nat.mod_lt _ hp⟩
  let K := range (divisionCyclePhaseTarget w p batch)
  have hK : K.Finite := finite_range _
  apply limit_mem_of_scheduled_averages (hK.isCompact_convexHull ℝ).isClosed
    (convex_convexHull ℝ K) (gain := gain) (x := x) (actual := actual) (reference := target)
  · intro t
    exact ⟨div_nonneg (hpos _) (by norm_num), (div_le_one (by norm_num)).mpr (hcut _ (by omega)).le⟩
  · intro hs
    apply hmass
    apply (summable_nat_add_iff cut).mp
    simpa only [gain, div_mul_cancel₀ _ (by norm_num : (100 : ℝ) ≠ 0)] using hs.mul_right (100 : ℝ)
  · intro t
    exact subset_convexHull ℝ K (mem_range_self _)
  · exact (division_direction_tends_to_phase_target hpath hw hp hperiod hbatch hgrad).comp
      (tendsto_add_atTop_nat cut)
  · intro t
    funext i
    change (s (t + 1 + cut)).weights i = (1 - gain t) * (s (t + cut)).weights i + gain t * actual t i
    rw [add_right_comm t 1 cut, divisionAdamW_weight_succ hpath]
    dsimp only [gain, actual]
    ring
  · exact hw.comp (tendsto_add_atTop_nat cut)

/-- Stable ReLU pullbacks give the convex balance on the exact eventual
batch cycle, with no restriction on the relative rates within that cycle. -/
theorem divisionAdamW_limit_convex_balance {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (hpos : ∀ t, 0 ≤ rate t) (hrate : Tendsto rate atTop (𝓝 0)) (hmass : ¬ Summable rate)
    {w : Weights 8 16 4} (hw : Tendsto (fun t => (s t).weights) atTop (𝓝 w))
    (hgrad : ∀ᶠ t in atTop, divisionBatchReLUPullbacksStable w (divisionContinuationSample (s t) t).2) :
    ∃ (p : ℕ) (batch : ℕ → List (Fin 9312)),
      0 < p ∧ Function.Periodic batch p ∧
      (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch ∧
      w ∈ convexHull ℝ (range (divisionCyclePhaseTarget w p batch)) := by
  obtain ⟨p, batch, hp, hperiod, hbatch⟩ := divisionContinuation_batch_eventually_periodic hpath
  exact ⟨p, batch, hp, hperiod, hbatch,
    divisionAdamW_limit_mem_cycle_convexHull hpath hpos hrate hmass hw hp hperiod hbatch
      (fun r _ => division_cycle_gradients_continuous hp hperiod hbatch hgrad r)⟩

example (w : Weights 8 16 4)
    (hw : Tendsto (fun t => (divisionAdamWContinuation_total
      (divisionNativeRate 1 (fun _ => 1 / 5)) t 11).choose.weights) atTop (𝓝 w))
    (hgrad : ∀ t, divisionBatchReLUPullbacksStable w (divisionContinuationSample
      (divisionAdamWContinuation_total (divisionNativeRate 1 (fun _ => 1 / 5)) t 11).choose t).2) :=
  divisionAdamW_limit_convex_balance
    (fun t => (divisionAdamWContinuation_total _ t 11).choose_spec)
    (fun t => (divisionNativeRate_pos_lt zero_lt_one (fun _ => by norm_num) t).1.le)
    (divisionNativeRate_const_tendsto_zero 1 (by norm_num))
    divisionNativeRate_const_oneFifth_not_summable hw (Eventually.of_forall hgrad)

end Transformer.Rotate90.CapriMicro
