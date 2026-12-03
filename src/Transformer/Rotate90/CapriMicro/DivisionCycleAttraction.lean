module

public import Transformer.Rotate90.CapriMicro.DivisionCycleSchedule

/-!
# Local convergence with positive periodic effective rates

Source: `review/flat_spectrum.md`, *Tracking the periodic AdamW direction at moving weights*.
If the actual continuation eventually stays in a region where its
weighted periodic target contracts toward a fixed point, it converges
to that point. Equal phase rates give the harmonic case.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.AdamW Filter Finset
open scoped Topology

private theorem tendsto_of_period_phases {X : Type*} [PseudoMetricSpace X]
    {w : ℕ → X} {target : X} {p : ℕ} (hp : 0 < p)
    (h : Tendsto (fun t => dist (w t) (w (t + 1))) atTop (𝓝 0))
    (hbase : Tendsto (fun n => w (n * p)) atTop (𝓝 target)) :
    Tendsto w atTop (𝓝 target) := by
  have hphase (r : ℕ) : Tendsto (fun n => w (n * p + r)) atTop (𝓝 target) := by
    apply tendsto_iff_dist_tendsto_zero.mpr
    have hclock : Tendsto (fun n : ℕ => n * p) atTop atTop := tendsto_id.atTop_mul_const' hp
    have hd : Tendsto (fun n => dist (w (n * p + r)) (w (n * p))) atTop (𝓝 0) :=
      ((tendsto_stepSpan h r).comp hclock).congr (fun _ => dist_comm _ _)
    have he := hd.add (tendsto_iff_dist_tendsto_zero.mp hbase)
    refine squeeze_zero (fun _ => dist_nonneg) (fun n => dist_triangle (w (n * p + r)) (w (n * p)) target) ?_
    simpa only [zero_add] using he
  apply Metric.tendsto_atTop.mpr
  intro ε hε
  have hclose (r : Fin p) : ∀ᶠ n in atTop, dist (w (n * p + r)) target < ε := by
    obtain ⟨k, hk⟩ := (Metric.tendsto_atTop.mp (hphase r)) ε hε
    exact eventually_atTop.mpr ⟨k, hk⟩
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp (eventually_all.mpr hclose)
  refine ⟨cut * p, ?_⟩
  intro n hn
  have he := hcut (n / p) ((Nat.le_div_iff_mul_le hp).mpr hn) ⟨n % p, Nat.mod_lt _ hp⟩
  change dist (w ((n / p) * p + n % p)) target < ε at he
  rwa [Nat.mul_comm (n / p), Nat.add_comm, Nat.mod_add_div] at he

/-- Positive periodic effective rates implement a weighted cycle. Its
contracting target gives convergence when the actual weights eventually
stay in the region of bounded Lipschitz batch gradients. -/
theorem divisionContinuation_tendsto_of_weighted_cycle_contraction_from
    {initial : ℝ} (hi : 0 < initial) {effective : ℕ → ℝ} (hepos : ∀ t, 0 < effective t)
    {seed : UInt32} {native : ℕ → ℝ} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation native t seed = some (s t))
    (anchor : ℕ) (htail : ∀ t, native (anchor + t) = divisionNativeRate initial effective t)
    (hpos : ∀ t, 0 ≤ native t)
    {U : Set (Weights 8 16 4)} (hU : ∀ᶠ t in atTop, (s t).weights ∈ U)
    {p : ℕ} (hp : 0 < p) (herate : Function.Periodic effective p)
    (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (B L : ℝ)
    (hB : ∀ i t w, w ∈ U → |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ i t w v, w ∈ U → v ∈ U →
      |divisionBatchGradient CapriMini.epsilon w (batch t) i -
        divisionBatchGradient CapriMini.epsilon v (batch t) i| ≤ L * dist w v)
    (wStar : Weights 8 16 4) {q : ℝ} (hq : 0 ≤ q) (hq' : q < 1)
    (hcontract : ∀ w ∈ U, dist (divisionCycleWeightedTargetAt anchor p batch effective w) wStar ≤ q * dist w wStar) :
    Tendsto (fun t => (s t).weights) atTop (𝓝 wStar) := by
  let w (t : ℕ) := (s t).weights
  let x (n : ℕ) := w (anchor + n * p)
  let F := divisionCycleWeightedTargetAt anchor p batch effective
  let M := ∑ r ∈ range p, effective r
  let A (n : ℕ) : Weights 8 16 4 :=
    fun i => -100 * ((∑ r ∈ range p, effective r *
      divisionNativeDirection (s (anchor + n * p + r)) (anchor + n * p + r) i) / M)
  let a := divisionCycleBlockGain initial M
  have hrate : Tendsto native atTop (𝓝 0) := by
    apply (tendsto_add_atTop_iff_nat anchor).mp
    simpa only [Nat.add_comm _ anchor, htail] using (divisionNativeRate_periodic hi hp herate hepos).2
  have htime : Tendsto (fun t : ℕ => anchor + t) atTop atTop :=
    (tendsto_add_atTop_nat anchor).congr (fun t => Nat.add_comm t anchor)
  have hmove := divisionContinuation_step_dist_tendsto hpath hpos hrate
  have hnoise : Tendsto (fun n => ‖A n - F (x n)‖ / (1 - q)) atTop (𝓝 0) := by
    have ht : Tendsto (fun n => A n - F (x n)) atTop (𝓝 (0 : Weights 8 16 4)) := by
      rw [tendsto_pi_nhds]
      intro i
      have h := divisionContinuation_cycle_weighted_average_tracks_from hpath hpos hrate hU hp batch hperiod
        hbatch i B L (hB i) (hL i) anchor effective M
      simpa only [A, F, x, w, M, divisionCycleWeightedTargetAt, Pi.sub_apply, Pi.zero_apply, ← mul_sub, mul_zero]
        using h.const_mul (-100 : ℝ)
    simpa only [norm_zero, zero_div] using ht.norm.div_const (1 - q)
  have hblock (n : ℕ) : x (n + 1) = (1 - a n) • x n + a n • A n := by
    funext i
    simpa only [x, w, a, A, M, Pi.smul_apply, smul_eq_mul, Pi.add_apply, Nat.add_assoc] using
      divisionContinuation_periodic_rate_block_from hi hp herate hepos hpath anchor htail n i
  have hM : 0 < M := sum_pos (fun r _ => hepos r) (nonempty_range_iff.mpr hp.ne')
  obtain ⟨ha, hmass⟩ := divisionCycleBlockGain_bounds hi hM
  have hgain (n : ℕ) : a n * (1 - q) ∈ Set.Icc 0 1 :=
    ⟨mul_nonneg (ha n).1 (sub_nonneg.mpr hq'.le),
      (mul_le_of_le_one_right (ha n).1 (by linarith only [hq])).trans (ha n).2⟩
  have hstep : ∀ᶠ n in atTop, dist (x (n + 1)) wStar ≤
      (1 - a n * (1 - q)) * dist (x n) wStar + a n * (1 - q) * (‖A n - F (x n)‖ / (1 - q)) := by
    have hclock : Tendsto (fun n : ℕ => anchor + n * p) atTop atTop :=
      htime.comp (tendsto_id.atTop_mul_const' hp)
    filter_upwards [hclock.eventually hU] with n hn
    have he : x (n + 1) - wStar =
        ((1 - a n) • (x n - wStar) + a n • (F (x n) - wStar)) + a n • (A n - F (x n)) := by
      rw [hblock n]
      funext i
      simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      ring
    have hD := hcontract (x n) hn
    have hDn : ‖F (x n) - wStar‖ ≤ q * ‖x n - wStar‖ := by
      simpa only [dist_eq_norm] using hD
    simp only [dist_eq_norm]
    rw [he]
    refine ((norm_add_le _ _).trans (add_le_add (norm_add_le _ _) le_rfl)).trans ?_
    have ha₀ : 0 ≤ a n := (ha n).1
    have ha₁ : 0 ≤ 1 - a n := sub_nonneg.mpr (ha n).2
    simp only [norm_smul, Real.norm_eq_abs, abs_of_nonneg ha₀, abs_of_nonneg ha₁]
    have hh := mul_le_mul_of_nonneg_left hDn ha₀
    have hq₀ : 1 - q ≠ 0 := (sub_pos.mpr hq').ne'
    rw [mul_assoc (a n), ← mul_div_assoc, mul_div_cancel_left₀ _ hq₀]
    linarith only [hh]
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp hstep
  suffices h : Tendsto (fun t => w (anchor + t)) atTop (𝓝 wStar) by
    apply (tendsto_add_atTop_iff_nat anchor).mp
    simpa only [Nat.add_comm _ anchor] using h
  have hmove' : Tendsto (fun t => dist (w (anchor + t)) (w (anchor + (t + 1)))) atTop (𝓝 0) := by
    have h := hmove.comp htime
    change Tendsto (fun t : ℕ => dist (w (anchor + t)) (w (anchor + t + 1))) atTop (𝓝 0) at h
    exact h.congr (fun t => by rw [Nat.add_assoc])
  apply tendsto_of_period_phases hp hmove'
  apply tendsto_iff_dist_tendsto_zero.mpr
  apply (tendsto_add_atTop_iff_nat cut).mp
  apply tendsto_of_scheduled_contraction
    (gain := fun t => a (t + cut) * (1 - q))
    (noise := fun t => ‖A (t + cut) - F (x (t + cut))‖ / (1 - q))
  · exact fun t => hgain (t + cut)
  · intro h
    apply hmass
    exact (summable_mul_right_iff (sub_pos.mpr hq').ne').mp ((summable_nat_add_iff cut).mp h)
  · exact fun _ => dist_nonneg
  · exact (tendsto_add_atTop_iff_nat cut).mpr hnoise
  · intro t
    simpa only [add_right_comm t 1 cut] using hcut (t + cut) (by omega)

/-- The weighted convergence criterion at the original rate origin. -/
theorem divisionContinuation_tendsto_of_weighted_cycle_contraction
    {initial : ℝ} (hi : 0 < initial) {effective : ℕ → ℝ} (hepos : ∀ t, 0 < effective t)
    {seed : UInt32} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation (divisionNativeRate initial effective) t seed = some (s t))
    {U : Set (Weights 8 16 4)} (hU : ∀ᶠ t in atTop, (s t).weights ∈ U)
    {p : ℕ} (hp : 0 < p) (herate : Function.Periodic effective p)
    (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (B L : ℝ)
    (hB : ∀ i t w, w ∈ U → |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ i t w v, w ∈ U → v ∈ U →
      |divisionBatchGradient CapriMini.epsilon w (batch t) i -
        divisionBatchGradient CapriMini.epsilon v (batch t) i| ≤ L * dist w v)
    (wStar : Weights 8 16 4) {q : ℝ} (hq : 0 ≤ q) (hq' : q < 1)
    (hcontract : ∀ w ∈ U, dist (divisionCycleWeightedTarget p batch effective w) wStar ≤ q * dist w wStar) :
    Tendsto (fun t => (s t).weights) atTop (𝓝 wStar) := by
  apply divisionContinuation_tendsto_of_weighted_cycle_contraction_from hi hepos hpath 0
    (fun t => by rw [Nat.zero_add]) (fun t => (divisionNativeRate_pos_lt hi hepos t).1.le)
    hU hp herate batch hperiod hbatch B L hB hL wStar hq hq'
  intro v hv
  have h := divisionCycleWeightedTargetAt_mul 0 p hp hperiod effective v
  rw [Nat.zero_mul] at h
  rw [h]
  exact hcontract v hv

/-- Equal effective rates recover the harmonic schedule's convergence criterion. -/
theorem divisionContinuation_tendsto_of_cycle_contraction {seed : UInt32} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation (divisionNativeRate 1 (fun _ => 1 / 5)) t seed = some (s t))
    {U : Set (Weights 8 16 4)} (hU : ∀ᶠ t in atTop, (s t).weights ∈ U)
    {p : ℕ} (hp : 0 < p) (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (B L : ℝ)
    (hB : ∀ i t w, w ∈ U → |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ i t w v, w ∈ U → v ∈ U →
      |divisionBatchGradient CapriMini.epsilon w (batch t) i -
        divisionBatchGradient CapriMini.epsilon v (batch t) i| ≤ L * dist w v)
    (wStar : Weights 8 16 4) {q : ℝ} (hq : 0 ≤ q) (hq' : q < 1)
    (hcontract : ∀ w ∈ U, dist (divisionCycleTarget p batch w) wStar ≤ q * dist w wStar) :
    Tendsto (fun t => (s t).weights) atTop (𝓝 wStar) := by
  apply divisionContinuation_tendsto_of_weighted_cycle_contraction zero_lt_one (fun _ => by norm_num)
    hpath hU hp (fun _ => rfl) batch hperiod hbatch B L hB hL wStar hq hq'
  intro v hv
  have hF : divisionCycleWeightedTarget p batch (fun _ => 1 / 5) v = divisionCycleTarget p batch v := by
    funext i
    simp only [divisionCycleWeightedTarget, divisionCycleTarget, ← mul_sum, sum_const, card_range, nsmul_eq_mul]
    rw [mul_comm (p : ℝ) (1 / 5), mul_div_mul_left _ _ (by norm_num : (1 / 5 : ℝ) ≠ 0)]
  rw [hF]
  exact hcontract v hv

end Transformer.Rotate90.CapriMicro
