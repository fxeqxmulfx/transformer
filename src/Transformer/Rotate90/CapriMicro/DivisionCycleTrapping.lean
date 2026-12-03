module

public import Transformer.Rotate90.CapriMicro.DivisionCycleBlockTracking
public import Transformer.Rotate90.CapriMicro.DivisionCycleAttraction
public import Mathlib.Analysis.Normed.Module.Convex

/-!
# A finite entry test for the native attraction region

Source: `review/flat_spectrum.md`, *A finite entry test for the native attraction region*.
At the entry boundary, check the weight ball and two retained buffers.
An explicit rate cap keeps all intermediate weights in the larger gradient
ball. The tracking error fits within the contraction margin, so the next
period boundary is again in the inner ball.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset
open scoped Topology

/-- A finite entry test on the native state implies residence and
convergence. The outer ball gives room for within-cycle motion, and
the inner ball and both raw buffer bounds are restored at each period
boundary. The rate cap and the bias power are derived from the schedule
and the original initialized clock. -/
theorem divisionContinuation_tendsto_of_cycle_entry
    {initial : ℝ} (hi : 0 < initial) {effective : ℕ → ℝ} (hepos : ∀ t, 0 < effective t)
    {seed : UInt32} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation (divisionNativeRate initial effective) t seed = some (s t))
    {p : ℕ} (hp : 0 < p) (herate : Function.Periodic effective p)
    (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (first : ℕ)
    (hbatch : ∀ t ≥ first * p, (divisionContinuationSample (s t) t).2 = batch t)
    (center : Weights 8 16 4) {radius step B L em ev q : ℝ}
    (hstep₀ : 0 ≤ step) (hL₀ : 0 ≤ L) (hq : 0 ≤ q) (hq' : q < 1)
    (hstart : dist (s (first * p)).weights center ≤ radius)
    (hbuffers : DivisionCycleBuffersClose (s (first * p)) p batch (first * p) em ev)
    (hrate :
      let cap := divisionDecayScale initial effective (first * p + 1) * ∑ r ∈ range p, effective r
      cap ≤ 1 ∧ (max ‖(s (first * p)).weights‖ (170 : ℝ) / 100 + 17 / 10) * cap ≤ step)
    (hm : L * step ≤ em / 10) (hv : 2 * B * (L * step) ≤ ev / 50)
    (hbudget :
      let cap := (98 / 100 : ℝ) ^ (2001 + first * p)
      let scale := L * ((p : ℝ) * step)
      100 * divisionCycleDirectionError B cap (em + scale) (ev + 2 * B * scale) ≤ (1 - q) * radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      v ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ L * dist w v)
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + (p : ℝ) * step),
      dist (divisionCycleWeightedTarget p batch effective w) center ≤ q * dist w center) :
    (∀ t ≥ first * p, (s t).weights ∈ Metric.closedBall center (radius + (p : ℝ) * step)) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) := by
  let w (t : ℕ) := (s t).weights
  let U := Metric.closedBall center (radius + (p : ℝ) * step)
  let F := divisionCycleWeightedTarget p batch effective
  let M := ∑ r ∈ range p, effective r
  let a := divisionCycleBlockGain initial M
  let A (n : ℕ) : Weights 8 16 4 := fun i => -100 *
    ((∑ r ∈ range p, effective r * divisionNativeDirection (s (n * p + r)) (n * p + r) i) / M)
  let cap := (98 / 100 : ℝ) ^ (2001 + first * p)
  let scale := L * ((p : ℝ) * step)
  let E := divisionCycleDirectionError B cap (em + scale) (ev + 2 * B * scale)
  let rcap := divisionDecayScale initial effective (first * p + 1) * M
  let C := max ‖w (first * p)‖ (170 : ℝ) / 100 + 17 / 10
  have hM : 0 < M := sum_pos (fun r _ => hepos r) (nonempty_range_iff.mpr hp.ne')
  have hC : 0 ≤ C := by
    have hmax : 0 ≤ max ‖w (first * p)‖ (170 : ℝ) := (norm_nonneg _).trans (le_max_left _ _)
    dsimp only [C]
    positivity
  have hcap : cap < 1 := pow_lt_one₀ (by norm_num) (by norm_num) (by omega)
  have hrate_le (t : ℕ) (ht : first * p ≤ t) :
      divisionNativeRate initial effective t ≤ rcap :=
    divisionNativeRate_periodic_le_from hi hp herate (fun k => (hepos k).le) ht
  have hlegal (t : ℕ) (ht : first * p ≤ t) :
      0 ≤ divisionNativeRate initial effective t ∧ divisionNativeRate initial effective t ≤ 1 :=
    ⟨(divisionNativeRate_pos_lt hi hepos t).1.le, (hrate_le t ht).trans hrate.1⟩
  have hmove (t : ℕ) (ht : first * p ≤ t) : dist (w t) (w (t + 1)) ≤ step :=
    (divisionContinuation_step_dist_le hpath (first * p) hlegal t ht).trans
      ((mul_le_mul_of_nonneg_left (hrate_le t ht) hC).trans hrate.2)
  have hindex (n : ℕ) (hn : first ≤ n) (r : ℕ) : first * p ≤ n * p + r :=
    (Nat.mul_le_mul_right p hn).trans (Nat.le_add_right _ _)
  have hblockMove (n : ℕ) (hn : first ≤ n) (r : ℕ) :
      dist (w (n * p + r)) (w (n * p + r + 1)) ≤ step :=
    hmove _ (hindex n hn r)
  have houter (n : ℕ) (hn : first ≤ n) (hbase : dist (w (n * p)) center ≤ radius) (r : ℕ) (hr : r ≤ p) :
      w (n * p + r) ∈ U := by
    have hspan := dist_add_le_of_cycle_steps w (n * p) p step (fun r _ => hblockMove n hn r) r hr
    have hcast : (r : ℝ) ≤ p := by exact_mod_cast hr
    apply Metric.mem_closedBall.mpr
    exact (dist_triangle _ (w (n * p)) _).trans
      (by simpa only [add_comm radius] using
        add_le_add (hspan.trans (mul_le_mul_of_nonneg_right hcast hstep₀)) hbase)
  have hboundaries (n : ℕ) (hn : first ≤ n) : dist (w (n * p)) center ≤ radius ∧
      DivisionCycleBuffersClose (s (n * p)) p batch (n * p) em ev := by
    induction n, hn using Nat.le_induction with
    | base => exact ⟨hstart, hbuffers⟩
    | succ n hn ih =>
      have hphaseCap (r : ℕ) : (98 / 100 : ℝ) ^ (2001 + (n * p + r)) ≤ cap :=
        pow_right_anti₀ (by norm_num) (by norm_num) (Nat.add_le_add_left (hindex n hn r) 2001)
      have h := divisionCycle_finite_block_tracking hpath hp hperiod n effective hepos
        (fun r _ => hbatch _ (hindex n hn r)) (houter n hn ih.1) hL₀ hstep₀ hB hL
        (fun r _ => hblockMove n hn r) (fun r _ => hphaseCap r) hcap hm hv ih.2
      have hE : 0 ≤ E := (abs_nonneg _).trans (h.2 (.inl (0, (0, 0))))
      have hnorm : ‖A n - F (w (n * p))‖ ≤ 100 * E := by
        apply (pi_norm_le_iff_of_nonneg (by positivity)).mpr
        intro i
        rw [Real.norm_eq_abs]
        change |(-100 : ℝ) * _ - (-100 : ℝ) * _| ≤ 100 * E
        rw [← mul_sub, abs_mul, show |(-100 : ℝ)| = 100 by norm_num]
        exact mul_le_mul_of_nonneg_left (h.2 i) (by norm_num)
      have hinner : A n ∈ Metric.closedBall center radius := by
        have hbase := houter n hn ih.1 0 (Nat.zero_le _)
        rw [Nat.add_zero] at hbase
        have hFn := (hcontract _ hbase).trans (mul_le_mul_of_nonneg_left ih.1 hq)
        apply Metric.mem_closedBall.mpr
        calc
          _ ≤ dist (A n) (F (w (n * p))) + dist (F (w (n * p))) center := dist_triangle _ _ _
          _ ≤ 100 * E + q * radius := by rw [dist_eq_norm]; exact add_le_add hnorm hFn
          _ ≤ radius := by
            change 100 * E ≤ (1 - q) * radius at hbudget
            linarith only [hbudget]
      have hmix : w ((n + 1) * p) = (1 - a n) • w (n * p) + a n • A n := by
        funext i
        exact divisionContinuation_periodic_rate_block hi hp herate hepos hpath n i
      have ha := (divisionCycleBlockGain_bounds hi hM).1 n
      have hin : w ((n + 1) * p) ∈ Metric.closedBall center radius := by
        rw [hmix]
        exact (convex_closedBall center radius) (Metric.mem_closedBall.mpr ih.1) hinner
          (sub_nonneg.mpr ha.2) ha.1 (sub_add_cancel 1 (a n))
      exact ⟨hin, by simpa only [Nat.add_mul, one_mul] using h.1⟩
  have htail (t : ℕ) (ht : first * p ≤ t) : w t ∈ U := by
    have hn : first ≤ t / p := (Nat.le_div_iff_mul_le hp).mpr ht
    have h := houter (t / p) hn (hboundaries _ hn).1 (t % p) (Nat.mod_lt _ hp).le
    rwa [Nat.mul_comm (t / p), Nat.add_comm, Nat.mod_add_div] at h
  exact ⟨htail, divisionContinuation_tendsto_of_weighted_cycle_contraction hi hepos hpath
    (eventually_atTop.mpr ⟨first * p, htail⟩) hp herate batch hperiod
    (eventually_atTop.mpr ⟨first * p, hbatch⟩) B L hB hL center hq hq' hcontract⟩

end Transformer.Rotate90.CapriMicro
