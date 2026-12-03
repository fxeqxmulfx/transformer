module

public import Transformer.Rotate90.CapriMicro.DivisionCycleBlockTracking
public import Transformer.Rotate90.CapriMicro.DivisionCycleEntryBudget
public import Transformer.Rotate90.CapriMicro.DivisionCycleAttraction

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

open Filter Finset Grokking.AdamW
open scoped Topology

/-- A finite entry test on the native state implies residence and
convergence. The outer ball gives room for within-cycle motion, and
the inner ball and both raw buffer bounds are restored at each period
boundary. The rate cap and the bias power are derived from the schedule
and the original initialized clock. -/
theorem divisionContinuation_tendsto_of_averaged_step_entry
    {initial : ℝ} (hi : 0 < initial) {effective : ℕ → ℝ} (hepos : ∀ t, 0 < effective t)
    {seed : UInt32} {native : ℕ → ℝ} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation native t seed = some (s t))
    (anchor : ℕ) (htailRate : ∀ t, native (anchor + t) = divisionNativeRate initial effective t)
    (hpos : ∀ t, 0 ≤ native t)
    {p : ℕ} (hp : 0 < p) (herate : Function.Periodic effective p)
    (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : ∀ t ≥ anchor, (divisionContinuationSample (s t) t).2 = batch t)
    (center : Weights 8 16 4) {radius step B em ev q maxGain : ℝ}
    (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) (hstep₀ : 0 ≤ step) (hq : 0 ≤ q) (hq' : q < 1)
    (hstart : dist (s anchor).weights center ≤ radius)
    (hbuffers : DivisionCycleBuffersClose (s anchor) p batch anchor em ev)
    (hrate :
      let cap := divisionDecayScale initial effective 1 * ∑ r ∈ range p, effective r
      cap ≤ 1 ∧ (max ‖(s anchor).weights‖ (170 : ℝ) / 100 + 17 / 10) * cap ≤ step)
    (hm : modulus step ≤ em / 10) (hv : 2 * B * (modulus step) ≤ ev / 50)
    (hbudget :
      let cap := (98 / 100 : ℝ) ^ (2001 + anchor)
      let scale := modulus ((p : ℝ) * step)
      100 * divisionCycleDirectionError B cap (em + scale) (ev + 2 * B * scale) ≤ (1 - q) * radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      v ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ modulus (dist w v))
    (hsize : ∀ n, divisionCycleBlockGain initial (∑ r ∈ range p, effective r) n ≤ maxGain)
    (hcontract : AveragedStepContracts (divisionCycleWeightedTargetAt anchor p batch effective) center
      (Metric.closedBall center (radius + (p : ℝ) * step)) q maxGain) :
    (∀ t ≥ anchor, (s t).weights ∈ Metric.closedBall center (radius + (p : ℝ) * step)) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) := by
  let w (t : ℕ) := (s t).weights
  let U := Metric.closedBall center (radius + (p : ℝ) * step)
  let F := divisionCycleWeightedTargetAt anchor p batch effective
  let M := ∑ r ∈ range p, effective r
  let a := divisionCycleBlockGain initial M
  let A (n : ℕ) : Weights 8 16 4 := fun i => -100 *
    ((∑ r ∈ range p, effective r * divisionNativeDirection (s (anchor + n * p + r)) (anchor + n * p + r) i) / M)
  let cap := (98 / 100 : ℝ) ^ (2001 + anchor)
  let scale := modulus ((p : ℝ) * step)
  let E := divisionCycleDirectionError B cap (em + scale) (ev + 2 * B * scale)
  let rcap := divisionDecayScale initial effective 1 * M
  let C := max ‖w anchor‖ (170 : ℝ) / 100 + 17 / 10
  have hM : 0 < M := sum_pos (fun r _ => hepos r) (nonempty_range_iff.mpr hp.ne')
  have hC : 0 ≤ C := by
    have hmax : 0 ≤ max ‖w anchor‖ (170 : ℝ) := (norm_nonneg _).trans (le_max_left _ _)
    dsimp only [C]
    positivity
  have hcap : cap < 1 := pow_lt_one₀ (by norm_num) (by norm_num) (by omega)
  have hrate_le (t : ℕ) (ht : anchor ≤ t) :
      native t ≤ rcap := by
    have h := divisionNativeRate_periodic_le_from hi hp herate (fun k => (hepos k).le)
      (Nat.zero_le (t - anchor))
    rw [← htailRate, Nat.add_sub_of_le ht] at h
    exact h
  have hlegal (t : ℕ) (ht : anchor ≤ t) : 0 ≤ native t ∧ native t ≤ 1 :=
    ⟨hpos t, (hrate_le t ht).trans hrate.1⟩
  have hmove (t : ℕ) (ht : anchor ≤ t) : dist (w t) (w (t + 1)) ≤ step :=
    (divisionContinuation_step_dist_le hpath anchor hlegal t ht).trans
      ((mul_le_mul_of_nonneg_left (hrate_le t ht) hC).trans hrate.2)
  have hindex (n r : ℕ) : anchor ≤ anchor + n * p + r := by omega
  have hblockMove (n r : ℕ) :
      dist (w (anchor + n * p + r)) (w (anchor + n * p + r + 1)) ≤ step :=
    hmove _ (hindex n r)
  have houter (n : ℕ) (hbase : dist (w (anchor + n * p)) center ≤ radius) (r : ℕ) (hr : r ≤ p) :
      w (anchor + n * p + r) ∈ U := by
    have hspan := dist_add_le_of_cycle_steps w (anchor + n * p) p step (fun r _ => hblockMove n r) r hr
    have hcast : (r : ℝ) ≤ p := by exact_mod_cast hr
    apply Metric.mem_closedBall.mpr
    exact (dist_triangle _ (w (anchor + n * p)) _).trans
      (by simpa only [add_comm radius] using
        add_le_add (hspan.trans (mul_le_mul_of_nonneg_right hcast hstep₀)) hbase)
  have hboundaries (n : ℕ) : dist (w (anchor + n * p)) center ≤ radius ∧
      DivisionCycleBuffersClose (s (anchor + n * p)) p batch (anchor + n * p) em ev := by
    induction n with
    | zero => simpa only [Nat.zero_mul, Nat.add_zero] using And.intro hstart hbuffers
    | succ n ih =>
      have hphaseCap (r : ℕ) : (98 / 100 : ℝ) ^ (2001 + (anchor + n * p + r)) ≤ cap :=
        pow_right_anti₀ (by norm_num) (by norm_num) (Nat.add_le_add_left (hindex n r) 2001)
      have h := divisionCycle_finite_block_tracking_from_of_modulus hpath hp hperiod anchor n effective hepos
        (fun r _ => hbatch _ (hindex n r)) (houter n ih.1) modulus hmod hstep₀ hB hL
        (fun r _ => hblockMove n r) (fun r _ => hphaseCap r) hcap hm hv ih.2
      have hE : 0 ≤ E := (abs_nonneg _).trans (h.2 (.inl (0, (0, 0))))
      have hnorm : ‖A n - F (w (anchor + n * p))‖ ≤ 100 * E := by
        apply (pi_norm_le_iff_of_nonneg (by positivity)).mpr
        intro i
        rw [Real.norm_eq_abs]
        change |(-100 : ℝ) * _ - (-100 : ℝ) * _| ≤ 100 * E
        rw [← mul_sub, abs_mul, show |(-100 : ℝ)| = 100 by norm_num]
        exact mul_le_mul_of_nonneg_left (h.2 i) (by norm_num)
      have hmix : w (anchor + (n + 1) * p) = (1 - a n) • w (anchor + n * p) + a n • A n := by
        funext i
        simpa only [w, a, A, M, Pi.smul_apply, smul_eq_mul, Pi.add_apply, Nat.add_assoc] using
          divisionContinuation_periodic_rate_block_from hi hp herate hepos hpath anchor htailRate n i
      have ha := (divisionCycleBlockGain_bounds hi hM).1 n
      have hin : w (anchor + (n + 1) * p) ∈ Metric.closedBall center radius := by
        have hbase := houter n ih.1 0 (Nat.zero_le _)
        rw [Nat.add_zero] at hbase
        have hstep := hcontract.perturbed hbase ⟨ha.1, hsize n⟩ (A n)
        have hkeep : 0 ≤ 1 - a n * (1 - q) := sub_nonneg.mpr
          ((mul_le_of_le_one_right ha.1 (by linarith only [hq])).trans ha.2)
        rw [hmix]
        apply Metric.mem_closedBall.mpr
        calc
          _ ≤ (1 - a n * (1 - q)) * dist (w (anchor + n * p)) center +
              a n * ‖A n - F (w (anchor + n * p))‖ := hstep
          _ ≤ (1 - a n * (1 - q)) * radius + a n * (100 * E) :=
            add_le_add (mul_le_mul_of_nonneg_left ih.1 hkeep) (mul_le_mul_of_nonneg_left hnorm ha.1)
          _ ≤ radius := by
            have he : 100 * E ≤ (1 - q) * radius := hbudget
            have h := mul_le_mul_of_nonneg_left he ha.1
            nlinarith only [h]
      exact ⟨hin, by simpa only [Nat.add_mul, one_mul, Nat.add_assoc] using h.1⟩
  have htail (t : ℕ) (ht : anchor ≤ t) : w t ∈ U := by
    let k := t - anchor
    have h := houter (k / p) (hboundaries _).1 (k % p) (Nat.mod_lt _ hp).le
    have he : anchor + k / p * p + k % p = t := by
      rw [Nat.add_assoc, Nat.mul_comm (k / p), Nat.add_comm (p * (k / p)), Nat.mod_add_div]
      exact Nat.add_sub_of_le ht
    rwa [he] at h
  exact ⟨htail, divisionContinuation_tendsto_of_averaged_step_contraction hi hepos hpath anchor
    htailRate hpos (eventually_atTop.mpr ⟨anchor, htail⟩) hp herate batch hperiod
    (eventually_atTop.mpr ⟨anchor, hbatch⟩) B modulus hmod hB hL center hq hq' hsize hcontract⟩

/-- A contracting target gives the finite-entry criterion for all legal gains. -/
theorem divisionContinuation_tendsto_of_cycle_entry_from_of_modulus
    {initial : ℝ} (hi : 0 < initial) {effective : ℕ → ℝ} (hepos : ∀ t, 0 < effective t)
    {seed : UInt32} {native : ℕ → ℝ} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation native t seed = some (s t))
    (anchor : ℕ) (htailRate : ∀ t, native (anchor + t) = divisionNativeRate initial effective t)
    (hpos : ∀ t, 0 ≤ native t)
    {p : ℕ} (hp : 0 < p) (herate : Function.Periodic effective p)
    (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : ∀ t ≥ anchor, (divisionContinuationSample (s t) t).2 = batch t)
    (center : Weights 8 16 4) {radius step B em ev q : ℝ}
    (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) (hstep₀ : 0 ≤ step) (hq : 0 ≤ q) (hq' : q < 1)
    (hstart : dist (s anchor).weights center ≤ radius)
    (hbuffers : DivisionCycleBuffersClose (s anchor) p batch anchor em ev)
    (hrate :
      let cap := divisionDecayScale initial effective 1 * ∑ r ∈ range p, effective r
      cap ≤ 1 ∧ (max ‖(s anchor).weights‖ (170 : ℝ) / 100 + 17 / 10) * cap ≤ step)
    (hm : modulus step ≤ em / 10) (hv : 2 * B * (modulus step) ≤ ev / 50)
    (hbudget :
      let cap := (98 / 100 : ℝ) ^ (2001 + anchor)
      let scale := modulus ((p : ℝ) * step)
      100 * divisionCycleDirectionError B cap (em + scale) (ev + 2 * B * scale) ≤ (1 - q) * radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      v ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ modulus (dist w v))
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + (p : ℝ) * step),
      dist (divisionCycleWeightedTargetAt anchor p batch effective w) center ≤ q * dist w center) :
    (∀ t ≥ anchor, (s t).weights ∈ Metric.closedBall center (radius + (p : ℝ) * step)) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) := by
  have hM : 0 < ∑ r ∈ range p, effective r :=
    sum_pos (fun r _ => hepos r) (nonempty_range_iff.mpr hp.ne')
  exact divisionContinuation_tendsto_of_averaged_step_entry hi hepos hpath anchor htailRate hpos hp herate
    batch hperiod hbatch center modulus hmod hstep₀ hq hq' hstart hbuffers hrate hm hv hbudget hB hL
    (fun n => ((divisionCycleBlockGain_bounds hi hM).1 n).2) (AveragedStepContracts.of_target_bound hcontract)

end Transformer.Rotate90.CapriMicro
