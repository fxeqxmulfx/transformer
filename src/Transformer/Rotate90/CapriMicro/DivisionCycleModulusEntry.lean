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
      have hinner : A n ∈ Metric.closedBall center radius := by
        have hbase := houter n ih.1 0 (Nat.zero_le _)
        rw [Nat.add_zero] at hbase
        have hFn := (hcontract _ hbase).trans (mul_le_mul_of_nonneg_left ih.1 hq)
        apply Metric.mem_closedBall.mpr
        calc
          _ ≤ dist (A n) (F (w (anchor + n * p))) + dist (F (w (anchor + n * p))) center := dist_triangle _ _ _
          _ ≤ 100 * E + q * radius := by rw [dist_eq_norm]; exact add_le_add hnorm hFn
          _ ≤ radius := by
            change 100 * E ≤ (1 - q) * radius at hbudget
            linarith only [hbudget]
      have hmix : w (anchor + (n + 1) * p) = (1 - a n) • w (anchor + n * p) + a n • A n := by
        funext i
        simpa only [w, a, A, M, Pi.smul_apply, smul_eq_mul, Pi.add_apply, Nat.add_assoc] using
          divisionContinuation_periodic_rate_block_from hi hp herate hepos hpath anchor htailRate n i
      have ha := (divisionCycleBlockGain_bounds hi hM).1 n
      have hin : w (anchor + (n + 1) * p) ∈ Metric.closedBall center radius := by
        rw [hmix]
        exact (convex_closedBall center radius) (Metric.mem_closedBall.mpr ih.1) hinner
          (sub_nonneg.mpr ha.2) ha.1 (sub_add_cancel 1 (a n))
      exact ⟨hin, by simpa only [Nat.add_mul, one_mul, Nat.add_assoc] using h.1⟩
  have htail (t : ℕ) (ht : anchor ≤ t) : w t ∈ U := by
    let k := t - anchor
    have h := houter (k / p) (hboundaries _).1 (k % p) (Nat.mod_lt _ hp).le
    have he : anchor + k / p * p + k % p = t := by
      rw [Nat.add_assoc, Nat.mul_comm (k / p), Nat.add_comm (p * (k / p)), Nat.mod_add_div]
      exact Nat.add_sub_of_le ht
    rwa [he] at h
  exact ⟨htail, divisionContinuation_tendsto_of_weighted_cycle_contraction_from_of_modulus hi hepos hpath anchor
    htailRate hpos (eventually_atTop.mpr ⟨anchor, htail⟩) hp herate batch hperiod
    (eventually_atTop.mpr ⟨anchor, hbatch⟩) B modulus hmod hB hL center hq hq' hcontract⟩

/-- A strict entry budget allows some positive step bound. -/
theorem divisionCycle_exists_small_entry_step (p : ℕ) (B cap : ℝ)
    (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) {em ev padding budget : ℝ}
    (hem : 0 < em) (hev : 0 < ev) (hpadding : 0 < padding)
    (hbudget : 100 * divisionCycleDirectionError B cap em ev < budget) :
    ∃ step : ℝ, 0 < step ∧ (p : ℝ) * step ≤ padding ∧
      modulus step ≤ em / 10 ∧ 2 * B * (modulus step) ≤ ev / 50 ∧
      100 * divisionCycleDirectionError B cap (em + modulus ((p : ℝ) * step))
        (ev + 2 * B * (modulus ((p : ℝ) * step))) ≤ budget := by
  let error (d : ℝ) := 100 * divisionCycleDirectionError B cap (em + modulus ((p : ℝ) * d))
    (ev + 2 * B * (modulus ((p : ℝ) * d)))
  have hm : ContinuousAt (fun d : ℝ => modulus ((p : ℝ) * d)) 0 := by
    have hm₀ : ContinuousAt modulus ((p : ℝ) * 0) := by
      rw [mul_zero]
      exact hmod.continuousAt_zero
    exact hm₀.comp (by fun_prop : ContinuousAt (fun d : ℝ => (p : ℝ) * d) 0)
  have herror : ContinuousAt error 0 := by
    have hmean : ContinuousAt (fun d : ℝ =>
        (em + modulus ((p : ℝ) * d) + cap * B) / (1 - cap)) 0 :=
      ((continuousAt_const.add hm).add continuousAt_const).div_const _
    have hvariance : ContinuousAt (fun d : ℝ =>
        (ev + 2 * B * modulus ((p : ℝ) * d) + cap * B ^ 2) / (1 - cap)) 0 :=
      ((continuousAt_const.add (hm.const_mul (2 * B))).add continuousAt_const).div_const _
    have hroot := Real.continuous_sqrt.continuousAt.comp hvariance
    exact (((hmean.add (hroot.const_mul (17 / 10 : ℝ))).div_const (1 / 100000000)).const_mul 100)
  have h0 : error 0 < budget := by simpa only [error, mul_zero, hmod.value_zero, add_zero] using hbudget
  have hlinear (k limit : ℝ) (hlimit : 0 < limit) : ∀ᶠ d : ℝ in 𝓝 0, k * d < limit := by
    have hc : ContinuousAt (fun d : ℝ => k * d) 0 := by fun_prop
    have hzero : k * (0 : ℝ) < limit := by rwa [mul_zero]
    exact hc.eventually_lt continuousAt_const hzero
  have h₁ := hlinear (p : ℝ) padding hpadding
  have h₂ : ∀ᶠ d : ℝ in 𝓝 0, modulus d < em / 10 :=
    hmod.continuousAt_zero.eventually_lt continuousAt_const
      (by rw [hmod.value_zero]; positivity)
  have h₃ : ∀ᶠ d : ℝ in 𝓝 0, 2 * B * modulus d < ev / 50 := by
    have hc : ContinuousAt (fun d : ℝ => 2 * B * modulus d) 0 :=
      hmod.continuousAt_zero.const_mul (2 * B)
    exact hc.eventually_lt continuousAt_const (by rw [hmod.value_zero, mul_zero]; positivity)
  have h : ∀ᶠ d : ℝ in 𝓝 0, (p : ℝ) * d < padding ∧ modulus d < em / 10 ∧
      2 * B * (modulus d) < ev / 50 ∧ error d < budget :=
    h₁.and (h₂.and (h₃.and (herror.eventually_lt continuousAt_const h0)))
  obtain ⟨ε, hε, hnear⟩ := Metric.eventually_nhds_iff.mp h
  have hε' : 0 < ε / 2 := by positivity
  have hd : dist (ε / 2) 0 < ε := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hε']
    linarith only [hε]
  obtain ⟨hpad, hm, hv, herr⟩ := hnear hd
  exact ⟨ε / 2, hε', hpad.le, hm.le, hv.le, herr.le⟩

end Transformer.Rotate90.CapriMicro
