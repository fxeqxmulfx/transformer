module

public import Transformer.Rotate90.CapriMicro.DivisionCycleTracking

/-!
# Cycle averages at the start of each block

Source: `review/flat_spectrum.md`, *Tracking the periodic AdamW direction at moving weights*.
The exact period mean of the moving native updates approaches the
frozen period mean at the weights at the start of that period.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.AdamW Filter Finset
open scoped Topology

/-- The frozen adaptive direction repeats with the underlying batch cycle. -/
theorem divisionFrozenCycleDirection_periodic (w : Weights 8 16 4) (p : ℕ) (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p) (i : Coordinate 8 16 4) :
    Function.Periodic (divisionFrozenCycleDirection w p batch i) p := by
  let g (t : ℕ) := divisionBatchGradient CapriMini.epsilon w (batch t) i
  have hg : Function.Periodic g p :=
    hperiod.comp (fun b => divisionBatchGradient CapriMini.epsilon w b i)
  have hg' : Function.Periodic (fun t => g t ^ 2) p := fun t => congrArg (fun x : ℝ => x ^ 2) (hg t)
  have hm := periodicMoment_periodic (9 / 10) p g hp (by norm_num) (by norm_num) hg
  have hv := periodicMoment_periodic (98 / 100) p _ hp (by norm_num) (by norm_num) hg'
  intro t
  change periodicMoment (9 / 10) p g (t + p + 1) / (Real.sqrt
    (periodicMoment (98 / 100) p (fun k => g k ^ 2) (t + p + 1)) + 1 / 100000000) = _
  rw [add_right_comm t p 1, hm (t + 1), hv (t + 1)]
  rfl

private theorem cycle_direction_difference_bound {p : ℕ} (hp : 0 < p)
    (batch : ℕ → List (Fin 9312)) (i : Coordinate 8 16 4) (w v : Weights 8 16 4)
    {B changeBound : ℝ}
    (hw : ∀ k, |divisionBatchGradient CapriMini.epsilon w (batch k) i| ≤ B)
    (hv : ∀ k, |divisionBatchGradient CapriMini.epsilon v (batch k) i| ≤ B)
    (hL : ∀ k, |divisionBatchGradient CapriMini.epsilon w (batch k) i -
      divisionBatchGradient CapriMini.epsilon v (batch k) i| ≤ changeBound)
    (r : ℕ) :
    let epsilon : ℝ := 1 / 100000000
    |divisionFrozenCycleDirection w p batch i r - divisionFrozenCycleDirection v p batch i r| ≤
      changeBound / epsilon + B * Real.sqrt (2 * B * changeBound) / epsilon ^ 2 := by
  let g (u : Weights 8 16 4) (t : ℕ) := divisionBatchGradient CapriMini.epsilon u (batch t) i
  let q (u : Weights 8 16 4) (t : ℕ) := g u t ^ 2
  let M (u : Weights 8 16 4) := periodicMoment (9 / 10) p (g u) (r + 1)
  let V (u : Weights 8 16 4) := periodicMoment (98 / 100) p (q u) (r + 1)
  have hm : |M w - M v| ≤ changeBound :=
    abs_periodicMoment_sub_le (g w) (g v) hp (by norm_num) (by norm_num) hL (r + 1)
  have hB : 0 ≤ B := (abs_nonneg _).trans (hv 0)
  have hvar : |V w - V v| ≤ 2 * B * changeBound := by
    apply abs_periodicMoment_sub_le (q w) (q v) hp (by norm_num) (by norm_num) _ (r + 1)
    intro k
    exact (abs_sq_sub_le_of_bounds (hw k) (hv k)).trans (by
      exact mul_le_mul_of_nonneg_left (hL k) (by positivity))
  have hmw : |M v| ≤ B := abs_periodicMoment_le (g v) hp (by norm_num) (by norm_num) hv (r + 1)
  have hpos (u : Weights 8 16 4) : 0 ≤ V u :=
    periodicMoment_sq_nonneg (g u) hp (by norm_num) (by norm_num) (r + 1)
  have h := abs_normalized_direction_sub_le (m := M w) (by norm_num : (0 : ℝ) < 1 / 100000000) (hpos w) (hpos v) hmw
  exact h.trans (add_le_add (div_le_div_of_nonneg_right hm (by norm_num))
    (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hvar) hB) (by positivity)))

theorem tendsto_stepSpan {X : Type*} [PseudoMetricSpace X] {w : ℕ → X}
    (h : Tendsto (fun t => dist (w t) (w (t + 1))) atTop (𝓝 0)) (r : ℕ) :
    Tendsto (fun t => dist (w t) (w (t + r))) atTop (𝓝 0) := by
  induction r with
  | zero => simpa only [Nat.add_zero, dist_self] using (tendsto_const_nhds (x := (0 : ℝ)))
  | succ r hr =>
    have he := (tendsto_add_atTop_iff_nat r).mpr h
    have hsum : Tendsto (fun t => dist (w t) (w (t + r)) + dist (w (t + r)) (w (t + r + 1)))
        atTop (𝓝 0) := by
      simpa only [zero_add] using hr.add he
    apply squeeze_zero (fun _ => dist_nonneg) _ hsum
    intro t
    rw [← Nat.add_assoc]
    exact dist_triangle _ _ _

/-- A weighted sum of native directions in a whole period tracks the
same combination of frozen directions at the starting weights. -/
theorem divisionContinuation_cycle_weighted_average_tracks_from_of_modulus {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (hpos : ∀ t, 0 ≤ rate t) (hrate : Tendsto rate atTop (𝓝 0))
    {U : Set (Weights 8 16 4)} (hU : ∀ᶠ t in atTop, (s t).weights ∈ U)
    {p : ℕ} (hp : 0 < p) (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (i : Coordinate 8 16 4) (B : ℝ) (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus)
    (hB : ∀ t w, w ∈ U → |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ t w v, w ∈ U → v ∈ U →
      |divisionBatchGradient CapriMini.epsilon w (batch t) i -
        divisionBatchGradient CapriMini.epsilon v (batch t) i| ≤ modulus (dist w v))
    (anchor : ℕ) (coeff : ℕ → ℝ) (total : ℝ) :
    Tendsto (fun n =>
      (∑ r ∈ range p, coeff r * divisionNativeDirection (s (anchor + n * p + r)) (anchor + n * p + r) i) / total -
      (∑ r ∈ range p, coeff r * divisionFrozenCycleDirection (s (anchor + n * p)).weights p batch i (anchor + r)) / total)
      atTop (𝓝 0) := by
  let w (t : ℕ) := (s t).weights
  let d (t : ℕ) := divisionNativeDirection (s t) t i
  let F (v : Weights 8 16 4) := divisionFrozenCycleDirection v p batch i
  have htrack := divisionContinuation_direction_tracks_cycle_of_modulus hpath hpos hrate hU hp batch hbatch i B modulus hmod hB hL
  have hmove := divisionContinuation_step_dist_tendsto hpath hpos hrate
  have hsubseq : Tendsto (fun n : ℕ => anchor + n * p) atTop atTop :=
    tendsto_atTop_mono (fun n => Nat.le_add_left (n * p) anchor) (tendsto_id.atTop_mul_const' hp)
  have hphase (r : ℕ) : Tendsto (fun n => d (anchor + n * p + r) - F (w (anchor + n * p)) (anchor + r)) atTop (𝓝 0) := by
    have hclock : Tendsto (fun n : ℕ => anchor + n * p + r) atTop atTop :=
      tendsto_atTop_mono (fun _ => Nat.le_add_right _ _) hsubseq
    have htrack' : Tendsto (fun n => d (anchor + n * p + r) - F (w (anchor + n * p + r)) (anchor + r)) atTop (𝓝 0) := by
      have h := htrack.comp hclock
      change Tendsto (fun n => d (anchor + n * p + r) - F (w (anchor + n * p + r)) (anchor + n * p + r)) atTop (𝓝 0) at h
      apply h.congr
      intro n
      have he : F (w (anchor + n * p + r)) (anchor + r + n * p) =
          F (w (anchor + n * p + r)) (anchor + r) :=
        (divisionFrozenCycleDirection_periodic (w (anchor + n * p + r)) p hp hperiod i).nat_mul n (anchor + r)
      rw [add_right_comm anchor r (n * p)] at he
      rw [show F (w (anchor + n * p + r)) (anchor + n * p + r) = F (w (anchor + n * p + r)) (anchor + r) from he]
    have hdist : Tendsto (fun n => dist (w (anchor + n * p + r)) (w (anchor + n * p))) atTop (𝓝 0) := by
      exact ((tendsto_stepSpan hmove r).comp hsubseq).congr (fun _ => dist_comm _ _)
    have hvariation := hmod.tendsto_zero.comp hdist
    have hpatch : Tendsto (fun n => F (w (anchor + n * p + r)) (anchor + r) - F (w (anchor + n * p)) (anchor + r)) atTop (𝓝 0) := by
      apply tendsto_zero_iff_norm_tendsto_zero.mpr
      let eps : ℝ := 1 / 100000000
      refine squeeze_zero' (g := fun n => modulus (dist (w (anchor + n * p + r)) (w (anchor + n * p))) / eps +
        B * Real.sqrt (2 * B * modulus (dist (w (anchor + n * p + r)) (w (anchor + n * p)))) / eps ^ 2)
        (Eventually.of_forall fun _ => norm_nonneg _) ?_ ?_
      · filter_upwards [hclock.eventually hU, hsubseq.eventually hU] with n hn hn'
        rw [Real.norm_eq_abs]
        exact cycle_direction_difference_bound hp batch i _ _
          (fun k => hB k _ hn) (fun k => hB k _ hn') (fun k => hL k _ _ hn hn') (anchor + r)
      · simpa only [Function.comp_apply, mul_zero, Real.sqrt_zero, zero_div, add_zero] using
          (hvariation.div_const eps).add (((hvariation.const_mul (2 * B)).sqrt.const_mul B).div_const (eps ^ 2))
    simpa only [zero_add, sub_add_sub_cancel] using htrack'.add hpatch
  have hweighted (r : ℕ) : Tendsto (fun n => coeff r * (d (anchor + n * p + r) - F (w (anchor + n * p)) (anchor + r)))
      atTop (𝓝 0) := by
    simpa only [mul_zero] using (hphase r).const_mul (coeff r)
  have hmean := (tendsto_finsetSum (range p) (fun r _ => hweighted r)).div_const total
  simpa only [mul_sub, sum_sub_distrib, sum_const_zero, zero_div, sub_div] using hmean

/-- Weighted tracking with a linear gradient modulus. -/
theorem divisionContinuation_cycle_weighted_average_tracks_from {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (hpos : ∀ t, 0 ≤ rate t) (hrate : Tendsto rate atTop (𝓝 0))
    {U : Set (Weights 8 16 4)} (hU : ∀ᶠ t in atTop, (s t).weights ∈ U)
    {p : ℕ} (hp : 0 < p) (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (i : Coordinate 8 16 4) (B L : ℝ)
    (hB : ∀ t w, w ∈ U → |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ t w v, w ∈ U → v ∈ U →
      |divisionBatchGradient CapriMini.epsilon w (batch t) i -
        divisionBatchGradient CapriMini.epsilon v (batch t) i| ≤ L * dist w v)
    (anchor : ℕ) (coeff : ℕ → ℝ) (total : ℝ) :
    Tendsto (fun n =>
      (∑ r ∈ range p, coeff r * divisionNativeDirection (s (anchor + n * p + r)) (anchor + n * p + r) i) / total -
      (∑ r ∈ range p, coeff r * divisionFrozenCycleDirection (s (anchor + n * p)).weights p batch i (anchor + r)) / total)
      atTop (𝓝 0) := by

  apply divisionContinuation_cycle_weighted_average_tracks_from_of_modulus hpath hpos hrate hU hp batch
    hperiod hbatch i B (fun d => max 0 L * d) (IsDivisionCycleModulus.linear (le_max_left _ _))
    hB ?_ anchor coeff total
  exact fun t w v hw hv => (hL t w v hw hv).trans
    (mul_le_mul_of_nonneg_right (le_max_right _ _) dist_nonneg)

/-- Weighted tracking at the original phase origin. -/
theorem divisionContinuation_cycle_weighted_average_tracks {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (hpos : ∀ t, 0 ≤ rate t) (hrate : Tendsto rate atTop (𝓝 0))
    {U : Set (Weights 8 16 4)} (hU : ∀ᶠ t in atTop, (s t).weights ∈ U)
    {p : ℕ} (hp : 0 < p) (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (i : Coordinate 8 16 4) (B L : ℝ)
    (hB : ∀ t w, w ∈ U → |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ t w v, w ∈ U → v ∈ U →
      |divisionBatchGradient CapriMini.epsilon w (batch t) i -
        divisionBatchGradient CapriMini.epsilon v (batch t) i| ≤ L * dist w v)
    (coeff : ℕ → ℝ) (total : ℝ) :
    Tendsto (fun n =>
      (∑ r ∈ range p, coeff r * divisionNativeDirection (s (n * p + r)) (n * p + r) i) / total -
      (∑ r ∈ range p, coeff r * divisionFrozenCycleDirection (s (n * p)).weights p batch i r) / total)
      atTop (𝓝 0) := by

  simpa only [Nat.zero_add] using divisionContinuation_cycle_weighted_average_tracks_from hpath hpos
    hrate hU hp batch hperiod hbatch i B L hB hL 0 coeff total

/-- The unweighted mean is the weighted result with equal coefficients. -/
theorem divisionContinuation_cycle_average_tracks {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (hpos : ∀ t, 0 ≤ rate t) (hrate : Tendsto rate atTop (𝓝 0))
    {U : Set (Weights 8 16 4)} (hU : ∀ᶠ t in atTop, (s t).weights ∈ U)
    {p : ℕ} (hp : 0 < p) (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (i : Coordinate 8 16 4) (B L : ℝ)
    (hB : ∀ t w, w ∈ U → |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ t w v, w ∈ U → v ∈ U →
      |divisionBatchGradient CapriMini.epsilon w (batch t) i -
        divisionBatchGradient CapriMini.epsilon v (batch t) i| ≤ L * dist w v) :
    Tendsto (fun n =>
      (∑ r ∈ range p, divisionNativeDirection (s (n * p + r)) (n * p + r) i) / p -
      (∑ r ∈ range p, divisionFrozenCycleDirection (s (n * p)).weights p batch i r) / p) atTop (𝓝 0) := by
  simpa only [one_mul] using divisionContinuation_cycle_weighted_average_tracks hpath hpos hrate
    hU hp batch hperiod hbatch i B L hB hL (fun _ => 1) (p : ℝ)

end Transformer.Rotate90.CapriMicro
