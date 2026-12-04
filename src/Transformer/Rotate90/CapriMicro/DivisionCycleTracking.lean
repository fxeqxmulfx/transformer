module

public import Transformer.Rotate90.CapriMicro.DivisionCycleHistory

/-!
# Native directions track the frozen periodic field at moving weights

Source: `review/flat_spectrum.md`, *Tracking the periodic AdamW direction at moving weights*.
When the tail stays in a region with bounded Lipschitz batch gradients,
positive vanishing rates let the actual two moment buffers track the
periodic reference at the current weights. A weight limit is unnecessary.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.AdamW Filter
open scoped Topology

/-- Squaring a bounded batch gradient multiplies its difference bound by at most twice its bound. -/
theorem abs_sq_sub_le_of_bounds {B a b : ℝ} (ha : |a| ≤ B) (hb : |b| ≤ B) :
    |a ^ 2 - b ^ 2| ≤ 2 * B * |a - b| := by
  rw [show a ^ 2 - b ^ 2 = (a + b) * (a - b) by ring, abs_mul]
  exact mul_le_mul_of_nonneg_right ((abs_add_le _ _).trans (by linarith only [ha, hb])) (abs_nonneg _)

/-- Along an exact positive-rate continuation contained eventually in
a region with bounded Lipschitz batch gradients, the adaptive direction
approaches the periodic direction evaluated at the moving weights.
The batches come from the exact seed's sampler. -/
theorem divisionContinuation_direction_tracks_cycle_of_modulus {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (hpos : ∀ t, 0 ≤ rate t) (hrate : Tendsto rate atTop (𝓝 0))
    {U : Set (Weights 8 16 4)} (hU : ∀ᶠ t in atTop, (s t).weights ∈ U)
    {period : ℕ} (hp : 0 < period) (batch : ℕ → List (Fin 9312))
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (i : Coordinate 8 16 4) (B : ℝ) (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus)
    (hB : ∀ t w, w ∈ U → |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ t w v, w ∈ U → v ∈ U →
      |divisionBatchGradient CapriMini.epsilon w (batch t) i -
        divisionBatchGradient CapriMini.epsilon v (batch t) i| ≤ modulus (dist w v)) :
    Tendsto (fun t => divisionNativeDirection (s t) t i -
      divisionFrozenCycleDirection (s t).weights period batch i t) atTop (𝓝 0) := by
  let w (t : ℕ) := (s t).weights
  let x (t : ℕ) := (s t).optimizer i
  let g (v : Weights 8 16 4) (t : ℕ) := divisionBatchGradient CapriMini.epsilon v (batch t) i
  let G (v : Weights 8 16 4) (t : ℕ) := g v t ^ 2
  have hmove := divisionContinuation_step_dist_tendsto hpath hpos hrate
  have hmRec : ∀ᶠ t in atTop, (x (t + 1)).moment =
      (9 / 10) * (x t).moment + (1 - 9 / 10) * g (w t) t := by
    filter_upwards [hbatch] with t ht
    have he := congrArg ScalarState.moment (divisionContinuation_optimizer hpath t i)
    simpa only [scalarNativeStep, divisionContinuationGradient, ht, x, g, w] using he
  have hvRec : ∀ᶠ t in atTop, (x (t + 1)).variance =
      (98 / 100) * (x t).variance + (1 - 98 / 100) * G (w t) t := by
    filter_upwards [hbatch] with t ht
    have he := congrArg ScalarState.variance (divisionContinuation_optimizer hpath t i)
    simpa only [scalarNativeStep, divisionContinuationGradient, ht, x, G, g, w] using he
  have hU' : ∀ᶠ t in atTop, w (t + 1) ∈ U := (tendsto_add_atTop_nat 1).eventually hU
  have hLip : ∀ᶠ t in atTop, ∀ k, |g (w t) k - g (w (t + 1)) k| ≤ modulus (dist (w t) (w (t + 1))) := by
    filter_upwards [hU, hU'] with t ht ht'
    exact fun k => hL k _ _ ht ht'
  have hLipSq : ∀ᶠ t in atTop, ∀ k, |G (w t) k - G (w (t + 1)) k| ≤ 2 * B * modulus (dist (w t) (w (t + 1))) := by
    filter_upwards [hU, hU', hLip] with t ht ht' hlt
    intro k
    have hBn : 0 ≤ B := (abs_nonneg _).trans (hB k _ ht)
    exact (abs_sq_sub_le_of_bounds (hB k _ ht) (hB k _ ht')).trans (by
      exact mul_le_mul_of_nonneg_left (hlt k) (by positivity))
  have hshift := hmod.tendsto_zero.comp hmove
  have hshiftSq : Tendsto (fun t => 2 * B * modulus (dist (w t) (w (t + 1)))) atTop (𝓝 0) := by
    simpa only [Function.comp_apply, mul_zero] using hshift.const_mul (2 * B)
  have hm := periodicMoment_moving_tendsto_of_input_bounds w g (fun t => (x t).moment) _
    hp (by norm_num) (by norm_num) hshift hLip hmRec
  have hv := periodicMoment_moving_tendsto_of_input_bounds w G (fun t => (x t).variance) _
    hp (by norm_num) (by norm_num) hshiftSq hLipSq hvRec
  have hclock : Tendsto (fun t => (x (t + 1)).clock) atTop atTop := by
    apply (tendsto_add_atTop_nat 2001).congr
    intro t
    rw [show (x (t + 1)).clock = 2000 + (t + 1) from divisionContinuation_clock_eq hpath i (t + 1)]
    omega
  have hmB : ∀ᶠ t in atTop, |periodicMoment (9 / 10) period (g (w t)) (t + 1)| ≤ B := by
    filter_upwards [hU] with t ht
    exact abs_periodicMoment_le _ hp (by norm_num) (by norm_num) (fun k => hB k _ ht) _
  have hvB : ∀ᶠ t in atTop, |periodicMoment (98 / 100) period (G (w t)) (t + 1)| ≤ B ^ 2 := by
    filter_upwards [hU] with t ht
    apply abs_periodicMoment_le _ hp (by norm_num) (by norm_num) _ _
    intro k
    have h := hB k _ ht
    change |g (w t) k ^ 2| ≤ B ^ 2
    rw [abs_of_nonneg (sq_nonneg _), ← sq_abs (g (w t) k)]
    exact pow_le_pow_left₀ (abs_nonneg _) h 2
  have hm' := bias_corrected_tracking (beta := 9 / 10) (by norm_num) (by norm_num) hclock hmB hm
  have hv' := bias_corrected_tracking (beta := 98 / 100) (by norm_num) (by norm_num) hclock hvB hv
  have hnonneg : ∀ᶠ t in atTop, 0 ≤ (x (t + 1)).variance / (1 - (98 / 100 : ℝ) ^ (x (t + 1)).clock) :=
    Eventually.of_forall fun t => div_nonneg (divisionContinuation_variance_nonneg hpath i (t + 1))
      (sub_nonneg.mpr (pow_le_one₀ (by norm_num) (by norm_num)))
  have href : ∀ᶠ t in atTop, 0 ≤ periodicMoment (98 / 100) period (G (w t)) (t + 1) :=
    Eventually.of_forall fun t => periodicMoment_sq_nonneg (g (w t))
    hp (by norm_num : (0 : ℝ) ≤ 98 / 100) (by norm_num) (t + 1)
  have hdir := normalized_direction_tracking (by norm_num : (0 : ℝ) < 1 / 100000000)
    hnonneg href hmB hm' hv'
  apply hdir.congr
  intro t
  change _ - divisionFrozenCycleDirection (w t) period batch i t =
    divisionNativeDirection (s t) t i - _
  have he : x (t + 1) = _ := divisionContinuation_optimizer hpath t i
  rw [he]
  rfl

/-- Linear gradient control is the Lipschitz specialization. -/
theorem divisionContinuation_direction_tracks_cycle {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (hpos : ∀ t, 0 ≤ rate t) (hrate : Tendsto rate atTop (𝓝 0))
    {U : Set (Weights 8 16 4)} (hU : ∀ᶠ t in atTop, (s t).weights ∈ U)
    {period : ℕ} (hp : 0 < period) (batch : ℕ → List (Fin 9312))
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (i : Coordinate 8 16 4) (B L : ℝ)
    (hB : ∀ t w, w ∈ U → |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ t w v, w ∈ U → v ∈ U →
      |divisionBatchGradient CapriMini.epsilon w (batch t) i -
        divisionBatchGradient CapriMini.epsilon v (batch t) i| ≤ L * dist w v) :
    Tendsto (fun t => divisionNativeDirection (s t) t i -
      divisionFrozenCycleDirection (s t).weights period batch i t) atTop (𝓝 0) := by

  apply divisionContinuation_direction_tracks_cycle_of_modulus hpath hpos hrate hU hp batch hbatch i B
    (fun d => max 0 L * d) (IsDivisionCycleModulus.linear (le_max_left _ _)) hB
  exact fun k w v hw hv => (hL k w v hw hv).trans
    (mul_le_mul_of_nonneg_right (le_max_right _ _) dist_nonneg)

/-- With native rate `100/(t+501)`, a block of updates has exactly
the same step coefficient on every adaptive direction in the block,
even though the individual native rates are unequal. -/
theorem divisionContinuation_harmonic_window {seed : UInt32} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation (divisionNativeRate 1 (fun _ => 1 / 5)) t seed = some (s t))
    (start count : ℕ) (i : Coordinate 8 16 4) :
    (((start + count : ℕ) : ℝ) + 500) * (s (start + count)).weights i =
      ((start : ℝ) + 500) * (s start).weights i -
        100 * ∑ r ∈ Finset.range count, divisionNativeDirection (s (start + r)) (start + r) i := by
  let d (t : ℕ) := divisionNativeDirection (s t) t i
  have hscaled (t : ℕ) : ((t : ℝ) + 500) * (s t).weights i =
      500 * (s 0).weights i - 100 * ∑ k ∈ Finset.range t, d k := by
    have ht := divisionAdamW_weight_eq_direction_sum zero_lt_one
      (fun _ => by norm_num : ∀ t, 0 ≤ (fun _ : ℕ => (1 / 5 : ℝ)) t) hpath t i
    simp only [divisionDecayScale, inv_one, div_one, Finset.sum_const, Finset.card_range,
      nsmul_eq_mul, ← Finset.mul_sum] at ht
    have hs : 1 + (t : ℝ) * (1 / 5 : ℝ) / 100 = ((t : ℝ) + 500) / 500 := by ring
    rw [hs] at ht
    rw [ht]
    have hp : (0 : ℝ) < (t : ℝ) + 500 := by positivity
    field_simp
    ring
  change _ = ((start : ℝ) + 500) * (s start).weights i -
    100 * ∑ r ∈ Finset.range count, d (start + r)
  rw [hscaled (start + count), hscaled start, Finset.sum_range_add]
  ring

example {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation (divisionNativeRate 1 (fun _ => 1 / 5)) t 11 = some (s t))
    (i : Coordinate 8 16 4) := divisionContinuation_harmonic_window hpath 0 10 i

end Transformer.Rotate90.CapriMicro
