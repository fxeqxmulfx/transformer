module

public import Transformer.Rotate90.CapriMicro.DivisionCycleModulusAttraction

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

/-- Weighted-cycle attraction with a linear gradient modulus. -/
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
  apply divisionContinuation_tendsto_of_weighted_cycle_contraction_from_of_modulus hi hepos hpath
    anchor htail hpos hU hp herate batch hperiod hbatch B (fun d => max 0 L * d)
    (IsDivisionCycleModulus.linear (le_max_left _ _)) hB ?_ wStar hq hq' hcontract
  exact fun i t w v hw hv => (hL i t w v hw hv).trans
    (mul_le_mul_of_nonneg_right (le_max_right _ _) dist_nonneg)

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
