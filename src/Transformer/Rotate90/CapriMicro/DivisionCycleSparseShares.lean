module

public import Transformer.Rotate90.CapriMicro.DivisionCycleFixedPoint
public import Transformer.Rotate90.CapriMicro.DivisionCycleJacobianContinuity
public import Transformer.Grokking.AdamW.AveragedStepMix

/-!
# Native continuations from sparse cycle phase shares

Source: `review/flat_spectrum.md`, *Keeping every phase rate positive*.
The selected phases can carry the contraction and balance estimates.
Mixing in a positive uniform share gives strictly positive periodic
effective rates on the exact sampler without resetting either buffer.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Grokking.AdamW
open scoped Topology

/-- The cycle target has a finite Lipschitz bound on a closed weight
ball whose recurring batch gradients have nonzero gates. -/
theorem divisionCycleWeightedTargetAt_exists_lipschitz
    {anchor p : ℕ} {batch : ℕ → List (Fin 9312)} {effective : ℕ → ℝ}
    (hp : 0 < p) (hperiod : Function.Periodic batch p) (candidate : Weights 8 16 4) (R : ℝ)
    (hgate : ∀ w ∈ Metric.closedBall candidate R, ∀ t < p, divisionBatchNonzeroPreactivations w (batch t)) :
    ∃ L ≥ 0, ∀ x ∈ Metric.closedBall candidate R, ∀ y ∈ Metric.closedBall candidate R,
      dist (divisionCycleWeightedTargetAt anchor p batch effective x)
        (divisionCycleWeightedTargetAt anchor p batch effective y) ≤ L * dist x y := by
  let D := divisionCycleNativeJacobian anchor p batch effective
  let U := Metric.closedBall candidate R
  have hc : ContinuousOn D U := fun w hw =>
    (continuousAt_divisionCycleNativeJacobian (anchor := anchor) (effective := effective)
      hp hperiod (hgate w hw)).continuousWithinAt
  obtain ⟨B, hB⟩ := (isCompact_closedBall candidate R).bddAbove_image hc.norm
  refine ⟨max 0 B, le_max_left _ _, fun x hx y hy => ?_⟩
  have hf (w : Weights 8 16 4) (hw : w ∈ U) :
      HasFDerivWithinAt (divisionCycleWeightedTargetAt anchor p batch effective) (D w) U w :=
    (hasFDerivAt_divisionCycleNativeJacobian (anchor := anchor) (effective := effective)
      hp hperiod (hgate w hw)).hasFDerivWithinAt
  have hb (w : Weights 8 16 4) (hw : w ∈ U) : ‖D w‖ ≤ max 0 B :=
    (hB (Set.mem_image_of_mem (fun w => ‖D w‖) hw)).trans (le_max_right _ _)
  simpa only [dist_eq_norm] using
    Convex.norm_image_sub_le_of_norm_hasFDerivWithin_le hf hb (convex_closedBall candidate R) hy hx

/-- Adding a positive uniform share to sparse shares of total one
gives a periodic, strictly positive rate profile. The new target is
exactly the same mixture of the two frozen targets. -/
theorem divisionCycleWeightedTargetAt_exists_positive_mix (anchor : ℕ) {p : ℕ} (hp : 0 < p)
    (batch : ℕ → List (Fin 9312)) (sparse : ℕ → ℝ)
    (hnonneg : ∀ r < p, 0 ≤ sparse r) (hsum : (∑ r ∈ range p, sparse r) = 1)
    {ε : ℝ} (he : ε ∈ Set.Ioo 0 1) :
    ∃ effective : ℕ → ℝ, Function.Periodic effective p ∧ (∀ t, 0 < effective t) ∧
      ∀ w, divisionCycleWeightedTargetAt anchor p batch effective w =
        (1 - ε) • divisionCycleWeightedTargetAt anchor p batch sparse w +
          ε • divisionCycleWeightedTargetAt anchor p batch (fun _ => (p : ℝ)⁻¹) w := by
  let uniform (_ : ℕ) : ℝ := (p : ℝ)⁻¹
  let effective (t : ℕ) := (1 - ε) * sparse (t % p) + ε * uniform t
  have hperiod (t : ℕ) : effective (t + p) = effective t := by
    dsimp only [effective, uniform]
    rw [Nat.add_mod_right]
  have hp' : 0 < (p : ℝ) := by exact_mod_cast hp
  have hpos (t : ℕ) : 0 < effective t :=
    add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr he.2.le) (hnonneg _ (Nat.mod_lt _ hp)))
      (mul_pos he.1 (inv_pos.mpr hp'))
  have heff (r : ℕ) (hr : r ∈ range p) :
      effective r = (1 - ε) * sparse r + ε * uniform r := by
    dsimp only [effective]
    rw [Nat.mod_eq_of_lt (mem_range.mp hr)]
  have hu : (∑ r ∈ range p, uniform r) = 1 := by
    simp only [uniform, sum_const, card_range, nsmul_eq_mul, mul_inv_cancel₀ hp'.ne']
  have hs : (∑ r ∈ range p, effective r) = 1 := by
    rw [sum_congr rfl heff, sum_add_distrib, ← mul_sum, ← mul_sum, hsum, hu, mul_one, mul_one, sub_add_cancel]
  refine ⟨effective, hperiod, hpos, fun w => ?_⟩
  funext i
  let d (r : ℕ) := divisionFrozenCycleDirection w p batch i (anchor + r)
  change (-100 : ℝ) * ((∑ r ∈ range p, effective r * d r) / _) =
    (1 - ε) * (-100 * ((∑ r ∈ range p, sparse r * d r) / _)) +
      ε * (-100 * ((∑ r ∈ range p, uniform r * d r) / _))
  rw [hs, hsum, hu, div_one, div_one, div_one]
  have hd : (∑ r ∈ range p, effective r * d r) =
      (∑ r ∈ range p, ((1 - ε) * (sparse r * d r) + ε * (uniform r * d r))) :=
    sum_congr rfl fun r hr => by rw [heff r hr]; ring
  rw [hd, sum_add_distrib, ← mul_sum, ← mul_sum]
  ring

/-- A sparse profile with strict balance clearance and pairwise
contraction admits a native positive-rate realization. A uniform
phase share chosen small enough keeps the same limit ball. -/
theorem divisionContinuation_exists_weighted_tail_of_sparse_target_in_candidate_ball
    {seed : UInt32} {oldRate : ℕ → ℝ} {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (sparse : ℕ → ℝ) (hnonneg : ∀ r < p, 0 ≤ sparse r) (hsum : (∑ r ∈ range p, sparse r) = 1)
    (candidate : Weights 8 16 4) {R displacement q cap : ℝ}
    (hq : 0 ≤ q) (hq' : q < 1) (hcap : 0 < cap)
    (hdefect : dist (divisionCycleWeightedTargetAt anchor p batch sparse candidate) candidate <
      (1 - q) * displacement)
    (hstart : dist (baseline anchor).weights candidate < R) (hdisplacement : displacement < R)
    (hgate : ∀ w ∈ Metric.closedBall candidate R, ∀ t < p, divisionBatchNonzeroPreactivations w (batch t))
    (hcontract : AveragedStepPairwiseContracts (divisionCycleWeightedTargetAt anchor p batch sparse)
      (Metric.closedBall candidate R) q cap) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState) (z : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 z) ∧ z ∈ Metric.closedBall candidate displacement := by
  let uniform (_ : ℕ) : ℝ := (p : ℝ)⁻¹
  obtain ⟨L, hL, hlip⟩ := divisionCycleWeightedTargetAt_exists_lipschitz
    (anchor := anchor) (effective := uniform) hp hperiod candidate R hgate
  obtain ⟨ε, he, hqMix, hqMix', hdef, hmix⟩ := hcontract.exists_pos_mix hlip hq hq' hL hdefect
  obtain ⟨effective, heper, hepos, heq⟩ :=
    divisionCycleWeightedTargetAt_exists_positive_mix anchor hp batch sparse hnonneg hsum he
  have hmaps := funext heq
  rw [← hmaps] at hmix
  obtain ⟨rate, s, z, hbeforeRate, hr, hz, hrun, hsame, hlim, _, hznear⟩ :=
    divisionContinuation_exists_weighted_tail_in_candidate_ball hbaseline anchor hbefore
      hp effective heper hepos batch hperiod hbatch candidate hqMix hqMix' (lt_min hcap zero_lt_one)
      (by rw [heq]; exact hdef) hstart hdisplacement
      (fun t ht w hw => (continuousAt_divisionBatchGradient _ (hgate w hw t ht)).continuousWithinAt) hmix
  exact ⟨rate, s, z, hbeforeRate, hr, hz, hrun, hsame, hlim, hznear⟩

/-- The original sparse-share entry test implies both candidate-ball bounds. -/
theorem divisionContinuation_exists_weighted_tail_of_sparse_cycle_target
    {seed : UInt32} {oldRate : ℕ → ℝ} {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (sparse : ℕ → ℝ) (hnonneg : ∀ r < p, 0 ≤ sparse r) (hsum : (∑ r ∈ range p, sparse r) = 1)
    (candidate : Weights 8 16 4) {R displacement q cap : ℝ}
    (hq : 0 ≤ q) (hq' : q < 1) (hcap : 0 < cap)
    (hdefect : dist (divisionCycleWeightedTargetAt anchor p batch sparse candidate) candidate <
      (1 - q) * displacement)
    (hstart : dist (baseline anchor).weights candidate + 2 * displacement < R)
    (hgate : ∀ w ∈ Metric.closedBall candidate R, ∀ t < p, divisionBatchNonzeroPreactivations w (batch t))
    (hcontract : AveragedStepPairwiseContracts (divisionCycleWeightedTargetAt anchor p batch sparse)
      (Metric.closedBall candidate R) q cap) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState) (z : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 z) ∧ z ∈ Metric.closedBall candidate displacement := by
  have hd : 0 ≤ displacement := nonneg_of_mul_nonneg_right
    (dist_nonneg.trans hdefect.le) (sub_pos.mpr hq')
  exact divisionContinuation_exists_weighted_tail_of_sparse_target_in_candidate_ball hbaseline anchor hbefore
    hp batch hperiod hbatch sparse hnonneg hsum candidate hq hq' hcap hdefect
    (by linarith only [hstart, hd])
    (by linarith only [hstart, hd, dist_nonneg (x := (baseline anchor).weights) (y := candidate)]) hgate hcontract

example :
    ∃ eff : ℕ → ℝ, Function.Periodic eff 2 ∧ (∀ t, 0 < eff t) ∧
      ∀ w, divisionCycleWeightedTargetAt 0 2 (fun _ => []) eff w =
        (1 - (1 / 4 : ℝ)) • divisionCycleWeightedTargetAt 0 2 (fun _ => []) (fun r => if r = 0 then 1 else 0) w +
          (1 / 4 : ℝ) • divisionCycleWeightedTargetAt 0 2 (fun _ => []) (fun _ => (2 : ℝ)⁻¹) w :=
  divisionCycleWeightedTargetAt_exists_positive_mix 0 (by decide) (fun _ => [])
    (fun r => if r = 0 then 1 else 0)
    (fun r _ => by split_ifs <;> norm_num) (by norm_num [sum_range_succ])
    (by norm_num [Set.mem_Ioo])

end Transformer.Rotate90.CapriMicro
