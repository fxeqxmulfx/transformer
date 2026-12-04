module

public import Transformer.Rotate90.CapriMicro.DivisionControlledExit

/-!
# First-order drift before a controlled AdamW exit

Source: `review/flat_spectrum.md`, *Controlled directions at a nonzero exit scale*.
The per-step adaptive directions have finite limits along the expanded window.
The normalized weights accumulate their drift with the positive scale increments.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset
open scoped Topology

/-- The direction of the candidate exit step after the gradients of the
expanded window vanish. The raw buffers and the clock are retained. -/
noncomputable def divisionControlledDirectionLimit (base : DivisionAdamWState)
    (anchor k : ℕ) : Weights 8 16 4 := fun i =>
  let limit := divisionControlledExitLimitBuffer (base.optimizer i) (anchor + 1 + k + 1) k
  limit.moment / divisionMomentDivisor limit

/-- First-order drift after undoing the expansion and weight decay. The
launch contributes the original weights and each scale increase weights
that step's limiting adaptive direction. -/
noncomputable def divisionControlledWindowDrift
    (s base : DivisionAdamWState) (anchor : ℕ) (amp : ℕ → ℝ) (k : ℕ) : Weights 8 16 4 := fun i =>
  -amp 0 * s.weights i + ∑ j ∈ range k,
    100 * (amp (j + 1) - amp j) * divisionControlledDirectionLimit base anchor j i

variable {seed : UInt32} {oldRate amp : ℕ → ℝ} {anchor : ℕ}
variable {s : DivisionAdamWState} {path : ℝ → ℕ → DivisionAdamWState}

/-- At a fixed step of the expanded window the native adaptive direction
approaches the readout of the limiting raw buffers on the exact clock. -/
theorem divisionControlledDirection_tendsto
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp δ) t seed =
      some (path δ t)) (hamp : ∀ j, 0 < amp j) (k : ℕ)
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (i : Coordinate 8 16 4) :
    let t := anchor + 1 + k
    Tendsto (fun δ => divisionNativeDirection (path δ t) t i) (𝓝[>] (0 : ℝ))
      (𝓝 (divisionControlledDirectionLimit (path 0 (anchor + 1)) anchor k i)) := by
  let t := anchor + 1 + k
  let limit := divisionControlledDirectionLimit (path 0 (anchor + 1)) anchor k i
  let rates := divisionControlledExitRates oldRate anchor k amp
  choose exit hexit using fun (δ : ℝ) n => divisionAdamWContinuation_total (rates δ) n seed
  have hW (δ : ℝ) : (exit δ (t + 1)).weights i = -100 * divisionNativeDirection (path δ t) t i := by
    have hw := divisionAdamW_weight_succ (hexit δ) t i
    have hsame := divisionControlledExit_before (hpath δ) (hexit δ) t le_rfl
    have hr : rates δ t = 100 := by
      simp only [rates, divisionControlledExitRates, t, Nat.lt_irrefl, ite_false]
    rw [hr, hsame, show 1 - (100 : ℝ) / 100 = 0 by norm_num, zero_mul, zero_sub] at hw
    simpa only [neg_mul] using hw
  have hslope := divisionControlledExit_weight_response hs hpath hamp k hexit hreg i
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have h := ((hslope.mul hδ).add (tendsto_const_nhds (x := -100 * limit))).const_mul (-1 / 100 : ℝ)
  have he : (-1 / 100 : ℝ) * (-100 * limit) = limit := by rw [← mul_assoc]; norm_num
  simp only [mul_zero, zero_add, he] at h
  change Tendsto (fun δ => divisionNativeDirection (path δ t) t i) _ (𝓝 limit)
  apply h.congr'
  filter_upwards [hpos] with δ hδ
  change (-1 / 100 : ℝ) * (((exit δ (t + 1)).weights i - -100 * limit) / δ * δ + -100 * limit) =
    divisionNativeDirection (path δ t) t i
  rw [hW]
  field_simp [hδ.ne']
  ring

/-- The normalized weight tangent over a finite window depends on the
native decay increments and the limiting adaptive directions before exit. -/
theorem divisionControlledWindowWeights_response
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp δ) t seed =
      some (path δ t)) (hamp : ∀ j, 0 < amp j) (k : ℕ)
    (hreg : ∀ j < k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (i : Coordinate 8 16 4) :
    let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
    Tendsto (fun δ => (divisionControlledWindowWeights path anchor amp k δ i - v i) / δ)
      (𝓝[>] (0 : ℝ)) (𝓝 (divisionControlledWindowDrift s (path 0 (anchor + 1)) anchor amp k i)) := by
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  let drift := divisionControlledWindowDrift s (path 0 (anchor + 1)) anchor amp
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  induction k with
  | zero =>
    have hc : Tendsto (fun _ : ℝ => -amp 0 * s.weights i) (𝓝[>] (0 : ℝ)) (𝓝 (drift 0 i)) := by
      simpa only [drift, divisionControlledWindowDrift, range_zero, sum_empty, add_zero] using
        (tendsto_const_nhds (x := -amp 0 * s.weights i))
    apply hc.congr'
    filter_upwards [hpos] with δ hδ
    change -amp 0 * s.weights i = (-(δ * amp 0) * (path δ (anchor + 1)).weights i - v i) / δ
    rw [divisionAdamW_weight_succ (hpath δ), divisionControlledWindow_anchor hs hpath δ]
    simp only [divisionControlledWindowRates, Nat.lt_irrefl, ite_false, ite_true, v,
      divisionReciprocalRateWeights, zero_mul, sub_zero]
    field_simp [hδ.ne', (hamp 0).ne']
    ring
  | succ k ih =>
    let a := 100 * (amp (k + 1) - amp k)
    let d := divisionControlledDirectionLimit (path 0 (anchor + 1)) anchor k i
    have hd := divisionControlledDirection_tendsto hs hpath hamp k
      (fun j hj => hreg j (Nat.lt_succ_of_le hj)) i
    have h := (ih (fun j hj => hreg j (hj.trans (Nat.lt_succ_self k)))).add (hd.const_mul a)
    have hsum : drift (k + 1) i = drift k i + a * d := by
      simp only [drift, divisionControlledWindowDrift, sum_range_succ, a, d, add_assoc]
    change Tendsto (fun δ => (divisionControlledWindowWeights path anchor amp (k + 1) δ i - v i) / δ)
      _ (𝓝 (drift (k + 1) i))
    rw [hsum]
    apply h.congr'
    filter_upwards [hpos] with δ hδ
    rw [divisionControlledWindowWeights_succ hpath k (hamp _) δ i]
    dsimp only [a]
    field_simp [hδ.ne']
    ring

example {initial : DivisionAdamWState} (hs : divisionAdamWRun 2000 11 = some initial)
    (i : Coordinate 8 16 4) :=
  let amp (j : ℕ) : ℝ := j + 1
  divisionControlledWindowWeights_response (oldRate := fun _ => 1) (anchor := 0)
    hs (fun δ t => (divisionAdamWContinuation_total (divisionControlledWindowRates (fun _ => 1) 0 amp δ) t 11).choose_spec)
    (fun _ => by dsimp [amp]; positivity) 0 (fun _ h => (Nat.not_lt_zero _ h).elim) i

end Transformer.Rotate90.CapriMicro
