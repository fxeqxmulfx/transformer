module

public import Transformer.Rotate90.CapriMicro.DivisionControlledDrift

/-!
# Controlled directions at a nonzero exit scale

Source: `review/flat_spectrum.md`, *Controlled directions at a nonzero exit scale*.
Changing the near-cancellation rate selects an affine exit point and adds a signed
tangent along the launch direction. The other tangent terms use the actual
minibatch gradients and native weight decay.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology

/-- The cancellation rate with a leading and first-order signed scale. -/
noncomputable def divisionControlledOffsetRate (amp κ τ δ : ℝ) : ℝ :=
  100 * (1 + (κ + τ * δ) * (δ * amp))

/-- Follow the controlled window, then allow a signed leading and
first-order scale of the exit weights. -/
noncomputable def divisionControlledOffsetRates (oldRate : ℕ → ℝ) (anchor k : ℕ)
    (amp : ℕ → ℝ) (κ τ δ : ℝ) (t : ℕ) : ℝ :=
  if t < anchor + 1 + k then divisionControlledWindowRates oldRate anchor amp δ t
  else divisionControlledOffsetRate (amp k) κ τ δ

/-- The limiting exit weights at a signed scale of the launch direction. -/
noncomputable def divisionControlledOffsetCenter (s base : DivisionAdamWState) (anchor k : ℕ)
    (κ : ℝ) : Weights 8 16 4 := fun i =>
  κ * divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0 i -
    100 * divisionControlledDirectionLimit base anchor k i

/-- The controlled minibatch contribution, normalized window drift and
exit rate correction together give the weight tangent. -/
noncomputable def divisionControlledOffsetVelocity
    (s base : DivisionAdamWState) (anchor k : ℕ) (amp : ℕ → ℝ) (batch : ℕ → List (Fin 9312))
    (κ τ : ℝ) : Weights 8 16 4 := fun i =>
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  let response j : Weights 8 16 4 := fun q => -amp j * divisionBatchGradient 0 v (batch j) q
  let limit := divisionControlledExitLimitBuffer (base.optimizer i) (anchor + 1 + k + 1) k
  let minibatch := -100 * divisionMomentResponse response (k + 1) i / divisionMomentDivisor limit
  minibatch + κ * divisionControlledWindowDrift s base anchor amp k i + τ * v i -
    100 * κ * amp k * divisionControlledDirectionLimit base anchor k i

/-- The signed exit controls preserve positive rates for sufficiently
large launches and retain the rates before the anchor. -/
theorem divisionControlledOffsetRates_eventually {oldRate amp : ℕ → ℝ} {anchor : ℕ}
    (hp : ∀ t < anchor, 0 < oldRate t) (hamp : ∀ j, 0 < amp j)
    (hinc : ∀ j, amp j < amp (j + 1)) (k : ℕ) (κ τ : ℝ) :
    ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ),
      (∀ t < anchor, divisionControlledOffsetRates oldRate anchor k amp κ τ δ t = oldRate t) ∧
      (∀ t, 0 < divisionControlledOffsetRates oldRate anchor k amp κ τ δ t) := by
  have hc : Continuous (divisionControlledOffsetRate (amp k) κ τ) :=
    continuous_const.mul (continuous_const.add ((continuous_const.add (continuous_id.const_mul τ)).mul
      (continuous_id.mul_const (amp k))))
  have hrate : Tendsto (divisionControlledOffsetRate (amp k) κ τ) (𝓝[>] (0 : ℝ)) (𝓝 100) := by
    have h : ContinuousWithinAt (divisionControlledOffsetRate (amp k) κ τ) (Set.Ioi 0) 0 :=
      hc.continuousAt.continuousWithinAt
    simpa only [divisionControlledOffsetRate, zero_mul, mul_zero, add_zero, mul_one] using h.tendsto
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  filter_upwards [hpos, hrate.eventually_const_lt (show (0 : ℝ) < 100 by norm_num)] with δ hδ hclose
  refine ⟨fun t ht => ?_, fun t => ?_⟩
  · simp only [divisionControlledOffsetRates, divisionControlledWindowRates,
      show t < anchor + 1 + k by omega, ht, ite_true]
  · unfold divisionControlledOffsetRates
    split_ifs
    · exact divisionControlledWindowRates_pos hp hamp hinc hδ t
    · exact hclose

/-- The actual positive-scale family has the stated first-order
response at any signed exit scale. The exit inserts its actual batch
before reading the moments and uses the advanced optimizer clock. -/
theorem divisionControlledOffset_weight_response {seed : UInt32} {oldRate amp : ℕ → ℝ}
    {anchor : ℕ} {s : DivisionAdamWState} {path offset : ℝ → ℕ → DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp δ) t seed =
      some (path δ t)) (hamp : ∀ j, 0 < amp j) (k : ℕ) (κ τ : ℝ)
    (hoffset : ∀ δ t,
      divisionAdamWContinuation (divisionControlledOffsetRates oldRate anchor k amp κ τ δ) t seed =
        some (offset δ t))
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (i : Coordinate 8 16 4) :
    let n := anchor + 1 + k + 1
    let base := path 0 (anchor + 1)
    let center := divisionControlledOffsetCenter s base anchor k κ
    let batch j := (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2
    Tendsto (fun δ => ((offset δ n).weights i - center i) / δ) (𝓝[>] (0 : ℝ))
      (𝓝 (divisionControlledOffsetVelocity s base anchor k amp batch κ τ i)) := by
  let t := anchor + 1 + k
  let n := t + 1
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  let base := path 0 (anchor + 1)
  let d := divisionControlledDirectionLimit base anchor k i
  let drift := divisionControlledWindowDrift s base anchor amp k i
  let w := fun δ => divisionControlledWindowWeights path anchor amp k δ i
  let dir := fun δ => divisionNativeDirection (path δ t) t i
  let batch j := (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2
  let response j : Weights 8 16 4 := fun q => -amp j * divisionBatchGradient 0 v (batch j) q
  let limit := divisionControlledExitLimitBuffer (base.optimizer i) n k
  let slope := -100 * divisionMomentResponse response (k + 1) i / divisionMomentDivisor limit
  choose pure hpure using fun (δ : ℝ) j =>
    divisionAdamWContinuation_total (divisionControlledExitRates oldRate anchor k amp δ) j seed
  have hsame (δ : ℝ) : offset δ t = path δ t := by
    apply Option.some.inj
    exact (hoffset δ t).symm.trans ((divisionAdamWContinuation_eq_of_rates t
      (fun j hj => by
        change j < anchor + 1 + k at hj
        simp only [divisionControlledOffsetRates, hj, ite_true]) seed).trans (hpath δ t))
  have hW (δ : ℝ) : (offset δ n).weights i = (pure δ n).weights i +
      (κ + τ * δ) * w δ - 100 * (κ + τ * δ) * (δ * amp k) * dir δ := by
    have hrate : divisionControlledOffsetRates oldRate anchor k amp κ τ δ t =
        divisionControlledOffsetRate (amp k) κ τ δ := by
      simp only [divisionControlledOffsetRates, Nat.lt_irrefl, t, ite_false]
    have hpureRate : divisionControlledExitRates oldRate anchor k amp δ t = 100 := by
      simp only [divisionControlledExitRates, Nat.lt_irrefl, t, ite_false]
    change (offset δ (t + 1)).weights i = (pure δ (t + 1)).weights i +
      (κ + τ * δ) * (-(δ * amp k) * (path δ t).weights i) - 100 * (κ + τ * δ) * (δ * amp k) *
        divisionNativeDirection (path δ t) t i
    rw [divisionAdamW_weight_succ (hoffset δ) t i, divisionAdamW_weight_succ (hpure δ) t i,
      hsame δ, divisionControlledExit_before (hpath δ) (hpure δ) t le_rfl, hrate, hpureRate]
    unfold divisionControlledOffsetRate
    ring
  have hp : Tendsto (fun δ => ((pure δ n).weights i - -100 * d) / δ) (𝓝[>] (0 : ℝ)) (𝓝 slope) :=
    divisionControlledExit_weight_response hs hpath hamp k hpure hreg i
  have hd : Tendsto dir (𝓝[>] (0 : ℝ)) (𝓝 d) := divisionControlledDirection_tendsto hs hpath hamp k hreg i
  have hw : Tendsto w (𝓝[>] (0 : ℝ)) (𝓝 (v i)) :=
    tendsto_pi_nhds.mp (divisionControlledWindowWeights_tendsto hs hpath hamp k) i
  have hDrift : Tendsto (fun δ => (w δ - v i) / δ) (𝓝[>] (0 : ℝ)) (𝓝 drift) :=
    divisionControlledWindowWeights_response hs hpath hamp k (fun j hj => hreg j hj.le) i
  have ht : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have hκ : Tendsto (fun δ => 100 * (κ + τ * δ) * amp k) (𝓝[>] (0 : ℝ)) (𝓝 (100 * κ * amp k)) := by
    have h := (((tendsto_const_nhds (x := κ)).add (ht.const_mul τ)).const_mul (100 : ℝ)).mul_const (amp k)
    simpa only [mul_zero, add_zero] using h
  change Tendsto (fun δ => ((offset δ n).weights i - (κ * v i - 100 * d)) / δ) _
    (𝓝 (slope + κ * drift + τ * v i - 100 * κ * amp k * d))
  apply (((hp.add (hDrift.const_mul κ)).add (hw.const_mul τ)).sub (hκ.mul hd)).congr'
  have hδ : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  filter_upwards [hδ] with δ hδ
  rw [hW δ]
  field_simp [hδ.ne']
  ring

example :=
  divisionControlledOffsetRates_eventually (oldRate := fun _ => 1) (anchor := 0) (amp := fun j => (j : ℝ) + 1)
    (fun _ _ => zero_lt_one) (fun _ => by positivity) (fun j => by push_cast; linarith) 1 (-1) 2

example {initial : DivisionAdamWState} (hs : divisionAdamWRun 2000 17 = some initial)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights initial.weights (divisionNativeDirection initial 0) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b) (i : Coordinate 8 16 4) :=
  let amp (j : ℕ) : ℝ := j + 1
  divisionControlledOffset_weight_response (oldRate := fun _ => 1) (anchor := 0)
    hs (fun δ t => (divisionAdamWContinuation_total (divisionControlledWindowRates (fun _ => 1) 0 amp δ) t 17).choose_spec)
    (fun _ => by dsimp [amp]; positivity) 1 2 (-1)
    (fun δ t => (divisionAdamWContinuation_total (divisionControlledOffsetRates (fun _ => 1) 0 1 amp 2 (-1) δ) t 17).choose_spec)
    (fun _ _ slot _ => hreg slot) i

end Transformer.Rotate90.CapriMicro
