module

public import Transformer.Rotate90.CapriMicro.DivisionAdamWDecayCoordinates
public import Transformer.Rotate90.CapriMicro.DivisionEpochCompensation

/-!
# Weighted adaptive directions determine the native weight limit

Source: `review/flat_spectrum.md`, *AdamW in coordinates that absorb decay*.
Summing the transformed native steps represents each weight as an
initial term minus a weighted sum of the actual adaptive directions.
When the effective rate sum diverges, weight convergence is equivalent
to convergence of those direction averages.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.AdamW Finset Filter
open scoped Topology

/-- The non-decay direction inserted by this scheduled batch. Both
buffers and bias correction belong to the native input state. -/
noncomputable def divisionNativeDirection (s : DivisionAdamWState) (t : ℕ)
    (i : Coordinate 8 16 4) : ℝ :=
  let opt := s.optimizer i
  nextBufferDirection (9 / 10) (98 / 100) (1 / 100000000)
    opt.moment opt.variance (divisionContinuationGradient s t i) opt.clock

/-- The retained native state gives an exact affine decay step toward the
point determined by its current adaptive direction. -/
theorem divisionAdamW_weight_succ {seed : UInt32} {rate : ℕ → ℝ} {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    (t : ℕ) (i : Coordinate 8 16 4) :
    (state (t + 1)).weights i = (1 - rate t / 100) * (state t).weights i -
      rate t * divisionNativeDirection (state t) t i := by
  let sample := divisionContinuationSample (state t) t
  have hb := divisionContinuationSample_spec (state t) t
  have he := (divisionAdamWContinuation_step hpath t).symm.trans
    (divisionAdamWStep_eq_some_of_batch (rate t) (2000 + t) (state t) sample.1 sample.2 hb)
  have h := congrArg (fun s : DivisionAdamWState => s.weights i) (Option.some.inj he)
  simpa only [DivisionAdamWState.weights, scalarNativeStep, divisionNativeDirection,
    divisionContinuationGradient, div_eq_mul_inv, one_mul, sample] using h

/-- Starting the decay coordinates at a reached anchor gives the finite
weight identity on the same trajectory, with all native state retained. -/
theorem divisionAdamW_weight_eq_direction_sum_from {initial : ℝ} (hi : 0 < initial)
    {rate : ℕ → ℝ} (hr : ∀ t, 0 ≤ rate t) {seed : UInt32} {native : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation native t seed = some (state t))
    (anchor : ℕ) (hrate : ∀ t, native (anchor + t) = divisionNativeRate initial rate t)
    (t : ℕ) (i : Coordinate 8 16 4) :
    (state (anchor + t)).weights i = divisionDecayScale initial rate t *
      ((state anchor).weights i / initial -
        ∑ k ∈ range t, rate k * divisionNativeDirection (state (anchor + k)) (anchor + k) i) := by
  induction t with
  | zero =>
    rw [Nat.add_zero, divisionDecayScale_zero, sum_range_zero, sub_zero, ← mul_div_assoc,
      mul_div_cancel_left₀ _ hi.ne']
  | succ t ih =>
    have hstep := divisionAdamW_weight_succ hpath (anchor + t) i
    rw [← Nat.add_assoc, hstep, hrate, ih, sum_range_succ]
    have hscale := divisionDecayScale_succ hi hr t
    rw [show divisionNativeRate initial rate t = divisionDecayScale initial rate (t + 1) * rate t
      from rfl]
    conv_rhs => rw [sub_add_eq_sub_sub, mul_sub,
      show divisionDecayScale initial rate (t + 1) *
          ((state anchor).weights i / initial -
            ∑ k ∈ range t, rate k * divisionNativeDirection (state (anchor + k)) (anchor + k) i) =
        (1 - divisionNativeRate initial rate t / 100) *
          (divisionDecayScale initial rate t *
            ((state anchor).weights i / initial -
              ∑ k ∈ range t, rate k * divisionNativeDirection (state (anchor + k)) (anchor + k) i)) by
        rw [hscale]; ring]
    simp only [divisionNativeRate, mul_assoc]

/-- The unshifted finite weight identity. -/
theorem divisionAdamW_weight_eq_direction_sum {initial : ℝ} (hi : 0 < initial)
    {rate : ℕ → ℝ} (hr : ∀ t, 0 ≤ rate t) {seed : UInt32}
    {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation (divisionNativeRate initial rate) t seed =
      some (state t)) (t : ℕ) (i : Coordinate 8 16 4) :
    (state t).weights i = divisionDecayScale initial rate t *
      ((state 0).weights i / initial - ∑ k ∈ range t, rate k * divisionNativeDirection (state k) k i) := by
  simpa only [Nat.zero_add] using
    divisionAdamW_weight_eq_direction_sum_from hi hr hpath 0 (fun k => by rw [Nat.zero_add]) t i

/-- With unbounded cumulative effective rate, the native weights tend
to `w` exactly when each effective-rate-weighted adaptive direction
average tends to `-w / 100`. For constant effective rates these are plain
arithmetic means of the directions along the actual trajectory. -/
theorem divisionAdamW_tendsto_iff_direction_average {initial : ℝ} (hi : 0 < initial)
    {rate : ℕ → ℝ} (hr : ∀ t, 0 ≤ rate t) {seed : UInt32}
    {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation (divisionNativeRate initial rate) t seed =
      some (state t)) (hSum : Tendsto (fun t => ∑ k ∈ range t, rate k) atTop atTop)
    (w : Weights 8 16 4) :
    Tendsto (fun t => (state t).weights) atTop (𝓝 w) ↔
      ∀ i, Tendsto (fun t => (∑ k ∈ range t, rate k * divisionNativeDirection (state k) k i) /
        (∑ k ∈ range t, rate k)) atTop (𝓝 (-w i / 100)) := by
  let A (t : ℕ) := ∑ k ∈ range t, rate k
  let c := divisionDecayScale initial rate
  have hc : Tendsto c atTop (𝓝 0) := divisionDecayScale_tendsto_zero_of_sum hSum
  have hcA (t : ℕ) : c t * A t = 100 * (1 - c t * initial⁻¹) := by
    have hb : 0 < initial⁻¹ + A t / 100 :=
      add_pos_of_pos_of_nonneg (inv_pos.mpr hi) (div_nonneg (sum_nonneg fun k _ => hr k) (by norm_num))
    change (initial⁻¹ + A t / 100)⁻¹ * A t = 100 * (1 - (initial⁻¹ + A t / 100)⁻¹ * initial⁻¹)
    have he := inv_mul_cancel₀ hb.ne'
    change (initial⁻¹ + A t / 100)⁻¹ * (initial⁻¹ + A t / 100) = 1 at he
    linear_combination 100 * he
  have hprod : Tendsto (fun t => c t * A t) atTop (𝓝 100) := by
    simp_rw [hcA]
    simpa only [zero_mul, sub_zero, mul_one] using
      ((tendsto_const_nhds (x := (1 : ℝ))).sub (hc.mul_const initial⁻¹)).const_mul (100 : ℝ)
  rw [tendsto_pi_nhds]
  apply forall_congr'
  intro i
  let N (t : ℕ) := ∑ k ∈ range t, rate k * divisionNativeDirection (state k) k i
  let x (t : ℕ) := (state t).weights i
  let start := (state 0).weights i / initial
  have hbase : Tendsto (fun t => c t * start) atTop (𝓝 0) := by
    simpa only [zero_mul] using hc.mul_const start
  have hformula (t : ℕ) (ht : 0 < A t) : x t = c t * start - (c t * A t) * (N t / A t) := by
    have he : A t * (N t / A t) = N t := by
      rw [← mul_div_assoc, mul_div_cancel_left₀ _ ht.ne']
    rw [mul_assoc, he, ← mul_sub]
    exact divisionAdamW_weight_eq_direction_sum hi hr hpath t i
  have hpos : ∀ᶠ t in atTop, 0 < A t := hSum.eventually_gt_atTop 0
  constructor
  · intro hx
    have hlimit := (hbase.sub hx).div hprod (by norm_num : (100 : ℝ) ≠ 0)
    rw [zero_sub] at hlimit
    apply hlimit.congr'
    filter_upwards [hpos] with t ht
    change (c t * start - x t) / (c t * A t) = N t / A t
    have hcAt : (c t * A t) ≠ 0 := (mul_pos (divisionDecayScale_pos hi hr t) ht).ne'
    rw [hformula t ht, sub_sub_cancel, mul_div_cancel_left₀ _ hcAt]
  · intro hmean
    have hlim := hbase.sub (hprod.mul hmean)
    have hvalue : 0 - 100 * (-w i / 100) = w i := by ring
    rw [hvalue] at hlim
    apply hlim.congr'
    filter_upwards [hpos] with t ht
    exact (hformula t ht).symm

example (seed : UInt32) (i : Coordinate 8 16 4) :=
  divisionAdamW_weight_eq_direction_sum (initial := 1) zero_lt_one (rate := fun _ => 1)
    (fun _ => zero_le_one)
    (fun t => (divisionAdamWContinuation_total (divisionNativeRate 1 (fun _ => 1)) t seed).choose_spec) 1 i

example (w : Weights 8 16 4) :=
  divisionAdamW_tendsto_iff_direction_average (initial := Real.sqrt 2) (by positivity)
    (rate := fun _ => 1) (fun _ => zero_le_one)
    (fun t => (divisionAdamWContinuation_total (divisionNativeRate (Real.sqrt 2) (fun _ => 1)) t 11).choose_spec)
    (divisionEffectiveRate_const_sum_tendsto zero_lt_one) w

end Transformer.Rotate90.CapriMicro
