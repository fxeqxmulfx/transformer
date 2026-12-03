module

public import Transformer.Rotate90.CapriMicro.DivisionExpandedResponse

/-!
# Prescribing relative batch contributions in a finite window

Source: `review/flat_spectrum.md`, *Prescribing the finite-window gradient coefficients*.
The ratio of two successive scales fixes the decoupled decay. A strictly
increasing positive scale sequence gives positive rates and controls the
coefficient of each scheduled gradient.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology

/-- The exact prefix, one large launch, then rates whose decay ratios
are `amp j / amp (j + 1)`. -/
noncomputable def divisionControlledWindowRates (oldRate : ℕ → ℝ) (anchor : ℕ)
    (amp : ℕ → ℝ) (δ : ℝ) (t : ℕ) : ℝ :=
  if t < anchor then oldRate t else if t = anchor then (δ * amp 0)⁻¹ else
    let j := t - (anchor + 1)
    100 * (1 - amp j / amp (j + 1))

/-- The rescaled weights remove the large launch and accumulated decay. -/
noncomputable def divisionControlledWindowWeights (path : ℝ → ℕ → DivisionAdamWState)
    (anchor : ℕ) (amp : ℕ → ℝ) (k : ℕ) (δ : ℝ) : Weights 8 16 4 :=
  fun i => -(δ * amp k) * (path δ (anchor + 1 + k)).weights i

/-- An increasing control sequence gives positive native rates while
preserving the exact rates before the anchor. -/
theorem divisionControlledWindowRates_pos {oldRate : ℕ → ℝ} {anchor : ℕ} {amp : ℕ → ℝ}
    (hp : ∀ t < anchor, 0 < oldRate t) (hamp : ∀ j, 0 < amp j)
    (hinc : ∀ j, amp j < amp (j + 1)) {δ : ℝ} (hδ : 0 < δ) :
    ∀ t, 0 < divisionControlledWindowRates oldRate anchor amp δ t := by
  intro t
  unfold divisionControlledWindowRates
  split_ifs with ht he
  · exact hp t ht
  · exact inv_pos.mpr (mul_pos hδ (hamp 0))
  · let j := t - (anchor + 1)
    have h := (div_lt_one (hamp (j + 1))).2 (hinc j)
    exact mul_pos (by norm_num) (sub_pos.mpr h)

variable {seed : UInt32} {oldRate amp : ℕ → ℝ} {anchor : ℕ}
variable {s : DivisionAdamWState} {path : ℝ → ℕ → DivisionAdamWState}

theorem divisionControlledWindow_anchor
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp δ) t seed =
      some (path δ t)) (δ : ℝ) : path δ anchor = s := by
  apply Option.some.inj
  refine (hpath δ anchor).symm.trans ?_
  exact (divisionAdamWContinuation_eq_of_rates anchor
    (fun t ht => by simp only [divisionControlledWindowRates, ht, ite_true]) seed).trans hs

/-- With inverse launch rate zero the post-launch reference state is
independent of the controls. All choices have used the same prefix and
inserted the same first batch at zero rate. -/
theorem divisionControlledWindowLaunch_zero_independent {amp' : ℕ → ℝ}
    {u v : DivisionAdamWState}
    (hu : divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp 0) (anchor + 1) seed = some u)
    (hv : divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp' 0) (anchor + 1) seed = some v) :
    u = v := by
  apply Option.some.inj
  refine hu.symm.trans ((divisionAdamWContinuation_eq_of_rates (anchor + 1) (fun t ht => ?_) seed).trans hv)
  by_cases h : t < anchor
  · simp only [divisionControlledWindowRates, h, ite_true]
  · have he : t = anchor := by omega
    rw [he]
    simp only [divisionControlledWindowRates, Nat.lt_irrefl, ite_false, ite_true, zero_mul]

/-- After undoing accumulated decay, the exact increment uses the
increase in scale and the native adaptive direction at this index. -/
theorem divisionControlledWindowWeights_succ
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp δ) t seed =
      some (path δ t)) (k : ℕ) (ha : 0 < amp (k + 1)) (δ : ℝ) (i : Coordinate 8 16 4) :
    divisionControlledWindowWeights path anchor amp (k + 1) δ i =
      divisionControlledWindowWeights path anchor amp k δ i +
        δ * (100 * (amp (k + 1) - amp k)) *
          divisionNativeDirection (path δ (anchor + 1 + k)) (anchor + 1 + k) i := by
  let t := anchor + 1 + k
  have hr : divisionControlledWindowRates oldRate anchor amp δ t = 100 * (1 - amp k / amp (k + 1)) := by
    simp only [divisionControlledWindowRates, t, show ¬ anchor + 1 + k < anchor by omega,
      show anchor + 1 + k ≠ anchor by omega, ite_false, Nat.add_sub_cancel_left]
  change -(δ * amp (k + 1)) * (path δ (t + 1)).weights i =
    -(δ * amp k) * (path δ t).weights i + δ * (100 * (amp (k + 1) - amp k)) *
      divisionNativeDirection (path δ t) t i
  rw [divisionAdamW_weight_succ (hpath δ), hr]
  field_simp [ha.ne']
  ring

/-- For every fixed window index, dividing the weights by the large
scale with its accumulated decay gives the original launch direction. -/
theorem divisionControlledWindowWeights_tendsto
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp δ) t seed =
      some (path δ t)) (hamp : ∀ j, 0 < amp j) (k : ℕ) :
    Tendsto (divisionControlledWindowWeights path anchor amp k) (𝓝[>] (0 : ℝ))
      (𝓝 (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0)) := by
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  have hδ : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have hto : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  apply tendsto_pi_nhds.mpr
  intro i
  induction k with
  | zero =>
    have hv : Continuous (fun δ : ℝ => v i - δ * (amp 0 * s.weights i)) :=
      continuous_const.sub (continuous_id.mul_const _)
    have hlim : Tendsto (fun δ : ℝ => v i - δ * (amp 0 * s.weights i)) (𝓝[>] (0 : ℝ)) (𝓝 (v i)) := by
      have hc : ContinuousWithinAt (fun δ : ℝ => v i - δ * (amp 0 * s.weights i)) (Set.Ioi 0) 0 :=
        hv.continuousAt.continuousWithinAt
      simpa only [zero_mul, sub_zero] using hc.tendsto
    apply hlim.congr'
    filter_upwards [hδ] with δ hp
    change v i - δ * (amp 0 * s.weights i) = -(δ * amp 0) * (path δ (anchor + 1)).weights i
    rw [divisionAdamW_weight_succ (hpath δ), divisionControlledWindow_anchor hs hpath δ]
    simp only [divisionControlledWindowRates, Nat.lt_irrefl, ite_false, ite_true, v,
      divisionReciprocalRateWeights, zero_mul, sub_zero]
    field_simp [hp.ne', (hamp 0).ne']
    ring
  | succ k ih =>
    let t := anchor + 1 + k
    let coefficient := 100 * (amp (k + 1) - amp k)
    have hscale : Tendsto (fun δ : ℝ => δ * coefficient) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      simpa only [zero_mul] using hto.mul_const coefficient
    have herr : Tendsto (fun δ => δ * coefficient * divisionNativeDirection (path δ t) t i)
        (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      apply squeeze_zero_norm' (a := fun δ => |δ * coefficient| * (17 / 10))
        ?_ (by simpa only [abs_zero, zero_mul] using hscale.abs.mul_const (17 / 10))
      exact Eventually.of_forall fun δ => by
        rw [Real.norm_eq_abs, abs_mul]
        exact mul_le_mul_of_nonneg_left (divisionNativeDirection_abs_le (hpath δ) t i) (abs_nonneg _)
    change Tendsto (fun δ => divisionControlledWindowWeights path anchor (amp := amp) (k + 1) δ i) _ (𝓝 (v i))
    rw [← add_zero (v i)]
    apply (ih.add herr).congr'
    exact Eventually.of_forall fun δ => (divisionControlledWindowWeights_succ hpath k (hamp _) δ i).symm

/-- In the first-order gradient on the actual batch at index `k`, its
zero-epsilon gradient is multiplied by the chosen scale `-amp k`. -/
theorem divisionControlledWindowGradient_div_tendsto
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp δ) t seed =
      some (path δ t)) (hamp : ∀ j, 0 < amp j) (k : ℕ)
    (hreg : ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + k)) (anchor + 1 + k)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (i : Coordinate 8 16 4) :
    let t := anchor + 1 + k
    let batch := (divisionContinuationSample (path 0 t) t).2
    let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
    Tendsto (fun δ => divisionContinuationGradient (path δ t) t i / δ) (𝓝[>] (0 : ℝ))
      (𝓝 (-amp k * divisionBatchGradient 0 v batch i)) := by
  let t := anchor + 1 + k
  let batch := (divisionContinuationSample (path 0 t) t).2
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have hscale : Tendsto (fun δ : ℝ => δ * amp k) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa only [zero_mul] using hδ.mul_const (amp k)
  have he : Tendsto (fun δ => CapriMini.epsilon * (δ * amp k) ^ 2) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa using (hscale.pow 2).const_mul CapriMini.epsilon
  have hg := (continuousAt_divisionBatchGradient_zeroEpsilon batch hreg i).tendsto.comp
    (he.prodMk_nhds (divisionControlledWindowWeights_tendsto hs hpath hamp k))
  change Tendsto (fun δ => divisionContinuationGradient (path δ t) t i / δ) _
    (𝓝 (-amp k * divisionBatchGradient 0 v batch i))
  apply (hg.const_mul (-amp k)).congr'
  have hpositive : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  filter_upwards [hpositive] with δ hp
  rw [divisionContinuationGradient_eq_negative_scale (hpath δ) (hpath 0) t (mul_pos hp (hamp k)) i]
  change _ * divisionBatchGradient _ (divisionControlledWindowWeights path anchor amp k δ) batch i =
    -(δ * amp k) * divisionBatchGradient _ (divisionControlledWindowWeights path anchor amp k δ) batch i / δ
  field_simp [hp.ne']

example (δ : ℝ) (hδ : 0 < δ) :=
  divisionControlledWindowRates_pos (oldRate := fun _ => 1) (anchor := 0) (amp := fun j => (j : ℝ) + 1)
    (fun _ _ => zero_lt_one) (fun _ => by positivity) (fun j => by push_cast; linarith) hδ

end Transformer.Rotate90.CapriMicro
