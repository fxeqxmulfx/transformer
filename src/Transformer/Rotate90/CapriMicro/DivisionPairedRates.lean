module

public import Transformer.Rotate90.CapriMicro.DivisionLargeRate

/-!
# Two native updates with a rate near the reciprocal decay

Source: `review/flat_spectrum.md`, *A large rate followed by near-cancellation
of decay*. A large first rate and a second rate tending to the reciprocal
decay can reach an affine line in the limit. The second adaptive direction
still uses the buffers and clock produced by the first scheduled update.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Grokking.AdamW
open scoped Topology

/-- Reading the retained buffers at the next clock with a zero gradient.
This is a limiting direction, not a batch replacement in the recurrence. -/
noncomputable def divisionZeroGradientDirection (s : DivisionAdamWState) : Weights 8 16 4 :=
  fun i => let opt := s.optimizer i
    nextBufferDirection (9 / 10) (98 / 100) (1 / 100000000) opt.moment opt.variance 0 opt.clock

/-- Hold the reached prefix fixed. At the next two updates use the reciprocal
of `δ` and a rate near the reciprocal of the native decay. -/
noncomputable def divisionPairedRates (oldRate : ℕ → ℝ) (anchor : ℕ) (κ δ : ℝ) (t : ℕ) : ℝ :=
  if t < anchor then oldRate t else if t = anchor then δ⁻¹ else 100 * (1 + κ * δ)

/-- After dividing the reflected weight ray by its rate, the gradient
at the actual large weights is the rescaled gradient times `-δ`. -/
theorem divisionBatchGradient_largeRate (w d : Weights 8 16 4) (batch : List (Fin 9312))
    {δ : ℝ} (hδ : 0 < δ) (i : Coordinate 8 16 4) :
    divisionBatchGradient CapriMini.epsilon
        (fun j => -(δ⁻¹ * divisionReciprocalRateWeights w d δ j)) batch i =
      -δ * divisionBatchGradient (CapriMini.epsilon * δ ^ 2)
        (divisionReciprocalRateWeights w d δ) batch i := by
  change divisionBatchGradient CapriMini.epsilon
    (-(fun j => δ⁻¹ * divisionReciprocalRateWeights w d δ j)) batch i = _
  rw [divisionBatchGradient_neg, Pi.neg_apply,
    divisionBatchGradient_uniformScale (inv_pos.mpr hδ), inv_pow, div_inv_eq_mul, div_inv_eq_mul]
  ring

private theorem divisionStep_data_and_buffers {left right : ℝ} {completed : ℕ}
    {s u v : DivisionAdamWState}
    (hu : divisionAdamWStepWithRate left completed s = some u)
    (hv : divisionAdamWStepWithRate right completed s = some v) :
    u.table = v.table ∧ u.sampler = v.sampler ∧
      ∀ i, (u.optimizer i).moment = (v.optimizer i).moment ∧
        (u.optimizer i).variance = (v.optimizer i).variance ∧ (u.optimizer i).clock = (v.optimizer i).clock := by
  obtain ⟨⟨sampler, batch⟩, hb⟩ :=
    CapriMini.scheduledBatch_total CapriMini.fullTraining completed s.table s.sampler
  rw [divisionAdamWStep_eq_some_of_batch _ _ _ _ _ hb, Option.some.injEq] at hu hv
  subst u
  subst v
  exact ⟨rfl, rfl, fun _ => ⟨rfl, rfl, rfl⟩⟩

/-- If the rescaled gradient of the second scheduled batch is locally bounded,
the exact weights after the two updates approach the stated affine line.
The reference output at rate one supplies the same sampler and buffers
as the large first update. -/
theorem divisionPairedRates_weights_tendsto {seed : UInt32} {oldRate : ℕ → ℝ} {anchor : ℕ}
    {s u : DivisionAdamWState} (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hu : divisionAdamWStepWithRate 1 (2000 + anchor) s = some u)
    (κ : ℝ) {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionPairedRates oldRate anchor κ δ) t seed =
      some (path δ t))
    (hbounded : ∀ i, ∃ C : ℝ, ∀ᶠ δ in 𝓝[>] (0 : ℝ),
      |divisionBatchGradient (CapriMini.epsilon * δ ^ 2)
        (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) δ)
        (divisionContinuationSample u (anchor + 1)).2 i| ≤ C) :
    Tendsto (fun δ => (path δ (anchor + 2)).weights) (𝓝[>] (0 : ℝ))
      (𝓝 (fun i => κ * divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0 i -
        100 * divisionZeroGradientDirection u i)) := by
  let d := divisionNativeDirection s anchor
  let v := divisionReciprocalRateWeights s.weights d
  let second (δ : ℝ) := 100 * (1 + κ * δ)
  have hanchor (δ : ℝ) : path δ anchor = s := Option.some.inj <|
    (hpath δ anchor).symm.trans ((divisionAdamWContinuation_eq_of_rates anchor
      (fun t ht => by simp only [divisionPairedRates, ite_eq_left ht]) seed).trans hs)
  have hfirst (δ : ℝ) : divisionAdamWStepWithRate δ⁻¹ (2000 + anchor) s =
      some (path δ (anchor + 1)) := by
    simpa only [divisionPairedRates, Nat.lt_irrefl, ite_false, ite_true, hanchor] using
      divisionAdamWContinuation_step (hpath δ) anchor
  have hsample (δ : ℝ) : divisionContinuationSample (path δ (anchor + 1)) (anchor + 1) =
      divisionContinuationSample u (anchor + 1) := by
    obtain ⟨ht, hb, _⟩ := divisionStep_data_and_buffers (hfirst δ) hu
    have h := divisionContinuationSample_spec (path δ (anchor + 1)) (anchor + 1)
    rw [ht, hb, divisionContinuationSample_spec] at h
    exact (Option.some.inj h).symm
  have hweights {δ : ℝ} (hδ : 0 < δ) :
      (path δ (anchor + 1)).weights = fun i => -(δ⁻¹ * v δ i) := by
    funext i
    rw [divisionAdamW_weight_succ (hpath δ), hanchor]
    simp only [divisionPairedRates, Nat.lt_irrefl, ite_false, ite_true, v, d, divisionReciprocalRateWeights]
    field_simp [hδ.ne']
    ring
  have hδ : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have hto : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  apply tendsto_pi_nhds.mpr
  intro i
  obtain ⟨C, hC⟩ := hbounded i
  have hg : Tendsto (fun δ => divisionContinuationGradient (path δ (anchor + 1)) (anchor + 1) i)
      (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    apply squeeze_zero_norm' (a := fun δ : ℝ => δ * C) ?_ (by simpa using hto.mul_const C)
    filter_upwards [hδ, hC] with δ hpos hbound
    rw [divisionContinuationGradient, hsample, hweights hpos, divisionBatchGradient_largeRate _ _ _ hpos,
      Real.norm_eq_abs, abs_mul, abs_neg, abs_of_pos hpos]
    exact mul_le_mul_of_nonneg_left hbound hpos.le
  have hdir : Tendsto (fun δ => divisionNativeDirection (path δ (anchor + 1)) (anchor + 1) i)
      (𝓝[>] (0 : ℝ)) (𝓝 (divisionZeroGradientDirection u i)) := by
    have hm := tendsto_const_nhds (x := (u.optimizer i).moment)
      (f := 𝓝[>] (0 : ℝ))
    have hv := tendsto_const_nhds (x := (u.optimizer i).variance)
      (f := 𝓝[>] (0 : ℝ))
    apply (tendsto_divisionBufferDirection hm hv hg (u.optimizer i).clock).congr'
    exact Eventually.of_forall fun δ => by
      obtain ⟨_, _, hb⟩ := divisionStep_data_and_buffers (hfirst δ) hu
      obtain ⟨hm, hv, hc⟩ := hb i
      simp only [divisionNativeDirection, hm, hv, hc]
  have hv : Tendsto (fun δ => v δ i) (𝓝[>] (0 : ℝ)) (𝓝 (v 0 i)) := by
    simpa only [v, divisionReciprocalRateWeights, zero_mul, sub_zero] using
      (tendsto_const_nhds.sub (hto.mul_const (s.weights i)))
  have hr : Tendsto second (𝓝[>] (0 : ℝ)) (𝓝 100) := by
    simpa only [second, mul_zero, add_zero, mul_one] using
      (((tendsto_const_nhds (x := (1 : ℝ))).add (hto.const_mul κ)).const_mul (100 : ℝ))
  apply ((hv.const_mul κ).sub (hr.mul hdir)).congr'
  filter_upwards [hδ] with δ hpos
  rw [show anchor + 2 = (anchor + 1) + 1 by omega, divisionAdamW_weight_succ (hpath δ), hweights hpos]
  have hrate : divisionPairedRates oldRate anchor κ δ (anchor + 1) = second δ := by
    simp [divisionPairedRates, second, show ¬anchor + 1 < anchor by omega]
  rw [hrate]
  dsimp only [second]
  field_simp [hpos.ne']
  ring

/-- An affine-line point in an open region gives two finite positive
updates into that region and a vanishing positive continuation with a
limit in the same region. All rates before the anchor are preserved. -/
theorem divisionContinuation_limit_mem_of_paired_rates
    {seed : UInt32} {oldRate : ℕ → ℝ} {anchor : ℕ} {s u : DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hu : divisionAdamWStepWithRate 1 (2000 + anchor) s = some u)
    (hpositive : ∀ t < anchor, 0 < oldRate t) (κ : ℝ)
    (hbounded : ∀ i, ∃ C : ℝ, ∀ᶠ δ in 𝓝[>] (0 : ℝ),
      |divisionBatchGradient (CapriMini.epsilon * δ ^ 2)
        (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) δ)
        (divisionContinuationSample u (anchor + 1)).2 i| ≤ C)
    {S : Set (Weights 8 16 4)} (hS : IsOpen S)
    (hmem : (fun i => κ * divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0 i -
      100 * divisionZeroGradientDirection u i) ∈ S) :
    ∃ (δ : ℝ) (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      0 < δ ∧ rate anchor = δ⁻¹ ∧ rate (anchor + 1) = 100 * (1 + κ * δ) ∧
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ w ∈ S := by
  choose path hpath using fun (δ : ℝ) t =>
    divisionAdamWContinuation_total (divisionPairedRates oldRate anchor κ δ) t seed
  have hnear := (divisionPairedRates_weights_tendsto hs hu κ hpath hbounded).eventually_mem
    (hS.mem_nhds hmem)
  have hpositiveSecond : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < 1 + κ * δ := by
    have h : Continuous (fun δ : ℝ => 1 + κ * δ) :=
      continuous_const.add (continuous_id.const_mul κ)
    exact h.continuousAt.continuousWithinAt.tendsto.eventually_const_lt (by simp)
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  have hpositiveDelta : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  obtain ⟨δ, htarget, hδ, hsecond⟩ :=
    (hnear.and (hpositiveDelta.and hpositiveSecond)).exists
  have hpre (t : ℕ) : 0 < divisionPairedRates oldRate anchor κ δ t := by
    unfold divisionPairedRates
    split_ifs with h h
    · exact hpositive t h
    · exact inv_pos.mpr hδ
    · exact mul_pos (by norm_num) hsecond
  obtain ⟨rate, state, w, hprefix, hrun, _, _, hpos, hzero, hlim, hw⟩ :=
    division_adamW_limit_mem_of_reached_open hS (hpath δ (anchor + 2)) (fun t _ => hpre t) htarget
  have ha : rate anchor = δ⁻¹ := (hprefix anchor (by omega)).trans (by simp [divisionPairedRates])
  have hb : rate (anchor + 1) = 100 * (1 + κ * δ) :=
    (hprefix (anchor + 1) (by omega)).trans (by
      simp [divisionPairedRates, show ¬anchor + 1 < anchor by omega])
  exact ⟨δ, rate, state, w, hδ, ha, hb,
    fun t ht => (hprefix t (by omega)).trans (by simp [divisionPairedRates, ht]),
    hpos, hzero, hrun, hlim, hw⟩

example (w d : Weights 8 16 4) (i : Coordinate 8 16 4) :=
  divisionBatchGradient_largeRate w d [] (δ := 1 / 2) (by norm_num) i

end Transformer.Rotate90.CapriMicro
