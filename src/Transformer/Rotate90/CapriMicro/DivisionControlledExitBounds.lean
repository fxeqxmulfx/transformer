module

public import Transformer.Rotate90.CapriMicro.DivisionControlledOffset
public import Transformer.Rotate90.CapriMicro.DivisionExpandedBuffers
public import Transformer.Rotate90.CapriMicro.DivisionLargeRate
public import Transformer.Rotate90.CapriMicro.DivisionLossBounds
public import Transformer.Grokking.FlatSpectrum.Training.Scope.CompletionDescent
public import Mathlib.Topology.MetricSpace.Thickening

/-!
# Training budget bounds on controlled AdamW exit scales

Source: `review/flat_spectrum.md`, *Training budget bounds on controlled exit
scales*. The retained moment offset vanishes with increasing window length.
Compact sets of failing pure scales therefore remain excluded at late windows.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Grokking.AdamW Grokking.FlatSpectrum.Training.Scope
open scoped Topology

private theorem divisionControlledDirectionLimit_eq_expanded
    {seed : UInt32} {rate : ℕ → ℝ} {base : DivisionAdamWState} {anchor : ℕ}
    (hbase : divisionAdamWContinuation rate (anchor + 1) seed = some base) (k : ℕ) :
    divisionControlledDirectionLimit base anchor k = divisionExpandedDirectionLimit base k := by
  funext i
  choose path hpath using fun t => divisionAdamWContinuation_total rate t seed
  have heq : path (anchor + 1) = base := Option.some.inj ((hpath _).symm.trans hbase)
  have hclock := divisionContinuation_clock_eq hpath i (anchor + 1)
  rw [heq] at hclock
  simp only [divisionControlledDirectionLimit, divisionControlledExitLimitBuffer, divisionMomentDivisor,
    divisionExpandedDirectionLimit, nextBufferDirection, hclock, Nat.add_assoc,
    zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero, add_zero, div_div]
  rw [pow_succ (9 / 10 : ℝ) k, pow_succ (98 / 100 : ℝ) k]
  simp only [mul_left_comm _ (_ ^ k), ← mul_assoc]

/-- As the expanded window grows, an exact post-launch reference carries
vanishing limiting adaptive directions into the cancellation step. -/
theorem divisionControlledDirectionLimit_tendsto_zero
    {seed : UInt32} {rate : ℕ → ℝ} {base : DivisionAdamWState} {anchor : ℕ}
    (hbase : divisionAdamWContinuation rate (anchor + 1) seed = some base) :
    Tendsto (divisionControlledDirectionLimit base anchor) atTop (𝓝 0) := by
  rw [show divisionControlledDirectionLimit base anchor = divisionExpandedDirectionLimit base from
    funext (divisionControlledDirectionLimit_eq_expanded hbase)]
  exact divisionExpandedDirectionLimit_tendsto_zero base

private theorem continuous_observedSquaredError_divisionFeature
    (χ : MulChar (ZMod 97) ℂ) (rows : Finset (Token × Fin 96)) :
    Continuous (fun w : Weights 8 16 4 =>
      observedSquaredError rows (divisionTargetFeature χ) (divisionFeature χ w)) := by
  apply continuous_finsetSum
  intro cell _
  have h := ((continuous_apply cell.2).comp (continuous_apply cell.1)).comp
    (continuous_divisionFeature χ)
  exact ((h.sub continuous_const).norm.pow 2)

/-- A compact set of signed scales whose pure ray fails the training budget
is eventually excluded for all controlled centers with those scales. -/
theorem divisionControlledOffsetCenter_eventually_training_excluded
    {seed : UInt32} {rate : ℕ → ℝ} (s : DivisionAdamWState)
    {base : DivisionAdamWState} {anchor : ℕ}
    (hbase : divisionAdamWContinuation rate (anchor + 1) seed = some base)
    (χ : MulChar (ZMod 97) ℂ) (rows : Finset (Token × Fin 96))
    {scales : Set ℝ} (hcompact : IsCompact scales)
    (hfail : let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ∀ κ ∈ scales, 1 < observedSquaredError rows (divisionTargetFeature χ) (divisionFeature χ (κ • v))) :
    ∀ᶠ k in atTop, ∀ κ ∈ scales, 1 < observedSquaredError rows (divisionTargetFeature χ)
      (divisionFeature χ (divisionControlledOffsetCenter s base anchor k κ)) := by
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  let loss (w : Weights 8 16 4) :=
    observedSquaredError rows (divisionTargetFeature χ) (divisionFeature χ w)
  have hOpen : IsOpen {w | 1 < loss w} :=
    isOpen_lt continuous_const (continuous_observedSquaredError_divisionFeature χ rows)
  have himage : IsCompact ((fun κ : ℝ => κ • v) '' scales) :=
    hcompact.image (continuous_id.smul continuous_const)
  have hsubset : (fun κ : ℝ => κ • v) '' scales ⊆ {w | 1 < loss w} := by
    rintro _ ⟨κ, hκ, rfl⟩
    exact hfail κ hκ
  obtain ⟨radius, hpos, hthick⟩ := himage.exists_thickening_subset_open hOpen hsubset
  have hoffset : Tendsto (fun k => (-100 : ℝ) • divisionControlledDirectionLimit base anchor k)
      atTop (𝓝 0) := by
    simpa only [smul_zero] using
      (tendsto_const_nhds (x := (-100 : ℝ))).smul (divisionControlledDirectionLimit_tendsto_zero hbase)
  filter_upwards [Metric.tendsto_nhds.mp hoffset radius hpos] with k hk
  intro κ hκ
  apply hthick
  refine Metric.mem_thickening_iff.mpr ⟨κ • v, ⟨κ, hκ, rfl⟩, ?_⟩
  have hcenter : divisionControlledOffsetCenter s base anchor k κ =
      (-100 : ℝ) • divisionControlledDirectionLimit base anchor k + κ • v := by
    funext i
    simp only [divisionControlledOffsetCenter, v, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  rw [hcenter]
  rw [← dist_add_right _ _ (κ • v)] at hk
  simpa only [zero_add] using hk

/-- The phase error on a checked subset is jointly continuous in epsilon and
weights at its regular zero-epsilon evaluation. -/
private theorem continuousAt_divisionZeroEpsilonError
    (χ : MulChar (ZMod 97) ℂ) (rows : Finset (Token × Fin 96)) (v : Weights 8 16 4)
    (hreg : ∀ cell ∈ rows, ZeroEpsilonRegular v cell.1 (divisionDenominator cell.2)) :
    ContinuousAt (fun p : ℝ × Weights 8 16 4 => observedSquaredError rows (divisionTargetFeature χ)
      (divisionFeatureOfLogits χ (divisionLogitTable p.1 p.2))) (0, v) := by
  apply tendsto_finsetSum
  intro cell hcell
  have hz : ContinuousAt (fun p : ℝ × Weights 8 16 4 =>
      divisionLogitTable p.1 p.2 cell.1 cell.2) (0, v) :=
    continuousAt_capriLogits_zeroEpsilon continuous_fst.continuousAt rfl
      continuous_snd.continuousAt _ _ (hreg cell hcell)
  have hprobe : Continuous (fun z : Token → ℝ =>
      divisionFeatureOfLogits χ (fun _ _ => z) cell.1 cell.2) := by
    have hlift : Continuous (fun (z : Token → ℝ) (_ : Token) (_ : Fin 96) => z) :=
      continuous_pi fun _ => continuous_pi fun _ => continuous_id
    exact ((continuous_apply cell.2).comp (continuous_apply cell.1)).comp
      ((continuous_divisionFeatureOfLogits χ).comp hlift)
  exact (((hprobe.continuousAt.comp hz).sub continuousAt_const).norm.pow 2)

/-- A regular zero-epsilon obstruction on any observed subset excludes
both signs of sufficiently large scales, uniformly over offsets of norm
at most one. -/
theorem division_exists_large_scale_training_obstruction
    (χ : MulChar (ZMod 97) ℂ) (rows : Finset (Token × Fin 96)) (v : Weights 8 16 4)
    (hreg : ∀ cell ∈ rows, ZeroEpsilonRegular v cell.1 (divisionDenominator cell.2))
    (hfail : 1 < observedSquaredError rows (divisionTargetFeature χ)
      (divisionFeatureOfLogits χ (divisionLogitTable 0 v))) :
    ∃ cutoff > 0, ∀ (κ : ℝ) (offset : Weights 8 16 4), cutoff < |κ| → ‖offset‖ ≤ 1 →
      1 < observedSquaredError rows (divisionTargetFeature χ) (divisionFeature χ (κ • v + offset)) := by
  let adjusted (p : ℝ × Weights 8 16 4) := (CapriMini.epsilon * p.1 ^ 2, v + p.2)
  have hadjusted : Continuous adjusted :=
    (continuous_const.mul (continuous_fst.pow 2)).prodMk (continuous_const.add continuous_snd)
  have hzero : adjusted (0, 0) = (0, v) := by simp [adjusted]
  let loss (p : ℝ × Weights 8 16 4) := observedSquaredError rows (divisionTargetFeature χ)
    (divisionFeatureOfLogits χ (divisionLogitTable p.1 p.2))
  have hc : ContinuousAt loss (0, v) := continuousAt_divisionZeroEpsilonError χ rows v hreg
  have hc' : Tendsto (loss ∘ adjusted) (𝓝 (0, 0)) (𝓝 (loss (0, v))) := by
    exact hc.tendsto.comp (by rw [← hzero]; exact hadjusted.continuousAt)
  have hnear : ∀ᶠ p in 𝓝 (0, 0), 1 < loss (adjusted p) :=
    hc'.eventually_const_lt (show 1 < loss (0, v) from hfail)
  obtain ⟨radius, hpos, hnear⟩ := Metric.eventually_nhds_iff.mp hnear
  refine ⟨radius⁻¹, by positivity, fun κ offset hκ hoffset => ?_⟩
  have hne : κ ≠ 0 := by
    intro h
    rw [h, abs_zero] at hκ
    exact (not_lt_of_ge (show 0 ≤ radius⁻¹ by positivity)) hκ
  have hsmall : |κ⁻¹| < radius := by
    have h := one_div_lt_one_div_of_lt (show 0 < radius⁻¹ by positivity) hκ
    simpa only [one_div, inv_inv, abs_inv] using h
  have hnearby : dist (κ⁻¹, κ⁻¹ • offset) (0, 0) < radius := by
    rw [Prod.dist_eq, max_lt_iff]
    constructor
    · simpa only [Real.dist_eq, sub_zero] using hsmall
    · simpa only [dist_zero_right, norm_smul, Real.norm_eq_abs] using
        (mul_le_of_le_one_right (abs_nonneg κ⁻¹) hoffset).trans_lt hsmall
  have hbad := hnear hnearby
  have heq : divisionLogitTable CapriMini.epsilon (κ • v + offset) =
      divisionLogitTable (CapriMini.epsilon * (κ⁻¹) ^ 2) (v + κ⁻¹ • offset) := by
    have hw : κ • v + offset = fun i => κ * (v + κ⁻¹ • offset) i := by
      funext i
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, mul_add, ← mul_assoc, mul_inv_cancel₀ hne, one_mul]
    unfold divisionLogitTable
    rw [hw, capriLogits_nonzeroScale hne, div_eq_mul_inv, inv_pow]
  change 1 < observedSquaredError rows (divisionTargetFeature χ)
    (divisionFeatureOfLogits χ (divisionLogitTable CapriMini.epsilon (κ • v + offset)))
  rw [heq]
  exact hbad

example : ∃ base, divisionAdamWContinuation (fun _ => 1) 1 17 = some base ∧
    Tendsto (divisionControlledDirectionLimit base 0) atTop (𝓝 0) := by
  obtain ⟨base, hbase⟩ := divisionAdamWContinuation_total (fun _ => 1) 1 17
  exact ⟨base, hbase, divisionControlledDirectionLimit_tendsto_zero (anchor := 0) hbase⟩

example (s : DivisionAdamWState) {base : DivisionAdamWState}
    (hbase : divisionAdamWContinuation (fun _ => 1) 1 11 = some base)
    (χ : MulChar (ZMod 97) ℂ) (rows : Finset (Token × Fin 96)) :
    ∀ᶠ k in atTop, ∀ κ ∈ (∅ : Set ℝ), 1 < observedSquaredError rows (divisionTargetFeature χ)
      (divisionFeature χ (divisionControlledOffsetCenter s base 0 k κ)) :=
  divisionControlledOffsetCenter_eventually_training_excluded (anchor := 0)
    s hbase χ rows isCompact_empty (fun _ h => h.elim)

example (χ : MulChar (ZMod 97) ℂ) (rows : Finset (Token × Fin 96)) (v : Weights 8 16 4)
    (hreg : ∀ cell ∈ rows, ZeroEpsilonRegular v cell.1 (divisionDenominator cell.2))
    (hfail : 1 < observedSquaredError rows (divisionTargetFeature χ)
      (divisionFeatureOfLogits χ (divisionLogitTable 0 v))) :
    ∃ cutoff > 0, ∀ κ : ℝ, cutoff < |κ| →
      1 < observedSquaredError rows (divisionTargetFeature χ) (divisionFeature χ (κ • v)) := by
  obtain ⟨cutoff, hpos, hlarge⟩ := division_exists_large_scale_training_obstruction χ rows v hreg hfail
  exact ⟨cutoff, hpos, fun κ hκ => by simpa using hlarge κ 0 hκ (by simp)⟩

end Transformer.Rotate90.CapriMicro
