module

public import Transformer.Rotate90.CapriMicro.DivisionAnchorNorm
public import Transformer.Rotate90.CapriMicro.DivisionControlledExitBounds
public import Transformer.Rotate90.CapriMicro.DivisionSeedEpsilonCutoff

/-!
# A lower scale bound for controlled AdamW exits

Source: `review/flat_spectrum.md`, *Training budget bounds on controlled exit
scales*. Native epsilon and the observed nonzero-label counts give a
positive weight radius that excludes the training budget for both seeds.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Grokking.FlatSpectrum.Training.Scope
open CapriMini (epsilon)
open scoped Topology

/-- The radius below which every model fails the unit training phase
budget on the two fixed seeded splits. -/
noncomputable def divisionTrainingWeightRadius : ℝ := Real.sqrt (epsilon * Real.log 3072 / 2176)

theorem divisionTrainingWeightRadius_pos : 0 < divisionTrainingWeightRadius := by
  unfold divisionTrainingWeightRadius
  exact Real.sqrt_pos.2 (div_pos (mul_pos (by norm_num [epsilon]) (Real.log_pos (by norm_num))) (by norm_num))

/-- The unit training budget requires a nonzero native norm at a fixed
positive distance from zero on either exact seed. -/
theorem division_seed_trainingWeightRadius_le {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {s : DivisionAdamWState} (hs : divisionAdamWRun 2000 seed = some s)
    (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1) (w : Weights 8 16 4)
    (hbudget : observedSquaredError (divisionObserved s.table) (divisionTargetFeature χ)
      (divisionFeature χ w) ≤ 1) : divisionTrainingWeightRadius ≤ ‖w‖ := by
  obtain ⟨rows, hsub, hcard, hlabel⟩ := divisionSeed_observed_nonzero_subset hseed (divisionAdamWRun_split hs)
  have hE : 0 < epsilon := by norm_num [epsilon]
  have h := division_effective_epsilon_le_of_training_budget χ hχ w hE _ rows hsub
    (card_pos.mp (by omega)) hlabel hbudget
  have hcast : (3072 : ℝ) ≤ rows.card := by exact_mod_cast hcard
  have hlog := mul_le_mul_of_nonneg_left (Real.log_le_log (by norm_num) hcast) hE.le
  have hcoef := capriLogitBoundCoefficient_le w
  apply Real.sqrt_le_iff.mpr
  exact ⟨norm_nonneg _, (div_le_iff₀ (by norm_num)).mpr (by linarith only [h, hlog, hcoef])⟩

private theorem divisionReciprocalRateWeights_checkpoint_norm_le {seed : UInt32}
    {s : DivisionAdamWState} (hs : divisionAdamWRun 2000 seed = some s) :
    ‖divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0‖ ≤ 17 / 5 := by
  choose path hpath using fun t => divisionAdamWContinuation_total (fun _ => 1) t seed
  have heq : path 0 = s := Option.some.inj ((hpath 0).symm.trans hs)
  apply (pi_norm_le_iff_of_nonneg (by norm_num)).mpr
  intro i
  have hw : |s.weights i| ≤ 170 := (norm_le_pi_norm s.weights i).trans (divisionAdamW_checkpoint_norm_le hs)
  have hd := divisionNativeDirection_abs_le hpath 0 i
  rw [heq] at hd
  simp only [divisionReciprocalRateWeights, zero_mul, sub_zero, Real.norm_eq_abs]
  refine (abs_add_le _ _).trans ?_
  rw [abs_div, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 100)]
  linarith only [hw, hd]

private theorem divisionControlledOffsetCenter_eq_affine
    (s base : DivisionAdamWState) (k : ℕ) (κ : ℝ) :
    divisionControlledOffsetCenter s base 0 k κ =
      κ • divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0 +
        (-100 : ℝ) • divisionControlledDirectionLimit base 0 k := by
  funext i
  simp only [divisionControlledOffsetCenter, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

private theorem divisionControlledOffset_eventually_norm_lt
    {seed : UInt32} {rate : ℕ → ℝ} {base : DivisionAdamWState}
    (hbase : divisionAdamWContinuation rate 1 seed = some base) {radius : ℝ} (hr : 0 < radius) :
    ∀ᶠ k in atTop, ‖(-100 : ℝ) • divisionControlledDirectionLimit base 0 k‖ < radius := by
  have hoff : Tendsto (fun k => (-100 : ℝ) • divisionControlledDirectionLimit base 0 k) atTop (𝓝 0) := by
    simpa only [smul_zero] using (tendsto_const_nhds (x := (-100 : ℝ))).smul
      (divisionControlledDirectionLimit_tendsto_zero (anchor := 0) hbase)
  simpa only [dist_zero_right] using Metric.tendsto_nhds.mp hoff radius hr

/-- At the seeded 2,000-update anchor, all sufficiently late controlled
exits with small signed scale fail the exact training budget. -/
theorem division_seed_eventually_training_excluded_of_smallScale
    {seed : UInt32} (hseed : seed = 11 ∨ seed = 17) {s base : DivisionAdamWState}
    (hs : divisionAdamWRun 2000 seed = some s) {rate : ℕ → ℝ}
    (hbase : divisionAdamWContinuation rate 1 seed = some base)
    (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1) :
    ∀ᶠ k in atTop, ∀ κ : ℝ, |κ| ≤ 5 * divisionTrainingWeightRadius / 34 →
      1 < observedSquaredError (divisionObserved s.table) (divisionTargetFeature χ)
        (divisionFeature χ (divisionControlledOffsetCenter s base 0 k κ)) := by
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
  let offset (k : ℕ) := (-100 : ℝ) • divisionControlledDirectionLimit base 0 k
  filter_upwards [divisionControlledOffset_eventually_norm_lt hbase
    (half_pos divisionTrainingWeightRadius_pos)] with k hk
  intro κ hκ
  have hv : ‖κ • v‖ ≤ divisionTrainingWeightRadius / 2 := by
    rw [norm_smul, Real.norm_eq_abs]
    calc
      _ ≤ (5 * divisionTrainingWeightRadius / 34) * (17 / 5) :=
        mul_le_mul hκ (divisionReciprocalRateWeights_checkpoint_norm_le hs)
          (norm_nonneg _) ((abs_nonneg κ).trans hκ)
      _ = divisionTrainingWeightRadius / 2 := by ring
  have hsmall : ‖divisionControlledOffsetCenter s base 0 k κ‖ < divisionTrainingWeightRadius := by
    rw [divisionControlledOffsetCenter_eq_affine]
    exact (norm_add_le (κ • v) (offset k)).trans_lt (by linarith only [hv, show ‖offset k‖ < _ from hk])
  exact lt_of_not_ge fun h => (not_le_of_gt hsmall) (division_seed_trainingWeightRadius_le hseed hs χ hχ _ h)

/-- A strict zero-epsilon obstruction on observed cells confines all late
centers meeting the seeded training budget to a compact range of scales
bounded away from zero. The lower bound needs no regularity assumptions. -/
theorem division_seed_eventually_trainingScale_bounded
    {seed : UInt32} (hseed : seed = 11 ∨ seed = 17) {s base : DivisionAdamWState}
    (hs : divisionAdamWRun 2000 seed = some s) {rate : ℕ → ℝ}
    (hbase : divisionAdamWContinuation rate 1 seed = some base)
    (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1) (rows : Finset (Token × Fin 96))
    (hsub : rows ⊆ divisionObserved s.table)
    (hreg : let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
      ∀ cell ∈ rows, ZeroEpsilonRegular v cell.1 (divisionDenominator cell.2))
    (hfail : let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
      1 < observedSquaredError rows (divisionTargetFeature χ) (divisionFeatureOfLogits χ (divisionLogitTable 0 v))) :
    ∃ cutoff > 0, ∀ᶠ k in atTop, ∀ κ : ℝ,
      observedSquaredError (divisionObserved s.table) (divisionTargetFeature χ)
        (divisionFeature χ (divisionControlledOffsetCenter s base 0 k κ)) ≤ 1 →
      5 * divisionTrainingWeightRadius / 34 < |κ| ∧ |κ| ≤ cutoff := by
  obtain ⟨cutoff, hpos, hlarge⟩ := division_exists_large_scale_training_obstruction χ rows _ hreg hfail
  refine ⟨cutoff, hpos, ?_⟩
  filter_upwards [division_seed_eventually_training_excluded_of_smallScale hseed hs hbase χ hχ,
    divisionControlledOffset_eventually_norm_lt hbase (by norm_num : (0 : ℝ) < 1)] with k hsmall hoff
  intro κ hbudget
  refine ⟨lt_of_not_ge (fun h => (not_lt_of_ge hbudget) (hsmall κ h)), le_of_not_gt (fun h => ?_)⟩
  have hbad := hlarge κ _ h hoff.le
  rw [← divisionControlledOffsetCenter_eq_affine s base k κ] at hbad
  have hrows : observedSquaredError rows (divisionTargetFeature χ)
      (divisionFeature χ (divisionControlledOffsetCenter s base 0 k κ)) ≤ 1 :=
    (sum_le_sum_of_subset_of_nonneg hsub (fun _ _ _ => sq_nonneg _)).trans hbudget
  exact (not_lt_of_ge hrows) hbad

example (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1) :
    ∃ s base, divisionAdamWRun 2000 17 = some s ∧
      divisionAdamWContinuation (fun _ => 1) 1 17 = some base ∧
      ∀ᶠ k in atTop, 1 < observedSquaredError (divisionObserved s.table) (divisionTargetFeature χ)
        (divisionFeature χ (divisionControlledOffsetCenter s base 0 k 0)) := by
  obtain ⟨s, hs⟩ := divisionAdamWContinuation_total (fun _ => 1) 0 17
  obtain ⟨base, hbase⟩ := divisionAdamWContinuation_total (fun _ => 1) 1 17
  refine ⟨s, base, hs, hbase, ?_⟩
  have hcut : (0 : ℝ) ≤ 5 * divisionTrainingWeightRadius / 34 :=
    div_nonneg (mul_nonneg (by norm_num) divisionTrainingWeightRadius_pos.le) (by norm_num)
  exact (division_seed_eventually_training_excluded_of_smallScale (Or.inr rfl) hs hbase χ hχ).mono
    fun _ h => h 0 (by simpa only [abs_zero] using hcut)

end Transformer.Rotate90.CapriMicro
