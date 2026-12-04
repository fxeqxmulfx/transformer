module

public import Transformer.Rotate90.CapriMicro.DivisionResidualTraining
public import Transformer.Rotate90.CapriMicro.ResidualExponentialContinuity
public import Transformer.Rotate90.CapriMicro.ZeroEpsilonContinuity
public import Transformer.Rotate90.CapriMicro.DivisionSeedEpsilonCutoff

/-!
# A small-epsilon exclusion test for training code error

Source: `review/flat_spectrum.md`, *A small-epsilon exclusion from the
training budget*. Strictly passing lower thresholds at the regular
zero-epsilon prefix persist at all sufficiently small positive epsilons.
The thresholds use one fixed direction per observed cell.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Landscape.Neural Scale
open scoped Topology

private theorem zeroEpsilonStackRegular_take {w : Weights 8 16 4}
    (layers : List (Fin 4)) {x : Channel 8 → ℝ} (h : ZeroEpsilonStackRegular w layers x)
    (first : ℕ) : ZeroEpsilonStackRegular w (layers.take first) x := by
  induction layers generalizing x first with
  | nil => cases first <;> exact h
  | cons j layers ih =>
    cases first with
    | zero => simp [ZeroEpsilonStackRegular]
    | succ first =>
      obtain ⟨hblock, htail⟩ := h
      exact ⟨hblock, ih htail first⟩

/-- The lower and upper relative exponential bounds vary continuously as
epsilon tends to zero on a regular forward prefix. -/
theorem continuousAt_zero_divisionResidualOdds (first : ℕ) (w : Weights 8 16 4)
    (a b correct : Token) (hreg : ZeroEpsilonRegular w a b)
    (weight : Token → ℝ) (hw : ∀ q ≠ correct, 0 ≤ weight q) :
    ContinuousAt (fun eps => divisionResidualOddsLower first eps w a b correct weight) 0 ∧
      ContinuousAt (fun eps => divisionResidualOddsUpper first eps w a b correct weight) 0 := by
  let E (eps : ℝ) := CapriNorm.WithEpsilon.rows eps w
  let input (eps : ℝ) := tiedInput (E eps) a b
  have hE (q : Token) : ContinuousAt (fun eps => E eps q) 0 :=
    continuousAt_rmsNorm_varying continuous_id.continuousAt continuousAt_const
      (by simpa only [zero_add] using hreg.1 q)
  have hin : ContinuousAt input 0 := by
    refine continuousAt_pi.mpr fun i => (continuousAt_pi.mp (hE a) i).add ?_
    unfold rotate90
    split_ifs
    · exact (continuousAt_pi.mp (hE b) _).neg
    · exact continuousAt_pi.mp (hE b) _
  have hstate : ContinuousAt (fun eps => divisionPrefixHidden first eps w a b) 0 := by
    simp only [divisionPrefixHidden, CapriNorm.layers, List.ofFn_eq_map, ← List.map_take]
    exact continuousAt_zeroEpsilonStack (w := fun _ => w) continuous_id.continuousAt rfl
      continuousAt_const _ hin (zeroEpsilonStackRegular_take _ hreg.2 first)
  have hdiff (q : Token) : ContinuousAt (fun eps => divisionReadoutDifference eps w correct q) 0 :=
    continuousAt_pi.mpr fun i => (continuousAt_pi.mp (hE q) i).sub (continuousAt_pi.mp (hE correct) i)
  have hscore (q : Token) : ContinuousAt (fun eps => divisionPrefixRelativeScore first eps w a b correct q) 0 :=
    tendsto_finsetSum univ fun i _ => (continuousAt_pi.mp hstate i).mul (continuousAt_pi.mp (hdiff q) i)
  exact ⟨continuousAt_residualExponentialLower _ _ _
      (fun q hq => hw q (mem_erase.mp hq).1) (fun q _ => hscore q) (fun q _ => hdiff q),
    continuousAt_residualExponentialUpper _ _ _ (fun q _ => hscore q) (fun q _ => hdiff q)⟩

/-- Strict lower thresholds whose squared sum exceeds the unit budget at
zero epsilon rule out the budget at all sufficiently small positive epsilons. -/
theorem division_exists_small_epsilon_training_obstruction (χ : MulChar (ZMod 97) ℂ)
    (first : ℕ) (w : Weights 8 16 4) (observed subset : Finset (Token × Fin 96))
    (hsub : subset ⊆ observed) (direction : Token × Fin 96 → ℂ)
    (threshold : Token × Fin 96 → ℝ) (hnonneg : ∀ cell ∈ subset, 0 ≤ threshold cell)
    (hunit : ∀ cell ∈ subset, ‖direction cell‖ ≤ 1)
    (hreg : ∀ cell ∈ subset, ZeroEpsilonRegular w cell.1 (divisionDenominator cell.2))
    (hstrict : ∀ cell ∈ subset, let b := divisionDenominator cell.2
      let y := division97Label cell.1 b
      let d := divisionPhaseErrorWeight χ (direction cell) y
      threshold cell + divisionResidualOddsUpper first 0 w cell.1 b y (fun q => max 0 (threshold cell - d q)) <
        divisionResidualOddsLower first 0 w cell.1 b y (fun q => max 0 (d q - threshold cell)))
    (hbudget : 1 < ∑ cell ∈ subset, threshold cell ^ 2) :
    ∃ cutoff > 0, ∀ eps, 0 < eps → eps < cutoff →
      let X := divisionFeatureOfLogits χ (divisionLogitTable eps w)
      1 < ∑ cell ∈ observed, ‖X cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2 := by
  have hnear : ∀ᶠ eps : ℝ in 𝓝 0, ∀ cell ∈ subset,
      DivisionResidualTrainingThreshold χ first eps w cell (direction cell) (threshold cell) := by
    apply (eventually_all_finset subset).mpr
    intro cell hcell
    let b := divisionDenominator cell.2
    let y := division97Label cell.1 b
    let d := divisionPhaseErrorWeight χ (direction cell) y
    have hl := (continuousAt_zero_divisionResidualOdds first w cell.1 b y (hreg cell hcell)
      (fun q => max 0 (d q - threshold cell)) (fun _ _ => le_max_left _ _)).1
    have hu := (continuousAt_zero_divisionResidualOdds first w cell.1 b y (hreg cell hcell)
      (fun q => max 0 (threshold cell - d q)) (fun _ _ => le_max_left _ _)).2
    have hgap := hl.sub ((continuousAt_const (y := threshold cell)).add hu)
    exact (hgap.tendsto.eventually_const_lt (sub_pos.mpr (hstrict cell hcell))).mono fun _ h =>
      (sub_pos.mp h).le
  obtain ⟨cutoff, hpos, hwithin⟩ := Metric.eventually_nhds_iff.mp hnear
  refine ⟨cutoff, hpos, fun eps heps hcut => ?_⟩
  have hd : dist eps 0 < cutoff := by simpa [Real.dist_eq, abs_of_pos heps] using hcut
  exact hbudget.trans_le (division_training_sqError_ge_residualThresholds χ first heps w
    observed subset hsub threshold hnonneg
    (fun cell hc => ⟨direction cell, hunit cell hc, hwithin hd cell hc⟩))

/-- On either exact seeded direction, strict prefix thresholds at zero
epsilon confine every candidate for the training budget to a bounded
interval away from zero. -/
theorem division_seed_training_budget_epsilon_interval
    {seed : UInt32} (hseed : seed = 11 ∨ seed = 17) {s : DivisionAdamWState}
    (hs : divisionAdamWRun 2000 seed = some s) (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (first : ℕ) (subset : Finset (Token × Fin 96)) (hsub : subset ⊆ divisionObserved s.table)
    (direction : Token × Fin 96 → ℂ) (threshold : Token × Fin 96 → ℝ)
    (hnonneg : ∀ cell ∈ subset, 0 ≤ threshold cell) (hunit : ∀ cell ∈ subset, ‖direction cell‖ ≤ 1)
    (hreg : let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
      ∀ cell ∈ subset, ZeroEpsilonRegular v cell.1 (divisionDenominator cell.2))
    (hstrict : let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
      ∀ cell ∈ subset, let b := divisionDenominator cell.2
        let y := division97Label cell.1 b
        let d := divisionPhaseErrorWeight χ (direction cell) y
        threshold cell + divisionResidualOddsUpper first 0 v cell.1 b y (fun q => max 0 (threshold cell - d q)) <
          divisionResidualOddsLower first 0 v cell.1 b y (fun q => max 0 (d q - threshold cell)))
    (hthresholds : 1 < ∑ cell ∈ subset, threshold cell ^ 2) :
    let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
    ∃ cutoff > 0, ∀ eps, 0 < eps →
      (let X := divisionFeatureOfLogits χ (divisionLogitTable eps v)
       ∑ cell ∈ divisionObserved s.table, ‖X cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2 ≤ 1) →
      cutoff ≤ eps ∧ eps ≤ 4 * capriLogitBoundCoefficient v / Real.log 3072 := by
  obtain ⟨cutoff, hpos, hsmall⟩ := division_exists_small_epsilon_training_obstruction χ first
    (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0)
    (divisionObserved s.table) subset hsub direction threshold hnonneg hunit hreg hstrict hthresholds
  refine ⟨cutoff, hpos, fun eps heps hbudget => ⟨?_, ?_⟩⟩
  · exact le_of_not_gt fun hlt => (not_lt_of_ge hbudget) (hsmall eps heps hlt)
  · exact division_seed_effective_epsilon_le_of_training_budget hseed hs χ hχ heps hbudget

end Transformer.Rotate90.CapriMicro
