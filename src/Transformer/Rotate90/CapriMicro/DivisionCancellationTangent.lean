module

public import Transformer.Rotate90.CapriMicro.DivisionTrainingGradientTangent
public import Transformer.Rotate90.CapriMicro.DivisionAdamWNegation

/-!
# Both signs of a phase moment at reachable weights

Source: `review/flat_spectrum.md`, *Returning directly from a large signed scale*.
A positive rate close to 100 restores the original weight scale and
leaves a first-order displacement from the frozen adaptive direction.
The sign of the large starting scale selects either sign of that displacement.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set Grokking.AdamW
open scoped Topology

/-- From a regular reached line the near-cancellation step traces a
curve of reachable weights with either sign of the first-moment tangent. -/
theorem divisionReached_signed_phase_tangent {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y)
    (phase : ℕ) {sign : ℝ} (hsign : sign = 1 ∨ sign = -1) :
    let v := (-10000000000 * sign : ℝ) • divisionZeroEpsilonPhaseMoment w p batch phase
    ∃ curve : ℝ → Weights 8 16 4, curve 0 = w ∧ HasDerivWithinAt curve v (Ioi 0) 0 ∧
      ∀ᶠ t in 𝓝[>] (0 : ℝ), curve t ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  let R := {v : Weights 8 16 4 | divisionBatchNonzeroPreactivations v (List.finRange 9312)}
  let x (t : ℝ) := sign • (t⁻¹ • w)
  let η (t : ℝ) := 100 * (1 - sign * t)
  let curve (t : ℝ) := if 0 < t then divisionFrozenPhaseStep (x t) p batch phase (η t) else w
  let M := divisionZeroEpsilonPhaseMoment w p batch phase
  have h₀ : curve 0 = w := ite_eq_right (lt_irrefl _)
  have hsquare : sign * sign = 1 := by rcases hsign with rfl | rfl <;> norm_num
  have ht : Tendsto (fun t : ℝ => t) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have htpos : ∀ᶠ t : ℝ in 𝓝[>] (0 : ℝ), 0 < t := self_mem_nhdsWithin
  have hη : Tendsto η (𝓝[>] (0 : ℝ)) (𝓝 100) := by
    simpa only [η, mul_zero, sub_zero, mul_one] using
      ((tendsto_const_nhds (x := (1 : ℝ))).sub (ht.const_mul sign)).const_mul (100 : ℝ)
  have hzero (r i) := continuousAt_divisionBatchGradient_zeroEpsilon (batch r) (fun slot _ => hreg slot) i
  have hd (i : Coordinate 8 16 4) :
      Tendsto (fun t => divisionFrozenCycleDirection (x t) p batch i phase / t)
        (𝓝[>] (0 : ℝ)) (𝓝 (sign * (M i / (1 / 100000000)))) := by
    have hw : Tendsto (fun t : ℝ => t • (t⁻¹ • w)) (𝓝[>] (0 : ℝ)) (𝓝 w) :=
      tendsto_const_nhds.congr' (htpos.mono fun t h => by
        change w = t • (t⁻¹ • w)
        rw [smul_smul, mul_inv_cancel₀ h.ne', one_smul])
    have h := (tendsto_divisionFrozenCycleDirection_div_scale_of_normalized ht htpos hw hzero p phase i).const_mul sign
    refine h.congr' (Eventually.of_forall fun t => ?_)
    rcases hsign with rfl | rfl
    · simp only [x, one_smul, one_mul]
    · simp only [x, neg_smul, one_smul, divisionFrozenCycleDirection_neg, neg_mul, one_mul, neg_div]
  have hder : HasDerivWithinAt curve ((-10000000000 * sign : ℝ) • M) (Ioi 0) 0 := by
    apply hasDerivWithinAt_pi.mpr
    intro i
    rw [hasDerivWithinAt_iff_tendsto_slope' (lt_irrefl _)]
    have h := hη.neg.mul (hd i)
    have hlim : -(100 : ℝ) * (sign * (M i / (1 / 100000000))) =
        (((-10000000000 * sign : ℝ) • M) i) := by
      simp only [Pi.smul_apply, smul_eq_mul]
      ring
    rw [hlim] at h
    apply h.congr'
    filter_upwards [htpos] with t ht
    have hval : curve t = divisionFrozenPhaseStep (x t) p batch phase (η t) := ite_eq_left ht
    have hrestore : (1 - η t / 100) * x t i = w i := by
      have he : 1 - η t / 100 = sign * t := by dsimp only [η]; ring
      rw [he]
      change (sign * t) * (sign * (t⁻¹ * w i)) = w i
      calc
        _ = (sign * sign) * (t * t⁻¹) * w i := by ring
        _ = _ := by rw [hsquare, mul_inv_cancel₀ ht.ne', one_mul, one_mul]
    simp only [slope_def_field, h₀, hval, divisionFrozenPhaseStep, hrestore, sub_zero]
    ring
  have hnative := eventually_divisionNativeNonzeroGates_of_normalized ht htpos
    (weight := fun _ => w) tendsto_const_nhds hreg
  refine ⟨curve, h₀, hder, ?_⟩
  filter_upwards [htpos, hη.eventually_const_lt (by norm_num : 0 < (100 : ℝ)), hnative] with t ht hrate hbase
  have hgate : x t ∈ R := by
    change divisionBatchNonzeroPreactivations (x t) (List.finRange 9312)
    rcases hsign with rfl | rfl
    · simpa only [x, one_smul] using hbase
    · simpa only [x, neg_smul, one_smul, divisionBatchNonzeroPreactivations_neg_iff] using hbase
  have hin : x t ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
    change sign • (t⁻¹ • w) ∈ _
    rw [smul_smul]
    exact hline _
  have hgrad (v : Weights 8 16 4) (hv : v ∈ R) (b : List (Fin 9312)) :
      ContinuousAt (fun u => divisionBatchGradient CapriMini.epsilon u b) v :=
    continuousAt_divisionBatchGradient b (fun slot _ => hv slot (List.mem_finRange slot))
  rw [show curve t = divisionFrozenPhaseStep (x t) p batch phase (η t) from ite_eq_left ht]
  exact closure_divisionReachedWeights_frozen_step href hp hperiod hbatch isOpen_divisionNativeNonzeroGates
    hgrad hgate hin phase hrate

/-- A smooth score minimized locally in the closure of actual reached
weights annihilates the phase moments at any regular reached line. -/
theorem divisionReached_phase_annihilated_of_local_minimum {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y)
    {score : Weights 8 16 4 → ℝ} {D : Weights 8 16 4 →L[ℝ] ℝ} (hscore : HasFDerivAt score D w)
    (hmin : ∀ᶠ v in 𝓝[closure (divisionReachedWeights seed prefixRate anchor)] w, score w ≤ score v)
    (phase : ℕ) : D (divisionZeroEpsilonPhaseMoment w p batch phase) = 0 := by
  let M := divisionZeroEpsilonPhaseMoment w p batch phase
  have hsignNonneg (s : ℝ) (hs : s = 1 ∨ s = -1) : 0 ≤ D ((-10000000000 * s : ℝ) • M) := by
    by_contra! hneg
    obtain ⟨curve, h₀, hder, hcurve⟩ :=
      divisionReached_signed_phase_tangent href hp hperiod hbatch hline hreg phase hs
    have hw : Tendsto curve (𝓝[>] (0 : ℝ)) (𝓝 w) := h₀ ▸ hder.continuousWithinAt.tendsto
    have hwithin := tendsto_nhdsWithin_iff.mpr ⟨hw, hcurve⟩
    have hle := hwithin.eventually hmin
    have hlt := eventually_scores_lt_of_right_tangent (I := Unit) h₀ hder (fun _ => hscore) (fun _ => hneg)
    let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
    obtain ⟨t, hle, hlt⟩ := (hle.and hlt).exists
    exact (not_lt_of_ge hle) (hlt ())
  have hplus := hsignNonneg 1 (Or.inl rfl)
  have hminus := hsignNonneg (-1) (Or.inr rfl)
  simp only [map_smul, smul_eq_mul, mul_one, mul_neg, neg_mul] at hplus hminus
  linarith only [hplus, hminus]

/-- The full split gradient has zero score derivative at a regular
reached line that minimizes the score locally among reachable weights. -/
theorem divisionReached_trainingMean_annihilated_of_local_minimum {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y)
    {score : Weights 8 16 4 → ℝ} {D : Weights 8 16 4 →L[ℝ] ℝ} (hscore : HasFDerivAt score D w)
    (hmin : ∀ᶠ v in 𝓝[closure (divisionReachedWeights seed prefixRate anchor)] w, score w ≤ score v) :
    D (divisionTrainingMeanGradient (reference 0).table w) = 0 := by
  obtain ⟨cut, p, σ, batch, hp, _, hperiod, hbatch⟩ := divisionContinuation_batch_cycle_factored href
  let q := 10 * (orderOf σ * p)
  have hq : 0 < q := Nat.mul_pos (by decide) (Nat.mul_pos (orderOf_pos σ) hp)
  have hphase := divisionReached_phase_annihilated_of_local_minimum href hq hperiod
    (eventually_atTop.mpr ⟨10 * cut, hbatch⟩) hline hreg hscore hmin
  have h := congrArg D (divisionEpochRateShare_phaseMean_eq_training (p := q) href hbatch
    (cut + 1) (by omega) (by omega) w)
  simp only [map_sum, map_add, map_smul, smul_eq_mul, hphase, mul_zero, sum_const_zero, add_zero] at h
  linarith only [h]

end Transformer.Rotate90.CapriMicro
