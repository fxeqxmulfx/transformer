module

public import Transformer.Rotate90.CapriMicro.DivisionDecayWindowCone

/-!
# The sampler span at a regular training-stationary point

Source: `review/flat_spectrum.md`, *Changing the training tangent within
the sampler span*. Small signed changes in sampler moments can be added
to the full training tangent. When that tangent is zero, the entire
span of native batch gradients is available for the joint inward test.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Grokking.AdamW
open scoped Topology

/-- Directions along which a line segment about a point stays in a cone. -/
private def coneDirections (C : ConvexCone ℝ (Weights 8 16 4)) (base : Weights 8 16 4)
    (hbase : base ∈ C) : Submodule ℝ (Weights 8 16 4) where
  carrier := {v | ∀ᶠ t : ℝ in 𝓝 0, base + t • v ∈ C}
  zero_mem' := by
    change ∀ᶠ t : ℝ in 𝓝 0, base + t • (0 : Weights 8 16 4) ∈ C
    simpa only [smul_zero, add_zero] using Eventually.of_forall (fun (_ : ℝ) => hbase)
  add_mem' := by
    intro v u hv hu
    have hscale : Tendsto (fun t : ℝ => 2 * t) (𝓝 0) (𝓝 0) := by
      have h : ContinuousAt (fun t : ℝ => 2 * t) 0 := (continuous_id.const_mul (2 : ℝ)).continuousAt
      simpa only [mul_zero] using h.tendsto
    filter_upwards [hscale.eventually hv, hscale.eventually hu] with t ht ht'
    have hp := C.smul_mem (by norm_num : (0 : ℝ) < 1 / 2) (C.add_mem ht ht')
    convert hp using 1
    funext i
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  smul_mem' := by
    intro a v hv
    have hscale : Tendsto (fun t : ℝ => t * a) (𝓝 0) (𝓝 0) := by
      have h : ContinuousAt (fun t : ℝ => t * a) 0 := (continuous_id.mul_const a).continuousAt
      simpa only [zero_mul] using h.tendsto
    exact (hscale.eventually hv).mono fun t ht => by simpa only [mul_smul] using ht

private theorem divisionZeroEpsilonPhaseMoment_periodic (w : Weights 8 16 4) {p : ℕ} (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p) :
    Function.Periodic (divisionZeroEpsilonPhaseMoment w p batch) p := by
  intro t
  funext i
  unfold divisionZeroEpsilonPhaseMoment
  rw [show t + p + 1 = (t + 1) + p by omega]
  exact periodicMoment_periodic (9 / 10) p _ hp (by norm_num) (by norm_num)
    (hperiod.comp fun b => divisionBatchGradient 0 w b i) (t + 1)

/-- An arbitrary direction in the phase-moment span can perturb the
whole training gradient by sufficiently small amounts of either sign. -/
theorem divisionDecayWindowCone_around_phaseSpan {seed : UInt32}
    {referenceRate : ℕ → ℝ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p cut : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : ∀ t, cut ≤ t → (divisionContinuationSample (reference t) t).2 = batch t)
    (w : Weights 8 16 4) {a : ℝ} (n : ℕ) (hshare : (96 / 193 : ℝ) < divisionDecayPhaseShare a n)
    (hsmall : divisionDecayPhaseShare a n < 1) {v : Weights 8 16 4}
    (hv : v ∈ Submodule.span ℝ (range (divisionZeroEpsilonPhaseMoment w p batch))) :
    ∀ᶠ t : ℝ in 𝓝 0, divisionTrainingMeanGradient (reference 0).table w + t • v ∈
      divisionDecayWindowCone w p batch a n := by
  let M := divisionZeroEpsilonPhaseMoment w p batch
  let G := divisionTrainingMeanGradient (reference 0).table w
  let C := divisionDecayWindowCone w p batch a n
  have hphase (r : ℕ) : ∃ radius > (0 : ℝ), ∀ t : ℝ, |t| ≤ radius → G + t • M r ∈ C := by
    let u := r + (cut + 10) * p
    have hu : cut + 10 ≤ u :=
      (Nat.le_mul_of_pos_right _ hp).trans (Nat.le_add_left _ _)
    let epoch := u / 10
    let j : Fin 10 := ⟨u % 10, Nat.mod_lt _ (by decide)⟩
    have he : 10 * epoch + j.val = u := by simpa only [epoch, j, Nat.add_comm] using Nat.mod_add_div u 10
    have hj := j.isLt
    have hm : M u = M r := (divisionZeroEpsilonPhaseMoment_periodic w hp hperiod).nat_mul (cut + 10) r
    obtain ⟨radius, hr, h⟩ := divisionDecayWindowCone_around_epochPhase (p := p) href hbatch
      epoch (by omega) (by omega) w n hshare hsmall j
    rw [he] at h
    refine ⟨radius, hr, fun t ht => ?_⟩
    rw [← hm]
    exact h t ht
  have hG : G ∈ C := by
    obtain ⟨radius, hr, h⟩ := hphase 0
    simpa only [zero_smul, add_zero] using h 0 (by simpa only [abs_zero] using hr.le)
  have hspan : Submodule.span ℝ (range M) ≤ coneDirections C G hG := by
    apply Submodule.span_le.mpr (range_subset_iff.mpr ?_)
    intro r
    change ∀ᶠ t : ℝ in 𝓝 0, G + t • M r ∈ C
    obtain ⟨radius, hr, h⟩ := hphase r
    refine Metric.eventually_nhds_iff_ball.mpr ⟨radius, hr, fun t ht => h t ?_⟩
    exact (by simpa only [Metric.mem_ball, Real.dist_eq, sub_zero] using ht : |t| < radius).le
  exact hspan hv

/-- The fresh minibatch gradient is a signed combination of two steady
moments on the same periodic sampler. -/
theorem divisionBatchGradient_mem_phaseSpan (w : Weights 8 16 4) {p : ℕ} (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p) (t : ℕ) :
    (fun i => divisionBatchGradient 0 w (batch t) i) ∈
      Submodule.span ℝ (range (divisionZeroEpsilonPhaseMoment w p batch)) := by
  let M := divisionZeroEpsilonPhaseMoment w p batch
  have heq : (fun i => divisionBatchGradient 0 w (batch t) i) =
      (10 : ℝ) • M (t + p) - (9 : ℝ) • M (t + p - 1) := by
    funext i
    let g (s : ℕ) := divisionBatchGradient 0 w (batch s) i
    let m := periodicMoment (9 / 10) p g
    have hrec : m (t + p + 1) = (9 / 10) * m (t + p) + (1 - 9 / 10) * g (t + p) := rfl
    have hg : g (t + p) = g t := congrArg (fun b => divisionBatchGradient 0 w b i) (hperiod t)
    rw [hg] at hrec
    change g t = 10 * m (t + p + 1) - 9 * m (t + p - 1 + 1)
    rw [show t + p - 1 + 1 = t + p by omega]
    linarith only [hrec]
  rw [heq]
  exact Submodule.sub_mem _ (Submodule.smul_mem _ _ (Submodule.subset_span (mem_range_self (t + p))))
    (Submodule.smul_mem _ _ (Submodule.subset_span (mem_range_self (t + p - 1))))

/-- At a regular reached line where the full zero-epsilon training
gradient vanishes, every signed combination of the native batch
gradients is one reachable right tangent. -/
theorem hasDivisionReachedLineTangent_trainingStationary_batchSpan {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p cut : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : ∀ t, cut ≤ t → (divisionContinuationSample (reference t) t).2 = batch t)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y)
    (hG : divisionTrainingMeanGradient (reference 0).table w = 0) {v : Weights 8 16 4}
    (hv : v ∈ Submodule.span ℝ (range (fun t i => divisionBatchGradient 0 w (batch t) i))) :
    HasDivisionReachedLineTangent (closure (divisionReachedWeights seed prefixRate anchor)) w v := by
  have hs : Submodule.span ℝ (range (fun t i => divisionBatchGradient 0 w (batch t) i)) ≤
      Submodule.span ℝ (range (divisionZeroEpsilonPhaseMoment w p batch)) :=
    Submodule.span_le.mpr (range_subset_iff.mpr (divisionBatchGradient_mem_phaseSpan w hp hperiod))
  obtain ⟨a, ha, n, hn⟩ := exists_divisionDecayPhaseShare_gt (earlier := 1)
    (later := (96 / 193 : ℝ)) (by norm_num)
  rw [mul_one] at hn
  have h := divisionDecayWindowCone_around_phaseSpan href hp hperiod hbatch w n hn
    ((divisionDecayPhaseShare_lt_half ha n).trans (by norm_num)) (hs hv)
  simp only [hG, zero_add] at h
  have ht : ∀ᶠ t : ℝ in 𝓝[>] (0 : ℝ), 0 < t := self_mem_nhdsWithin
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨t, ht, htmem⟩ := (ht.and (h.filter_mono nhdsWithin_le_nhds)).exists
  have hmem := (divisionDecayWindowCone w p batch a n).smul_mem (inv_pos.mpr ht) htmem
  rw [smul_smul, inv_mul_cancel₀ ht.ne', one_smul] at hmem
  exact divisionDecayWindowCone_tangent href hp hperiod (eventually_atTop.mpr ⟨cut, hbatch⟩) hline hreg ha n hmem

/-- One direction in the signed batch span at a training-stationary
point suffices for the exact two unit budgets and the held-out affine
certificate at a common native limit, including the zero numerator. -/
theorem division_adamW_limit_of_stationary_batchSpan_affine_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p cut : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : ∀ t, cut ≤ t → (divisionContinuationSample (reference t) t).2 = batch t)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y)
    (hG : divisionTrainingMeanGradient (reference 0).table w = 0) {v : Weights 8 16 4}
    (hv : v ∈ Submodule.span ℝ (range (fun t i => divisionBatchGradient 0 w (batch t) i)))
    (χ : MulChar (ZMod 97) ℂ)
    (hspec : HasDivisionInwardSpectralBudgets χ (divisionObserved (reference 0).table) w v)
    (haffine : HasDivisionInwardAffineSupports χ (divisionObserved (reference 0).table) w v) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      let observed := divisionObserved (state 0).table
      limit ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed limit ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed limit margin := by
  let observed := divisionObserved (reference 0).table
  have ht := hasDivisionReachedLineTangent_trainingStationary_batchSpan href hp hperiod hbatch hline hreg hG hv
  obtain ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, hspec', hrec⟩ :=
    HasDivisionReachedLineTangent.limit_exact_inward href ht χ (isOpen_divisionAffineRecovery χ observed) hspec (by
      intro curve h₀ hder
      exact eventually_divisionAffineRecovery_of_inward χ observed hder (by simpa only [h₀] using haffine))
  have hrec' : HasDivisionAffineRecovery χ (divisionObserved (state 0).table) limit :=
    (divisionContinuation_sampler_independent hrun href 0).2.1.symm ▸ hrec
  exact ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, hspec', hrec',
    division_heldoutMargin_of_affine_recovery χ _ limit hrec'⟩

example (w : Weights 8 16 4) (batch : List (Fin 9312)) :
    (fun i => divisionBatchGradient 0 w batch i) ∈
      Submodule.span ℝ (range (divisionZeroEpsilonPhaseMoment w 1 (fun _ => batch))) :=
  divisionBatchGradient_mem_phaseSpan w (by decide) (fun _ => rfl) 0

end Transformer.Rotate90.CapriMicro
