module

public import Transformer.Rotate90.CapriMicro.DivisionWindowControlMap
public import Transformer.Rotate90.CapriMicro.DivisionControlledRecovery
public import Transformer.Rotate90.CapriMicro.DivisionNuclearSlope
public import Transformer.Grokking.AdamW.CompactPhaseFeasibility

/-!
# A finite feasibility test for controlled AdamW exits

Source: `review/flat_spectrum.md`, *A finite feasibility test for controlled AdamW exits*.
Compact slope rows admit a strict separating control with positive increments
if their convex hull avoids the nonpositive orthant. This yields an actual
positive-rate prefix at the seed's original sampler and clock.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set Grokking.AdamW
open scoped Topology

/-- On compact rows, a strict nonnegative mixture can be perturbed
to make all of its coordinates strictly positive. -/
theorem exists_strictly_positive_control_iff_disjoint {J : Type*} [Fintype J]
    {rows : Set (J → ℝ)} (hc : IsCompact rows) :
    (∃ a : J → ℝ, (∀ j, 0 < a j) ∧ ∀ x ∈ rows, 0 < ∑ j, a j * x j) ↔
      Disjoint (convexHull ℝ rows) {x | ∀ j, x j ≤ 0} := by
  classical
  constructor
  · rintro ⟨a, ha, hpos⟩
    exact (exists_positive_phase_mixture_iff_disjoint_convexHull hc).mp ⟨a, fun j => (ha j).le, hpos⟩
  · intro hdis
    obtain ⟨a, ha, hpos⟩ := (exists_positive_phase_mixture_iff_disjoint_convexHull hc).mpr hdis
    by_cases hne : rows.Nonempty
    · let f (x : J → ℝ) := ∑ j, a j * x j
      let g (x : J → ℝ) := |∑ j, x j|
      have hf : Continuous f := continuous_finsetSum _ fun j _ => continuous_const.mul (continuous_apply j)
      have hg : Continuous g := (continuous_finsetSum _ fun j _ => continuous_apply j).abs
      obtain ⟨x, hx, hmin⟩ := hc.exists_isMinOn hne hf.continuousOn
      obtain ⟨y, hy, hmax⟩ := hc.exists_isMaxOn hne hg.continuousOn
      let δ := f x / (2 * (g y + 1))
      have hm : 0 < f x := hpos x hx
      have hgy : 0 ≤ g y := abs_nonneg _
      have hden : 0 < 2 * (g y + 1) := by positivity
      have hδ : 0 < δ := div_pos hm hden
      have hmul : δ * (2 * (g y + 1)) = f x := div_mul_cancel₀ _ hden.ne'
      have hδg : δ * g y < f x := by nlinarith only [hmul, hδ, hm]
      refine ⟨fun j => a j + δ, fun j => add_pos_of_nonneg_of_pos (ha j) hδ, ?_⟩
      intro z hz
      have hgz : -(g y) ≤ ∑ j, z j := (neg_le_neg (hmax hz)).trans (neg_abs_le _)
      have hfz : f x ≤ f z := hmin hz
      have h := mul_le_mul_of_nonneg_left hgz hδ.le
      simp only [add_mul, sum_add_distrib]
      rw [← mul_sum]
      change 0 < f z + δ * ∑ j, z j
      linarith only [hδg, hfz, h]
    · exact ⟨fun _ => 1, fun _ => zero_lt_one, fun x hx => (hne ⟨x, hx⟩).elim⟩

/-- A linear score on the finite controls is its row of values on
the single-coordinate controls. -/
theorem divisionWindowControl_row_apply {k : ℕ}
    (score : (DivisionWindowControl k → ℝ) →ₗ[ℝ] ℝ) (a : DivisionWindowControl k → ℝ) :
    score a = ∑ j, a j * score (Pi.single j 1) := by
  classical
  have ha : a = ∑ j, a j • (Pi.single j (1 : ℝ)) := by
    funext i
    simp [Pi.single_apply, mul_ite]
  conv_lhs => rw [ha]
  simp only [map_sum, map_smul, smul_eq_mul]

/-- A finite system of linear slope tests on the controls is feasible
with positive coordinates exactly when its row hull has no obstruction. -/
theorem divisionWindowControl_finiteTests_iff_disjoint {I : Type*} [Finite I] (k : ℕ)
    (score : I → (DivisionWindowControl k → ℝ) →ₗ[ℝ] ℝ) :
    let row i (j : DivisionWindowControl k) := score i (Pi.single j 1)
    (∃ a : DivisionWindowControl k → ℝ, (∀ j, 0 < a j) ∧ ∀ i, 0 < score i a) ↔
      Disjoint (convexHull ℝ (range row)) {x | ∀ j, x j ≤ 0} := by
  dsimp only
  rw [← exists_strictly_positive_control_iff_disjoint (finite_range _).isCompact]
  constructor
  · rintro ⟨a, ha, hscore⟩
    refine ⟨a, ha, ?_⟩
    rintro _ ⟨i, rfl⟩
    rw [← divisionWindowControl_row_apply]
    exact hscore i
  · rintro ⟨a, ha, hscore⟩
    exact ⟨a, ha, fun i => (divisionWindowControl_row_apply (score i) a).symm ▸ hscore _ (mem_range_self i)⟩

/-- A compact strict control test produces an actual native continuation.
The zero-inverse-rate reference fixes the launch buffers and the
scheduled batches before the positive controls are chosen. -/
theorem division_adamW_limit_of_window_control_test {seed : UInt32}
    {oldRate : ℕ → ℝ} {anchor : ℕ} {s : DivisionAdamWState} {reference : ℕ → DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpositive : ∀ t < anchor, 0 < oldRate t)
    (href : ∀ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor (fun _ => 1) 0) t seed =
      some (reference t)) (k : ℕ) (κ : ℝ)
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (reference (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    {S : Set (Weights 8 16 4)} (hS : IsOpen S) {rows : Set (DivisionWindowControl k → ℝ)}
    (hc : IsCompact rows) (hsep : Disjoint (convexHull ℝ rows) {x | ∀ j, x j ≤ 0}) :
    let base := reference (anchor + 1)
    let center := divisionControlledOffsetCenter s base anchor k κ
    let batch j := (divisionContinuationSample (reference (anchor + 1 + j)) (anchor + 1 + j)).2
    let L := divisionWindowControlTangentMap s base anchor k batch κ
    (∀ a : DivisionWindowControl k → ℝ, (∀ x ∈ rows, 0 < ∑ j, a j * x j) →
      ∀ {curve : ℝ → Weights 8 16 4}, curve 0 = center →
        (∀ i, HasDerivWithinAt (fun δ => curve δ i) (L a i) (Ioi 0) 0) →
        ∀ᶠ δ in 𝓝[>] (0 : ℝ), curve δ ∈ S) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      (∀ t, (state t).table = s.table) ∧ Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ w ∈ S := by
  dsimp only
  intro henter
  obtain ⟨a, ha, hrows⟩ := (exists_strictly_positive_control_iff_disjoint hc).mpr hsep
  let amp := divisionWindowControlScale k a
  let τ := a (.inr true) - a (.inr false)
  let batch j := (divisionContinuationSample (reference (anchor + 1 + j)) (anchor + 1 + j)).2
  obtain ⟨hamp, hinc⟩ := divisionWindowControlScale_pos (fun j => ha (.inl j))
  choose path hpath using fun (δ : ℝ) t =>
    divisionAdamWContinuation_total (divisionControlledWindowRates oldRate anchor amp δ) t seed
  have hbase : path 0 (anchor + 1) = reference (anchor + 1) :=
    divisionControlledWindowLaunch_zero_independent (hpath 0 (anchor + 1)) (href (anchor + 1))
  have hbatch (j : ℕ) :
      (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2 = batch j :=
    congrArg Prod.snd (divisionContinuation_sampler_independent (hpath 0) href _).2.2
  have hreg' (j : ℕ) (hj : j ≤ k) :
      ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
        let (a, b) := Reference.operands slot
        let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
        ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b := by
    rw [hbatch j]
    exact hreg j hj
  refine division_adamW_limit_of_controlled_inward hs hpositive hpath hamp hinc k κ τ hreg' hS ?_
  intro curve h0 hcurve
  have hL := divisionWindowControlTangentMap_apply s (reference (anchor + 1)) anchor k batch κ a
  apply henter a hrows (by simpa only [hbase] using h0)
  intro i
  change HasDerivWithinAt (fun δ => curve δ i)
    (divisionWindowControlTangentMap s (reference (anchor + 1)) anchor k batch κ a i) (Ioi 0) 0
  rw [hL]
  simpa only [hbase, hbatch] using hcurve i

/-- Positive rows that certify the exact spectral tests and the signed
held-out tests give a native limit with both unit budgets and a margin.
The compact-row obstruction is the only feasibility hypothesis on
the window controls. -/
theorem division_adamW_limit_of_window_exact_recovery_test {seed : UInt32}
    {oldRate : ℕ → ℝ} {anchor : ℕ} {s : DivisionAdamWState} {reference : ℕ → DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpositive : ∀ t < anchor, 0 < oldRate t)
    (href : ∀ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor (fun _ => 1) 0) t seed =
      some (reference t)) (k : ℕ) (κ : ℝ)
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (reference (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (χ : MulChar (ZMod 97) ℂ) {rows : Set (DivisionWindowControl k → ℝ)}
    (hc : IsCompact rows) (hsep : Disjoint (convexHull ℝ rows) {x | ∀ j, x j ≤ 0}) :
    let base := reference (anchor + 1)
    let center := divisionControlledOffsetCenter s base anchor k κ
    let batch j := (divisionContinuationSample (reference (anchor + 1 + j)) (anchor + 1 + j)).2
    let L := divisionWindowControlTangentMap s base anchor k batch κ
    let observed := divisionObserved s.table
    (∀ a : DivisionWindowControl k → ℝ, (∀ x ∈ rows, 0 < ∑ j, a j * x j) →
      HasDivisionInwardSpectralBudgets χ observed center (L a) ∧
        HasDivisionInwardAffineSupports χ observed center (L a)) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  dsimp only
  intro htests
  let observed := divisionObserved s.table
  have hS := (isOpen_divisionStrictSpectralBounds observed χ).inter (isOpen_divisionAffineRecovery χ observed)
  obtain ⟨rate, state, w, hkeep, hp, hz, hrun, htable, hw, hmem⟩ :=
    division_adamW_limit_of_window_control_test hs hpositive href k κ hreg hS hc hsep (by
      intro a ha curve h0 hcurve
      obtain ⟨hspec, hac⟩ := htests a ha
      exact (eventually_division_strictSpectralBounds_of_exact_inward χ observed hcurve
        (by simpa only [h0] using hspec)).and
        (eventually_divisionAffineRecovery_of_inward χ observed hcurve (by simpa only [h0] using hac)))
  refine ⟨rate, state, w, hkeep, hp, hz, hrun, hw, ?_⟩
  rw [htable 0]
  exact ⟨hmem.1, hmem.2, division_heldoutMargin_of_affine_recovery χ observed w hmem.2⟩

example (score : Fin 2 → (DivisionWindowControl 1 → ℝ) →ₗ[ℝ] ℝ) :=
  divisionWindowControl_finiteTests_iff_disjoint 1 score

end Transformer.Rotate90.CapriMicro
