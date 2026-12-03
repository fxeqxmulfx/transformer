module

public import Transformer.Rotate90.CapriMicro.DivisionPreparedPhase
public import Transformer.Rotate90.CapriMicro.DivisionSignedWindowExit
public import Mathlib.Algebra.Order.Floor.Semiring

/-!
# Actual anchors for signed large-scale windows

Source: `review/flat_spectrum.md`, *Preparing a late signed-window anchor*.
The native wait approximates the finite-epsilon periodic buffers at
large weights. Scaling the approximation gives the zero-epsilon
first moment, a vanishing second moment and an unbounded clock.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Grokking.AdamW
open scoped Topology

/-- The leading first moment at the beginning of a native sampler period. -/
noncomputable def divisionZeroEpsilonInitialMoment (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) : Weights 8 16 4 :=
  fun i => periodicMoment (9 / 10) p (fun t => divisionBatchGradient 0 w (batch t) i) 0

/-- At a regular reached line, actual positive-rate prefixes prepare
the weight and raw-buffer limits for a signed window. Each anchor is
at phase zero on its original sampler and tends to arbitrarily late clocks. -/
theorem divisionReached_prepares_scaled_phase {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (u, v) := Reference.operands slot
      ZeroEpsilonRegular w u v ∧ ZeroEpsilonRowNonzeroGates w u v) :
    ∃ (rate : ℝ → ℕ → ℝ) (path : ℝ → ℕ → DivisionAdamWState) (start : ℝ → ℕ),
      (∀ δ t, divisionAdamWContinuation (rate δ) t seed = some (path δ t)) ∧
      Tendsto start (𝓝[>] (0 : ℝ)) atTop ∧
      (∀ᶠ δ in 𝓝[>] (0 : ℝ), anchor ≤ start δ ∧ (∃ k, start δ = k * p) ∧
        (∀ t < anchor, rate δ t = prefixRate t) ∧ ∀ t, 0 < rate δ t) ∧
      Tendsto (fun δ i => (δ * (path δ (start δ)).weights i - w i) / δ) (𝓝[>] (0 : ℝ)) (𝓝 0) ∧
      Tendsto (fun δ i => ((path δ (start δ)).optimizer i).moment / δ) (𝓝[>] (0 : ℝ))
        (𝓝 (divisionZeroEpsilonInitialMoment w p batch)) ∧
      Tendsto (fun δ i => ((path δ (start δ)).optimizer i).variance) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
  classical
  let R := {v : Weights 8 16 4 | divisionBatchNonzeroPreactivations v (List.finRange 9312)}
  let x (δ : ℝ) := δ⁻¹ • w
  let frozen (δ : ℝ) := divisionPeriodicWeightBuffers (x δ) p batch 0
  let T (δ : ℝ) := {b : Weights 8 16 4 × Weights 8 16 4 × Weights 8 16 4 |
    ‖b.1 - (frozen δ).1‖ < δ ^ 2 ∧ ‖b.2.1 - (frozen δ).2.1‖ < δ ^ 2 ∧ ‖b.2.2 - (frozen δ).2.2‖ < δ ^ 2}
  let prepared (δ : ℝ) (rate : ℕ → ℝ) (s : DivisionAdamWState) (n : ℕ) :=
    max anchor ⌈δ⁻¹⌉₊ ≤ n ∧ (∃ k, n = k * p) ∧ (∀ t < anchor, rate t = prefixRate t) ∧
      (∀ t, 0 < rate t) ∧ divisionAdamWContinuation rate n seed = some s ∧ divisionWeightBuffers s ∈ T δ
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have hδsq : Tendsto (fun δ : ℝ => δ ^ 2) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa only [zero_pow (by decide : (2 : ℕ) ≠ 0)] using hδ.pow 2
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have hR : ∀ᶠ δ in 𝓝[>] (0 : ℝ), x δ ∈ R :=
    eventually_divisionNativeNonzeroGates_of_normalized hδ hpos tendsto_const_nhds hreg
  have hcont (u : Weights 8 16 4) (hu : u ∈ R) (b : List (Fin 9312)) :
      ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v b) u :=
    continuousAt_divisionBatchGradient b (fun slot _ => hu slot (List.mem_finRange slot))
  have hex (δ : ℝ) (hd : 0 < δ) (hx : x δ ∈ R) : ∃ rate s n, prepared δ rate s n := by
    have hOpen : IsOpen (T δ) :=
      (isOpen_lt ((continuous_fst.sub continuous_const).norm) continuous_const).inter
        ((isOpen_lt ((continuous_fst.comp continuous_snd).sub continuous_const).norm continuous_const).inter
          (isOpen_lt ((continuous_snd.comp continuous_snd).sub continuous_const).norm continuous_const))
    have hmem : frozen δ ∈ T δ := by
      have hsq : 0 < δ ^ 2 := sq_pos_of_pos hd
      change _ ∧ _ ∧ _
      simpa only [sub_self, norm_zero] using And.intro hsq (And.intro hsq hsq)
    obtain ⟨rate, s, n, hn, hphase, hprefix, hpositive, hpath, ht⟩ :=
      divisionReached_approximates_phaseBuffers href hp hperiod hbatch isOpen_divisionNativeNonzeroGates
        hcont hx (hline δ⁻¹) 0 (max anchor ⌈δ⁻¹⌉₊) hOpen hmem
    exact ⟨rate, s, n, hn, by simpa only [Nat.add_zero] using hphase, hprefix, hpositive, hpath, ht⟩
  have hchoose (δ : ℝ) : ∃ rate s n, (0 < δ ∧ x δ ∈ R) → prepared δ rate s n := by
    by_cases h : 0 < δ ∧ x δ ∈ R
    · obtain ⟨r, s, n, hs⟩ := hex δ h.1 h.2
      exact ⟨r, s, n, fun _ => hs⟩
    · exact ⟨referenceRate, reference 0, 0, fun hp => (h hp).elim⟩
  choose rate before start hchosen using hchoose
  choose path hpath using fun δ t => divisionAdamWContinuation_total (rate δ) t seed
  have hprep : ∀ᶠ δ in 𝓝[>] (0 : ℝ), prepared δ (rate δ) (path δ (start δ)) (start δ) := by
    filter_upwards [hpos, hR] with δ hp hR
    have h := hchosen δ ⟨hp, hR⟩
    have he : path δ (start δ) = before δ := Option.some.inj ((hpath δ _).symm.trans h.2.2.2.2.1)
    exact he.symm ▸ h
  have hstart : Tendsto start (𝓝[>] (0 : ℝ)) atTop := by
    apply tendsto_atTop.mpr
    intro n
    filter_upwards [hprep, (tendsto_inv_nhdsGT_zero.eventually_ge_atTop (n : ℝ))] with δ hp hd
    have hn : n ≤ ⌈δ⁻¹⌉₊ := by exact_mod_cast hd.trans (Nat.le_ceil δ⁻¹)
    exact hn.trans ((le_max_right _ _).trans hp.1)
  have hphase : ∀ᶠ δ in 𝓝[>] (0 : ℝ), anchor ≤ start δ ∧ (∃ k, start δ = k * p) ∧
      (∀ t < anchor, rate δ t = prefixRate t) ∧ ∀ t, 0 < rate δ t :=
    hprep.mono fun _ h => ⟨(le_max_left _ _).trans h.1, h.2.1, h.2.2.1, h.2.2.2.1⟩
  have hx : Tendsto (fun δ => (δ * 1) • x δ) (𝓝[>] (0 : ℝ)) (𝓝 w) :=
    tendsto_const_nhds.congr' (hpos.mono fun δ hd => by
      change w = (δ * 1) • (δ⁻¹ • w)
      rw [mul_one, smul_smul, mul_inv_cancel₀ hd.ne', one_smul])
  have hg (t : ℕ) (i : Coordinate 8 16 4) :=
    tendsto_divisionBatchGradient_div_of_signedScale one_ne_zero hx (batch t) (fun s _ => hreg s) i
  refine ⟨rate, path, start, hpath, hstart, hphase, ?_, ?_, ?_⟩
  · apply tendsto_pi_nhds.mpr
    intro i
    apply squeeze_zero_norm' (a := fun δ : ℝ => δ ^ 2) ?_ hδsq
    filter_upwards [hprep, hpos] with δ hp hδ
    have hw : ‖(path δ (start δ)).weights - x δ‖ < δ ^ 2 := hp.2.2.2.2.2.1
    have he : (δ * (path δ (start δ)).weights i - w i) / δ =
        ((path δ (start δ)).weights - x δ) i := by
      simp only [x, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
      field_simp [hδ.ne']
    rw [he]
    exact (norm_le_pi_norm _ _).trans hw.le
  · apply tendsto_pi_nhds.mpr
    intro i
    have hf : Tendsto (fun δ => (frozen δ).2.1 i / δ) (𝓝[>] (0 : ℝ))
        (𝓝 (divisionZeroEpsilonInitialMoment w p batch i)) := by
      apply (tendsto_periodicMoment (9 / 10) p 0 (fun t => by simpa only [one_mul] using hg t i)).congr'
      exact Eventually.of_forall fun δ => by
        change periodicMoment (9 / 10) p (fun t => divisionBatchGradient CapriMini.epsilon (x δ) (batch t) i / δ) 0 =
          periodicMoment (9 / 10) p (fun t => divisionBatchGradient CapriMini.epsilon (x δ) (batch t) i) 0 / δ
        simp only [div_eq_mul_inv, mul_comm _ (δ⁻¹), periodicMoment_scale]
    have herr : Tendsto (fun δ => (((path δ (start δ)).optimizer i).moment - (frozen δ).2.1 i) / δ)
        (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      apply squeeze_zero_norm' (a := fun δ : ℝ => δ) ?_ hδ
      filter_upwards [hprep, hpos] with δ hp hd
      have hsmall := (norm_le_pi_norm ((divisionWeightBuffers (path δ (start δ))).2.1 - (frozen δ).2.1) i).trans
        hp.2.2.2.2.2.2.1.le
      rw [Real.norm_eq_abs, abs_div, abs_of_pos hd, div_le_iff₀ hd, ← pow_two]
      exact hsmall
    have h := herr.add hf
    simp only [zero_add] at h
    apply h.congr'
    filter_upwards [] with δ
    rw [sub_div, sub_add_cancel]
  · have hraw (t : ℕ) (i : Coordinate 8 16 4) :
        Tendsto (fun δ => divisionBatchGradient CapriMini.epsilon (x δ) (batch t) i) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      have h := (hg t i).mul hδ
      rw [mul_zero] at h
      exact h.congr' (hpos.mono fun _ hd => div_mul_cancel₀ _ hd.ne')
    apply tendsto_pi_nhds.mpr
    intro i
    have hf : Tendsto (fun δ => (frozen δ).2.2 i) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      change Tendsto (fun δ => periodicMoment (98 / 100) p
        (fun t => divisionBatchGradient CapriMini.epsilon (x δ) (batch t) i ^ 2) 0) (𝓝[>] (0 : ℝ)) (𝓝 0)
      have h := tendsto_periodicMoment (98 / 100) p 0 (fun t => (hraw t i).pow 2)
      have hz : periodicMoment (98 / 100) p (fun _ => (0 : ℝ)) 0 = 0 := by
        simpa only [zero_mul] using periodicMoment_scale (98 / 100) 0 p (fun _ => 0) 0
      simpa only [zero_pow (by decide : (2 : ℕ) ≠ 0), hz] using h
    have herr : Tendsto (fun δ => ((path δ (start δ)).optimizer i).variance - (frozen δ).2.2 i)
        (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      apply squeeze_zero_norm' (a := fun δ : ℝ => δ ^ 2) ?_ hδsq
      filter_upwards [hprep] with δ hp
      exact (norm_le_pi_norm ((divisionWeightBuffers (path δ (start δ))).2.2 - (frozen δ).2.2) i).trans
        hp.2.2.2.2.2.2.2.le
    exact (by simpa only [zero_add] using herr.add hf :
      Tendsto _ _ (𝓝 (0 : ℝ))).congr' (Eventually.of_forall fun _ => sub_add_cancel _ _)

end Transformer.Rotate90.CapriMicro
