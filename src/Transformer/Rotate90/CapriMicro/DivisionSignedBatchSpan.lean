module

public import Transformer.Rotate90.CapriMicro.DivisionScaledPhasePreparation
public import Mathlib.LinearAlgebra.Finsupp.LinearCombination

/-!
# Signed batch combinations at reachable weights

Source: `review/flat_spectrum.md`, *Preparing a late signed-window anchor*.
The prepared native prefix and the two signed periods realize the
batch span at a regular reached line. The full training gradient need
not vanish there.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set Grokking.AdamW
open scoped Topology

/-- Every signed combination of the native batch gradients is a right
tangent to reachable weights at a regular reached line. The construction
preserves the original prefix and both optimizer buffers. -/
theorem divisionReached_signed_batchSpan_tangent {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (u, v) := Reference.operands slot
      ZeroEpsilonRegular w u v ∧ ZeroEpsilonRowNonzeroGates w u v)
    {v : Weights 8 16 4}
    (hv : v ∈ Submodule.span ℝ (Set.range (fun t i => divisionBatchGradient 0 w (batch t) i))) :
    ∃ curve : ℝ → Weights 8 16 4, curve 0 = w ∧ HasDerivWithinAt curve v (Ioi 0) 0 ∧
      ∀ᶠ t in 𝓝[>] (0 : ℝ), curve t ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  let G (t : ℕ) : Weights 8 16 4 := fun i => divisionBatchGradient 0 w (batch t) i
  have hG := hperiod.comp (fun b i => divisionBatchGradient 0 w b i)
  have hrange : Set.range G = Set.range (fun j : Fin p => G j.val) := by
    ext x
    constructor
    · rintro ⟨j, rfl⟩
      exact ⟨⟨j % p, Nat.mod_lt _ hp⟩, hG.map_mod_nat j⟩
    · rintro ⟨j, rfl⟩
      exact ⟨j.val, rfl⟩
  have hv' : v ∈ Submodule.span ℝ (Set.range (fun j : Fin p => G j.val)) := hrange ▸ hv
  obtain ⟨c, hc⟩ := (Submodule.mem_span_range_iff_exists_fun (R := ℝ)).mp hv'
  let coeff (j : ℕ) := if hj : j < p then c ⟨j, hj⟩ else 0
  have hsum : (∑ j ∈ range p, coeff j • G j) = v := by
    rw [← Fin.sum_univ_eq_sum_range (fun j => coeff j • G j) p]
    simpa only [coeff, dite_eq_left (Fin.isLt _)] using hc
  let β : ℝ := 9 / 10
  let weight (j : ℕ) := (1 - β) * β ^ (p - 1 - j)
  let control (j : ℕ) := (-(1 / 100000000 : ℝ) / 100) * coeff j / weight j
  obtain ⟨size, hs, hane, hlegal⟩ := exists_signedPeriodScale_legal
    (β := β) (p := p) (by norm_num [β]) (by norm_num [β]) hp control
  let a := signedPeriodScale β p control size
  let k := p + p - 1
  have hk : k + 1 = p + p := by dsimp only [k]; omega
  have ha₀ : a 0 = 1 := by simp only [a, signedPeriodScale, hp, ite_true, Nat.cast_zero, zero_add]
  obtain ⟨oldRate, old, start, hold, hstart, hprep, hw, hm, hV⟩ :=
    divisionReached_prepares_scaled_phase href hp hperiod hbatch hline hreg
  let rate (δ : ℝ) (t : ℕ) := if t < start δ then oldRate δ t else
    if t - start δ < k then 100 * (1 - a (t - start δ) / a (t - start δ + 1)) else
    if t - start δ = k then 100 * (1 - δ * a k) else 1
  choose path hpath using fun δ t => divisionAdamWContinuation_total (rate δ) t seed
  have hentry (δ : ℝ) : path δ (start δ) = old δ (start δ) :=
    Option.some.inj ((hpath δ _).symm.trans
      ((divisionAdamWContinuation_eq_of_rates (start δ) (fun t ht => ite_eq_left ht) seed).trans (hold δ _)))
  have hrate (δ : ℝ) (j : ℕ) (hj : j < k) :
      rate δ (start δ + j) = 100 * (1 - a j / a (j + 1)) := by
    simp only [rate, show ¬ start δ + j < start δ by omega, ite_false, Nat.add_sub_cancel_left, hj, ite_true]
  have hexit (δ : ℝ) : rate δ (start δ + k) = 100 * (1 - δ * a k) := by
    simp only [rate, show ¬ start δ + k < start δ by omega, Nat.add_sub_cancel_left, lt_irrefl, ite_false,
      ite_true]
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp hbatch
  have hsample (j : ℕ) (_ : j ≤ k) : ∀ᶠ δ in 𝓝[>] (0 : ℝ),
      (divisionContinuationSample (path δ (start δ + j)) (start δ + j)).2 = batch j := by
    filter_upwards [hprep, hstart.eventually_ge_atTop cut] with δ hd ht
    obtain ⟨l, hl⟩ := hd.2.1
    have he := congrArg Prod.snd (divisionContinuation_sampler_independent (hpath δ) href (start δ + j)).2.2
    have hb := hcut (start δ + j) (ht.trans (Nat.le_add_right _ _))
    change (divisionContinuationSample (reference (start δ + j)) (start δ + j)).2 = batch (start δ + j) at hb
    rw [he, hb, hl, Nat.add_comm]
    exact hperiod.nat_mul l j
  have h := divisionContinuation_signedWindowExit_tendsto hpath start hstart a k
    (fun j hj => hane j (by omega)) hrate hexit batch hsample w (divisionZeroEpsilonInitialMoment w p batch)
    (fun _ _ s _ => hreg s) (by simpa only [ha₀, mul_one, hentry] using hw)
    (by simpa only [hentry] using hm) (by simpa only [hentry] using hV)
  have htangent :
      Tendsto (fun δ i => ((path δ (start δ + (k + 1))).weights i - w i) / δ) (𝓝[>] (0 : ℝ))
        (𝓝 (size • v)) := by
    convert h using 2
    funext i
    change size * v i = -100 * momentAt β (fun j => a j * G j i)
      (periodicMoment β p (fun j => G j i) 0) (k + 1) / (1 / 100000000)
    have hg : Function.Periodic (fun j => G j i) p :=
      hperiod.comp (fun b => divisionBatchGradient 0 w b i)
    have hmoment : momentAt β (fun j => a j * G j i) (periodicMoment β p (fun j => G j i) 0) (p + p) =
        size * ∑ j ∈ range p, weight j * control j * G j i :=
      momentAt_signedPeriodScale (β := β) (by norm_num [β]) (by norm_num [β]) hp hg control size
    rw [hk, hmoment]
    rw [← hsum, Finset.sum_apply]
    simp only [Pi.smul_apply, smul_eq_mul]
    have hweight (j : ℕ) : weight j ≠ 0 :=
      mul_ne_zero (by norm_num [β]) (pow_ne_zero _ (by norm_num [β]))
    have hm : (∑ j ∈ range p, weight j * control j * G j i) =
        (-(1 / 100000000 : ℝ) / 100) * (∑ j ∈ range p, coeff j * G j i) := by
      rw [mul_sum]
      refine sum_congr rfl fun j _ => ?_
      simp only [control]
      field_simp [hweight j]
    rw [hm]
    ring
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have hexitpos : ∀ᶠ δ in 𝓝[>] (0 : ℝ), 0 < rate δ (start δ + k) := by
    have ht : Tendsto (fun δ => rate δ (start δ + k)) (𝓝[>] (0 : ℝ)) (𝓝 100) := by
      simpa only [hexit, zero_mul, sub_zero, mul_one] using
        ((tendsto_const_nhds (x := (1 : ℝ))).sub (hδ.mul_const (a k))).const_mul (100 : ℝ)
    exact ht.eventually_const_lt (by norm_num)
  have hreach : ∀ᶠ δ in 𝓝[>] (0 : ℝ),
      (path δ (start δ + (k + 1))).weights ∈ divisionReachedWeights seed prefixRate anchor := by
    filter_upwards [hprep, hexitpos] with δ ⟨ha, _, hprefix, holdpos⟩ he
    refine ⟨rate δ, start δ + (k + 1), path δ (start δ + (k + 1)), by omega,
      fun t ht => (ite_eq_left (ht.trans_le ha)).trans (hprefix t ht), ?_, hpath δ _, rfl⟩
    intro t ht
    by_cases hb : t < start δ
    · simpa only [rate, hb, ite_true] using holdpos t
    · let j := t - start δ
      have hj : t = start δ + j := by dsimp only [j]; omega
      by_cases hlt : j < k
      · rw [hj, hrate δ j hlt]
        exact mul_pos (by norm_num) (sub_pos.mpr (hlegal j (by omega)))
      · have hj' : j = k := by omega
        rw [hj, hj']
        exact he
  let curve (t : ℝ) := if 0 < t then (path (t / size) (start (t / size) + (k + 1))).weights else w
  have h₀ : curve 0 = w := ite_eq_right (lt_irrefl _)
  have hscale : Tendsto (fun t : ℝ => t / size) (𝓝[>] (0 : ℝ)) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨by simpa only [zero_div] using hδ.div_const size, ?_⟩
    exact hpos.mono fun _ ht => div_pos ht hs
  refine ⟨curve, h₀, ?_, ?_⟩
  · apply hasDerivWithinAt_pi.mpr
    intro i
    rw [hasDerivWithinAt_iff_tendsto_slope' (lt_irrefl _)]
    have h := ((tendsto_pi_nhds.mp htangent i).comp hscale).div_const size
    simp only [Pi.smul_apply, smul_eq_mul, mul_div_cancel_left₀ _ hs.ne'] at h
    apply h.congr'
    filter_upwards [hpos] with t ht
    have he : curve t = (path (t / size) (start (t / size) + (k + 1))).weights := ite_eq_left ht
    simp only [Function.comp_apply, slope_def_field, h₀, he, sub_zero, div_div, div_mul_cancel₀ _ hs.ne']
  · filter_upwards [hpos, hscale.eventually hreach] with t ht h
    apply subset_closure
    rw [show curve t = (path (t / size) (start (t / size) + (k + 1))).weights from ite_eq_left ht]
    exact h

/-- The exact budgets and all signed supports, including zero numerator
comparisons, can be tested on any vector in the scheduled batch span at
a regular reached line. -/
theorem division_adamW_limit_of_signed_batchSpan_affine_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (u, v) := Reference.operands slot
      ZeroEpsilonRegular w u v ∧ ZeroEpsilonRowNonzeroGates w u v)
    {v : Weights 8 16 4} (hv : v ∈ Submodule.span ℝ (Set.range (fun t i => divisionBatchGradient 0 w (batch t) i)))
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
  obtain ⟨curve, h₀, hder, hcurve⟩ := divisionReached_signed_batchSpan_tangent href hp hperiod hbatch hline hreg hv
  have henter := eventually_divisionAffineRecovery_of_inward χ observed (hasDerivWithinAt_pi.mp hder)
    (by simpa only [h₀] using haffine)
  obtain ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, hspec', hrec⟩ :=
    division_adamW_limit_of_reached_right_tangent href h₀ hder hcurve χ
      (isOpen_divisionAffineRecovery χ observed) hspec henter
  have hrec' : HasDivisionAffineRecovery χ (divisionObserved (state 0).table) limit :=
    (divisionContinuation_sampler_independent hrun href 0).2.1.symm ▸ hrec
  exact ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, hspec', hrec',
    division_heldoutMargin_of_affine_recovery χ _ limit hrec'⟩

end Transformer.Rotate90.CapriMicro
