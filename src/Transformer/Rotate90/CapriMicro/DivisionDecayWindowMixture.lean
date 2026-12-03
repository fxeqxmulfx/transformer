module

public import Transformer.Rotate90.CapriMicro.DivisionDecayPhaseRegularity
public import Transformer.Rotate90.CapriMicro.DivisionNuclearSlope
public import Mathlib.Analysis.Calculus.Deriv.Prod

/-!
# Mixtures of restored AdamW decay windows

Source: `review/flat_spectrum.md`, *Composing restored decay windows*.
The output of one restored window can serve as the moving base of the
next. Their right tangents add while the reached-line property persists.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- The restored displacement contributed by one decay window. -/
noncomputable def divisionDecayWindowDirection (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first second : ℕ) (a : ℝ) (n : ℕ) : Weights 8 16 4 :=
  fun i => (divisionZeroEpsilonPhaseMoment w p batch second i -
    divisionDecayPhaseShare a n * divisionZeroEpsilonPhaseMoment w p batch first i) / (1 / 100000000)

/-- A right tangent represented by a curve of whole lines in the reached closure. -/
def HasDivisionReachedLineTangent (R : Set (Weights 8 16 4)) (w v : Weights 8 16 4) : Prop :=
  ∃ curve : ℝ → Weights 8 16 4, curve 0 = w ∧ HasDerivWithinAt curve v (Ioi 0) 0 ∧
    ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ c : ℝ, c • curve t ∈ R

/-- A decay window started on a moving base adds its own weighted tangent
and returns a curve of reached lines for the same sampler and prefix. -/
theorem HasDivisionReachedLineTangent.add_decay_window {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w v : Weights 8 16 4}
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y)
    (hbase : HasDivisionReachedLineTangent (closure (divisionReachedWeights seed prefixRate anchor)) w v)
    (first second : ℕ) {a : ℝ} (ha : a ∈ Ioo (0 : ℝ) 1) (n : ℕ) {gain : ℝ} (hgain : 0 ≤ gain) :
    HasDivisionReachedLineTangent (closure (divisionReachedWeights seed prefixRate anchor)) w
      (v + gain • divisionDecayWindowDirection w p batch first second a n) := by
  rcases hgain.eq_or_lt with hzero | hgainPos
  · rwa [← hzero, zero_smul, add_zero]
  obtain ⟨u, hu₀, hder, hline⟩ := hbase
  have hu : Tendsto u (𝓝[>] (0 : ℝ)) (𝓝 w) := hu₀ ▸ hder.continuousWithinAt.tendsto
  let b : ℝ := 100 / (a ^ n) ^ 2
  have hb : 0 < b := by dsimp [b]; have := ha.1; positivity
  let δ (t : ℝ) := √(gain / b * t)
  have hδ : Tendsto δ (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    have h := ((continuous_id.const_mul (gain / b)).sqrt.continuousAt :
      ContinuousAt δ 0).continuousWithinAt (s := Ioi 0)
    simpa only [δ, id_eq, mul_zero, Real.sqrt_zero] using h.tendsto
  have htpos : ∀ᶠ t : ℝ in 𝓝[>] (0 : ℝ), 0 < t := self_mem_nhdsWithin
  have hδpos : ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < δ t :=
    htpos.mono fun _ ht => Real.sqrt_pos.2 (mul_pos (div_pos hgainPos hb) ht)
  let x (t : ℝ) := divisionRescaledPhaseWindow (u t) p batch first second a (δ t) n
  let z (t : ℝ) := if 0 < t then x t else w
  let direction := divisionDecayWindowDirection w p batch first second a n
  have hz₀ : z 0 = w := ite_eq_right (lt_irrefl _)
  have hcontinuity (t i) := continuousAt_divisionBatchGradient_zeroEpsilon (batch t) (fun slot _ => hreg slot) i
  have hdis : Tendsto (fun t i => (x t i - u t i) / (b * δ t ^ 2)) (𝓝[>] (0 : ℝ)) (𝓝 direction) :=
    tendsto_divisionRescaledPhaseWindow_displacement_of_base hu hδ hδpos p batch first second
      ha.1 hcontinuity n
  have hzd : HasDerivWithinAt z (v + gain • direction) (Ioi 0) 0 := by
    apply hasDerivWithinAt_pi.mpr
    intro i
    rw [hasDerivWithinAt_iff_tendsto_slope' (lt_irrefl _)]
    have h₁ := (hasDerivWithinAt_iff_tendsto_slope' (lt_irrefl _)).mp (hasDerivWithinAt_pi.mp hder i)
    have h₂ := (tendsto_pi_nhds.mp hdis i).const_mul gain
    apply (h₁.add h₂).congr'
    filter_upwards [htpos] with t ht
    have ht' : 0 < t := ht
    have hsquare : b * δ t ^ 2 = gain * t := by
      change b * √(gain / b * t) ^ 2 = gain * t
      rw [Real.sq_sqrt (by positivity), ← mul_assoc, mul_comm b, div_mul_cancel₀ _ hb.ne']
    simp only [slope_def_field, hz₀, hu₀, show z t = x t from ite_eq_left ht', sub_zero, hsquare]
    field_simp [hgainPos.ne', ht'.ne']
    ring
  have hzEq : z =ᶠ[𝓝[>] (0 : ℝ)] x := htpos.mono fun _ ht => ite_eq_left ht
  have hx : Tendsto x (𝓝[>] (0 : ℝ)) (𝓝 w) :=
    (hz₀ ▸ hzd.continuousWithinAt.tendsto).congr' hzEq
  have hreach := eventually_divisionReached_line_of_decay_window href hp hperiod hbatch
    hu hline hreg hδ hδpos first second ha n hx
  exact ⟨z, hz₀, hzd, (hzEq.and hreach).mono fun _ ⟨heq, h⟩ c => heq.symm ▸ h c⟩

/-- One finite sequence of windows realizes the sum of all chosen
signed phase differences as a right tangent of reached lines. -/
theorem hasDivisionReachedLineTangent_decay_mixture {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y)
    {a : ℝ} (ha : a ∈ Ioo (0 : ℝ) 1) (n : ℕ)
    (windows : List (ℕ × ℕ × ℝ)) (hgain : ∀ triplet ∈ windows, 0 ≤ triplet.2.2) :
    HasDivisionReachedLineTangent (closure (divisionReachedWeights seed prefixRate anchor)) w
      (windows.map (fun (first, second, gain) => gain • divisionDecayWindowDirection w p batch
        first second a n)).sum := by
  induction windows with
  | nil =>
    exact ⟨fun _ => w, rfl, hasDerivWithinAt_const _ _ _, Eventually.of_forall fun _ => hline⟩
  | cons window rest ih =>
    obtain ⟨first, second, gain⟩ := window
    have hrest := ih (fun k hk => hgain k (List.mem_cons_of_mem _ hk))
    have h := HasDivisionReachedLineTangent.add_decay_window href hp hperiod hbatch hreg hrest
      first second ha n (hgain (first, second, gain) (List.mem_cons_self ..))
    simpa only [List.map_cons, List.sum_cons, add_comm] using h

/-- A curve of reachable weights entering the exact spectral budgets and
an open held-out target gives one convergent positive native continuation. -/
theorem division_adamW_limit_of_reached_right_tangent {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {w direction : Weights 8 16 4}
    {curve : ℝ → Weights 8 16 4} (h₀ : curve 0 = w) (hder : HasDerivWithinAt curve direction (Ioi 0) 0)
    (hcurve : ∀ᶠ t in 𝓝[>] (0 : ℝ), curve t ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (χ : MulChar (ZMod 97) ℂ) {S : Set (Weights 8 16 4)} (hS : IsOpen S)
    (hspec : HasDivisionInwardSpectralBudgets χ (divisionObserved (reference 0).table) w direction)
    (henter : ∀ᶠ t in 𝓝[>] (0 : ℝ), curve t ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      limit ∈ divisionStrictSpectralBounds (divisionObserved (state 0).table) χ ∧ limit ∈ S := by
  let observed := divisionObserved (reference 0).table
  let target := divisionStrictSpectralBounds observed χ ∩ S
  have hOpen : IsOpen target := (isOpen_divisionStrictSpectralBounds observed χ).inter hS
  have hcoord := hasDerivWithinAt_pi.mp hder
  have henter' : ∀ᶠ t in 𝓝[>] (0 : ℝ), curve t ∈ target :=
    (eventually_division_strictSpectralBounds_of_exact_inward χ observed hcoord
      (by simpa only [h₀] using hspec)).and henter
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨t, ht, hreached⟩ := (henter'.and hcurve).exists
  obtain ⟨rate, state, limit, hkeep, hrate, hzero, hrun, hlim, hmem⟩ :=
    divisionContinuation_limit_mem_of_closure_reached hOpen ⟨curve t, ht, hreached⟩
  have htable := (divisionContinuation_sampler_independent hrun href 0).2.1
  exact ⟨rate, state, limit, hkeep, hrate, hzero, hrun, hlim, htable.symm ▸ hmem.1, hmem.2⟩

/-- The same two inward tests apply to curves of whole reached lines. -/
theorem HasDivisionReachedLineTangent.limit_exact_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {w direction : Weights 8 16 4}
    (htangent : HasDivisionReachedLineTangent (closure (divisionReachedWeights seed prefixRate anchor)) w direction)
    (χ : MulChar (ZMod 97) ℂ) {S : Set (Weights 8 16 4)} (hS : IsOpen S)
    (hspec : HasDivisionInwardSpectralBudgets χ (divisionObserved (reference 0).table) w direction)
    (henter : ∀ {curve : ℝ → Weights 8 16 4}, curve 0 = w →
      (∀ i, HasDerivWithinAt (fun t => curve t i) (direction i) (Ioi 0) 0) →
      ∀ᶠ t in 𝓝[>] (0 : ℝ), curve t ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      limit ∈ divisionStrictSpectralBounds (divisionObserved (state 0).table) χ ∧ limit ∈ S := by
  obtain ⟨curve, h₀, hder, hcurve⟩ := htangent
  have hpoint := hcurve.mono fun t h => by
    simpa only [one_smul] using h 1
  exact division_adamW_limit_of_reached_right_tangent href h₀ hder hpoint χ hS hspec
    (henter h₀ (hasDerivWithinAt_pi.mp hder))

end Transformer.Rotate90.CapriMicro
