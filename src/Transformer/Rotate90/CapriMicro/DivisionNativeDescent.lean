module

public import Transformer.Rotate90.CapriMicro.DivisionNativeStepGraph
public import Transformer.Rotate90.CapriMicro.DivisionRecoveryViolations
public import Transformer.Rotate90.CapriMicro.DivisionWeightedCompletion

/-!
# Compact descent along exact AdamW steps

Source: `review/flat_spectrum.md`, *Compact descent with exact next-batch directions*.
Right slopes of finitely many maximal scores rule out a nonnegative minimum
over the projection of the joint closure. An open neighborhood of a point
passing the tests then contains exact reached weights.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Set
open scoped Topology

/-- Each bad point at or below the start score has a compatible limiting
next-step velocity that lowers every maximal violation. -/
def DivisionReachedStepDescent {I : Type*} [Fintype I] [Nonempty I]
    (graph : Set (Weights 8 16 4 × Weights 8 16 4)) (violation : I → Weights 8 16 4 → ℝ)
    (start : Weights 8 16 4) : Prop :=
  ∀ w ∈ Prod.fst '' closure graph, 0 ≤ divisionWorstViolation violation w →
    divisionWorstViolation violation w ≤ divisionWorstViolation violation start →
    ∃ v, (w, v) ∈ closure graph ∧ ∀ i, violation i w = divisionWorstViolation violation w →
      ∃ d < 0, HasDerivWithinAt (fun t : ℝ => violation i (w + t • v)) d (Ioi 0) 0

/-- Along the exact continuation, compact descent yields one common
weight limit satisfying all strict scores. The exact state at the fixed
anchor and the seed's table are preserved. -/
theorem divisionContinuation_limit_mem_of_reachedStepDescent {seed : UInt32}
    {oldRate : ℕ → ℝ} {anchor : ℕ} {start : DivisionAdamWState}
    (hold : divisionAdamWContinuation oldRate anchor seed = some start)
    (hpositive : ∀ t < anchor, 0 < oldRate t)
    {B : ℝ} (hB : 170 ≤ B) (hnorm : ‖start.weights‖ ≤ B)
    {I : Type*} [Fintype I] [Nonempty I] (violation : I → Weights 8 16 4 → ℝ)
    (hcont : ∀ i, Continuous (violation i))
    (hdescent : DivisionReachedStepDescent (divisionReachedStepGraph seed oldRate anchor B)
      violation start.weights) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      state anchor = start ∧ (∀ t, (state t).table = start.table) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ ∀ i, violation i w < 0 := by
  let graph := divisionReachedStepGraph seed oldRate anchor B
  let K := Prod.fst '' closure graph
  let worst := divisionWorstViolation violation
  have hK : IsCompact K :=
    (isCompact_closure_divisionReachedStepGraph seed oldRate anchor B).image continuous_fst
  have hstart : start.weights ∈ K :=
    ⟨(start.weights, divisionNativeStepVelocity start anchor),
      subset_closure ⟨oldRate, anchor, start, le_rfl, fun _ _ => rfl, hpositive, hold, hnorm, rfl⟩,
      rfl⟩
  have hworst : Continuous worst := continuous_divisionWorstViolation violation hcont
  obtain ⟨best, hbest, hmin⟩ := hK.exists_isMinOn ⟨_, hstart⟩ hworst.continuousOn
  have hneg : worst best < 0 := by
    by_contra! hbad
    obtain ⟨v, hv, hslope⟩ := hdescent best hbest hbad (hmin hstart)
    let path : ℝ → Weights 8 16 4 := fun t => best + t • v
    have hpath : Continuous path := continuous_const.fun_add (continuous_id.fun_smul continuous_const)
    have hlt := eventually_divisionWorstViolation_lt_of_right_slopes path
      (by simp [path]) hpath.continuousWithinAt violation (fun i => (hcont i).continuousAt) hslope
    have hpos : ∀ᶠ t : ℝ in 𝓝[>] 0, 0 < t := self_mem_nhdsWithin
    have hsmall : ∀ᶠ t : ℝ in 𝓝[>] 0, t < 100 :=
      tendsto_nhdsWithin_of_tendsto_nhds tendsto_id |>.eventually_lt_const (by norm_num)
    let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
    obtain ⟨t, ht, ha, ha'⟩ := (hlt.and (hpos.and hsmall)).exists
    have hj : path t ∈ K := closure_divisionReachedStepGraph_jump hB ha ha'.le hv
    exact (not_lt_of_ge (hmin hj)) ht
  let U : Set (Weights 8 16 4) := {w | worst w < 0}
  have hU : IsOpen U := isOpen_lt hworst continuous_const
  obtain ⟨z, hz, rfl⟩ := hbest
  have hpre : Prod.fst ⁻¹' U ∈ 𝓝 z :=
    (hU.preimage continuous_fst).mem_nhds hneg
  obtain ⟨y, hy, hgraph⟩ := mem_closure_iff_nhds.mp hz _ hpre
  obtain ⟨r, n, s, hn, hprefix, hpos, hs, _, rfl⟩ := hgraph
  obtain ⟨rate, state, w, hagree, hrun, _, htable, hrate, hzero, hlim, hstrict⟩ :=
    division_adamW_limit_mem_of_reached_open hU hs hpos hy
  have hprefix' : ∀ t < anchor, rate t = oldRate t :=
    fun t ht => (hagree t (ht.trans_le hn)).trans (hprefix t ht)
  have hanchor : state anchor = start := Option.some.inj
    ((hrun anchor).symm.trans ((divisionAdamWContinuation_eq_of_rates anchor hprefix' seed).trans hold))
  have htable' : s.table = start.table := Option.some.inj
    ((divisionAdamWContinuation_split hs).symm.trans (divisionAdamWContinuation_split hold))
  have hpass : Finset.univ.sup' Finset.univ_nonempty (fun i => violation i w) < 0 := hstrict
  exact ⟨rate, state, w, hprefix', hrate, hzero, hrun, hanchor, fun t => (htable t).trans htable',
    hlim, fun i => (Finset.sup'_lt_iff _).mp hpass i (mem_univ i)⟩

/-- Native gap descent supplies the two budgets and a strictly positive
held-out native margin on the same limit. -/
theorem divisionContinuation_strictBounds_of_reachedStepDescent {seed : UInt32}
    {oldRate : ℕ → ℝ} {anchor : ℕ} {start : DivisionAdamWState}
    (hold : divisionAdamWContinuation oldRate anchor seed = some start)
    (hpositive : ∀ t < anchor, 0 < oldRate t) {B : ℝ} (hB : 170 ≤ B)
    (hnorm : ‖start.weights‖ ≤ B) (χ : MulChar (ZMod 97) ℂ) :
    let observed := divisionObserved start.table
    DivisionReachedStepDescent (divisionReachedStepGraph seed oldRate anchor B)
      (divisionLimitViolation χ observed (B + 1) (divisionMarginViolation observed)) start.weights →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      state anchor = start ∧ (∀ t, (state t).table = start.table) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ w ∈ divisionStrictBounds observed χ := by
  dsimp only
  intro hd
  let observed := divisionObserved start.table
  let score := divisionLimitViolation χ observed (B + 1) (divisionMarginViolation observed)
  obtain ⟨rate, state, w, ha, hp, hz, hr, hstart, ht, hw, hs⟩ :=
    divisionContinuation_limit_mem_of_reachedStepDescent hold hpositive hB hnorm score
      (continuous_divisionLimitViolation χ observed _ _ (continuous_divisionMarginViolation observed)) hd
  exact ⟨rate, state, w, ha, hp, hz, hr, hstart, ht, hw,
    divisionStrictBounds_of_marginViolations χ observed _ w hs⟩

/-- Signed odds descent gives the phase and principal-probe affine
certificate, with the two budgets and a native margin at the same limit.
The construction fixes the split separately for each input seed. -/
theorem divisionContinuation_signedRecovery_of_reachedStepDescent {seed : UInt32}
    {oldRate : ℕ → ℝ} {anchor : ℕ} {start : DivisionAdamWState}
    (hold : divisionAdamWContinuation oldRate anchor seed = some start)
    (hpositive : ∀ t < anchor, 0 < oldRate t) {B : ℝ} (hB : 170 ≤ B)
    (hnorm : ‖start.weights‖ ≤ B) (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ) (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) :
    let observed := divisionObserved start.table
    DivisionReachedStepDescent (divisionReachedStepGraph seed oldRate anchor B)
      (divisionLimitViolation χ observed (B + 1) (divisionSignedOddsViolation χ observed)) start.weights →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      state anchor = start ∧ (∀ t, (state t).table = start.table) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  dsimp only
  intro hd
  let observed := divisionObserved start.table
  let score := divisionLimitViolation χ observed (B + 1) (divisionSignedOddsViolation χ observed)
  obtain ⟨rate, state, w, ha, hp, hz, hr, hstart, ht, hw, hs⟩ :=
    divisionContinuation_limit_mem_of_reachedStepDescent hold hpositive hB hnorm score
      (continuous_divisionLimitViolation χ observed _ _ (continuous_divisionSignedOddsViolation χ observed)) hd
  exact ⟨rate, state, w, ha, hp, hz, hr, hstart, ht, hw,
    divisionRecovery_of_signedOddsLimitViolations χ hχ hfive observed _ w hs⟩

example :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t 11 = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) := by
  let oldRate : ℕ → ℝ := fun _ => 1 / 5
  obtain ⟨start, hstart⟩ := divisionAdamWContinuation_total oldRate 0 11
  let B := max 170 ‖start.weights‖
  let score : Unit → Weights 8 16 4 → ℝ := fun _ w => ‖w - start.weights‖ - 1
  have hd : DivisionReachedStepDescent (divisionReachedStepGraph 11 oldRate 0 B) score start.weights := by
    intro w _ hbad hlevel
    have hstart_score : divisionWorstViolation score start.weights = -1 := by
      simp [divisionWorstViolation, score]
    linarith only [hbad, hlevel, hstart_score]
  obtain ⟨rate, state, w, _, hp, hz, hr, _, _, hw, _⟩ :=
    divisionContinuation_limit_mem_of_reachedStepDescent hstart (fun t ht => (Nat.not_lt_zero t ht).elim)
      (le_max_left _ _) (le_max_right _ _) score
        (fun _ => (continuous_id.sub continuous_const).norm.sub continuous_const) hd
  exact ⟨rate, state, w, hp, hz, hr, hw⟩

end Transformer.Rotate90.CapriMicro
