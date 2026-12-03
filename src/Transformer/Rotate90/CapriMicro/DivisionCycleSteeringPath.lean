module

public import Transformer.Rotate90.CapriMicro.DivisionCycleSteering
public import Transformer.Rotate90.CapriMicro.DivisionAffineContinuation

/-!
# Finite sequences of frozen-phase AdamW steps

Source: `review/flat_spectrum.md`, *The periodic sampler and a necessary
AdamW limit equation* and *Rank-one recovery certificate at an AdamW limit*.
An open target reached by finitely many frozen phase steps from regular
weights is also reached by the exact native optimizer at positive rates.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- A finite sequence of positive jumps, each from a weight vector in
the set where the batch gradients are regular. -/
inductive DivisionFrozenPhasePath (R : Set (Weights 8 16 4)) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) : Weights 8 16 4 → Weights 8 16 4 → Prop
  | refl (w : Weights 8 16 4) : DivisionFrozenPhasePath R p batch w w
  | step {start w : Weights 8 16 4} (path : DivisionFrozenPhasePath R p batch start w)
      (hw : w ∈ R) (phase : ℕ) {jump : ℝ} (hjump : 0 < jump) :
      DivisionFrozenPhasePath R p batch start (divisionFrozenPhaseStep w p batch phase jump)

/-- In the native continuation of `review/flat_spectrum.md`, an open
target hit by a finite sequence of frozen phase steps is hit by an exact
positive-rate prefix. The rates up to the starting checkpoint are preserved. -/
theorem divisionContinuation_reaches_open_of_frozen_phase_path {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    {target : Weights 8 16 4} (hpath : DivisionFrozenPhasePath R p batch (old anchor).weights target)
    {S : Set (Weights 8 16 4)} (hS : IsOpen S) (htarget : target ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (n : ℕ),
      anchor ≤ n ∧ (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧ (state n).weights ∈ S := by
  induction hpath generalizing S with
  | refl =>
    let rate (t : ℕ) := if t < anchor then oldRate t else 1
    choose state hstate using fun t => divisionAdamWContinuation_total rate t seed
    have heq : ∀ t < anchor, rate t = oldRate t := fun _ ht => ite_eq_left ht
    have hstateAnchor : state anchor = old anchor :=
      Option.some.inj ((hstate anchor).symm.trans
        ((divisionAdamWContinuation_eq_of_rates anchor heq seed).trans (hold anchor)))
    refine ⟨rate, state, anchor, le_rfl, heq, ?_, hstate, by rwa [hstateAnchor]⟩
    intro t
    by_cases ht : t < anchor
    · rw [heq t ht]
      exact hpositive t ht
    · simp only [rate, ite_eq_right ht, zero_lt_one]
  | @step w _ hw phase jump hjump ih =>
    let f (v : Weights 8 16 4) := divisionFrozenPhaseStep v p batch phase jump
    have hf : ContinuousAt f w :=
      continuousAt_divisionFrozenPhaseStep w p batch phase jump (fun t => hgrad w hw (batch t))
    have hnear : R ∩ f ⁻¹' S ∈ 𝓝 w :=
      inter_mem (hR.mem_nhds hw) (hf.preimage_mem_nhds (hS.mem_nhds htarget))
    obtain ⟨U, hU, hUopen, hwU⟩ := mem_nhds_iff.mp hnear
    obtain ⟨firstRate, state, n, hn, hprefix, hrates, hstate, hnU⟩ := ih hUopen hwU
    have hn' : (state n).weights ∈ R ∩ f ⁻¹' S := hU hnU
    have hbatch' : (fun t => (divisionContinuationSample (state t) t).2) =ᶠ[atTop] batch := by
      filter_upwards [hbatch] with t ht
      exact (congrArg Prod.snd (divisionContinuation_sampler_independent hstate hold t).2.2).trans ht
    obtain ⟨rate, next, m, hm, _, hagree, _, hpos, hnext, hmem⟩ :=
      divisionContinuation_reaches_open_of_frozen_phase hstate (fun t _ => hrates t)
        hp hperiod hbatch' (hgrad _ hn'.1) phase hjump hS hn'.2
    choose result hresult using fun t => divisionAdamWContinuation_total rate t seed
    have he : result (m + 1) = next := Option.some.inj ((hresult _).symm.trans hnext)
    exact ⟨rate, result, m + 1, by omega,
      fun t ht => (hagree t (ht.trans_le hn)).trans (hprefix t ht), hpos, hresult, he.symm ▸ hmem⟩

/-- In the division limit problem of `review/flat_spectrum.md`, a finite
frozen-phase path into an open set gives a positive native continuation
converging in that set. In particular the open set can impose the two
strict unit budgets and the native held-out margin. -/
theorem divisionContinuation_limit_mem_of_frozen_phase_path {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    {target : Weights 8 16 4} (hpath : DivisionFrozenPhasePath R p batch (old anchor).weights target)
    {S : Set (Weights 8 16 4)} (hS : IsOpen S) (htarget : target ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧ w ∈ S := by
  obtain ⟨firstRate, s, n, hn, heq, hpos, hs, hmem⟩ :=
    divisionContinuation_reaches_open_of_frozen_phase_path hold hpositive hp hperiod hbatch
      hR hgrad hpath hS htarget
  have he : s anchor = old anchor :=
    Option.some.inj ((hs anchor).symm.trans
      ((divisionAdamWContinuation_eq_of_rates anchor heq seed).trans (hold anchor)))
  have htable (t : ℕ) : (s t).table = (s 0).table := by
    induction t with
    | zero => rfl
    | succ t ih => exact (divisionContinuation_sampler_table_succ hs t).2.trans ih
  have hobs : (s n).table = (old anchor).table := by
    rw [htable n, ← htable anchor, he]
  obtain ⟨rate, state, w, hagree, hrun, _, hseed, hrate, hzero, hw, hwS⟩ :=
    division_adamW_limit_mem_of_reached_open hS (hs n) (fun t _ => hpos t) hmem
  exact ⟨rate, state, w, fun t ht => (hagree t (ht.trans_le hn)).trans (heq t ht),
    hrate, hzero, hrun, hw, fun t => (hseed t).trans hobs, hwS⟩

/-- For the signed rank-one certificate in `review/flat_spectrum.md`,
a finite frozen-phase path into the strict spectral and recovery region
gives a native continuation with the entire certificate at one limit. -/
theorem division_adamW_limit_of_frozen_phase_path_affine {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    {target : Weights 8 16 4} (hpath : DivisionFrozenPhasePath R p batch (old anchor).weights target)
    (χ : MulChar (ZMod 97) ℂ)
    (hspec : target ∈ divisionStrictSpectralBounds (divisionObserved (old anchor).table) χ)
    (haffine : HasDivisionAffineRecovery χ (divisionObserved (old anchor).table) target) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  let observed := divisionObserved (old anchor).table
  let S := divisionStrictSpectralBounds observed χ ∩ {v | HasDivisionAffineRecovery χ observed v}
  have hS : IsOpen S :=
    (isOpen_divisionStrictSpectralBounds observed χ).inter (isOpen_divisionAffineRecovery χ observed)
  obtain ⟨rate, state, w, heq, hpos, hzero, hrun, hw, htable, hmem⟩ :=
    divisionContinuation_limit_mem_of_frozen_phase_path hold hpositive hp hperiod hbatch
      hR hgrad hpath hS ⟨hspec, haffine⟩
  have hmargin := division_heldoutMargin_of_affine_recovery χ observed w hmem.2
  refine ⟨rate, state, w, heq, hpos, hzero, hrun, hw, ?_⟩
  rw [htable 0]
  exact ⟨hmem.1, hmem.2, hmargin⟩

example {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t 17 = some (old t))
    (χ : MulChar (ZMod 97) ℂ)
    (hstrict : (old 0).weights ∈ divisionStrictBounds (divisionObserved (old 0).table) χ) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, 0 < rate t) ∧ (∀ t, divisionAdamWContinuation rate t 17 = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  obtain ⟨p, batch, hp, hperiod, hbatch⟩ := divisionContinuation_batch_eventually_periodic hold
  obtain ⟨rate, state, w, _, hpos, _, hstate, hw, htable, hmem⟩ :=
    divisionContinuation_limit_mem_of_frozen_phase_path hold (anchor := 0)
      (fun t ht => (Nat.not_lt_zero t ht).elim) hp hperiod hbatch (R := ∅)
      isOpen_empty (fun _ hm => (notMem_empty _ hm).elim) (.refl _)
      (isOpen_divisionStrictBounds (divisionObserved (old 0).table) χ) hstrict
  exact ⟨rate, state, w, hpos, hstate, hw, by simpa only [htable 0] using hmem⟩

example {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t 17 = some (old t))
    (χ : MulChar (ZMod 97) ℂ)
    (hspec : (old 0).weights ∈ divisionStrictSpectralBounds (divisionObserved (old 0).table) χ)
    (haffine : HasDivisionAffineRecovery χ (divisionObserved (old 0).table) (old 0).weights) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, 0 < rate t) ∧ (∀ t, divisionAdamWContinuation rate t 17 = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      HasDivisionAffineRecovery χ (divisionObserved (state 0).table) w := by
  obtain ⟨p, batch, hp, hperiod, hbatch⟩ := divisionContinuation_batch_eventually_periodic hold
  obtain ⟨rate, state, w, _, hpos, _, hstate, hw, _, hrec, _⟩ :=
    division_adamW_limit_of_frozen_phase_path_affine hold (anchor := 0)
    (fun t ht => (Nat.not_lt_zero t ht).elim) hp hperiod hbatch (R := ∅)
    isOpen_empty (fun _ hm => (notMem_empty _ hm).elim) (.refl _) χ hspec haffine
  exact ⟨rate, state, w, hpos, hstate, hw, hrec⟩

end Transformer.Rotate90.CapriMicro
