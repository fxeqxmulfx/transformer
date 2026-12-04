module

public import Transformer.Rotate90.CapriMicro.DivisionReflectedSumRecovery
public import Transformer.Rotate90.CapriMicro.DivisionWindowStableGates

/-!
# An exact row test for reflected phase mixtures

Source: `review/flat_spectrum.md`, *Separating the active rows of reflected
phases*. Use the original optimizer's phase moments as the columns in the
native spectral and held-out slope tests.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set Grokking.AdamW Grokking.FlatSpectrum
open Grokking.FlatSpectrum.Training Grokking.FlatSpectrum.Training.Scope
open scoped Topology

/-- The selected first-moment columns of a reflected phase mixture. -/
noncomputable def divisionReflectedPhaseMap {k : ℕ} (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phase : DivisionWindowControl k → ℕ) :
    (DivisionWindowControl k → ℝ) →ₗ[ℝ] Weights 8 16 4 where
  toFun a := ∑ j, a j • divisionZeroEpsilonPhaseMoment w p batch (phase j)
  map_add' a b := by simp only [Pi.add_apply, add_smul, sum_add_distrib]
  map_smul' c a := by simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, smul_sum, smul_smul]

private theorem divisionReflectedPhaseMap_eq_mixture {k n : ℕ} (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phase : DivisionWindowControl k → ℕ)
    (e : DivisionWindowControl k ≃ Fin n) (a : DivisionWindowControl k → ℝ) :
    divisionReflectedPhaseMap w p batch phase a =
      divisionReflectedPhaseMixture w p batch (phase ∘ e.symm) (a ∘ e.symm) := by
  unfold divisionReflectedPhaseMap divisionReflectedPhaseMixture
  exact Fintype.sum_equiv e _ _ (fun j => by simp only [Function.comp_apply, e.symm_apply_apply])

/-- At stable native gates, separation of the spectral and tied logit
rows of selected phase moments gives a common exact limit meeting the
unit budgets and a strictly positive held-out margin. -/
theorem division_adamW_limit_of_reflected_margin_rows {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    {k : ℕ} (phase : DivisionWindowControl k → ℕ) (final : ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    (hstable : ∀ i j, CapriNorm.StableRowGateBranches w i (divisionDenominator j))
    (χ : MulChar (ZMod 97) ℂ) (Z : Matrix Token (Fin 96) ℂ) :
    let observed := divisionObserved (reference 0).table
    let X := divisionFeature χ w
    let T := divisionReflectedPhaseMap w p batch phase
    let D := (divisionLogitDerivative w).comp T
    let L := divisionPhaseTangentOfLogitMap χ w D
    let G := divisionWindowMarginOfLogitMap observed D
    let rows := divisionWindowSpectralRows χ observed w Z L ∪ divisionWindowMarginRows observed w G
    Z ∈ nuclearCompletionDualSet (↑observed : Set (Token × Fin 96)) →
    observedSquaredError observed (divisionTargetFeature χ) X ≤ 1 →
    nuclearNorm X - pairing Z X ≤ 1 →
    HasDivisionHeldoutMarginOn observed w 0 →
    Disjoint (convexHull ℝ rows) {x | ∀ j, x j ≤ 0} →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      limit ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  let observed := divisionObserved (reference 0).table
  let T := divisionReflectedPhaseMap w p batch phase
  let D := (divisionLogitDerivative w).comp T
  let L := divisionPhaseTangentOfLogitMap χ w D
  let G := divisionWindowMarginOfLogitMap observed D
  dsimp only
  intro hZ hfit hcap hweak hsep
  have hc := (isCompact_divisionWindowSpectralRows χ observed w Z L).union
    (isCompact_divisionWindowMarginRows observed w G)
  obtain ⟨a, ha, hrows⟩ := (exists_positive_phase_mixture_iff_disjoint_convexHull hc).mpr hsep
  obtain ⟨hL, _, hG⟩ := divisionWindow_stableGateMaps observed χ w T hstable a
  have hspec := divisionWindowSpectralRows_inward χ observed w (T a) Z hZ L a hL hfit hcap
    (fun x hx => hrows x (Or.inl hx))
  have hmargin : HasDivisionInwardHeldoutMargin observed w (T a) :=
    ⟨hweak, divisionWindowMarginRows_inward observed w (T a) G a hG (fun x hx => hrows x (Or.inr hx))⟩
  let e := Fintype.equivFin (DivisionWindowControl k)
  have he := divisionReflectedPhaseMap_eq_mixture w p batch phase e a
  exact division_adamW_limit_of_reflected_mixture_margin_inward href hp hperiod hbatch hline
    (phase ∘ e.symm) (a ∘ e.symm) (fun i => ha (e.symm i)) final hreg χ (he ▸ hspec) (he ▸ hmargin)

/-- The analogous compact row test for the two signed probes gives a
single limit with both spectral budgets, signed recovery including zero,
and the uniform positive native margin. -/
theorem division_adamW_limit_of_reflected_affine_rows {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    {k : ℕ} (phase : DivisionWindowControl k → ℕ) (final : ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    (hstable : ∀ i j, CapriNorm.StableRowGateBranches w i (divisionDenominator j))
    (χ : MulChar (ZMod 97) ℂ) (Z : Matrix Token (Fin 96) ℂ)
    (coeff : DivisionHeldoutComparison (divisionObserved (reference 0).table) → ℂ × ℝ)
    (offset : DivisionHeldoutComparison (divisionObserved (reference 0).table) → ℝ) :
    let observed := divisionObserved (reference 0).table
    let X := divisionFeature χ w
    let T := divisionReflectedPhaseMap w p batch phase
    let D := (divisionLogitDerivative w).comp T
    let L := divisionPhaseTangentOfLogitMap χ w D
    let L₁ := divisionPhaseTangentOfLogitMap 1 w D
    let rows := divisionWindowSpectralRows χ observed w Z L ∪
      divisionWindowAffineRows χ observed w coeff offset L L₁
    Z ∈ nuclearCompletionDualSet (↑observed : Set (Token × Fin 96)) →
    observedSquaredError observed (divisionTargetFeature χ) X ≤ 1 →
    nuclearNorm X - pairing Z X ≤ 1 →
    (∀ (h : DivisionHeldoutComparison observed) (q : Token),
      let cell := h.val.1
      let correct := division97Label cell.1 (divisionDenominator cell.2)
      divisionProbeLinear (coeff h).1 (coeff h).2 (divisionProbeCode χ q) + offset h ≤
        if q = correct then 1 else if q = h.val.2 then -1 else 0) →
    (∀ h, 0 ≤ divisionWindowAffineScore χ w h.val.1 (coeff h) (offset h)) →
    Disjoint (convexHull ℝ rows) {x | ∀ j, x j ≤ 0} →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      let observed := divisionObserved (state 0).table
      limit ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed limit ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed limit margin := by
  let observed := divisionObserved (reference 0).table
  let T := divisionReflectedPhaseMap w p batch phase
  let D := (divisionLogitDerivative w).comp T
  let L := divisionPhaseTangentOfLogitMap χ w D
  let L₁ := divisionPhaseTangentOfLogitMap 1 w D
  dsimp only
  intro hZ hfit hcap hcode hweak hsep
  have hc := (isCompact_divisionWindowSpectralRows χ observed w Z L).union
    (isCompact_divisionWindowAffineRows χ observed w coeff offset L L₁)
  obtain ⟨a, ha, hrows⟩ := (exists_positive_phase_mixture_iff_disjoint_convexHull hc).mpr hsep
  obtain ⟨hL, hL₁, _⟩ := divisionWindow_stableGateMaps observed χ w T hstable a
  have hspec := divisionWindowSpectralRows_inward χ observed w (T a) Z hZ L a hL hfit hcap
    (fun x hx => hrows x (Or.inl hx))
  have haffine := divisionWindowAffineRows_inward χ observed w (T a) coeff offset hcode hweak
    L L₁ a hL hL₁ (fun x hx => hrows x (Or.inr hx))
  let e := Fintype.equivFin (DivisionWindowControl k)
  have he := divisionReflectedPhaseMap_eq_mixture w p batch phase e a
  exact division_adamW_limit_of_reflected_mixture_affine_inward href hp hperiod hbatch hline
    (phase ∘ e.symm) (a ∘ e.symm) (fun i => ha (e.symm i)) final hreg χ (he ▸ hspec) (he ▸ haffine)

end Transformer.Rotate90.CapriMicro
