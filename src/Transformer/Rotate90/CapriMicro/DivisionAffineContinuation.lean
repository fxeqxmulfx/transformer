module

public import Transformer.Rotate90.CapriMicro.DivisionProbeMargin
public import Transformer.Rotate90.CapriMicro.DivisionAdamWStability

/-!
# Stability of the rank-one certificate along a native continuation

Source: `review/flat_spectrum.md`, *Rank-one recovery certificate at an AdamW limit*.
The same affine support for a held-out comparison remains valid when weights
move. Its positive expected score persists by continuity. The two strict
spectral budgets and all finite signed comparisons persist at one limit of a
sufficiently small positive-rate continuation.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- For a fixed split and character, strict signed recovery defines an
open region in the weights of the native model. -/
theorem isOpen_divisionAffineRecovery (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) : IsOpen {w | HasDivisionAffineRecovery χ observed w} := by
  apply isOpen_iff_mem_nhds.mpr
  intro w₀ hw₀
  have h₀ : HasDivisionAffineRecovery χ observed w₀ := hw₀
  change ∀ᶠ w in 𝓝 w₀, HasDivisionAffineRecovery χ observed w
  unfold HasDivisionAffineRecovery
  apply eventually_all.mpr
  intro cell
  by_cases hc : cell ∉ observed
  · simp only [hc, not_false_eq_true, true_implies]
    apply eventually_all.mpr
    intro wrong
    let correct := division97Label cell.1 (divisionDenominator cell.2)
    by_cases hwrong : wrong ≠ correct
    · obtain ⟨d, s, b, hcode, herror⟩ := h₀ cell hc wrong hwrong
      let err (w : Weights 8 16 4) : ℝ :=
        (star d * (divisionTargetFeature χ cell.1 cell.2 - divisionFeature χ w cell.1 cell.2)).re +
          s * (divisionTargetFeature 1 cell.1 cell.2 - divisionFeature 1 w cell.1 cell.2).re
      have hentry (probe : MulChar (ZMod 97) ℂ) :
          Continuous fun w : Weights 8 16 4 => divisionFeature probe w cell.1 cell.2 :=
        (continuous_apply cell.2).comp ((continuous_apply cell.1).comp (continuous_divisionFeature probe))
      have hresidual (probe : MulChar (ZMod 97) ℂ) :
          Continuous fun w : Weights 8 16 4 =>
            divisionTargetFeature probe cell.1 cell.2 - divisionFeature probe w cell.1 cell.2 :=
        continuous_const.sub (hentry probe)
      have herr : Continuous err :=
        (Complex.continuous_re.comp (continuous_const.mul (hresidual χ))).add
          (continuous_const.mul (Complex.continuous_re.comp (hresidual 1)))
      have hnear := (herr.tendsto w₀).eventually_lt_const herror
      exact hnear.mono fun _ he _ => ⟨d, s, b, hcode, he⟩
    · exact Eventually.of_forall fun _ he => (hwrong he).elim
  · exact Eventually.of_forall fun _ he => (hc he).elim

/-- If the exact checkpoint for a seed satisfies both strict budgets and
the signed recovery inequalities, a single positive-rate tail preserves
these conditions and has a uniform native held-out margin at its limit. -/
theorem division_adamW_limit_of_affine_checkpoint {seed : UInt32} {s : DivisionAdamWState}
    (hs : divisionAdamWRun 2000 seed = some s) (χ : MulChar (ZMod 97) ℂ)
    (hspec : s.weights ∈ divisionStrictSpectralBounds (divisionObserved s.table) χ)
    (haffine : HasDivisionAffineRecovery χ (divisionObserved s.table) s.weights) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  let observed := divisionObserved s.table
  let S := divisionStrictSpectralBounds observed χ ∩ {w | HasDivisionAffineRecovery χ observed w}
  have hS : IsOpen S :=
    (isOpen_divisionStrictSpectralBounds observed χ).inter (isOpen_divisionAffineRecovery χ observed)
  have hmem : s.weights ∈ S := ⟨hspec, haffine⟩
  obtain ⟨amplitude, state, w, hrun, htable, hrates, hzero, hlim, hcertificate⟩ :=
    division_adamW_limit_mem_of_open hS hs hmem
  have hrec : HasDivisionAffineRecovery χ observed w := hcertificate.2
  have hmargin := division_heldoutMargin_of_affine_recovery χ observed w hrec
  have hobserved : divisionObserved (state 0).table = observed :=
    congrArg divisionObserved (htable 0)
  refine ⟨fun t => amplitude * (1 / 2 : ℝ) ^ t, state, w, hrates, hzero, hrun, hlim, ?_⟩
  simpa only [hobserved] using And.intro hcertificate.1 (And.intro hrec hmargin)

example {s : DivisionAdamWState} (h : divisionAdamWRun 2000 11 = some s) (χ : MulChar (ZMod 97) ℂ)
    (hspec : s.weights ∈ divisionStrictSpectralBounds (divisionObserved s.table) χ)
    (haffine : HasDivisionAffineRecovery χ (divisionObserved s.table) s.weights) :=
  division_adamW_limit_of_affine_checkpoint h χ hspec haffine

end Transformer.Rotate90.CapriMicro
