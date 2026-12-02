module

public import Transformer.Rotate90.CapriMicro.DivisionCenteredNuclear
public import Transformer.Rotate90.CapriMicro.DivisionSeed17Matching

/-!
# A centered phase criterion for the seed-17 AdamW limit

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
At a positive first continuation rate, the centered phase residual
and the matching calibration control the two unit budgets. A separate
cap on held-out loss supplies the logit margin. The geometric tail
uses the actual retained state and sampler.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Grokking.FlatSpectrum
open scoped Topology

/-- The observed half is an image of the first 4,656 positions. -/
theorem divisionObserved_card_le (table : Vector (Fin 9312) 9312) :
    (divisionObserved table).card ≤ 4656 := by
  unfold divisionObserved
  exact Finset.card_image_le.trans (by simp)

/-- The match-calibrated phase residual controls the exact nuclear and
training budgets. The held-out loss cap can be chosen below `log 2`. -/
theorem divisionStrictBounds_of_centered (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token) (w : Weights 8 16 4)
    (hseen : ∀ b, (r b, b) ∈ observed) (hcard : observed.card ≤ 4656)
    (hscale : |divisionMatchingScale r (divisionFeature χ w) - 1| ≤ 1 / 100)
    (hshape : frobeniusSq (divisionCenteredResidual χ r (divisionFeature χ w)) < 1 / 96)
    {cap : ℝ} (hcap : 0 < cap) (hsmall : cap < Real.log 2)
    (hloss : ∀ cell ∉ observed, divisionRowLoss w cell.1 cell.2 ≤ cap) :
    w ∈ divisionStrictBounds observed χ := by
  have hbudget : √(96 * frobeniusSq (divisionCenteredResidual χ r (divisionFeature χ w))) < 1 :=
    (Real.sqrt_lt' zero_lt_one).mpr (by linarith only [hshape])
  exact ⟨division_codeError_lt_one_of_centered χ observed r _ hcard hscale hshape,
    ⟨_, hbudget, fun Y hY => division_nuclearGap_le_centered χ observed r hseen _ Y hY⟩,
    division_heldoutMargin_of_loss_cap observed w hcap hsmall hloss⟩

/-- A first positive step satisfying the centered criterion gives a
strict limit of the actual seed-17 continuation with the fixed character. -/
theorem division_adamW_limit_of_immediate_centered (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ) (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    {jump cap : ℝ} (hj : 0 < jump) (hcap : 0 < cap) (hsmall : cap < Real.log 2)
    (hshape : ∃ r : Fin 96 ↪ Token,
      (∀ b, (r b, b) ∈ divisionObserved (divisionAdamWFrozenState 0).table) ∧
      let X := divisionFeature χ (divisionAdamWFrozenJump 0 jump)
      |divisionMatchingScale r X - 1| ≤ 1 / 100 ∧
        frobeniusSq (divisionCenteredResidual χ r X) < 1 / 96)
    (hloss : ∀ cell ∉ divisionObserved (divisionAdamWFrozenState 0).table,
      divisionRowLoss (divisionAdamWFrozenJump 0 jump) cell.1 cell.2 ≤ cap) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      rate 0 = jump ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  obtain ⟨r, hseen, hscale, hresidual⟩ := hshape
  let table := (divisionAdamWFrozenState 0).table
  let observed := divisionObserved table
  have hb := divisionStrictBounds_of_centered χ observed r _ hseen (divisionObserved_card_le table)
    hscale hresidual hcap hsmall hloss
  obtain ⟨rate, state, w, hrate, hrun, htable, hpos, hlim, hw, hstrict⟩ :=
    division_adamW_limit_mem_of_immediate_jump (isOpen_divisionStrictBounds observed χ) hj hb
  exact ⟨rate, state, w, hrate, hpos, hlim, hrun, hw, hχ, hfive, htable 0 ▸ hstrict⟩

example := divisionObserved_card_le (divisionAdamWFrozenState 0).table

end Transformer.Rotate90.CapriMicro
