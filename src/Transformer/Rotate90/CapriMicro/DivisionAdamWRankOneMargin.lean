module

public import Transformer.Rotate90.CapriMicro.DivisionLossBounds

/-!
# Rank-one recovery and the AdamW margin on seeds 11 and 17

Source: `review/flat_spectrum.md`, *Rank-one recovery certificate at an AdamW limit*,
following Theorem G and QR3.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Matrix
open scoped Topology
open Grokking.FlatSpectrum (nuclearNorm)

/-- **A rank-one certificate for the native held-out margin on each seed.**
The phase and principal characters give two rank-one reference tables. For each
held-out competitor, an affine function of the two probes must lower-bound the
correct-versus-competitor probability difference on every individual answer code.
The signed recovery error must stay below the affine function's value on the
reference tables. The principal character supplies the probability of a nonzero
answer, which detects mass that can cancel in the phase probe. -/
theorem division_adamW_limit_rankOneMargin :
    ∀ seed : {s : UInt32 // s = 11 ∨ s = 17},
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4)
      (χ : MulChar (ZMod 97) ℂ),
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed.val = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      let observed := divisionObserved (state 0).table
      let X := divisionFeature χ w
      let K := divisionTargetFeature χ
      let nonzeroFeature := divisionFeature 1 w
      let nonzeroTarget := divisionTargetFeature 1
      (∑ cell ∈ observed, ‖X cell.1 cell.2 - K cell.1 cell.2‖ ^ 2) ≤ 1 ∧
      (∀ Y : Matrix Token (Fin 96) ℂ,
        (∀ cell ∈ observed, Y cell.1 cell.2 = X cell.1 cell.2) →
          nuclearNorm X ≤ nuclearNorm Y + 1) ∧
      (∀ cell : Token × Fin 96, cell ∉ observed →
        let correct := division97Label cell.1 (divisionDenominator cell.2)
        ∀ wrong : Token, wrong ≠ correct →
          ∃ (direction : ℂ) (nonzeroScale offset : ℝ),
            (∀ q : Token,
              (star direction * χ (q.val : ZMod 97)).re +
                  nonzeroScale * ((1 : MulChar (ZMod 97) ℂ) (q.val : ZMod 97)).re + offset ≤
                if q = correct then 1 else if q = wrong then -1 else 0) ∧
            (star direction * (K cell.1 cell.2 - X cell.1 cell.2)).re +
                nonzeroScale * (nonzeroTarget cell.1 cell.2 - nonzeroFeature cell.1 cell.2).re <
              (star direction * K cell.1 cell.2).re +
                nonzeroScale * (nonzeroTarget cell.1 cell.2).re + offset) ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  sorry

end Transformer.Rotate90.CapriMicro
