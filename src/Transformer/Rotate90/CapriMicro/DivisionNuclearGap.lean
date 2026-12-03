module

public import Transformer.Rotate90.CapriMicro.RowAdjoint
public import Transformer.Rotate90.Reference.FirstHit
public import Transformer.Grokking.FlatSpectrum.Defs
public import Mathlib.NumberTheory.MulChar.Basic

/-!
# A finite nuclear-gap target for Capri Micro on division modulo 97

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 5.
The task uses the W16/D4/FFN16 run's seed-17 division split. A multiplicative
character probes the softmax of the ordinary tied logits. All training
gradients use ordinary cross-entropy.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Matrix
open Grokking.FlatSpectrum (nuclearNorm)
open CapriMini (softmaxValue)

variable {pairs ffnWidth depth : ℕ+}

/-- A full pass through all observed cells of the unaugmented Capri model. -/
noncomputable def fullGradientStep (observed : Finset (Token × Token))
    (label : Token × Token → Token) (decay η : ℝ) (w : Weights pairs ffnWidth depth) :
    Weights pairs ffnWidth depth :=
  fun i => w i - η * ((∑ cell ∈ observed,
    CapriNorm.rowGradient w cell.1 cell.2 (label cell) i) / observed.card + decay * w i)

/-- The pure full-gradient run uses the existing mask-675 backpropagation
convention, including the derivative at a zero ReLU preactivation. -/
noncomputable def fullGradientRun (observed : Finset (Token × Token))
    (label : Token × Token → Token) (decay η : ℝ) (w₀ : Weights pairs ffnWidth depth) (t : ℕ) :
    Weights pairs ffnWidth depth :=
  (fullGradientStep observed label decay η)^[t] w₀

/-- Column `j` of the division table corresponds to denominator `j + 1`. -/
def divisionDenominator (j : Fin 96) : Token := ⟨j.val + 1, by omega⟩

/-- The first half of the source permutation, indexed on the 97-by-96 table. -/
def divisionObserved (table : Vector (Fin 9312) 9312) : Finset (Token × Fin 96) :=
  Finset.univ.image fun i : Fin 4656 =>
    let slot := table.get ⟨i.val, by omega⟩
    (⟨slot.val / 96, by omega⟩, ⟨slot.val % 96, by omega⟩)

/-- Read a division logit table in the multiplicative character. -/
noncomputable def divisionFeatureOfLogits (χ : MulChar (ZMod 97) ℂ)
    (z : Token → Fin 96 → Token → ℝ) : Matrix Token (Fin 96) ℂ :=
  fun a j => ∑ q : Token, softmaxValue (z a j) q • χ (q.val : ZMod 97)

/-- Read the exact network’s output distribution in the multiplicative character. -/
noncomputable def divisionFeature (χ : MulChar (ZMod 97) ℂ)
    (w : Weights pairs ffnWidth depth) : Matrix Token (Fin 96) ℂ :=
  fun a j => ∑ q : Token, softmaxValue (CapriNorm.logits w a (divisionDenominator j)) q •
    χ (q.val : ZMod 97)

/-- The native score table induces the native softmax character probe. -/
theorem divisionFeatureOfLogits_native (χ : MulChar (ZMod 97) ℂ)
    (w : Weights pairs ffnWidth depth) :
    divisionFeatureOfLogits χ (fun a b => CapriNorm.logits w a (divisionDenominator b)) =
      divisionFeature χ w := rfl

/-- **A finite division endpoint with spectral bounds and a held-out margin**
(`review/flat_spectrum.md`, stage 5). Start W16/D4/FFN16 at seed 17 and
take full gradient steps on its division half-table. One endpoint meets
both unit spectral budgets and a uniform positive native logit margin
on the held-out half. The primitive residue 5 fixes the character. -/
theorem division_fullGradient_nuclearGap :
    ∃ (table : Vector (Fin 9312) 9312) (χ : MulChar (ZMod 97) ℂ)
      (decay η : ℝ) (t : ℕ),
      Reference.splitOrder 17 = some table ∧ Function.Injective χ ∧
      χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      0 < decay ∧ 0 < η ∧ 0 < t ∧
      let observed := divisionObserved table
      let inputs := observed.image fun cell => (cell.1, divisionDenominator cell.2)
      let w := fullGradientRun inputs (fun cell => division97Label cell.1 cell.2)
        decay η (initialWeights 8 16 4 17) t
      let X := divisionFeature χ w
      (∑ cell ∈ observed, ‖X cell.1 cell.2 -
        χ ((division97Label cell.1 (divisionDenominator cell.2)).val : ZMod 97)‖ ^ 2) ≤ 1 ∧
      (∀ Y : Matrix Token (Fin 96) ℂ,
        (∀ cell ∈ observed, Y cell.1 cell.2 = X cell.1 cell.2) →
          nuclearNorm X ≤ nuclearNorm Y + 1) ∧
      ∃ margin > 0,
        ∀ cell : Token × Fin 96, cell ∉ observed →
          let b := divisionDenominator cell.2
          let correct := division97Label cell.1 b
          ∀ q : Token, q ≠ correct →
            margin ≤ CapriNorm.logits w cell.1 b correct - CapriNorm.logits w cell.1 b q := by
  sorry

end Transformer.Rotate90.CapriMicro
