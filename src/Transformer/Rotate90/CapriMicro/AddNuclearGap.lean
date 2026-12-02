module

public import Transformer.Rotate90.CapriMicro.RowAdjoint
public import Transformer.Grokking.FlatSpectrum.Defs
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Mask

/-!
# A finite nuclear-gap target for pure Capri Micro

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 5.
The task is addition mod 97 on the original SplitMix64 half-table.
The additive character is a fixed probe applied to the softmax of the
ordinary tied logits. All training gradients use ordinary cross-entropy.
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

/-- The original arithmetic half-table, indexed by the two vocabulary entries. -/
def additionObserved : Finset (Token × Token) :=
  Finset.univ.filter fun cell =>
    Grokking.FlatSpectrum.TablePart.E6.halfMask.testBit (97 * cell.1.val + cell.2.val)

/-- The additive character for the fixed diagnostic on mod-97 addition. -/
noncomputable def additionCode (q : Token) : ℂ :=
  ZMod.stdAddChar (q.val : ZMod 97)

/-- Read the exact network's output distribution in the additive character. -/
noncomputable def additionFeature (w : Weights pairs ffnWidth depth) : Matrix Token Token ℂ :=
  fun a b => ∑ q : Token, softmaxValue (CapriNorm.logits w a b) q • additionCode q

/-- **A finite pure-Capri endpoint with spectral bounds and a held-out margin**
(`review/flat_spectrum.md`, stage 5). For the W128/D16/FFN512 initializer at
seed 11, seek a positive decay, a constant positive step and a positive
number of full passes. At the same endpoint, both spectral error budgets
are at most one and every held-out correct logit has a uniform positive
margin over its competitors. -/
theorem addition_fullGradient_nuclearGap :
    ∃ (decay η : ℝ) (t : ℕ), 0 < decay ∧ 0 < η ∧ 0 < t ∧
      let w := fullGradientRun additionObserved (fun cell => cell.1 + cell.2)
        decay η (initialWeights 64 512 16 11) t
      let X := additionFeature w
      (∑ cell ∈ additionObserved, ‖X cell.1 cell.2 - additionCode (cell.1 + cell.2)‖ ^ 2) ≤ 1 ∧
        (∀ Y : Matrix Token Token ℂ,
          (∀ cell ∈ additionObserved, Y cell.1 cell.2 = X cell.1 cell.2) →
            nuclearNorm X ≤ nuclearNorm Y + 1) ∧
        ∃ margin > 0,
          ∀ cell : Token × Token, cell ∉ additionObserved →
            ∀ q : Token, q ≠ cell.1 + cell.2 →
              margin ≤ CapriNorm.logits w cell.1 cell.2 (cell.1 + cell.2) -
                CapriNorm.logits w cell.1 cell.2 q := by
  sorry

end Transformer.Rotate90.CapriMicro
