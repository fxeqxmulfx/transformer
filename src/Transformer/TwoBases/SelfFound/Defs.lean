module

public import Mathlib.Analysis.Fourier.FiniteAbelian.PontryaginDuality
public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisDefs

/-!
# Product units and the plain labels

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself. The data here are the labels alone, `1` at the right answer and `0` elsewhere. The model is
a layer of product units: unit `j` multiplies a function of one input by a function of the other
and writes a function of the answer. No character, wave or power stands in the model or in the
labels; such functions may appear only in conclusions.

* `unitScores` are the scores of one layer, `FitsLabels` says that they are the labels of
  `first + second`.
* `size` is the Euclidean size of a function.
* `twoLayerScores` are the scores of two such layers for `a / b + c`, joined by any number of
  channels.

What is built in: the weights are complex, and a unit multiplies its two inputs.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum

section OneOperation

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]

/-- The scores of a layer of product units: unit `j` multiplies a function of each input and writes
a function of the answer. Nothing says which functions. -/
def unitScores (left right out : k → G → ℂ) (first second answer : G) : ℂ :=
  ∑ j, left j first * right j second * out j answer

/-- The labels alone: `1` at the right answer and `0` elsewhere. -/
def FitsLabels (left right out : k → G → ℂ) : Prop :=
  ∀ first second answer,
    unitScores left right out first second answer = if answer = first + second then 1 else 0

/-- The Euclidean size of a function. -/
noncomputable def size (function : G → ℂ) : ℝ := √(∑ x, ‖function x‖ ^ 2)

end OneOperation

section TwoLayers

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]

/-- The scores of two layers of product units. The first reads `a` and `b` and writes into the
channels; the second reads the channels and `c`. No basis is named. -/
def twoLayerScores (numerator : k → ZMod 97 → ℂ) (denominator : k → (ZMod 97)ˣ → ℂ)
    (write : k → channel → ℂ) (read : l → channel → ℂ) (summand out : l → ZMod 97 → ℂ)
    (question : Question) (candidate : ZMod 97) : ℂ :=
  ∑ unit, (∑ i, read unit i *
      ∑ j, numerator j question.1.1 * denominator j question.1.2 * write j i) *
    summand unit question.2 * out unit candidate

end TwoLayers

end Transformer.TwoBases.SelfFound
