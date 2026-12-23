import Mathlib.Analysis.Fourier.FiniteAbelian.PontryaginDuality
import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisDefs

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

namespace SelfBasisTargets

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

/-- **T8a.** A layer with as many units as the group has elements that reproduces the labels has
one character in each unit, and each character once. -/
theorem target_units_are_characters (width : Fintype.card k = Fintype.card G)
    {left right out : k → G → ℂ} (fits : FitsLabels left right out) :
    ∃ frequency : k ≃ AddChar G ℂ, ∀ j,
      (∃ scale ≠ 0, ∀ x, left j x = scale * frequency j x) ∧
      (∃ scale ≠ 0, ∀ x, right j x = scale * frequency j x) ∧
      ∃ scale ≠ 0, ∀ x, out j x = scale * conj (frequency j x) := by
  sorry

/-- The Euclidean size of a function. -/
noncomputable def size (function : G → ℂ) : ℝ := √(∑ x, ‖function x‖ ^ 2)

/-- **T8b.** At any width the labels cost at least `|G| ^ (3/2)`, and a layer that attains it has a
single character in every unit that is not zero. -/
theorem target_least_size {left right out : k → G → ℂ} (fits : FitsLabels left right out) :
    (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) ≤ ∑ j, size (left j) * size (right j) * size (out j) ∧
    ((∑ j, size (left j) * size (right j) * size (out j)) = (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) →
      ∀ j, size (left j) * size (right j) * size (out j) ≠ 0 → ∃ character : AddChar G ℂ,
        (∃ scale ≠ 0, ∀ x, left j x = scale * character x) ∧
        (∃ scale ≠ 0, ∀ x, right j x = scale * character x) ∧
        ∃ scale ≠ 0, ∀ x, out j x = scale * conj (character x)) := by
  sorry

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

/-- **T8c, the two bases are forced.** Two layers of `97` product units each, with any number of
channels between them, that reproduce the labels of `a / b + c`: every unit of the first layer is a
Dirichlet character in `b` and, off `a = 0`, a multiple of the same character in `a`; every unit of
the second layer is an additive wave in `c` and in the answer. All characters and waves occur. -/
theorem target_two_bases_forced (firstWidth : Fintype.card k = 97) (secondWidth : Fintype.card l = 97)
    {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ} {write : k → channel → ℂ}
    {read : l → channel → ℂ} {summand out : l → ZMod 97 → ℂ}
    (fits : ∀ question candidate,
      twoLayerScores numerator denominator write read summand out question candidate =
        if candidate = answer question then 1 else 0) :
    (∃ character : k → MulChar (ZMod 97) ℂ, Function.Surjective character ∧ ∀ j,
      (∃ scale ≠ 0, ∀ b, denominator j b = scale * conj (character j b)) ∧
      ∃ scale, ∀ a ≠ 0, numerator j a = scale * character j a) ∧
    ∃ wave : l ≃ AddChar (ZMod 97) ℂ, ∀ unit,
      (∃ scale ≠ 0, ∀ c, summand unit c = scale * wave unit c) ∧
      ∃ scale ≠ 0, ∀ q, out unit q = scale * conj (wave unit q) := by
  sorry

/-- **T8d.** Neither layer can be narrower. -/
theorem target_least_width {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ}
    {write : k → channel → ℂ} {read : l → channel → ℂ} {summand out : l → ZMod 97 → ℂ}
    (fits : ∀ question candidate,
      twoLayerScores numerator denominator write read summand out question candidate =
        if candidate = answer question then 1 else 0) :
    97 ≤ Fintype.card k ∧ 97 ≤ Fintype.card l := by
  sorry

end TwoLayers

end SelfBasisTargets
