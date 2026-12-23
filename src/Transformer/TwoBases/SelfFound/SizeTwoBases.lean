module

public import Transformer.TwoBases.SelfFound.SizeDivision
public import Transformer.TwoBases.SelfFound.SizePrune
public import Transformer.TwoBases.SelfFound.SizeTwoDecay

/-!
# Weight decay finds the two bases of `a / b + c`

Source: the question whether a network that learns `a / b + c` modulo 97 from the plain labels finds
its two bases by itself: Dirichlet characters for the division and additive waves for the sum.

* `two_bases_of_least_decay`: two layers of product units, with any numbers of units and channels,
  that reproduce the labels with the least weight decay. Every unit of the first layer that is not
  zero has one Dirichlet character in the denominator and the same one in the numerator; every unit
  of the second layer that is not zero is one additive wave in the summand and in the answer.

The two operations of the task choose the bases. No character, wave or power stands in the model,
in the labels or in the weight decay. The zero numerator, where a Dirichlet character says nothing,
leaves a trace in one place only: a unit with the trivial character may take any value at `a = 0`.

What is built in: a unit multiplies one function of each input, the first layer sees `a` and `b`
only, the second sees `c` and the channels, and the weights are complex. The theorem speaks about
the fits of least weight decay, not about the path of training.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]
  {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ} {write : k → channel → ℂ}
  {read : l → channel → ℂ} {summand out : l → ZMod 97 → ℂ}

/-- Pruning both layers leaves their scores alone. -/
lemma FitsQuotientSum.prune
    (fits : FitsQuotientSum numerator denominator write read summand out) :
    FitsQuotientSum (SelfFound.prune numerator denominator write numerator)
      (SelfFound.prune numerator denominator write denominator)
      (SelfFound.prune numerator denominator write write) (SelfFound.prune summand out read read)
      (SelfFound.prune summand out read summand) (SelfFound.prune summand out read out) :=
  fun question candidate => by
    rw [twoLayerScores_eq_mul, unitTable_prune, unitTable_prune, ← twoLayerScores_eq_mul, fits]

/-- In two layers of least weight decay each unit is wholly zero or nowhere zero. -/
lemma alive_or_zero_two_layers
    (fits : FitsQuotientSum numerator denominator write read summand out)
    (attained : weightDecay numerator denominator write + weightDecay read summand out =
      6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ)) :
    (∀ j, Alive numerator denominator write j ∨
      (numerator j = 0 ∧ denominator j = 0 ∧ write j = 0)) ∧
    ∀ u, Alive summand out read u ∨ (summand u = 0 ∧ out u = 0 ∧ read u = 0) := by
  have hleast := least_decay_two_layers fits.prune
  rw [weightDecay_rotate (SelfFound.prune summand out read read)] at hleast
  rw [weightDecay_rotate read] at attained
  have hfirst := weightDecay_prune_le numerator denominator write
  have hsecond := weightDecay_prune_le summand out read
  exact ⟨alive_or_zero (by linarith), alive_or_zero (by linarith)⟩

/-- **Weight decay finds the two bases.** Two layers of product units that reproduce the labels of
`a / b + c` with the least weight decay, at any numbers of units and channels: in the first layer
each unit is zero or has one Dirichlet character, conjugate in `b`, and the same one in `a`; at the
numerator `0` the two agree as well, unless the character is trivial. In the second layer each unit
is zero or is one additive wave in `c` and its conjugate in the answer. -/
theorem two_bases_of_least_decay
    (fits : FitsQuotientSum numerator denominator write read summand out)
    (attained : weightDecay numerator denominator write + weightDecay read summand out =
      6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ)) :
    (∀ j, (numerator j = 0 ∧ denominator j = 0 ∧ write j = 0) ∨
      ∃ character : MulChar (ZMod 97) ℂ,
        (∃ scale ≠ 0, ∀ b : (ZMod 97)ˣ, denominator j b = scale * conj (character b)) ∧
        (∃ scale, ∀ a ≠ 0, numerator j a = scale * character a) ∧
        (character = 1 ∨ ∃ scale ≠ 0, ∀ a, numerator j a = scale * character a)) ∧
    ∀ u, (read u = 0 ∧ summand u = 0 ∧ out u = 0) ∨
      ∃ wave : AddChar (ZMod 97) ℂ,
        (∃ scale ≠ 0, ∀ c, summand u c = scale * wave c) ∧
        ∃ scale ≠ 0, ∀ q, out u q = scale * conj (wave q) := by
  obtain ⟨hfirst, hsecond⟩ := alive_or_zero_two_layers fits attained
  obtain ⟨hquotient, hdifference⟩ := products_of_least_decay fits attained
  refine ⟨fun j => (hfirst j).symm.imp_right fun alive => ?_, fun u => ?_⟩
  · obtain ⟨quotient, h⟩ := hquotient j
    obtain ⟨character, hne, hdenominator, hnumerator, hzero⟩ :=
      exists_dirichlet_of_mul_eq h alive.1 alive.2.1
    exact ⟨character, ⟨_, hne, hdenominator⟩, ⟨_, hnumerator⟩,
      hzero.imp_right fun h => ⟨_, h.1, h.2⟩⟩
  · rcases hsecond u with alive | ⟨hsummand, hout, hread⟩
    · obtain ⟨difference, h⟩ := hdifference u
      obtain ⟨hsummand, hout, wave, hs, ho⟩ := exists_character_of_mul_eq
        (left := summand u) (right := fun q => out u (-q)) (both := fun x => difference (-x))
        (fun c q => by rw [h]; congr 1; ring) alive.1
        fun hneg => alive.2.1 (funext fun q => by simpa using congrFun hneg (-q))
      refine .inr ⟨wave, ⟨_, hsummand, hs⟩, _, hout, fun q => ?_⟩
      have := ho (-q)
      rwa [neg_neg, AddChar.map_neg_eq_conj] at this
    · exact .inl ⟨hread, hsummand, hout⟩

end Transformer.TwoBases.SelfFound
