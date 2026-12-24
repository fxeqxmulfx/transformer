module

public import Transformer.TwoBases.SelfFound.TrainingRead

/-!
# Each stage of the training finds one basis

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the two trainings of `TrainingNetwork` with the rule `alternation` of `TrainingDefs`.
`Main` has the same for gradient descent.

* `ae_first_finds_dirichlet`: stage one, from almost every choice of the starts of its `97` units,
  ends with one Dirichlet character in the denominator of every unit, and the frozen outputs are
  exactly `1` in the channel of `a / b` and `0` elsewhere.
* `ae_second_finds_waves`: stage two, from almost every choice of the starts of its `97` units,
  ends with one additive wave in every unit, each wave once, and reproduces the labels of all
  questions.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

local instance fact97Stages : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- **Stage one finds the Dirichlet characters.** -/
theorem ae_first_finds_dirichlet :
    ∀ᵐ start : FirstLayer,
      let first := trained numeratorInput quotientLabels (findLimit alternation start)
      (∀ j, CanStop numeratorInput quotientLabels alternation start j) ∧
      (∃ character : Fin 97 → MulChar (ZMod 97) ℂ,
        (∀ j, (∃ scale : ℂ, scale ≠ 0 ∧ ∀ b : (ZMod 97)ˣ,
            (first j).2.1 b = scale * conj (character j (b : ZMod 97))) ∧
          (∃ scale : ℂ, (character j = 1 ∨ scale ≠ 0 ∧ (first j).1 0 = 0) ∧
            ∀ a ≠ 0, (first j).1 a = scale * character j a) ∧
          ∃ scale : ℂ, scale ≠ 0 ∧ ∀ q, (first j).2.2 q = scale * conj ((first j).1 q)) ∧
        ∀ some, #{j | character j = some} = if some = 1 then 2 else 1) ∧
      firstOutput first = exactOutput := by
  have h := ae_layer_finds_characters isOrthogonal_denominator isOrthogonal_numeratorInput
    isParts_quotient sum_trace_quotientPart
  rw [← quotientLabels_eq] at h
  filter_upwards [h] with start hstart
  exact ⟨hstart.1, dirichlet_of_singleWave hstart.2⟩

/-- **Stage two finds the additive waves.** -/
theorem ae_second_finds_waves :
    ∀ᵐ start : SecondLayer,
      let second := trained exactOutput allLabels (findLimit alternation start)
      (∀ unit, CanStop exactOutput allLabels alternation start unit) ∧
      (∃ wave : Fin 97 ≃ AddChar (ZMod 97) ℂ, ∀ unit,
        (∃ scale : ℂ, scale ≠ 0 ∧ ∀ x, (second unit).1 x = scale * wave unit x) ∧
        (∃ scale : ℂ, scale ≠ 0 ∧ ∀ c, (second unit).2.1 c = scale * wave unit c) ∧
        ∃ scale : ℂ, scale ≠ 0 ∧ ∀ q, (second unit).2.2 q = scale * conj (wave unit q)) ∧
      ∑ unit, contribution exactOutput (second unit) = allLabels := by
  have h := ae_layer_finds_characters isOrthogonal_character isOrthogonal_exactOutput
    isParts_sum sum_trace_sumPart
  rw [← allLabels_eq] at h
  filter_upwards [h] with start hstart
  obtain ⟨canStop, wave, single, count, fits⟩ := hstart
  exact ⟨canStop, waves_of_singleWave ⟨wave, single, count⟩, fits⟩

end Transformer.TwoBases.SelfFound
